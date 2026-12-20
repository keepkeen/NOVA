#!/usr/bin/env python3
"""Evaluate one frozen ECRMF checkpoint on the complete Real3D-12 split."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_reference_mixture_normality_field import (  # noqa: E402
    E3ReferenceMixtureFieldConfig,
    E3ReferenceMixtureNormalityField,
)
from entries import build_real3d12_flow_archive_ecrmf_cache as cache  # noqa: E402
from entries import cache_ncrf_flow_canonical_offset_repair as reference_cache  # noqa: E402
from entries import evaluate_ncrf_flow_canonical_offset_repair as base  # noqa: E402
from entries import run_real3d12_flow_archive_ecrmf as trainer  # noqa: E402

FORMAT = "real3d12_flow_archive_ecrmf_real3d12_exploratory_v1"
CLASSES = tuple(base.DEFAULT_CLASSES)
ALLOWED_ARMS = (trainer.ARM, "F15-ECRMF-v1")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-checkpoint", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache-root", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-contract-document", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(trainer._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[E3ReferenceMixtureNormalityField, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise RuntimeError("ECRMF checkpoint payload must be a mapping")
    row = dict(payload)
    if (
        row.get("format") != trainer.CHECKPOINT_FORMAT
        or row.get("arm") not in ALLOWED_ARMS
        or int(row.get("seed", -1)) != trainer.SEED
        or int(row.get("stage_a_epochs", -1)) != trainer.STAGE_A_EPOCHS
        or int(row.get("stage_b_epochs", -1)) != trainer.STAGE_B_EPOCHS
        or int(row.get("stage_a_updates", -1)) != trainer.STAGE_A_UPDATES
        or int(row.get("stage_b_updates", -1)) != trainer.STAGE_B_UPDATES
        or int(row.get("optimizer_updates_executed", -1)) != trainer.TOTAL_UPDATES
        or row.get("checkpoint_rule") != "fixed_stageB_epoch8_no_validation_selection"
        or row.get("score_contract") != trainer.SCORE_CONTRACT
    ):
        raise RuntimeError("checkpoint is not the frozen ECRMF Stage-B endpoint")
    config = E3ReferenceMixtureFieldConfig.from_mapping(row["model_config"])
    if config.as_dict() != trainer.MODEL_CONFIG.as_dict():
        raise RuntimeError("ECRMF checkpoint model configuration drift")
    model = E3ReferenceMixtureNormalityField(
        config,
        baseline_sigma=float(row["baseline_sigma"]),
    )
    model.load_state_dict(row["model_state"], strict=True)
    model.to(device).eval()
    return model, row


def _reference_for_class(
    args: argparse.Namespace,
    class_name: str,
) -> tuple[tuple[str, ...], np.ndarray, Any]:
    helper = SimpleNamespace(
        class_name=str(class_name),
        checkpoint=Path(args.reference_checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.reference_contract_document),
    )
    (
        checkpoint,
        _,
        reference_ids,
        reference_points,
        _,
        _,
        _,
        frame,
    ) = reference_cache._reference_context(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("normal reference checkpoint used real anomalies")
    references = np.stack(
        [frame.transform_points(np.asarray(row, dtype=np.float32)) for row in reference_points]
    ).astype(np.float32)
    if references.shape != (4, cache.POINT_COUNT, 3):
        raise RuntimeError(f"{class_name}: authoritative reference shape drift")
    return tuple(str(value) for value in reference_ids), references, frame


def _hierarchy_batch(
    rows: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    local = np.stack([cache._tree_index(row, row, cache.FULL_NEIGHBOURS) for row in rows]).astype(
        np.int64
    )
    hierarchy = [
        cache.hierarchy_indices_numpy(
            row,
            coarse_points=cache.COARSE_POINTS,
            coarse_neighbours=cache.COARSE_NEIGHBOURS,
            interpolation_neighbours=cache.INTERPOLATION_NEIGHBOURS,
        )
        for row in rows
    ]
    return {
        "local": torch.from_numpy(local[None]).to(device),
        "coarse": torch.from_numpy(
            np.stack([item["coarse_index"] for item in hierarchy]).astype(np.int64)[None]
        ).to(device),
        "coarse_local": torch.from_numpy(
            np.stack([item["coarse_local_index"] for item in hierarchy]).astype(np.int64)[None]
        ).to(device),
        "interpolation": torch.from_numpy(
            np.stack([item["interpolation_index"] for item in hierarchy]).astype(np.int64)[None]
        ).to(device),
    }


@torch.inference_mode()
def _prepare_references(
    model: E3ReferenceMixtureNormalityField,
    references: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    hierarchy = _hierarchy_batch(references, device)
    batch = {
        "references": torch.from_numpy(references[None]).to(device),
        "reference_local_index": hierarchy["local"],
        "reference_coarse_index": hierarchy["coarse"],
        "reference_coarse_local_index": hierarchy["coarse_local"],
        "reference_interpolation_index": hierarchy["interpolation"],
    }
    with torch.autocast(device_type=device.type, enabled=False):
        encoded = model.encode_reference_carriers(
            batch["references"].float(),
            reference_local_index=batch["reference_local_index"],
            reference_coarse_index=batch["reference_coarse_index"],
            reference_coarse_local_index=batch["reference_coarse_local_index"],
            reference_interpolation_index=batch["reference_interpolation_index"],
        )
    return batch, encoded


def _query_batch(
    query: np.ndarray,
    references: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    hierarchy = cache.hierarchy_indices_numpy(
        query,
        coarse_points=cache.COARSE_POINTS,
        coarse_neighbours=cache.COARSE_NEIGHBOURS,
        interpolation_neighbours=cache.INTERPOLATION_NEIGHBOURS,
    )
    cross = np.stack(
        [
            cache._tree_index(query, reference, cache.REFERENCE_NEIGHBOURS)
            for reference in references
        ]
    ).astype(np.int64)
    return {
        "query_roles": torch.from_numpy(query[None, None]).to(device),
        "query_local_index": torch.from_numpy(
            cache._tree_index(query, query, cache.FULL_NEIGHBOURS)[None, None].astype(np.int64)
        ).to(device),
        "query_coarse_index": torch.from_numpy(
            hierarchy["coarse_index"].astype(np.int64)[None, None]
        ).to(device),
        "query_coarse_local_index": torch.from_numpy(
            hierarchy["coarse_local_index"].astype(np.int64)[None, None]
        ).to(device),
        "query_interpolation_index": torch.from_numpy(
            hierarchy["interpolation_index"].astype(np.int64)[None, None]
        ).to(device),
        "cross_reference_index": torch.from_numpy(cross[None, None]).to(device),
    }


@torch.inference_mode()
def _score(
    model: E3ReferenceMixtureNormalityField,
    query: np.ndarray,
    references: np.ndarray,
    reference_batch: Mapping[str, torch.Tensor],
    reference_encoded: Mapping[str, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    query_batch = _query_batch(query, references, device)
    with torch.autocast(device_type=device.type, enabled=False):
        query_encoded = model.encode_query_carriers(
            query_batch["query_roles"].float(),
            query_local_index=query_batch["query_local_index"],
            query_coarse_index=query_batch["query_coarse_index"],
            query_coarse_local_index=query_batch["query_coarse_local_index"],
            query_interpolation_index=query_batch["query_interpolation_index"],
        )
        encoded = model.combine_encoded_geometry(
            query_batch["query_roles"].float(),
            reference_batch["references"].float(),
            query_encoded,
            reference_encoded,
            cross_reference_index=query_batch["cross_reference_index"],
        )
        output = model.field_from_encoded(
            encoded,
            torch.ones((1, 1, 4), device=device, dtype=torch.bool),
        )
    score = output["point_score"][0, 0].float().cpu().numpy()
    displacement = output["fixed_displacement"][0, 0]
    raw_k1 = torch.linalg.vector_norm(displacement, dim=-1).amin(dim=0).cpu().numpy()
    prior = output["prior"][0, 0].float().clamp_min(1.0e-12)
    diagnostics = {
        "sigma_mean": float(output["sigma"].mean()),
        "sigma_spatial_std": float(output["sigma"].std(dim=-1, unbiased=False).mean()),
        "mean_spatial_std": float(output["mean"].std(dim=-2, unbiased=False).mean()),
        "router_entropy": float(-(prior * prior.log()).sum(dim=0).mean()),
        "router_spatial_std": float(prior.std(dim=-1, unbiased=False).mean()),
        "mixture_gain_mean": float(output["mixture_gain"].mean()),
    }
    if (
        score.shape != (cache.POINT_COUNT,)
        or raw_k1.shape != (cache.POINT_COUNT,)
        or not np.all(np.isfinite(score))
        or not np.all(np.isfinite(raw_k1))
    ):
        raise RuntimeError("ECRMF Real3D score is invalid")
    return score.astype(np.float32), raw_k1.astype(np.float32), diagnostics


def _object_score(value: np.ndarray) -> float:
    tensor = torch.from_numpy(np.asarray(value, dtype=np.float32))
    return float(trainer._top_fraction_mean(tensor, 0.01))


@torch.inference_mode()
def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    model: E3ReferenceMixtureNormalityField,
    device: torch.device,
) -> dict[str, Any]:
    reference_ids, references, frame = _reference_for_class(args, class_name)
    item = base._official_item(args, class_name)
    if tuple(str(value) for value in item.reference_ids) != reference_ids:
        raise RuntimeError(f"{class_name}: Real3D/reference order drift")
    reference_batch, reference_encoded = _prepare_references(model, references, device)
    point_labels: list[np.ndarray] = []
    point_scores: list[np.ndarray] = []
    raw_scores: list[np.ndarray] = []
    object_labels: list[int] = []
    object_scores: list[float] = []
    raw_object_scores: list[float] = []
    diagnostic_rows: list[dict[str, float]] = []
    object_rows: list[dict[str, Any]] = []
    for object_index, (points, labels) in enumerate(
        zip(item.official_points, item.official_labels)
    ):
        query = frame.transform_points(np.asarray(points, dtype=np.float32)).astype(np.float32)
        label = np.asarray(labels, dtype=np.uint8).reshape(-1)
        if query.shape != (cache.POINT_COUNT, 3) or label.size != cache.POINT_COUNT:
            raise RuntimeError(f"{class_name}: Real3D point-count drift")
        score, raw_k1, diagnostics = _score(
            model,
            query,
            references,
            reference_batch,
            reference_encoded,
            device,
        )
        metadata = item.official_rows[object_index]
        object_label = int(metadata.get("object_label", int(np.any(label))))
        object_score = _object_score(score)
        raw_object = _object_score(raw_k1)
        point_labels.append(label)
        point_scores.append(score)
        raw_scores.append(raw_k1)
        object_labels.append(object_label)
        object_scores.append(object_score)
        raw_object_scores.append(raw_object)
        diagnostic_rows.append(diagnostics)
        object_rows.append(
            {
                "class_name": class_name,
                "object_index": object_index,
                "object_label": object_label,
                "object_score": object_score,
                "raw_k1_object_score": raw_object,
                **diagnostics,
            }
        )
        print(
            f"[ecrmf-real3d12] class={class_name} object={object_index + 1}/"
            f"{len(item.official_points)}",
            flush=True,
        )
    labels_point = np.concatenate(point_labels)
    scores_point = np.concatenate(point_scores)
    scores_raw = np.concatenate(raw_scores)
    labels_object = np.asarray(object_labels, dtype=np.uint8)
    scores_object = np.asarray(object_scores, dtype=np.float64)
    scores_raw_object = np.asarray(raw_object_scores, dtype=np.float64)
    return {
        "point": base._metric(labels_point, scores_point),
        "object": base._metric(labels_object, scores_object),
        "raw_k1_point": base._metric(labels_point, scores_raw),
        "raw_k1_object": base._metric(labels_object, scores_raw_object),
        "objects": int(labels_object.size),
        "points": int(labels_point.size),
        "normal_object_score_mean": float(np.mean(scores_object[labels_object == 0])),
        "anomaly_object_score_mean": float(np.mean(scores_object[labels_object == 1])),
        "normal_raw_k1_object_mean": float(np.mean(scores_raw_object[labels_object == 0])),
        "anomaly_raw_k1_object_mean": float(np.mean(scores_raw_object[labels_object == 1])),
        "diagnostics": {
            key: float(np.mean([row[key] for row in diagnostic_rows])) for key in diagnostic_rows[0]
        },
        "object_rows": object_rows,
    }


def _macro(per_class: Mapping[str, Any], prefix: str) -> dict[str, float]:
    return {
        "point_auroc": float(
            np.mean([per_class[name][prefix + "point"]["auroc"] for name in CLASSES])
        ),
        "point_ap": float(np.mean([per_class[name][prefix + "point"]["ap"] for name in CLASSES])),
        "object_auroc": float(
            np.mean([per_class[name][prefix + "object"]["auroc"] for name in CLASSES])
        ),
        "object_ap": float(np.mean([per_class[name][prefix + "object"]["ap"] for name in CLASSES])),
    }


def run(args: argparse.Namespace) -> Path:
    required = (
        args.detector_checkpoint,
        args.official_root,
        args.stage9_feature_cache_root,
        args.synthetic_panel_root,
        args.upstream_code_root,
        args.aligned_root,
        args.reference_checkpoint,
        args.reference_contract_document,
    )
    for path in required:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    device = torch.device(str(args.device))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("ECRMF Real3D evaluation requires CUDA")
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing ECRMF Real3D root: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    model, checkpoint = _load_checkpoint(Path(args.detector_checkpoint), device)
    checkpoint_audit = {
        "checkpoint": str(Path(args.detector_checkpoint).resolve()),
        "checkpoint_sha256": trainer._sha256(Path(args.detector_checkpoint)),
        "format": checkpoint["format"],
        "arm": checkpoint["arm"],
        "seed": checkpoint["seed"],
        "stage_a_epochs": checkpoint["stage_a_epochs"],
        "stage_b_epochs": checkpoint["stage_b_epochs"],
        "updates": checkpoint["optimizer_updates_executed"],
        "checkpoint_selected_using_real3d": False,
    }
    _write_json(output_dir / "checkpoint_audit.json", checkpoint_audit)
    per_class = {
        class_name: _evaluate_class(args, class_name, model, device) for class_name in CLASSES
    }
    macro = _macro(per_class, "")
    raw_macro = _macro(per_class, "raw_k1_")
    stress = ("airplane", "chicken", "duck", "gemstone")
    strong = ("fish", "seahorse", "shell", "starfish")
    result = {
        "format": FORMAT,
        "status": "COMPLETE / EXPLORATORY",
        "arm": checkpoint["arm"],
        "seed": checkpoint["seed"],
        "classes": list(CLASSES),
        "checkpoint": checkpoint_audit,
        "score_contract": trainer.SCORE_CONTRACT,
        "graph_contract": cache.GRAPH_CONTRACT,
        "macro": macro,
        "raw_k1_macro": raw_macro,
        "per_class": per_class,
        "stress_class_mean_object_auroc": float(
            np.mean([per_class[name]["object"]["auroc"] for name in stress])
        ),
        "strong_class_mean_object_auroc": float(
            np.mean([per_class[name]["object"]["auroc"] for name in strong])
        ),
        "object_gt_0p90": bool(macro["object_auroc"] > 0.90),
        "all_values_finite": all(math.isfinite(float(value)) for value in macro.values()),
        "checkpoint_selected_using_real3d": False,
        "threshold_or_formula_selected_using_real3d": False,
        "normalization_selected_using_real3d": False,
        "ensemble_used": False,
        "promotion_allowed": False,
        "exploratory": True,
    }
    result_path = output_dir / "result.json"
    _write_json(result_path, result)
    _write_json(
        output_dir / "object_rows.json",
        {"rows": [row for class_name in CLASSES for row in per_class[class_name]["object_rows"]]},
    )
    print(result_path, flush=True)
    return result_path


if __name__ == "__main__":
    run(_parse_args())
