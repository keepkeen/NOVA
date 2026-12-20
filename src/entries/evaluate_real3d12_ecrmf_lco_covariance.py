#!/usr/bin/env python3
"""Evaluate one fixed LCO-covariance detector on complete Real3D-12."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import build_real3d12_flow_archive_ecrmf_cache as cache  # noqa: E402
from entries import evaluate_real3d12_flow_archive_ecrmf as old_evaluator  # noqa: E402
from entries import (  # noqa: E402
    run_real3d12_ecrmf_lco_covariance_synthesis_source_comparison as training,
)

FORMAT = "real3d12_ecrmf_lco_covariance_real3d12_exploratory_v1"
CLASSES = training.CLASSES
ALLOWED_ARMS = training.ARMS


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
        json.dumps(training.parent._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[LeaveCenterOutEquivariantCovarianceField, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise RuntimeError("LCO detector checkpoint payload must be a mapping")
    row = dict(payload)
    if (
        row.get("format") != training.CHECKPOINT_FORMAT
        or row.get("arm") not in ALLOWED_ARMS
        or int(row.get("seed", -1)) != training.SEED
        or int(row.get("stage_a_epochs", -1)) != training.STAGE_A_EPOCHS
        or int(row.get("stage_a_updates", -1)) != training.STAGE_A_UPDATES
        or int(row.get("stage_b_epochs", -1)) != training.STAGE_B_EPOCHS
        or int(row.get("stage_b_updates", -1)) != training.STAGE_B_UPDATES
        or row.get("checkpoint_rule") != "fixed_stageB_epoch8_no_validation_selection"
        or row.get("score_contract") != training.SCORE_CONTRACT
        or row.get("detector_preregistration_sha256") != training.DETECTOR_PREREGISTRATION_SHA256
        or row.get("graph_amendment_sha256") != training.GRAPH_AMENDMENT_SHA256
        or row.get("checkpoint_selected_using_validation") is not False
    ):
        raise RuntimeError("checkpoint is not the frozen LCO Stage-B endpoint")
    config = LeaveCenterOutCovarianceConfig.from_mapping(row["model_config"])
    if config.as_dict() != training.normal.MODEL_CONFIG.as_dict():
        raise RuntimeError("LCO checkpoint model configuration drift")
    model = LeaveCenterOutEquivariantCovarianceField(
        config,
        baseline_sigma=float(row["baseline_sigma"]),
    ).to(device)
    model.load_state_dict(row["model_state"], strict=True)
    model.eval()
    return model, row


def _local_index(rows: np.ndarray) -> np.ndarray:
    return np.stack([cache._tree_index(row, row, cache.FULL_NEIGHBOURS) for row in rows]).astype(
        np.int64
    )


@torch.inference_mode()
def _prepare_references(
    references: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    local = _local_index(references)
    return {
        "references": torch.from_numpy(references[None]).to(device=device, dtype=torch.float32),
        "reference_local_index": torch.from_numpy(local[None]).to(device=device, dtype=torch.long),
    }


def _query_batch(
    query: np.ndarray,
    references: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    local = cache._tree_index(query, query, cache.FULL_NEIGHBOURS).astype(np.int64)
    cross = np.stack(
        [
            cache._tree_index(query, reference, cache.REFERENCE_NEIGHBOURS)
            for reference in references
        ]
    ).astype(np.int64)
    return {
        "query_roles": torch.from_numpy(query[None, None]).to(device=device, dtype=torch.float32),
        "query_local_index": torch.from_numpy(local[None, None]).to(
            device=device, dtype=torch.long
        ),
        "cross_reference_index": torch.from_numpy(cross[None, None]).to(
            device=device, dtype=torch.long
        ),
        "reference_valid": torch.ones((1, 1, 4), device=device, dtype=torch.bool),
    }


@torch.inference_mode()
def _score(
    model: LeaveCenterOutEquivariantCovarianceField,
    query: np.ndarray,
    references: np.ndarray,
    reference_batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    batch = _query_batch(query, references, device)
    with torch.autocast(device_type=device.type, enabled=False):
        output = model(
            batch["query_roles"].float(),
            reference_batch["references"].float(),
            reference_valid=batch["reference_valid"],
            query_local_index=batch["query_local_index"],
            reference_local_index=reference_batch["reference_local_index"],
            cross_reference_index=batch["cross_reference_index"],
        )
    energy = output["conditional_nll"] - output["baseline_nll"]
    point_score = F.softplus(energy)[0, 0]
    displacement = output["fixed_displacement"][0, 0]
    raw_k1 = torch.linalg.vector_norm(displacement, dim=-1).amin(dim=0)
    covariance_trace = output["covariance"].diagonal(dim1=-2, dim2=-1).sum(-1)
    posterior_trace = (output["posterior"] * covariance_trace).sum(dim=2)
    posterior_mahalanobis = (output["posterior"] * output["mahalanobis"]).sum(dim=2)
    diagnostics = {
        "conditional_gain_mean": float(output["mixture_gain"].mean()),
        "anisotropic_gain_mean": float(output["anisotropic_gain"].mean()),
        "anisotropy_ratio_median": float(output["anisotropy_ratio"].median()),
        "covariance_trace_mean": float(posterior_trace.mean()),
        "mahalanobis_mean": float(posterior_mahalanobis.mean()),
        "iso_log_ratio_mean": float(output["iso_log_ratio"].mean()),
        "centroid_gap_anisotropic_ratio_mean": float(
            output["anisotropic_variance_ratio"][..., 2].mean()
        ),
    }
    score_np = point_score.float().cpu().numpy().astype(np.float32)
    raw_np = raw_k1.float().cpu().numpy().astype(np.float32)
    if (
        score_np.shape != (cache.POINT_COUNT,)
        or raw_np.shape != (cache.POINT_COUNT,)
        or not np.all(np.isfinite(score_np))
        or not np.all(np.isfinite(raw_np))
    ):
        raise RuntimeError("LCO Real3D score is invalid")
    return score_np, raw_np, diagnostics


def _object_score(value: np.ndarray) -> float:
    tensor = torch.from_numpy(np.asarray(value, dtype=np.float32))
    return float(training._top_fraction_mean(tensor, 0.01))


@torch.inference_mode()
def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    model: LeaveCenterOutEquivariantCovarianceField,
    device: torch.device,
) -> dict[str, Any]:
    reference_ids, references, frame = old_evaluator._reference_for_class(args, class_name)
    item = old_evaluator.base._official_item(args, class_name)
    if tuple(str(value) for value in item.reference_ids) != reference_ids:
        raise RuntimeError(f"{class_name}: Real3D/reference order drift")
    reference_batch = _prepare_references(references, device)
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
            f"[lco-real3d12] class={class_name} object={object_index + 1}/"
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
        "point": old_evaluator.base._metric(labels_point, scores_point),
        "object": old_evaluator.base._metric(labels_object, scores_object),
        "raw_k1_point": old_evaluator.base._metric(labels_point, scores_raw),
        "raw_k1_object": old_evaluator.base._metric(labels_object, scores_raw_object),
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


def _macro(per_class: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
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
    for path in (
        args.detector_checkpoint,
        args.official_root,
        args.stage9_feature_cache_root,
        args.synthetic_panel_root,
        args.upstream_code_root,
        args.aligned_root,
        args.reference_checkpoint,
        args.reference_contract_document,
    ):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    device = torch.device(str(args.device))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("LCO Real3D evaluation requires CUDA")
    output_dir = Path(args.output_dir).expanduser().resolve()
    model, checkpoint = _load_checkpoint(Path(args.detector_checkpoint), device)
    checkpoint_audit = {
        "checkpoint": str(Path(args.detector_checkpoint).resolve()),
        "checkpoint_sha256": training._sha256(Path(args.detector_checkpoint)),
        "format": checkpoint["format"],
        "arm": checkpoint["arm"],
        "seed": checkpoint["seed"],
        "stage_a_updates": checkpoint["stage_a_updates"],
        "stage_b_updates": checkpoint["stage_b_updates"],
        "checkpoint_selected_using_real3d": False,
    }
    if output_dir.exists():
        existing = output_dir / "checkpoint_audit.json"
        if not existing.is_file() or json.loads(existing.read_text()) != checkpoint_audit:
            raise RuntimeError("LCO Real3D resume checkpoint audit drift")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(output_dir / "checkpoint_audit.json", checkpoint_audit)
    class_root = output_dir / "per_class"
    class_root.mkdir(parents=True, exist_ok=True)
    per_class: dict[str, Any] = {}
    for class_name in CLASSES:
        path = class_root / f"{class_name}.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if row.get("class_name") != class_name:
                raise RuntimeError(f"{class_name}: resumed Real3D class drift")
            per_class[class_name] = row["result"]
            print(f"[lco-real3d12] class={class_name} resume=complete", flush=True)
            continue
        result = _evaluate_class(args, class_name, model, device)
        per_class[class_name] = result
        _write_json(path, {"class_name": class_name, "result": result})
    macro = _macro(per_class)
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
        "score_contract": training.SCORE_CONTRACT,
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


def main(argv: Sequence[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
