#!/usr/bin/env python3
"""Evaluate one spatial conditional-tail v2 endpoint on Real3D-12."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
)
from core.phase5_ad.e3_lco_reference_shape_covariance_field import (  # noqa: E402
    ReferenceShapeOnlyCovarianceField,
)
from core.phase5_ad.e3_lco_spatial_conditional_tail import (  # noqa: E402
    spatial_object_score,
    spatial_point_map,
)
from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import evaluate_real3d12_ecrmf_lco_covariance as old_lco  # noqa: E402
from entries import (  # noqa: E402
    run_real3d12_ecrmf_lco_spatial_conditional_tail_v2_upper_bound as training,
)
from entries import (  # noqa: E402
    select_real3d12_ecrmf_lco_spatial_tail_v2_score as selector,
)

FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_real3d12_v1"
CLASSES = training.CLASSES


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-checkpoint", type=Path, required=True)
    parser.add_argument("--score-selection", type=Path, required=True)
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
        json.dumps(training.parent.parent._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_selection(path: Path) -> dict[str, Any]:
    row = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        row.get("format") != selector.FORMAT
        or row.get("status") != "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1"
        or row.get("point_candidate") != selector.EXPECTED_POINT_CANDIDATE
        or row.get("object_candidate") != selector.EXPECTED_OBJECT_CANDIDATE
        or row.get("object_pooling") != selector.EXPECTED_OBJECT_POOLING
        or row.get("point_selection_rule") != selector.POINT_SELECTION_RULE
        or row.get("object_selection_rule") != selector.OBJECT_SELECTION_RULE
        or row.get("selection_rule") != selector.SELECTION_RULE
        or row.get("cluster_result_sha256") != selector.EXPECTED_CLUSTER_RESULT_SHA256
        or row.get("score_amendment_sha256") != selector.EXPECTED_SCORE_AMENDMENT_SHA256
        or row.get("rank_fusion_considered") is not False
    ):
        raise RuntimeError("invalid spatial-v2 score selection")
    return row


def _load_model(
    checkpoint_path: Path,
    score_selection_path: Path,
    device: torch.device,
) -> tuple[
    LeaveCenterOutEquivariantCovarianceField,
    dict[str, Any],
    LCOConditionalTailCalibration,
    dict[str, Any],
]:
    row = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    selection = _load_selection(score_selection_path)
    if (
        row.get("format") != training.CHECKPOINT_FORMAT
        or row.get("status") != "COMPLETE / TEST-DRIVEN EPOCH ENDPOINT"
        or row.get("arm") not in training.ARMS
        or int(row.get("epoch", -1)) not in range(0, training.EPOCHS + 1)
        or int(row.get("optimizer_updates", -1)) != int(row["epoch"]) * training.UPDATES_PER_EPOCH
        or row.get("score_selection_sha256") != training._sha256(score_selection_path)
        or row.get("parent_checkpoint_sha256") != training.PARENT_CHECKPOINT_SHA256
        or row.get("test_driven") is not True
    ):
        raise RuntimeError("invalid spatial-v2 endpoint checkpoint")
    frozen_selection = row.get("score_selection", {})
    for key in ("point_candidate", "object_candidate", "object_pooling"):
        if frozen_selection.get(key) != selection.get(key):
            raise RuntimeError("checkpoint/score-selection drift")
    config = LeaveCenterOutCovarianceConfig.from_mapping(row["model_config"])
    model_class = (
        LeaveCenterOutEquivariantCovarianceField
        if row["arm"] == "full"
        else ReferenceShapeOnlyCovarianceField
    )
    model = model_class(config, baseline_sigma=float(row["baseline_sigma"])).to(device)
    model.load_state_dict(row["model_state"], strict=True)
    model.eval()
    calibration = LCOConditionalTailCalibration.from_mapping(row["calibration"])
    return model, row, calibration, selection


@torch.inference_mode()
def _score(
    model: LeaveCenterOutEquivariantCovarianceField,
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    query: np.ndarray,
    references: np.ndarray,
    reference_batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray, dict[str, float]]:
    batch = old_lco._query_batch(query, references, device)
    with torch.autocast(device_type=device.type, enabled=False):
        output = model(
            batch["query_roles"].float(),
            reference_batch["references"].float(),
            reference_valid=batch["reference_valid"],
            query_local_index=batch["query_local_index"],
            reference_local_index=reference_batch["reference_local_index"],
            cross_reference_index=batch["cross_reference_index"],
        )
    raw_tail = best_reference_tail_energy(
        output["mahalanobis"], output["reference_valid"], reference_dim=2
    )
    z = calibrated_tail_z(raw_tail, calibration)
    point = spatial_point_map(z, batch["query_local_index"], str(selection["point_candidate"]))[
        0, 0
    ]
    object_map = spatial_point_map(
        z, batch["query_local_index"], str(selection["object_candidate"])
    )[0, 0]
    object_score = spatial_object_score(object_map, str(selection["object_pooling"]))
    raw_k1 = torch.linalg.vector_norm(output["fixed_displacement"][0, 0], dim=-1).amin(dim=0)
    diagnostics = {
        "raw_tail_mean": float(raw_tail.mean()),
        "calibrated_z_mean": float(z.mean()),
        "conditional_gain_mean": float(output["mixture_gain"].mean()),
        "anisotropic_gain_mean": float(output["anisotropic_gain"].mean()),
        "anisotropy_ratio_median": float(output["anisotropy_ratio"].median()),
        "iso_log_ratio_mean": float(output["iso_log_ratio"].mean()),
    }
    point_np = point.float().cpu().numpy().astype(np.float32)
    raw_np = raw_k1.float().cpu().numpy().astype(np.float32)
    if (
        point_np.shape != (old_lco.cache.POINT_COUNT,)
        or raw_np.shape != (old_lco.cache.POINT_COUNT,)
        or not np.all(np.isfinite(point_np))
        or not np.all(np.isfinite(raw_np))
        or not math.isfinite(float(object_score))
    ):
        raise RuntimeError("invalid spatial-v2 Real3D score")
    return point_np, float(object_score), raw_np, diagnostics


@torch.inference_mode()
def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    model: LeaveCenterOutEquivariantCovarianceField,
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    reference_ids, references, frame = old_lco.old_evaluator._reference_for_class(args, class_name)
    item = old_lco.old_evaluator.base._official_item(args, class_name)
    if tuple(str(value) for value in item.reference_ids) != reference_ids:
        raise RuntimeError(f"{class_name}: Real3D/reference order drift")
    reference_batch = old_lco._prepare_references(references, device)
    point_labels: list[np.ndarray] = []
    point_scores: list[np.ndarray] = []
    raw_scores: list[np.ndarray] = []
    object_labels: list[int] = []
    object_scores: list[float] = []
    raw_object_scores: list[float] = []
    object_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, float]] = []
    for object_index, (points, labels) in enumerate(
        zip(item.official_points, item.official_labels)
    ):
        query = frame.transform_points(np.asarray(points, dtype=np.float32)).astype(np.float32)
        label = np.asarray(labels, dtype=np.uint8).reshape(-1)
        score, object_score, raw_k1, diagnostics = _score(
            model,
            calibration,
            selection,
            query,
            references,
            reference_batch,
            device,
        )
        metadata = item.official_rows[object_index]
        object_label = int(metadata.get("object_label", int(np.any(label))))
        raw_object = float(training.parent.top_fraction_mean(torch.from_numpy(raw_k1), 0.01))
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
            f"[lco-spatial-v2-real3d12] class={class_name} "
            f"object={object_index + 1}/{len(item.official_points)}",
            flush=True,
        )
    labels_point = np.concatenate(point_labels)
    scores_point = np.concatenate(point_scores)
    scores_raw = np.concatenate(raw_scores)
    labels_object = np.asarray(object_labels, dtype=np.uint8)
    scores_object = np.asarray(object_scores, dtype=np.float64)
    scores_raw_object = np.asarray(raw_object_scores, dtype=np.float64)
    return {
        "point": old_lco.old_evaluator.base._metric(labels_point, scores_point),
        "object": old_lco.old_evaluator.base._metric(labels_object, scores_object),
        "raw_k1_point": old_lco.old_evaluator.base._metric(labels_point, scores_raw),
        "raw_k1_object": old_lco.old_evaluator.base._metric(labels_object, scores_raw_object),
        "objects": int(labels_object.size),
        "points": int(labels_point.size),
        "normal_object_score_mean": float(np.mean(scores_object[labels_object == 0])),
        "anomaly_object_score_mean": float(np.mean(scores_object[labels_object == 1])),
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
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("spatial-v2 Real3D evaluation requires CUDA")
    model, checkpoint, calibration, selection = _load_model(
        args.detector_checkpoint, args.score_selection, device
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_root = output_dir / "classes"
    class_root.mkdir(exist_ok=True)
    per_class: dict[str, Any] = {}
    for class_name in CLASSES:
        path = class_root / f"{class_name}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("class_name") != class_name:
                raise RuntimeError(f"{class_name}: resumed class drift")
            per_class[class_name] = row["result"]
            print(
                f"[lco-spatial-v2-real3d12] class={class_name} resume=complete",
                flush=True,
            )
            continue
        result = _evaluate_class(args, class_name, model, calibration, selection, device)
        per_class[class_name] = result
        _write_json(path, {"class_name": class_name, "result": result})
    macro = _macro(per_class)
    raw_macro = _macro(per_class, "raw_k1_")
    result = {
        "format": FORMAT,
        "status": "COMPLETE / TEST-DRIVEN UPPER-BOUND ENDPOINT",
        "arm": checkpoint["arm"],
        "epoch": int(checkpoint["epoch"]),
        "optimizer_updates": int(checkpoint["optimizer_updates"]),
        "checkpoint": str(Path(args.detector_checkpoint).resolve()),
        "checkpoint_sha256": training._sha256(args.detector_checkpoint),
        "score_selection": {
            key: selection[key]
            for key in (
                "point_candidate",
                "object_candidate",
                "object_pooling",
                "cluster_result_sha256",
            )
        },
        "score_selection_sha256": training._sha256(args.score_selection),
        "macro": macro,
        "raw_k1_macro": raw_macro,
        "per_class": per_class,
        "all_values_finite": all(math.isfinite(float(value)) for value in macro.values()),
        "test_driven": True,
        "confirmatory_claim_allowed": False,
        "checkpoint_updated_during_evaluation": False,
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
