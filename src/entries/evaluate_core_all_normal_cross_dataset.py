#!/usr/bin/env python3
"""Evaluate frozen normal/evidence/fusion scores on ASN or MulSen official test."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.anomaly_evidence_branch import (  # noqa: E402
    AnomalyEvidenceConfig,
    FrozenFeatureEvidenceHead,
    normal_tail_exceedance,
    raw_all_reference_distance_feature,
    remove_fixed_displacement_statistics,
    rich_all_reference_feature,
    rich_leave_one_reference_out_feature,
)
from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
)
from core.phase5_ad.e3_lco_spatial_conditional_tail import (  # noqa: E402
    spatial_object_score,
    spatial_point_map,
)
from core.phase5_ad.frozen_fps_contract import (  # noqa: E402
    load_frozen_fps_indices,
    mulsen_allnormal_test_sidecar,
)
from core.phase5_ad.io import load_point_cloud  # noqa: E402
from core.phase5_ad.metrics import safe_ap, safe_auc  # noqa: E402
from core.phase5_ad.object_pooling_ablation import (  # noqa: E402
    POOLING_NAMES,
    object_pooling_panel,
)
from entries.run_real3d12_protected_repair_detector import _load_base  # noqa: E402

POINT_CANDIDATE = "k16_twohop_mean_z"
OBJECT_CANDIDATE = "k8_q0p75_z"
OBJECT_POOLING = "top0p1pct_median"


@dataclass(frozen=True)
class Record:
    class_name: str
    defect_type: str
    stem: str
    points_path: Path
    mask_path: Path | None
    fps_path: Path
    object_label: int


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _asn_fps_path(fps_root: Path, class_name: str, stem: str, num_points: int) -> Path:
    candidates = sorted(
        (fps_root / "asn" / class_name).glob(f"**/{stem}_aligned.fps_{int(num_points)}.npy")
    )
    if len(candidates) != 1:
        raise RuntimeError(
            f"{class_name}/{stem}: expected one authoritative FPS sidecar, found {len(candidates)}"
        )
    return candidates[0]


def _asn_records(
    aligned_root: Path,
    metadata_root: Path,
    fps_root: Path,
    class_name: str,
    num_points: int,
) -> list[Record]:
    result = []
    for meta_path in sorted((metadata_root / class_name / "test").glob("*/*_aligned_meta.json")):
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        stem = meta_path.name.removesuffix("_aligned_meta.json")
        defect_type = str(payload.get("defect_type") or meta_path.parent.name)
        points_path = aligned_root / class_name / "test" / f"{stem}_aligned_norm.ply"
        mask_path = meta_path.parent / f"{stem}_point_gt_mask.npy"
        if not points_path.is_file():
            raise FileNotFoundError(f"missing normalized ASN query: {points_path}")
        if "pointcloud_object_label" not in payload or int(
            payload["pointcloud_object_label"]
        ) not in (0, 1):
            raise ValueError(f"missing or invalid explicit object label: {meta_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"missing required ASN point mask: {mask_path}")
        result.append(
            Record(
                class_name=class_name,
                defect_type=defect_type,
                stem=stem,
                points_path=points_path,
                mask_path=mask_path if mask_path.is_file() else None,
                fps_path=_asn_fps_path(fps_root, class_name, stem, int(num_points)),
                object_label=int(payload.get("pointcloud_object_label", 0)),
            )
        )
    if not result:
        raise RuntimeError(f"{class_name}: no ASN official records")
    return result


def _mulsen_records(
    aligned_root: Path,
    fps_root: Path,
    class_name: str,
    num_points: int,
) -> list[Record]:
    result = []
    for meta_path in sorted((aligned_root / class_name / "test").glob("*/*_aligned_meta.json")):
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        stem = meta_path.name.removesuffix("_aligned_meta.json")
        points_path = meta_path.parent / f"{stem}_aligned.ply"
        mask_path = meta_path.parent / f"{stem}_point_gt_mask.npy"
        if not points_path.is_file():
            raise FileNotFoundError(f"missing aligned MulSen query: {points_path}")
        result.append(
            Record(
                class_name=class_name,
                defect_type=str(payload.get("defect_type") or meta_path.parent.name),
                stem=stem,
                points_path=points_path,
                mask_path=mask_path if mask_path.is_file() else None,
                fps_path=mulsen_allnormal_test_sidecar(
                    points_path, cache_root=fps_root, num_points=int(num_points)
                ),
                object_label=int(payload.get("pointcloud_object_label", 0)),
            )
        )
    if not result:
        raise RuntimeError(f"{class_name}: no MulSen official records")
    return result


def _load_heads(
    paths: list[Path], device: torch.device, recipes: set[str] | None = None
) -> tuple[dict[str, FrozenFeatureEvidenceHead], dict[str, dict[str, object]]]:
    heads = {}
    endpoints = {}
    accepted = {
        "core_all_normal_evidence_ablation_checkpoint_v1",
        "core_all_normal_evidence_ablation_checkpoint_memmap_v1",
        "core_joint_residual_count_ablation_checkpoint_v1",
    }
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (
            payload.get("format") not in accepted
            or payload.get("status") != "COMPLETE"
            or payload.get("normal_base_frozen") is not True
        ):
            raise RuntimeError(f"invalid all-normal evidence checkpoint: {path}")
        config = AnomalyEvidenceConfig(**payload["head_config"])
        for name in payload["recipes"]:
            if recipes is not None and str(name) not in recipes:
                continue
            if name in heads:
                raise RuntimeError(f"duplicate evidence recipe: {name}")
            endpoint = payload["endpoints"][name]
            head = FrozenFeatureEvidenceHead(int(endpoint["feature_mean"].numel()), config).to(
                device
            )
            head.load_state_dict(endpoint["model_state"], strict=True)
            heads[str(name)] = head.eval()
            endpoints[str(name)] = endpoint
    return heads, endpoints


def _local_index(points: np.ndarray) -> np.ndarray:
    return np.asarray(cKDTree(points).query(points, k=16, workers=-1)[1], dtype=np.int64)


def _query_batch(
    query: np.ndarray,
    references: np.ndarray,
    reference_local: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    cross = np.stack(
        [
            np.asarray(cKDTree(reference).query(query, k=4, workers=-1)[1], dtype=np.int64)
            for reference in references
        ]
    )
    return {
        "query_roles": torch.from_numpy(query[None, None]).to(device, torch.float32),
        "references": torch.from_numpy(references[None]).to(device, torch.float32),
        "reference_valid": torch.ones((1, 1, len(references)), device=device, dtype=torch.bool),
        "query_local_index": torch.from_numpy(_local_index(query)[None, None]).to(device),
        "reference_local_index": torch.from_numpy(reference_local[None]).to(device),
        "cross_reference_index": torch.from_numpy(cross[None, None]).to(device),
    }


@torch.inference_mode()
def _scores(
    base,
    heads: dict[str, FrozenFeatureEvidenceHead],
    endpoints: dict[str, dict[str, object]],
    base_calibration: LCOConditionalTailCalibration,
    class_name: str,
    query: np.ndarray,
    references: np.ndarray,
    reference_local: np.ndarray,
    device: torch.device,
) -> dict[str, tuple[np.ndarray, dict[str, float]]]:
    batch = _query_batch(query, references, reference_local, device)
    output = base.forward_evidence_features(**batch)
    normal_raw = best_reference_tail_energy(
        output["mahalanobis"], output["reference_valid"], reference_dim=2
    )
    normal_z = calibrated_tail_z(normal_raw, base_calibration)
    local = batch["query_local_index"]
    normal_point = spatial_point_map(normal_z, local, POINT_CANDIDATE)[0, 0]
    normal_pooling = object_pooling_panel(normal_z, local_index=local)
    result = {
        "normal": (
            normal_point.float().cpu().numpy(),
            {name: float(normal_pooling[name]) for name in POOLING_NAMES},
        )
    }
    feature_cache = {
        "raw": raw_all_reference_distance_feature(output)[0, 0],
        "rich": rich_all_reference_feature(output)[0, 0],
    }
    feature_cache["rich_nodisp"] = remove_fixed_displacement_statistics(feature_cache["rich"])
    feature_cache["rich_loo_nodisp"] = rich_leave_one_reference_out_feature(
        output, include_displacement=False
    )[0, 0]
    for name, head in heads.items():
        endpoint = endpoints[name]
        feature_name = str(endpoint["recipe"]["feature"])
        standardized = (
            feature_cache[feature_name] - endpoint["feature_mean"].to(device)
        ) / endpoint["feature_std"].to(device)
        evidence = head(standardized)
        calibration = endpoint["calibration"][class_name]
        exceedance = normal_tail_exceedance(
            evidence, float(calibration["q95"]), float(calibration["q99"])
        )
        evidence_point = spatial_point_map(exceedance[None, None], local, POINT_CANDIDATE)[0, 0]
        evidence_pooling = object_pooling_panel(exceedance[None, None], local_index=local)
        fusion_pooling = object_pooling_panel(normal_z, exceedance[None, None], local_index=local)
        result[f"{name}__evidence_only"] = (
            evidence_point.float().cpu().numpy(),
            {key: float(evidence_pooling[key]) for key in POOLING_NAMES},
        )
        result[f"{name}__fusion"] = (
            (normal_point + evidence_point).float().cpu().numpy(),
            {key: float(fusion_pooling[key]) for key in POOLING_NAMES},
        )
    return result


def _metrics(
    labels: list[np.ndarray] | list[int], scores: list[np.ndarray] | list[float]
) -> dict[str, float]:
    target = (
        np.concatenate(labels)
        if labels and isinstance(labels[0], np.ndarray)
        else np.asarray(labels)
    )
    value = (
        np.concatenate(scores)
        if scores and isinstance(scores[0], np.ndarray)
        else np.asarray(scores)
    )
    return {"auroc": safe_auc(target, value), "ap": safe_ap(target, value)}


def _finite_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if len(finite) else float("nan")


def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    base,
    heads: dict[str, FrozenFeatureEvidenceHead],
    endpoints: dict[str, dict[str, object]],
    base_calibration: LCOConditionalTailCalibration,
    device: torch.device,
) -> dict[str, object]:
    reference_root = args.pool_root / class_name / "references"
    references = np.asarray(
        np.load(reference_root / "xyz.npy", mmap_mode="r", allow_pickle=False),
        dtype=np.float32,
    )
    reference_local = np.asarray(
        np.load(reference_root / "local.npy", mmap_mode="r", allow_pickle=False),
        dtype=np.int64,
    )
    records = (
        _asn_records(
            args.aligned_root,
            args.asn_metadata_root,
            args.fps_root,
            class_name,
            args.num_points,
        )
        if args.dataset == "asn"
        else _mulsen_records(args.aligned_root, args.fps_root, class_name, args.num_points)
    )
    arm_names = [
        "normal",
        *[suffix for name in heads for suffix in (f"{name}__evidence_only", f"{name}__fusion")],
    ]
    point_labels = []
    point_scores = {name: [] for name in arm_names}
    object_labels = []
    object_scores = {name: {pooling: [] for pooling in POOLING_NAMES} for name in arm_names}
    object_rows = []
    for object_index, record in enumerate(records):
        raw = load_point_cloud(record.points_path).astype(np.float32, copy=False)
        index = load_frozen_fps_indices(
            record.fps_path,
            source_point_count=len(raw),
            num_points=int(args.num_points),
            allow_short_source=args.dataset == "mulsen",
        )
        query = np.asarray(raw[index], dtype=np.float32)
        if record.mask_path is None:
            raw_label = np.zeros(len(raw), dtype=np.uint8)
            point_eligible = record.object_label == 0
        else:
            raw_label = np.asarray(
                np.load(record.mask_path, allow_pickle=False), dtype=np.uint8
            ).reshape(-1)
            if raw_label.shape != (len(raw),):
                raise RuntimeError(f"mask/point row mismatch: {record.mask_path}")
            if args.dataset == "asn" and bool(raw_label.any()) != bool(record.object_label):
                raise RuntimeError(f"object/mask label inconsistency: {record.mask_path}")
            point_eligible = record.object_label == 0 or bool(raw_label.any())
        label = (raw_label[index] > 0).astype(np.uint8)
        scored = _scores(
            base,
            heads,
            endpoints,
            base_calibration,
            class_name,
            query,
            references,
            reference_local,
            device,
        )
        object_labels.append(record.object_label)
        if point_eligible:
            point_labels.append(label)
        row = {
            "class_name": class_name,
            "defect_type": record.defect_type,
            "stem": record.stem,
            "object_label": record.object_label,
            "raw_points": len(raw),
            "sampled_points": len(index),
            "point_metric_eligible": point_eligible,
        }
        for name in arm_names:
            point, pooled = scored[name]
            if point_eligible:
                point_scores[name].append(point)
            for pooling in POOLING_NAMES:
                object_scores[name][pooling].append(pooled[pooling])
            row[f"{name}_object_score"] = pooled["spatial_v2"]
        object_rows.append(row)
        if (object_index + 1) % 25 == 0 or object_index + 1 == len(records):
            print(
                f"[cross-dataset-eval] class={class_name} object={object_index + 1}/{len(records)}",
                flush=True,
            )
    arms = {
        name: {
            "point": _metrics(point_labels, point_scores[name]),
            "object": _metrics(object_labels, object_scores[name]["spatial_v2"]),
        }
        for name in arm_names
    }
    per_defect = {}
    normal_index = [index for index, row in enumerate(object_rows) if row["object_label"] == 0]
    for defect_type in sorted({row["defect_type"] for row in object_rows}):
        positive = [
            index
            for index, row in enumerate(object_rows)
            if row["defect_type"] == defect_type and row["object_label"] == 1
        ]
        if not positive:
            continue
        selected = np.asarray([*normal_index, *positive], dtype=np.int64)
        labels = np.asarray(object_labels, dtype=np.uint8)[selected]
        per_defect[defect_type] = {
            name: _metrics(
                labels.tolist(),
                np.asarray(object_scores[name]["spatial_v2"])[selected].tolist(),
            )
            for name in arm_names
        }
    object_pooling_arms = {
        name: {
            pooling: _metrics(object_labels, object_scores[name][pooling])
            for pooling in POOLING_NAMES
        }
        for name in arm_names
    }
    return {
        "class_name": class_name,
        "objects": len(records),
        "arms": arms,
        "object_pooling_arms": object_pooling_arms,
        "per_defect_object": per_defect,
        "object_rows": object_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("asn", "mulsen"), required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--asn-metadata-root", type=Path)
    parser.add_argument("--fps-root", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--head-checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--recipes", nargs="+")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--num-points", type=int, default=16384)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.dataset == "asn" and args.asn_metadata_root is None:
        parser.error("--asn-metadata-root is required for ASN")
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else json.loads((args.pool_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    device = torch.device(args.device)
    base, base_payload = _load_base(args.base_checkpoint, device)
    heads, endpoints = _load_heads(
        list(args.head_checkpoints),
        device,
        None if args.recipes is None else set(args.recipes),
    )
    if not heads:
        raise RuntimeError("no requested evidence recipe found")
    calibration = LCOConditionalTailCalibration.from_mapping(base_payload["calibration"])
    class_root = args.output_root / "classes"
    per_class = {}
    for class_name in classes:
        path = class_root / f"{class_name}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))["result"]
        else:
            result = _evaluate_class(
                args,
                class_name,
                base,
                heads,
                endpoints,
                calibration,
                device,
            )
            _write_json(path, {"class_name": class_name, "result": result})
        per_class[class_name] = result
        print(f"[cross-dataset-eval] class={class_name} COMPLETE", flush=True)
    arm_names = list(next(iter(per_class.values()))["arms"])
    macro = {
        arm: {
            f"{level}_{metric}": _finite_mean(
                [per_class[name]["arms"][arm][level][metric] for name in classes]
            )
            for level in ("point", "object")
            for metric in ("auroc", "ap")
        }
        for arm in arm_names
    }
    object_pooling_macro = {
        arm: {
            pooling: {
                metric: _finite_mean(
                    [
                        per_class[name]["object_pooling_arms"][arm][pooling][metric]
                        for name in classes
                    ]
                )
                for metric in ("auroc", "ap")
            }
            for pooling in POOLING_NAMES
        }
        for arm in arm_names
    }
    _write_json(
        args.output_root / "result.json",
        {
            "format": "core_all_normal_cross_dataset_evaluation_v1",
            "status": "COMPLETE",
            "dataset": args.dataset,
            "classes": classes,
            "arms": arm_names,
            "reference_contract": "all_current_train_normals",
            "query_contract": "full_aligned_ply_then_frozen_fps_rows",
            "point_candidate": POINT_CANDIDATE,
            "object_candidate": OBJECT_CANDIDATE,
            "object_pooling": OBJECT_POOLING,
            "macro": macro,
            "object_pooling_macro": object_pooling_macro,
            "per_class": per_class,
        },
    )


if __name__ == "__main__":
    main()
