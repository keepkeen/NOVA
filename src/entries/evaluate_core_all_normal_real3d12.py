#!/usr/bin/env python3
"""Evaluate all-normal evidence ablations on official Real3D-12."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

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
    rich_frozen_feature,
    rich_leave_one_reference_out_feature,
)
from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
)
from core.phase5_ad.e3_lco_spatial_conditional_tail import (  # noqa: E402
    spatial_point_map,
)
from core.phase5_ad.object_pooling_ablation import (  # noqa: E402
    POOLING_NAMES,
    object_pooling_panel,
)
from entries import evaluate_real3d12_ecrmf_lco_covariance as old_lco  # noqa: E402
from entries import (  # noqa: E402
    evaluate_real3d12_ecrmf_lco_spatial_conditional_tail_v2_upper_bound as base_eval,
)
from entries.build_real3d12_normal_residual_bank import CLASSES  # noqa: E402
from entries.run_real3d12_protected_repair_detector import _load_base  # noqa: E402


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_heads(
    path: Path, device: torch.device, recipes: set[str] | None = None
) -> tuple[dict[str, FrozenFeatureEvidenceHead], dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("format")
        not in {
            "core_all_normal_evidence_ablation_checkpoint_v1",
            "core_all_normal_evidence_ablation_checkpoint_memmap_v1",
            "core_joint_residual_count_ablation_checkpoint_v1",
        }
        or payload.get("status") != "COMPLETE"
        or payload.get("normal_base_frozen") is not True
    ):
        raise RuntimeError("invalid all-normal evidence checkpoint")
    config = AnomalyEvidenceConfig(**payload["head_config"])
    heads = {}
    for name in payload["recipes"]:
        if recipes is not None and str(name) not in recipes:
            continue
        endpoint = payload["endpoints"][name]
        head = FrozenFeatureEvidenceHead(int(endpoint["feature_mean"].numel()), config).to(device)
        head.load_state_dict(endpoint["model_state"], strict=True)
        heads[str(name)] = head.eval()
    return heads, payload


def _query_batch(
    query: np.ndarray, references: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    local = old_lco.cache._tree_index(query, query, old_lco.cache.FULL_NEIGHBOURS).astype(np.int64)
    cross = np.stack(
        [
            old_lco.cache._tree_index(query, reference, old_lco.cache.REFERENCE_NEIGHBOURS)
            for reference in references
        ]
    ).astype(np.int64)
    return {
        "query_roles": torch.from_numpy(query[None, None]).to(device, torch.float32),
        "query_local_index": torch.from_numpy(local[None, None]).to(device, torch.long),
        "cross_reference_index": torch.from_numpy(cross[None, None]).to(device, torch.long),
        "reference_valid": torch.ones((1, 1, len(references)), device=device, dtype=torch.bool),
    }


def _explicit_loo_query_batch(
    query: np.ndarray, references: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    if len(references) != 4:
        raise ValueError("historical explicit-LOO feature requires four references")
    base = _query_batch(query, references, device)
    result = {
        name: value.repeat(1, 5, *([1] * (value.ndim - 2)))
        if name in {"query_roles", "query_local_index", "cross_reference_index"}
        else value
        for name, value in base.items()
    }
    valid = torch.ones((1, 5, 4), device=device, dtype=torch.bool)
    valid[0, 1 + torch.arange(4, device=device), torch.arange(4, device=device)] = False
    result["reference_valid"] = valid
    return result


@torch.inference_mode()
def _score_query(
    *,
    base,
    heads: dict[str, FrozenFeatureEvidenceHead],
    checkpoint: dict[str, object],
    calibration: LCOConditionalTailCalibration,
    selection: dict[str, object],
    class_name: str,
    query: np.ndarray,
    references: np.ndarray,
    reference_batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, dict[str, object]]:
    needs_explicit_loo = any(
        str(checkpoint["endpoints"][name]["recipe"]["feature"]) == "rich_explicit_loo_nodisp"
        for name in heads
    )
    batch = (
        _explicit_loo_query_batch(query, references, device)
        if needs_explicit_loo
        else _query_batch(query, references, device)
    )
    output = base.forward_evidence_features(
        batch["query_roles"].float(),
        reference_batch["references"].float(),
        reference_valid=batch["reference_valid"],
        query_local_index=batch["query_local_index"],
        reference_local_index=reference_batch["reference_local_index"],
        cross_reference_index=batch["cross_reference_index"],
    )
    normal_raw = best_reference_tail_energy(
        output["mahalanobis"][:, :1],
        output["reference_valid"][:, :1],
        reference_dim=2,
    )
    normal_z = calibrated_tail_z(normal_raw, calibration)
    local_index = batch["query_local_index"][:, :1]
    normal_point = spatial_point_map(normal_z, local_index, str(selection["point_candidate"]))[0, 0]
    normal_pooling = object_pooling_panel(normal_z, local_index=local_index)
    result: dict[str, dict[str, object]] = {
        "normal": {
            "point": normal_point.float().cpu().numpy().astype(np.float32),
            "object": float(normal_pooling["spatial_v2"]),
            "object_pooling": {name: float(normal_pooling[name]) for name in POOLING_NAMES},
        }
    }
    feature_cache: dict[str, torch.Tensor] = {}
    if needs_explicit_loo:
        feature_cache["rich_explicit_loo_nodisp"] = rich_frozen_feature(
            {
                name: output[name][:, 1:]
                for name in (
                    "context",
                    "mahalanobis",
                    "logdet",
                    "fixed_displacement",
                    "posterior",
                )
            }
            | {"query_context": {"scalar": output["query_context"]["scalar"][:, 1:]}},
            roles=1,
            include_displacement=False,
        )[0, 0]
    else:
        feature_cache = {
            "raw": raw_all_reference_distance_feature(output)[0, 0],
            "rich": rich_all_reference_feature(output)[0, 0],
        }
        feature_cache["rich_nodisp"] = remove_fixed_displacement_statistics(feature_cache["rich"])
        feature_cache["rich_loo_nodisp"] = rich_leave_one_reference_out_feature(
            output, include_displacement=False
        )[0, 0]
    for name, head in heads.items():
        endpoint = checkpoint["endpoints"][name]
        feature_name = str(endpoint["recipe"]["feature"])
        standardized = (
            feature_cache[feature_name] - endpoint["feature_mean"].to(device)
        ) / endpoint["feature_std"].to(device)
        evidence = head(standardized)
        class_calibration = endpoint["calibration"][class_name]
        exceedance = normal_tail_exceedance(
            evidence,
            float(class_calibration["q95"]),
            float(class_calibration["q99"]),
        )
        evidence_point = spatial_point_map(
            exceedance[None, None],
            local_index,
            str(selection["point_candidate"]),
        )[0, 0]
        evidence_pooling = object_pooling_panel(exceedance[None, None], local_index=local_index)
        fusion_pooling = object_pooling_panel(
            normal_z, exceedance[None, None], local_index=local_index
        )
        result[f"{name}__evidence_only"] = {
            "point": evidence_point.float().cpu().numpy().astype(np.float32),
            "object": float(evidence_pooling["spatial_v2"]),
            "object_pooling": {key: float(evidence_pooling[key]) for key in POOLING_NAMES},
        }
        result[f"{name}__fusion"] = {
            "point": (normal_point + evidence_point).float().cpu().numpy().astype(np.float32),
            "object": float(fusion_pooling["spatial_v2"]),
            "object_pooling": {key: float(fusion_pooling[key]) for key in POOLING_NAMES},
        }
    return result


@torch.inference_mode()
def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    base,
    heads: dict[str, FrozenFeatureEvidenceHead],
    checkpoint: dict[str, object],
    calibration: LCOConditionalTailCalibration,
    selection: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    reference_ids, references, frame = old_lco.old_evaluator._reference_for_class(args, class_name)
    pool_root = args.pool_root / class_name / "references"
    pool_manifest = json.loads((pool_root / "manifest.json").read_text(encoding="utf-8"))
    pool_references = np.load(pool_root / "xyz.npy", allow_pickle=False)
    if tuple(str(value) for value in pool_manifest["reference_ids"]) != reference_ids:
        raise RuntimeError(f"{class_name}: all-normal reference identity drift")
    if not np.array_equal(pool_references, references):
        raise RuntimeError(f"{class_name}: all-normal reference XYZ drift")
    item = old_lco.old_evaluator.base._official_item(args, class_name)
    reference_batch = old_lco._prepare_references(references, device)
    arm_names = ("normal",) + tuple(
        suffix for name in heads for suffix in (f"{name}__evidence_only", f"{name}__fusion")
    )
    point_labels = []
    object_labels = []
    point_scores = {name: [] for name in arm_names}
    object_scores = {name: {pooling: [] for pooling in POOLING_NAMES} for name in arm_names}
    object_rows = []
    for object_index, (points, labels) in enumerate(
        zip(item.official_points, item.official_labels, strict=True)
    ):
        query = frame.transform_points(np.asarray(points, dtype=np.float32)).astype(np.float32)
        label = np.asarray(labels, dtype=np.uint8).reshape(-1)
        scored = _score_query(
            base=base,
            heads=heads,
            checkpoint=checkpoint,
            calibration=calibration,
            selection=selection,
            class_name=class_name,
            query=query,
            references=references,
            reference_batch=reference_batch,
            device=device,
        )
        object_label = int(item.official_rows[object_index].get("object_label", int(np.any(label))))
        point_labels.append(label)
        object_labels.append(object_label)
        row = {
            "class_name": class_name,
            "object_index": object_index,
            "object_label": object_label,
        }
        for name in arm_names:
            point_scores[name].append(scored[name]["point"])
            for pooling in POOLING_NAMES:
                object_scores[name][pooling].append(float(scored[name]["object_pooling"][pooling]))
            row[f"{name}_object_score"] = float(scored[name]["object"])
        object_rows.append(row)
        if (object_index + 1) % 50 == 0 or object_index + 1 == len(item.official_points):
            print(
                f"[core-ablation-real3d12] class={class_name} "
                f"object={object_index + 1}/{len(item.official_points)}",
                flush=True,
            )
    labels_point = np.concatenate(point_labels)
    labels_object = np.asarray(object_labels, dtype=np.uint8)
    arms = {}
    for name in arm_names:
        arms[name] = {
            "point": old_lco.old_evaluator.base._metric(
                labels_point, np.concatenate(point_scores[name])
            ),
            "object": old_lco.old_evaluator.base._metric(
                labels_object,
                np.asarray(object_scores[name]["spatial_v2"], dtype=np.float64),
            ),
        }
    object_pooling_arms = {
        name: {
            pooling: old_lco.old_evaluator.base._metric(
                labels_object,
                np.asarray(object_scores[name][pooling], dtype=np.float64),
            )
            for pooling in POOLING_NAMES
        }
        for name in arm_names
    }
    return {
        "objects": int(labels_object.size),
        "points": int(labels_point.size),
        "arms": arms,
        "object_pooling_arms": object_pooling_arms,
        "object_rows": object_rows,
    }


def _macro(
    per_class: Mapping[str, Mapping[str, object]], arms: tuple[str, ...]
) -> dict[str, object]:
    return {
        arm: {
            "point_auroc": float(
                np.mean([per_class[name]["arms"][arm]["point"]["auroc"] for name in CLASSES])
            ),
            "point_ap": float(
                np.mean([per_class[name]["arms"][arm]["point"]["ap"] for name in CLASSES])
            ),
            "object_auroc": float(
                np.mean([per_class[name]["arms"][arm]["object"]["auroc"] for name in CLASSES])
            ),
            "object_ap": float(
                np.mean([per_class[name]["arms"][arm]["object"]["ap"] for name in CLASSES])
            ),
        }
        for arm in arms
    }


def _object_pooling_macro(
    per_class: Mapping[str, Mapping[str, object]], arms: tuple[str, ...]
) -> dict[str, object]:
    return {
        arm: {
            pooling: {
                metric: float(
                    np.mean(
                        [
                            per_class[name]["object_pooling_arms"][arm][pooling][metric]
                            for name in CLASSES
                        ]
                    )
                )
                for metric in ("auroc", "ap")
            }
            for pooling in POOLING_NAMES
        }
        for arm in arms
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "analyze"), required=True)
    parser.add_argument("--head-checkpoint", type=Path, required=True)
    parser.add_argument("--recipes", nargs="+")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--score-selection", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache-root", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--reference-contract-document", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    class_root = args.output_dir / "classes"
    class_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "evaluate":
        device = torch.device(args.device)
        base, base_payload = _load_base(args.base_checkpoint, device)
        heads, checkpoint = _load_heads(
            args.head_checkpoint,
            device,
            None if args.recipes is None else set(args.recipes),
        )
        if not heads:
            raise RuntimeError("no requested evidence recipe found")
        calibration = LCOConditionalTailCalibration.from_mapping(base_payload["calibration"])
        selection = base_eval._load_selection(args.score_selection)
        for class_name in args.classes:
            path = class_root / f"{class_name}.json"
            if path.exists():
                print(f"[core-ablation-real3d12] class={class_name} REUSE", flush=True)
                continue
            result = _evaluate_class(
                args,
                class_name,
                base,
                heads,
                checkpoint,
                calibration,
                selection,
                device,
            )
            _write_json(path, {"class_name": class_name, "result": result})
        return
    per_class = {}
    for class_name in CLASSES:
        path = class_root / f"{class_name}.json"
        if not path.exists():
            raise RuntimeError(f"missing official class result: {class_name}")
        per_class[class_name] = json.loads(path.read_text(encoding="utf-8"))["result"]
    arms = tuple(next(iter(per_class.values()))["arms"])
    macro = _macro(per_class, arms)
    object_pooling_macro = _object_pooling_macro(per_class, arms)
    if not all(math.isfinite(float(value)) for row in macro.values() for value in row.values()):
        raise RuntimeError("non-finite core-ablation metric")
    _write_json(
        args.output_dir / "result.json",
        {
            "format": "core_all_normal_real3d12_evaluation_v1",
            "status": "COMPLETE",
            "arms": list(arms),
            "reference_contract": "all_current_train_normals",
            "fusion": "normal_plus_one_sided_tail_exceedance",
            "point_candidate": "k16_twohop_mean_z",
            "object_candidate": "k8_q0p75_z",
            "object_pooling": "top0p1pct_median",
            "macro": macro,
            "object_pooling_macro": object_pooling_macro,
            "per_class": per_class,
            "checkpoint_updated_during_evaluation": False,
        },
    )


if __name__ == "__main__":
    main()
