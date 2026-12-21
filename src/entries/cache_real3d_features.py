#!/usr/bin/env python3
"""Cache compact leave-one-out features for Single/Soft count experiments."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

from core.detection.anomaly_evidence_branch import (
    rich_leave_one_reference_out_feature,
    rich_frozen_feature,
)
from core.training.features import (
    _reference_cross,
    _single_query_batch,
)
from core.training.normal_checkpoint import (
    ClassData,
    _load_base,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _expand_masks(batch):
    valid = batch["reference_valid"]
    if tuple(valid.shape) != (1, 1, 4) or not valid.all():
        raise ValueError("expected one query with four available references")
    result = dict(batch)
    for k in ("query_roles", "query_local_index", "cross_reference_index"):
        result[k] = batch[k].repeat(1, 4, *([1] * (batch[k].ndim - 2)))
    result["reference_valid"] = (~torch.eye(4, device=valid.device, dtype=torch.bool))[None]
    return result


def _feature(base, batch: dict[str, torch.Tensor], explicit=False) -> np.ndarray:
    with torch.inference_mode():
        if explicit:
            output = base.forward_evidence_features(**_expand_masks(batch))
            value = rich_frozen_feature(output, roles=1, include_displacement=False)[0, 0]
        else:
            output = base.forward_evidence_features(**batch)
            value = rich_leave_one_reference_out_feature(output, include_displacement=False)[0, 0]
    if value.shape[-1] != 233 or not bool(torch.isfinite(value).all()):
        raise RuntimeError("invalid analytic-LOO feature")
    limit = torch.finfo(torch.float16).max
    return value.clamp(min=-limit, max=limit).to(torch.float16).cpu().numpy()


def _all_valid_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = dict(batch)
    result["reference_valid"] = torch.ones_like(batch["reference_valid"])
    return result


def _store_stats(root: Path, name: str, feature: np.ndarray) -> None:
    numeric = feature.astype(np.float64)
    np.save(root / f"{name}_sum.npy", numeric.sum(axis=1))
    np.save(root / f"{name}_square.npy", np.square(numeric).sum(axis=1))


def _cache_null(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output_root: Path,
    device: torch.device,
    explicit=False,
) -> None:
    for class_name in classes:
        output = output_root / "loo_null" / class_name
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") == "COMPLETE":
                if manifest.get("explicit_loo", False) != explicit:
                    raise ValueError("LOO mode mismatch; use a new cache directory")
                print(f"[loo-null] class={class_name} REUSE", flush=True)
                continue
        cell = ClassData(pool_root, panel_root, class_name, arm)
        output.mkdir(parents=True, exist_ok=True)
        clean = open_memmap(
            output / "clean.npy",
            mode="w+",
            dtype=np.float16,
            shape=(cell.reference_count, len(cell.references[0]), 233),
        )
        scan = open_memmap(
            output / "scan.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(cell.scan), len(cell.references[0]), 233),
        )
        for query_index, query in enumerate(cell.references):
            batch = _single_query_batch(
                cell,
                query=query,
                query_local=cell.reference_local[query_index],
                cross=_reference_cross(cell, query),
                excluded_reference=None,
                device=device,
            )
            clean[query_index] = _feature(base, batch, explicit)
        for scan_index, query in enumerate(cell.scan):
            batch = _single_query_batch(
                cell,
                query=query,
                query_local=cell.scan_local[scan_index],
                cross=cell.scan_cross[scan_index],
                excluded_reference=None,
                device=device,
            )
            scan[scan_index] = _feature(base, batch, explicit)
        clean.flush()
        scan.flush()
        _store_stats(output, "clean", np.asarray(clean))
        _store_stats(output, "scan", np.asarray(scan))
        _write_json(
            manifest_path,
            {
                "format": "core_joint_residual_loo_null_memmap_v1",
                "status": "COMPLETE",
                "class_name": class_name,
                "normal": cell.reference_count,
                "scan_hard": len(cell.scan),
                "points": len(cell.references[0]),
                "feature_dim": 233,
                "explicit_loo": explicit,
                "reference_protocol": "four_explicit_masks"
                if explicit
                else "all_R_explicit_(R-1)-of-R_masks_analytically_averaged",
            },
        )
        print(f"[loo-null] class={class_name} COMPLETE", flush=True)
        del cell, clean, scan
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _cache_arm(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output_root: Path,
    device: torch.device,
    explicit=False,
) -> None:
    output = output_root / "loo_arms" / arm
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "COMPLETE":
            if manifest.get("explicit_loo", False) != explicit:
                raise ValueError("LOO mode mismatch; use a new cache directory")
            print(f"[loo-arm] arm={arm} REUSE", flush=True)
            return
    schedules = [
        len(
            json.loads((panel_root / class_name / "manifest.json").read_text(encoding="utf-8"))[
                "schedule"
            ]
        )
        for class_name in classes
    ]
    rows = sum(schedules)
    probe = ClassData(pool_root, panel_root, classes[0], arm)
    points = len(probe.references[0])
    del probe
    output.mkdir(parents=True, exist_ok=True)
    feature = open_memmap(
        output / "feature.npy",
        mode="w+",
        dtype=np.float16,
        shape=(rows, points, 233),
    )
    target = open_memmap(output / "target.npy", mode="w+", dtype=np.float32, shape=(rows, points))
    metadata = {
        name: open_memmap(output / f"{name}.npy", mode="w+", dtype=np.int32, shape=(rows,))
        for name in ("class_index", "carrier_index", "sample_index")
    }
    row = 0
    for class_index, class_name in enumerate(classes):
        cell = ClassData(pool_root, panel_root, class_name, arm)
        for sample_index in range(len(cell.anomaly)):
            batch, magnitude = cell.batch(
                sample_index, scan_index=sample_index + 1900, device=device
            )
            query_keys = {
                "query_roles",
                "reference_valid",
                "query_local_index",
                "cross_reference_index",
            }
            anomaly_batch = {
                name: value[:, :1] if name in query_keys else value for name, value in batch.items()
            }
            feature[row] = _feature(base, _all_valid_batch(anomaly_batch), explicit)
            target[row] = torch.expm1(magnitude[0]).cpu().numpy()
            metadata["class_index"][row] = class_index
            metadata["carrier_index"][row] = int(cell.carrier_index[sample_index])
            metadata["sample_index"][row] = sample_index
            row += 1
        feature.flush()
        target.flush()
        for value in metadata.values():
            value.flush()
        print(f"[loo-arm] arm={arm} class={class_name} COMPLETE", flush=True)
        del cell
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if row != rows:
        raise RuntimeError(f"{arm}: wrote {row} rows, expected {rows}")
    _write_json(
        manifest_path,
        {
            "format": "core_joint_residual_loo_arm_memmap_v1",
            "status": "COMPLETE",
            "arm": arm,
            "classes": classes,
            "rows": rows,
            "points": points,
            "feature_dim": 233,
            "explicit_loo": explicit,
            "samples_per_class": schedules,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["single_broad", "soft_broad"])
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--skip-null", action="store_true")
    parser.add_argument("--null-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--explicit-loo", action="store_true")
    args = parser.parse_args()
    explicit = args.explicit_loo
    classes = (
        args.classes
        or json.loads((args.panel_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    classes = [str(value) for value in classes]
    device = torch.device(args.device)
    base, _ = _load_base(args.base_checkpoint, device)
    if not args.skip_null:
        _cache_null(
            base,
            pool_root=args.pool_root,
            panel_root=args.panel_root,
            classes=classes,
            arm=str(args.arms[0]),
            output_root=args.output_root,
            explicit=explicit,
            device=device,
        )
    if not args.null_only:
        for arm in args.arms:
            _cache_arm(
                base,
                pool_root=args.pool_root,
                panel_root=args.panel_root,
                classes=classes,
                arm=str(arm),
                output_root=args.output_root,
                explicit=explicit,
                device=device,
            )
    _write_json(
        args.output_root / "loo_manifest.json",
        {
            "format": "core_joint_residual_loo_feature_collection_v1",
            "status": "COMPLETE",
            "classes": classes,
            "arms": [str(value) for value in args.arms],
            "feature_dim": 233,
            "explicit_loo": explicit,
            "reference_contract": "all_current_train_normals_explicit_LOO"
            if explicit
            else "all_current_train_normals_analytic_LOO",
        },
    )


if __name__ == "__main__":
    main()
