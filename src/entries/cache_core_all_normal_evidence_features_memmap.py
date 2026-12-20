#!/usr/bin/env python3
"""Stream all-normal evidence features into disk-backed NumPy arrays."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries.cache_core_all_normal_evidence_features import (  # noqa: E402
    _features,
    _reference_cross,
    _single_query_batch,
)
from entries.run_real3d12_protected_repair_detector import (  # noqa: E402
    ClassData,
    _load_base,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _schedule_size(panel_root: Path, class_name: str) -> int:
    payload = json.loads((panel_root / class_name / "manifest.json").read_text(encoding="utf-8"))
    return len(payload["schedule"])


def _allocate_arm(
    output: Path,
    *,
    rows: int,
    roles: int,
    points: int,
    feature_dims: dict[str, int],
) -> dict[str, np.memmap]:
    output.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.memmap] = {}
    for name, channels in feature_dims.items():
        arrays[f"feature_{name}"] = open_memmap(
            output / f"feature_{name}.npy",
            mode="w+",
            dtype=np.float16,
            shape=(rows, roles, points, channels),
        )
        for statistic in ("sum", "square"):
            arrays[f"{statistic}_{name}"] = open_memmap(
                output / f"feature_{statistic}_{name}.npy",
                mode="w+",
                dtype=np.float64,
                shape=(rows, roles, channels),
            )
    arrays["target"] = open_memmap(
        output / "target.npy",
        mode="w+",
        dtype=np.float32,
        shape=(rows, points),
    )
    for name in ("class_index", "carrier_index", "sample_index"):
        arrays[name] = open_memmap(output / f"{name}.npy", mode="w+", dtype=np.int32, shape=(rows,))
    return arrays


def _store_feature(arrays: dict[str, np.memmap], row: int, name: str, value: torch.Tensor) -> None:
    quantized = value.numpy()
    arrays[f"feature_{name}"][row] = quantized
    numeric = quantized.astype(np.float64)
    arrays[f"sum_{name}"][row] = numeric.sum(axis=1)
    arrays[f"square_{name}"][row] = np.square(numeric).sum(axis=1)


def _flush(arrays: dict[str, np.memmap]) -> None:
    for value in arrays.values():
        value.flush()


def _cache_arm(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output_root: Path,
    device: torch.device,
) -> None:
    output = output_root / "arms" / arm
    total_rows = sum(_schedule_size(panel_root, name) for name in classes)
    probe = ClassData(pool_root, panel_root, classes[0], arm)
    probe_batch, _ = probe.batch(0, scan_index=1900, device=device)
    probe_feature = _features(base, probe_batch)
    roles, points = probe_feature["raw"].shape[:2]
    feature_dims = {name: int(value.shape[-1]) for name, value in probe_feature.items()}
    del probe, probe_batch, probe_feature
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _write_json(
        output / "manifest.json",
        {
            "format": "core_all_normal_evidence_arm_memmap_v1",
            "status": "RUNNING",
            "arm": arm,
            "classes": classes,
            "rows": total_rows,
            "roles": roles,
            "points": points,
            "feature_dims": feature_dims,
        },
    )
    arrays = _allocate_arm(
        output,
        rows=total_rows,
        roles=roles,
        points=points,
        feature_dims=feature_dims,
    )
    reference_counts = []
    row = 0
    for class_index, class_name in enumerate(classes):
        cell = ClassData(pool_root, panel_root, class_name, arm)
        reference_counts.append(cell.reference_count)
        for sample_index in range(len(cell.anomaly)):
            batch, target = cell.batch(
                sample_index,
                scan_index=sample_index + 1900,
                device=device,
            )
            for name, value in _features(base, batch).items():
                if tuple(value.shape[:2]) != (roles, points):
                    raise RuntimeError(f"{class_name}: inconsistent feature geometry")
                _store_feature(arrays, row, name, value)
            arrays["target"][row] = torch.expm1(target[0]).cpu().numpy()
            arrays["class_index"][row] = class_index
            arrays["carrier_index"][row] = int(cell.carrier_index[sample_index])
            arrays["sample_index"][row] = sample_index
            row += 1
        _flush(arrays)
        print(
            f"[all-normal-evidence-memmap] arm={arm} class={class_name} COMPLETE",
            flush=True,
        )
        del cell
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if row != total_rows:
        raise RuntimeError(f"{arm}: wrote {row} rows, expected {total_rows}")
    _flush(arrays)
    _write_json(
        output / "manifest.json",
        {
            "format": "core_all_normal_evidence_arm_memmap_v1",
            "status": "COMPLETE",
            "arm": arm,
            "classes": classes,
            "rows": total_rows,
            "roles": roles,
            "points": points,
            "feature_dims": feature_dims,
            "reference_counts": reference_counts,
            "reference_contract": "all_current_train_normals",
            "scan_contract": "one_of_64_fresh_scan_hard_per_event_offset1900",
        },
    )


def _allocate_calibration(
    output: Path, *, rows: int, points: int, feature_dims: dict[str, int]
) -> dict[str, np.memmap]:
    output.mkdir(parents=True, exist_ok=True)
    return {
        name: open_memmap(
            output / f"feature_{name}.npy",
            mode="w+",
            dtype=np.float16,
            shape=(rows, points, channels),
        )
        for name, channels in feature_dims.items()
    }


def _cache_calibration(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output_root: Path,
    device: torch.device,
    include_scan_hard: bool = True,
) -> None:
    root = output_root / "calibration"
    _write_json(
        root / "manifest.json",
        {
            "format": "core_all_normal_evidence_calibration_memmap_v1",
            "status": "RUNNING",
            "classes": classes,
        },
    )
    counts: dict[str, dict[str, int]] = {}
    feature_dims: dict[str, int] | None = None
    points: int | None = None
    for class_name in classes:
        cell = ClassData(pool_root, panel_root, class_name, arm)
        rows = cell.reference_count + (len(cell.scan) if include_scan_hard else 0)
        class_output = root / class_name
        arrays = None
        row = 0
        for query_index, query in enumerate(cell.references):
            batch = _single_query_batch(
                cell,
                query=query,
                query_local=cell.reference_local[query_index],
                cross=_reference_cross(cell, query),
                excluded_reference=query_index,
                device=device,
            )
            values = _features(base, batch)
            if arrays is None:
                points = int(values["raw"].shape[1])
                feature_dims = {name: int(value.shape[-1]) for name, value in values.items()}
                arrays = _allocate_calibration(
                    class_output,
                    rows=rows,
                    points=points,
                    feature_dims=feature_dims,
                )
            for name, value in values.items():
                arrays[name][row] = value[0].numpy()
            row += 1
        if include_scan_hard:
            for scan_index, query in enumerate(cell.scan):
                batch = _single_query_batch(
                    cell,
                    query=query,
                    query_local=cell.scan_local[scan_index],
                    cross=cell.scan_cross[scan_index],
                    excluded_reference=None,
                    device=device,
                )
                for name, value in _features(base, batch).items():
                    arrays[name][row] = value[0].numpy()
                row += 1
        if arrays is None or row != rows:
            raise RuntimeError(f"{class_name}: incomplete calibration cache")
        _flush(arrays)
        counts[class_name] = {
            "normal": cell.reference_count,
            "scan_hard": len(cell.scan) if include_scan_hard else 0,
        }
        _write_json(
            class_output / "manifest.json",
            {
                "format": "core_all_normal_evidence_calibration_class_memmap_v1",
                "status": "COMPLETE",
                "class_name": class_name,
                "rows": rows,
                "points": points,
                "feature_dims": feature_dims,
                "normal": cell.reference_count,
                "scan_hard": len(cell.scan) if include_scan_hard else 0,
            },
        )
        print(
            f"[all-normal-evidence-calibration-memmap] class={class_name} COMPLETE",
            flush=True,
        )
        del cell, arrays
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _write_json(
        root / "manifest.json",
        {
            "format": "core_all_normal_evidence_calibration_memmap_v1",
            "status": "COMPLETE",
            "classes": classes,
            "counts": counts,
            "points": points,
            "feature_dims": feature_dims,
            "reference_contract": "all_current_train_normals_leave_one_out",
            "scan_contract": (
                "64_fresh_current_normal_scan_hard" if include_scan_hard else "excluded"
            ),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=[])
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--calibration-arm")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--exclude-scan-calibration", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else json.loads((args.panel_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    if not args.arms and not args.calibration_arm:
        raise ValueError("provide --arms and/or --calibration-arm")
    device = torch.device(args.device)
    base, _ = _load_base(args.base_checkpoint, device)
    if not args.calibration_only:
        for arm in args.arms:
            _cache_arm(
                base,
                pool_root=args.pool_root,
                panel_root=args.panel_root,
                classes=classes,
                arm=str(arm),
                output_root=args.output_root,
                device=device,
            )
    if not args.skip_calibration:
        calibration_arm = str(args.calibration_arm or args.arms[0])
        _cache_calibration(
            base,
            pool_root=args.pool_root,
            panel_root=args.panel_root,
            classes=classes,
            arm=calibration_arm,
            output_root=args.output_root,
            device=device,
            include_scan_hard=not bool(args.exclude_scan_calibration),
        )
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "core_all_normal_evidence_feature_memmap_collection_v1",
            "status": "COMPLETE",
            "classes": classes,
            "arms": [str(value) for value in args.arms],
            "calibration": not args.skip_calibration,
        },
    )


if __name__ == "__main__":
    main()
