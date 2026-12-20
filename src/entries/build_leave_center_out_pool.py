#!/usr/bin/env python3
"""Convert one matched normal-residual synthesis arm into a paired LCO pool."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

POINTS = 16384
LOCAL_NEIGHBOURS = 16
CROSS_NEIGHBOURS = 4
PAIRS = 32
SCANS = 64
CORE_RELATIVE_AMPLITUDE = 0.25
MASK_NUMERICAL_TOLERANCE = 1.0e-6
ARMS = ("random", "empirical", "flow", "shuffled_flow", "manual")
CLASSES = (
    "airplane",
    "candybar",
    "car",
    "chicken",
    "diamond",
    "duck",
    "fish",
    "gemstone",
    "seahorse",
    "shell",
    "starfish",
    "toffees",
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _open(path: Path, dtype: str, shape: tuple[int, ...]) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _cross_index(query: np.ndarray, references: np.ndarray) -> np.ndarray:
    rows = []
    for reference in references:
        _, index = cKDTree(reference).query(query, k=CROSS_NEIGHBOURS, workers=-1)
        rows.append(np.asarray(index, dtype=np.uint16))
    return np.stack(rows).astype(np.uint16)


def _local_index(points: np.ndarray) -> np.ndarray:
    _, index = cKDTree(points).query(points, k=LOCAL_NEIGHBOURS, workers=-1)
    value = np.asarray(index, dtype=np.int64)
    for row in range(len(value)):
        matches = np.flatnonzero(value[row] == row)
        if len(matches) == 0:
            value[row, -1] = row
        elif len(matches) > 1:
            raise RuntimeError("local KNN contains duplicate self indices")
    return value.astype(np.uint16)


def realized_core_masks(
    target: np.ndarray,
    support_indices: np.ndarray,
    severity: float,
    *,
    core_relative_amplitude: float = CORE_RELATIVE_AMPLITUDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive core/transition masks only from realized normalized displacement."""

    value = np.asarray(target, dtype=np.float64)
    support = np.asarray(support_indices, dtype=np.int64)
    if value.shape != (POINTS,) or support.ndim != 1:
        raise ValueError("normal-residual mask shape mismatch")
    if len(np.unique(support)) != len(support) or np.any((support < 0) | (support >= POINTS)):
        raise ValueError("normal-residual support indices are invalid")
    if not np.isfinite(severity) or severity <= 0.0:
        raise ValueError("normal-residual severity must be positive")
    if not 0.0 < core_relative_amplitude < 1.0:
        raise ValueError("core relative amplitude must lie in (0, 1)")
    relative = np.expm1(value) / float(severity)
    support_mask = np.zeros(POINTS, dtype=bool)
    support_mask[support] = True
    positive = support_mask & (
        relative >= float(core_relative_amplitude) - MASK_NUMERICAL_TOLERANCE
    )
    ignore = support_mask & ~positive
    stable = ~support_mask
    if not bool(positive.any()) or not bool(stable.any()) or bool(np.any(positive & ignore)):
        raise RuntimeError("normal-residual core/transition partition is invalid")
    return positive.astype(np.uint8), ignore.astype(np.uint8), relative.astype(np.float32)


def _write_class(
    panel_root: Path,
    source_pool_root: Path,
    output_root: Path,
    class_name: str,
    arm: str,
) -> dict[str, object]:
    source = source_pool_root / class_name
    target_root = output_root / class_name
    with np.load(panel_root / class_name / "samples.npz", allow_pickle=False) as archive:
        clean = np.asarray(archive["clean_xyz"], dtype=np.float32)
        displacement = np.asarray(archive[f"{arm}_displacement"], dtype=np.float32)
        realized_target = np.asarray(archive[f"{arm}_target"], dtype=np.float32)
        support = np.asarray(archive["support_indices"], dtype=np.int64)
        severity = np.asarray(archive["severity"], dtype=np.float32)
    panel_manifest = json.loads(
        (panel_root / class_name / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        clean.shape != (PAIRS, POINTS, 3)
        or displacement.shape != clean.shape
        or realized_target.shape != (PAIRS, POINTS)
        or support.shape[0] != PAIRS
        or severity.shape != (PAIRS,)
        or panel_manifest.get("class_name") != class_name
        or arm not in panel_manifest.get("arms", [])
        or bool(panel_manifest.get("anomaly_labels_loaded", True))
    ):
        raise RuntimeError(f"{class_name}: invalid normal-residual panel")
    schedule = panel_manifest["schedule"]
    if len(schedule) != PAIRS:
        raise RuntimeError(f"{class_name}: normal-residual schedule drift")

    total = 2 * PAIRS + SCANS
    stores = {
        "xyz": _open(target_root / "xyz.npy", "<f4", (total, POINTS, 3)),
        "labels": _open(target_root / "labels.npy", "u1", (total, POINTS)),
        "ignore": _open(target_root / "ignore.npy", "u1", (total, POINTS)),
        "local": _open(target_root / "local.npy", "<u2", (total, POINTS, LOCAL_NEIGHBOURS)),
        "cross": _open(
            target_root / "cross.npy",
            "<u2",
            (total, 4, POINTS, CROSS_NEIGHBOURS),
        ),
    }
    reference_root = source / "references"
    references = np.asarray(
        np.load(reference_root / "xyz.npy", mmap_mode="r", allow_pickle=False),
        dtype=np.float32,
    )
    reference_local = np.asarray(
        np.load(reference_root / "local.npy", mmap_mode="r", allow_pickle=False),
        dtype=np.uint16,
    )
    if references.shape != (4, POINTS, 3) or reference_local.shape != (
        4,
        POINTS,
        LOCAL_NEIGHBOURS,
    ):
        raise RuntimeError(f"{class_name}: invalid four-carrier references")
    clean_cross = [_cross_index(row, references) for row in references]

    rows: list[dict[str, object]] = []
    positive_counts: list[int] = []
    ignore_counts: list[int] = []
    index = 0
    for rank in range(PAIRS):
        carrier_index = int(schedule[rank]["carrier_index"])
        if int(schedule[rank]["sample_index"]) != rank or not np.array_equal(
            clean[rank], references[carrier_index]
        ):
            raise RuntimeError(f"{class_name}/{rank}: carrier identity drift")
        labels, ignore, relative = realized_core_masks(
            realized_target[rank],
            support[rank],
            float(severity[rank]),
        )
        anomaly = clean[rank] + displacement[rank]
        case_id = f"normal_residual_{class_name}_carrier{carrier_index}__seed{rank:03d}"
        pair_id = f"normal_residual::{arm}::{class_name}::{rank:03d}"
        records = (
            (
                "anomaly",
                anomaly,
                labels,
                ignore,
                _local_index(anomaly),
                _cross_index(anomaly, references),
            ),
            (
                "clean",
                clean[rank],
                np.zeros(POINTS, np.uint8),
                np.zeros(POINTS, np.uint8),
                reference_local[carrier_index],
                clean_cross[carrier_index],
            ),
        )
        for role, xyz, role_labels, role_ignore, local, cross in records:
            stores["xyz"][index] = xyz
            stores["labels"][index] = role_labels
            stores["ignore"][index] = role_ignore
            stores["local"][index] = local
            stores["cross"][index] = cross
            rows.append(
                {
                    "index": index,
                    "pair_role": role,
                    "pair_id": pair_id,
                    "nested_rank": rank,
                    "case_id": case_id,
                    "carrier_index": carrier_index,
                }
            )
            index += 1
        positive_counts.append(int(labels.sum()))
        ignore_counts.append(int(ignore.sum()))
        if int(
            np.count_nonzero(relative >= CORE_RELATIVE_AMPLITUDE - MASK_NUMERICAL_TOLERANCE)
        ) != int(labels.sum()):
            raise RuntimeError(f"{class_name}/{rank}: relative-amplitude mask drift")

    source_rows = json.loads((source / "rows.json").read_text(encoding="utf-8"))["rows"]
    scans = sorted(
        (row for row in source_rows if row.get("pair_role") == "negative"),
        key=lambda row: int(row["scan_rank"]),
    )
    if len(scans) != SCANS:
        raise RuntimeError(f"{class_name}: expected {SCANS} scan-hard rows")
    source_arrays = {
        name: np.load(source / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in ("xyz", "labels", "local", "cross")
    }
    for scan_rank, row in enumerate(scans):
        source_index = int(row["index"])
        for name in ("xyz", "labels", "local", "cross"):
            stores[name][index] = source_arrays[name][source_index]
        stores["ignore"][index] = 0
        rows.append(
            {
                "index": index,
                "pair_role": "negative",
                "scan_rank": scan_rank,
                "source_index": source_index,
            }
        )
        index += 1
    if index != total:
        raise RuntimeError(f"{class_name}: output row count drift")
    for store in stores.values():
        store.flush()

    reference_target = target_root / "references"
    reference_target.mkdir(parents=True, exist_ok=True)
    for name in ("xyz.npy", "local.npy", "manifest.json"):
        shutil.copyfile(reference_root / name, reference_target / name)
    _write_json(target_root / "rows.json", {"rows": rows})
    manifest = {
        "format": "real3d4_native_flow_boundary_pool_v1",
        "source_format": "real3d12_normal_residual_flow_materialization_v1",
        "class_name": class_name,
        "arm": arm,
        "anomaly_pairs": PAIRS,
        "scan_hard": SCANS,
        "records": total,
        "core_relative_amplitude": CORE_RELATIVE_AMPLITUDE,
        "positive_count_min": min(positive_counts),
        "positive_count_median": float(np.median(positive_counts)),
        "positive_count_max": max(positive_counts),
        "ignore_count_min": min(ignore_counts),
        "ignore_count_median": float(np.median(ignore_counts)),
        "ignore_count_max": max(ignore_counts),
        "historical_anomaly_loaded": False,
        "official_labels_loaded": False,
    }
    _write_json(target_root / "manifest.json", manifest)
    print(
        f"[normal-residual-lco-pool] arm={arm} class={class_name} "
        f"positive_median={manifest['positive_count_median']:.1f} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--source-pool-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    args = parser.parse_args()
    manifests = [
        _write_class(
            args.panel_root,
            args.source_pool_root,
            args.output_root,
            class_name,
            args.arm,
        )
        for class_name in args.classes
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_normal_residual_lco_pool_collection_v1",
            "arm": args.arm,
            "classes": manifests,
            "core_relative_amplitude": CORE_RELATIVE_AMPLITUDE,
            "historical_anomaly_loaded": False,
            "official_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
