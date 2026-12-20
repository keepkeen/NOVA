"""Resolve and validate frozen FPS row-index contracts.

Aligned point clouds remain full resolution on disk. These helpers only map
an aligned object to the row indices used by the detector/cache pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_frozen_fps_indices(
    sidecar: Path,
    *,
    source_point_count: int,
    num_points: int = 16384,
    allow_short_source: bool = False,
) -> np.ndarray:
    """Load a frozen FPS index and fail closed on a mismatched source cloud."""

    path = Path(sidecar)
    if not path.is_file():
        raise FileNotFoundError(f"frozen FPS sidecar is missing: {path}")
    source_count = int(source_point_count)
    target_count = int(num_points)
    if source_count <= 0 or target_count <= 0:
        raise ValueError(f"invalid FPS sizes source={source_count} target={target_count}")
    if source_count < target_count and not bool(allow_short_source):
        raise RuntimeError(
            f"source has {source_count} points, fewer than required {target_count}: {path}"
        )
    expected = min(source_count, target_count) if allow_short_source else target_count
    indices = np.asarray(np.load(path, allow_pickle=False), dtype=np.int64).reshape(-1)
    if indices.shape != (expected,):
        raise RuntimeError(
            f"frozen FPS shape mismatch for {path}: {indices.shape} != {(expected,)}"
        )
    if np.unique(indices).size != expected:
        raise RuntimeError(f"frozen FPS indices are not unique: {path}")
    if int(indices.min(initial=0)) < 0 or int(indices.max(initial=0)) >= source_count:
        raise RuntimeError(f"frozen FPS indices are outside [0, {source_count}): {path}")
    return indices


def asn_aligned_v2_train_sidecar(
    normalized_ply: Path,
    *,
    aligned_root: Path,
    num_points: int = 16384,
) -> Path:
    """Map an ASN normalized train PLY to its row-preserving aligned sidecar."""

    source = Path(normalized_ply)
    suffix = "_aligned_norm.ply"
    if not source.name.endswith(suffix):
        raise ValueError(f"unexpected ASN normalized train filename: {source}")
    class_name = source.parent.parent.name
    object_name = source.name[: -len(suffix)]
    return (
        Path(aligned_root)
        / class_name
        / "train"
        / f"{object_name}_aligned.fps_{int(num_points)}.npy"
    )


def mulsen_allnormal_train_sidecar(
    aligned_ply: Path,
    *,
    cache_root: Path,
    num_points: int = 16384,
) -> Path:
    """Map a MulSen v3r1 train PLY to allnormal_fps_v1_20260801."""

    source = Path(aligned_ply)
    suffix = "_aligned.ply"
    if not source.name.endswith(suffix):
        raise ValueError(f"unexpected MulSen aligned train filename: {source}")
    class_name = source.parent.parent.name
    object_name = source.name[: -len(suffix)]
    return Path(cache_root) / "mulsen" / class_name / f"{object_name}.fps_{int(num_points)}.npy"


def mulsen_allnormal_test_sidecar(
    aligned_ply: Path,
    *,
    cache_root: Path,
    num_points: int = 16384,
) -> Path:
    """Map a MulSen v3r1 test PLY to the frozen test-query FPS sidecar."""

    source = Path(aligned_ply)
    class_name = source.parents[2].name
    defect_type = source.parent.name
    return (
        Path(cache_root)
        / "mulsen_test"
        / class_name
        / defect_type
        / f"{source.stem}.fps_{int(num_points)}.npy"
    )
