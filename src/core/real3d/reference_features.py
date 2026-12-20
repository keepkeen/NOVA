"""Reference features for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from core.real3d import sample_records as stage9a
from core.real3d import upstream_data as stage8

DEFAULT_CLASSES = (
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


def _normal_compatible_neighbourhood(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    k: int,
    normal_cos_min: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact upstream local-mean neighbourhood once per object."""

    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    axes = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if xyz.shape != axes.shape or xyz.shape[0] <= 0:
        raise ValueError("local feature points and normals must align")
    length = np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1.0e-12)
    axes = axes / length
    count = min(max(int(k), 1), xyz.shape[0])
    _, neighbour = cKDTree(xyz).query(xyz, k=count, workers=1)
    neighbour = np.asarray(neighbour, dtype=np.int64).reshape(xyz.shape[0], count)
    alignment = np.abs(np.einsum("ni,nki->nk", axes, axes[neighbour]))
    valid = alignment >= float(normal_cos_min)
    return np.ascontiguousarray(neighbour), np.ascontiguousarray(valid)


def _local_mean_from_neighbourhood(
    values: np.ndarray,
    neighbour: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Apply the upstream scalar local mean to one cached neighbourhood."""

    score = np.asarray(values, dtype=np.float64).reshape(-1)
    index = np.asarray(neighbour, dtype=np.int64)
    mask = np.asarray(valid, dtype=bool)
    if index.shape != mask.shape or index.shape[0] != score.size:
        raise ValueError("local mean values and neighbourhood must align")
    numerator = np.sum(score[index] * mask, axis=1)
    denominator = np.sum(mask, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=score.copy(),
        where=denominator > 0,
    ).astype(np.float32)


def _fast_relative_plus_excess_stack(
    points: np.ndarray,
    normals: np.ndarray,
    references: Sequence[Any],
    calibration: Any,
    config: Any,
    *,
    score_forward_observables,
) -> np.ndarray:
    """Exact relative-plus-excess stack with one local KNN query per object."""

    if str(config.feature_mode).strip().lower() != "relative_plus_excess":
        raise ValueError("formal PCDD fast feature path is frozen to relative_plus_excess")
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    axes = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    if xyz.shape != axes.shape:
        raise ValueError("formal feature points and normals must align")
    neighbour, valid = _normal_compatible_neighbourhood(
        xyz,
        axes,
        k=int(config.local_k),
        normal_cos_min=0.50,
    )
    names = ("point_to_plane", "normal_angle", "distance")
    rows: list[np.ndarray] = []
    for reference in references:
        raw = score_forward_observables(xyz, axes, reference)
        excess = {
            name: np.clip(
                calibration.zscore(name, raw[name]),
                0.0,
                float(config.feature_clip),
            ).astype(np.float32)
            for name in names
        }
        excess_local = {
            name: _local_mean_from_neighbourhood(excess[name], neighbour, valid) for name in names
        }
        relative: dict[str, np.ndarray] = {}
        for name in names:
            q95 = max(float(calibration.quantiles[name]["q95"]), 1.0e-6)
            relative[name] = np.clip(
                np.log1p(np.asarray(raw[name], dtype=np.float32) / q95),
                0.0,
                float(config.feature_clip),
            ).astype(np.float32)
        relative_local = {
            name: _local_mean_from_neighbourhood(relative[name], neighbour, valid) for name in names
        }
        rows.append(
            np.stack(
                [excess[name] for name in names]
                + [excess_local[name] for name in names]
                + [relative[name] for name in names]
                + [relative_local[name] for name in names],
                axis=1,
            ).astype(np.float32)
        )
    output = np.stack(rows, axis=0).astype(np.float32)
    if output.shape != (4, xyz.shape[0], 12) or not np.all(np.isfinite(output)):
        raise RuntimeError(f"invalid fast normal-relative stack: {output.shape}")
    return np.ascontiguousarray(output)


def _feature_builder(args: argparse.Namespace):
    stage9a._extend_upstream_namespace(Path(args.upstream_code_root))
    from core.minimal.observables import score_forward_observables
    from entries.train_eval_real3d_synthesis_quality import (
        _build_references,
        _fit_calibration,
    )

    helper = SimpleNamespace(
        dataset="real3d",
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        upstream_code_root=Path(args.upstream_code_root),
        device="cpu",
        aligned_root=Path(args.aligned_root),
        data_root=None,
        feature_mode_override="relative_plus_excess",
    )
    checkpoint, config, _, _ = stage8._load_model(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("feature checkpoint reports real anomaly use")
    references, _ = _build_references(Path(args.aligned_root), str(args.class_name), config)
    calibration, calibration_rows = _fit_calibration(references, config)

    def make_stack(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return _fast_relative_plus_excess_stack(
            points,
            normals,
            references,
            calibration,
            config,
            score_forward_observables=score_forward_observables,
        )

    reference_ids = tuple(str(row["target"]) for row in calibration_rows)
    if len(reference_ids) != 4:
        raise RuntimeError(f"expected four Real3D references, got {reference_ids}")
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("feature reference order drift")
    return checkpoint, config, reference_ids, references, make_stack
