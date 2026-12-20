"""Reference frame for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from core.detection.flow_canonical_offset_repair import (
    REFERENCE_COUNT,
    build_reference_patch_frame,
)
from core.real3d import reference_features as pcdd

FORMAT = "fcor_raw_xyz_patch_cache_v1"
DEFAULT_CLASSES = pcdd.DEFAULT_CLASSES


def _reference_context(args: argparse.Namespace):
    helper = argparse.Namespace(
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.feature_contract_document),
    )
    checkpoint, config, reference_ids, references, _ = pcdd._feature_builder(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("reference checkpoint reports real-anomaly use")
    if len(references) != REFERENCE_COUNT:
        raise RuntimeError("F-COR requires exactly four aligned normal references")
    points = [np.ascontiguousarray(np.asarray(row.points, dtype=np.float32)) for row in references]
    normals = [
        np.ascontiguousarray(np.asarray(row.normals, dtype=np.float32)) for row in references
    ]
    for index, (xyz, normal) in enumerate(zip(points, normals)):
        if xyz.ndim != 2 or xyz.shape[1] != 3 or normal.shape != xyz.shape:
            raise RuntimeError(f"invalid normal reference {index}: {xyz.shape}/{normal.shape}")
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(normal)):
            raise RuntimeError(f"normal reference {index} is non-finite")
    trees = [cKDTree(row) for row in points]
    center = np.mean(np.stack([row.mean(axis=0) for row in points]), axis=0).astype(np.float32)
    shared_frame = build_reference_patch_frame(
        center,
        np.stack(points).astype(np.float32),
        reference_object_center=center,
    )
    return (
        checkpoint,
        config,
        tuple(reference_ids),
        points,
        normals,
        trees,
        center,
        shared_frame,
    )
