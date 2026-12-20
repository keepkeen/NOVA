"""Neighbors for geometry."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from core.geometry import graph_config as planner

FORMAT = "real3d12_flow_archive_ecrmf_cache_v1"
POINT_COUNT = planner.POINT_COUNT
FULL_NEIGHBOURS = planner.FULL_NEIGHBOURS
COARSE_POINTS = planner.COARSE_POINTS
COARSE_NEIGHBOURS = planner.COARSE_NEIGHBOURS
INTERPOLATION_NEIGHBOURS = planner.INTERPOLATION_NEIGHBOURS
REFERENCE_NEIGHBOURS = planner.REFERENCE_NEIGHBOURS
CLASSES = planner.CLASSES


def _tree_index(query: np.ndarray, support: np.ndarray, count: int) -> np.ndarray:
    _, index = cKDTree(np.asarray(support, dtype=np.float32)).query(
        np.asarray(query, dtype=np.float32),
        k=int(count),
        workers=1,
    )
    value = np.asarray(index, dtype=np.int64).reshape(len(query), int(count))
    if int(value.min()) < 0 or int(value.max()) >= len(support):
        raise RuntimeError("KNN index is outside support")
    return value.astype(np.uint16)
