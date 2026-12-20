"""Coordinates for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

from core.real3d import upstream_data as stage8


def _coordinate_maps(
    payload: Mapping[str, Any], args: argparse.Namespace
) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]:
    helper_args = SimpleNamespace(
        dataset=str(payload["dataset"]),
        class_name=str(payload["class_name"]),
        official_root=args.official_root,
        data_root=args.data_root,
        fps_cache_root=args.fps_cache_root,
        synthetic_panel_root=args.synthetic_panel_root,
    )
    config = SimpleNamespace(point_count=int(payload["feature_config"]["point_count"]))
    official_points = {
        str(item["stem"]): np.asarray(item["points"], dtype=np.float32)
        for item in stage8._official_objects(helper_args, config)
    }
    synthetic_points = {
        (str(item["case_id"]), str(item["role"])): np.asarray(item["points"], dtype=np.float32)
        for item in stage8._synthetic_objects(helper_args)
    }
    return synthetic_points, official_points
