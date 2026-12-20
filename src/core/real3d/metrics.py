"""Metrics for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from core.detection.metrics import safe_ap, safe_auc
from core.real3d import official_samples as stage9f

FORMAT = "fcor_raw_spatial_exploratory_official_result_v1"


def _metric(labels: np.ndarray, scores: np.ndarray) -> dict[str, Optional[float]]:
    return {
        "auroc": safe_auc(labels.astype(np.uint8), scores.astype(np.float64)),
        "ap": safe_ap(labels.astype(np.uint8), scores.astype(np.float64)),
    }


def _official_item(args: argparse.Namespace, class_name: str):
    helper = SimpleNamespace(
        class_name=str(class_name),
        official_root=Path(args.official_root),
        stage9_feature_cache=(Path(args.stage9_feature_cache_root) / f"{class_name}.pt"),
        synthetic_panel_root=Path(args.synthetic_panel_root),
        upstream_code_root=Path(args.upstream_code_root),
    )
    return stage9f._official_item(helper)
