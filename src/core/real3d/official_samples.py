"""Official samples for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from core.real3d import sample_records as stage9a

FORMAT = "stage9f_archive_count_scaling_v1"


def _official_item(args: argparse.Namespace) -> stage9a.ClassRecord:
    stage9a.DEV_CLASSES = {"real3d": (str(args.class_name),)}
    stage9a._extend_upstream_namespace(Path(args.upstream_code_root))
    helper = SimpleNamespace(
        official_root=Path(args.official_root),
        data_root=Path(args.official_root),
        fps_cache_root=Path(args.official_root),
        synthetic_panel_root=Path(args.synthetic_panel_root),
        upstream_code_root=Path(args.upstream_code_root),
    )
    item = stage9a._load_class(Path(args.stage9_feature_cache), helper)
    if item is None:
        raise RuntimeError(f"unable to load official class {args.class_name}")
    return item
