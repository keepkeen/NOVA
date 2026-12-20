"""References for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from core.geometry import neighbors as cache
from core.real3d import reference_frame as reference_cache

FORMAT = "real3d12_flow_archive_ecrmf_real3d12_exploratory_v1"


def _reference_for_class(
    args: argparse.Namespace,
    class_name: str,
) -> tuple[tuple[str, ...], np.ndarray, Any]:
    helper = SimpleNamespace(
        class_name=str(class_name),
        checkpoint=Path(args.reference_checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.reference_contract_document),
    )
    (
        checkpoint,
        _,
        reference_ids,
        reference_points,
        _,
        _,
        _,
        frame,
    ) = reference_cache._reference_context(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("normal reference checkpoint used real anomalies")
    references = np.stack(
        [frame.transform_points(np.asarray(row, dtype=np.float32)) for row in reference_points]
    ).astype(np.float32)
    if references.shape != (4, cache.POINT_COUNT, 3):
        raise RuntimeError(f"{class_name}: authoritative reference shape drift")
    return tuple(str(value) for value in reference_ids), references, frame
