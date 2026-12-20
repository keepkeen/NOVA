"""Features for training."""

from __future__ import annotations

import numpy as np
import torch

from core.detection.anomaly_evidence_branch import (
    raw_all_reference_distance_feature,
    rich_all_reference_feature,
)
from core.geometry import neighbors as graph_cache
from core.training.normal_checkpoint import (
    ClassData,
)


def _finite_float16(value: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(value).all()):
        raise RuntimeError("non-finite frozen evidence feature before quantization")
    limit = torch.finfo(torch.float16).max
    return value.clamp(min=-limit, max=limit).to(torch.float16)


@torch.inference_mode()
def _features(base, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = base.forward_evidence_features(**batch)
    return {
        "raw": _finite_float16(raw_all_reference_distance_feature(output)[0]).cpu(),
        "rich": _finite_float16(rich_all_reference_feature(output)[0]).cpu(),
    }


def _single_query_batch(
    cell: ClassData,
    *,
    query: np.ndarray,
    query_local: np.ndarray,
    cross: np.ndarray,
    excluded_reference: int | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    valid = np.ones((1, 1, cell.reference_count), dtype=bool)
    if excluded_reference is not None:
        valid[0, 0, int(excluded_reference)] = False
    return {
        "query_roles": torch.from_numpy(np.asarray(query)[None, None]).to(device, torch.float32),
        "references": torch.from_numpy(np.asarray(cell.references)[None]).to(device, torch.float32),
        "reference_valid": torch.from_numpy(valid).to(device),
        "query_local_index": torch.from_numpy(
            np.asarray(query_local, dtype=np.int64)[None, None]
        ).to(device, torch.long),
        "reference_local_index": torch.from_numpy(
            np.asarray(cell.reference_local, dtype=np.int64)[None]
        ).to(device, torch.long),
        "cross_reference_index": torch.from_numpy(np.asarray(cross, dtype=np.int64)[None, None]).to(
            device, torch.long
        ),
    }


def _reference_cross(cell: ClassData, query: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.asarray(
                tree.query(
                    query,
                    k=graph_cache.REFERENCE_NEIGHBOURS,
                    workers=-1,
                )[1],
                dtype=np.uint16,
            )
            for tree in cell._reference_trees
        ]
    )
