"""Construct the per-reference nearest-neighbor graph."""

from __future__ import annotations

import numpy as np
import torch

from core.geometry import neighbors as cache


def _local_index(rows: np.ndarray) -> np.ndarray:
    return np.stack([cache._tree_index(row, row, cache.FULL_NEIGHBOURS) for row in rows]).astype(
        np.int64
    )


@torch.inference_mode()
def _prepare_references(
    references: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    local = _local_index(references)
    return {
        "references": torch.from_numpy(references[None]).to(device=device, dtype=torch.float32),
        "reference_local_index": torch.from_numpy(local[None]).to(device=device, dtype=torch.long),
    }
