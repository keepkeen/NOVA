"""Consensus for synthesis."""

from __future__ import annotations

import numpy as np
import torch

from core.geometry.support_residual_chart import (
    fixed_residual_shape_decomposition,
    weighted_ridge_code,
)
from core.synthesis.ranking import (
    _rank_score,
)


def _context_rows(
    events: dict[str, np.ndarray], context_id: int, heldout_carrier: int
) -> np.ndarray:
    index = np.flatnonzero(events["context_id"] == int(context_id))
    source = int(events["source_index"][index[0]])
    if source != int(heldout_carrier):
        index = index[events["target_index"][index] != int(heldout_carrier)]
    if len(index) < 2:
        raise RuntimeError(f"context {context_id}: fewer than two eligible targets")
    return index


@torch.inference_mode()
def _class_profiles(
    chart,
    events: dict[str, np.ndarray],
    selected: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    relative = torch.from_numpy(events["relative_xyz_event"][selected]).to(device, torch.float32)
    normal = torch.from_numpy(events["normal_event"][selected]).to(device, torch.float32)
    window = torch.from_numpy(events["window"][selected]).to(device, torch.float32)
    target = torch.from_numpy(events["signed_normal_residual"][selected]).to(device, torch.float32)
    valid = torch.from_numpy(events["valid_correspondence"][selected]).to(device, torch.bool)
    weight = window * valid.to(window.dtype)
    decomposition = fixed_residual_shape_decomposition(
        relative,
        weight,
        target,
        ridge=chart.config.ridge,
        dimension=4,
    )
    normalized = decomposition["normalized_residual_shape"]
    basis = chart(relative, normal, window)["basis"]
    code = weighted_ridge_code(
        basis,
        weight,
        normalized,
        ridge=chart.config.ridge,
    )
    return (
        {
            "normalized": normalized.cpu().numpy(),
            "basis": basis,
            "code": code.cpu().numpy(),
        },
        {
            "full_amplitude": decomposition["full_amplitude"].cpu().numpy(),
            "residual_amplitude": decomposition["residual_amplitude"].cpu().numpy(),
        },
    )


def _soft_consensus(
    normalized: np.ndarray,
    window: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    common = np.all(valid, axis=0) & (window[0] > 0.0)
    ranks = np.stack(
        [
            _rank_score(np.abs(window[row] * normalized[row]), common)
            for row in range(len(normalized))
        ]
    )
    signed = np.sign(np.sum(np.where(valid, normalized, 0.0), axis=0))
    return np.asarray(signed * np.mean(ranks, axis=0), dtype=np.float32)
