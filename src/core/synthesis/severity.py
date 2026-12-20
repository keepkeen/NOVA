"""Severity for synthesis."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from core.geometry.support_residual_chart import (
    SupportSeparatedNormalResidualChart,
    fixed_residual_shape_decomposition,
    tail_gap_severity,
    weighted_ridge_code,
)
from core.synthesis.displacement import (
    _training_indices,
)


def _robust_scale(code: np.ndarray) -> np.ndarray:
    median = np.median(code, axis=0)
    scale = 1.4826 * np.median(np.abs(code - median), axis=0)
    fallback = np.std(code, axis=0)
    return np.where(scale > 1.0e-5, scale, np.maximum(fallback, 1.0e-5)).astype(np.float32)


def _scaled_distance(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> float:
    return float(np.linalg.norm((left - right) / scale))


def _same_context_pairs(selected: np.ndarray, context: int) -> list[tuple[int, int, int]]:
    if len(selected) not in (2, 3):
        raise RuntimeError(f"context {context}: expected two or three training targets")
    return [
        (int(first), int(second), int(context))
        for first, second in combinations(selected.tolist(), 2)
    ]


@torch.inference_mode()
def _style_bank(
    chart: SupportSeparatedNormalResidualChart,
    payload: dict[str, object],
    bank_root: Path,
    class_name: str,
    device: torch.device,
) -> dict[str, object]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    classes = [str(value) for value in payload["diagnostics"]["classes"]]
    indices = _training_indices(events, payload, classes.index(class_name))
    code_rows, amplitude_rows = [], []
    for start in range(0, len(indices), 64):
        row = indices[start : start + 64]
        relative = torch.from_numpy(events["relative_xyz_event"][row]).to(device, torch.float32)
        normal = torch.from_numpy(events["normal_event"][row]).to(device, torch.float32)
        window = torch.from_numpy(events["window"][row]).to(device, torch.float32)
        target = torch.from_numpy(events["signed_normal_residual"][row]).to(device, torch.float32)
        valid = torch.from_numpy(events["valid_correspondence"][row]).to(device, torch.bool)
        weight = window * valid.to(window.dtype)
        decomposition = fixed_residual_shape_decomposition(
            relative,
            weight,
            target,
            ridge=chart.config.ridge,
            dimension=4,
        )
        basis = chart(relative, normal, window)["basis"]
        code = weighted_ridge_code(
            basis,
            weight,
            decomposition["normalized_residual_shape"],
            ridge=chart.config.ridge,
        )
        code_rows.append(code.cpu().numpy())
        amplitude_rows.append(decomposition["full_amplitude"].cpu().numpy())
    code = np.concatenate(code_rows).astype(np.float32)
    amplitude = np.concatenate(amplitude_rows).astype(np.float32)
    context_id = events["context_id"][indices]
    pairs = []
    for context in np.unique(context_id).tolist():
        selected = np.flatnonzero(context_id == int(context))
        try:
            pairs.extend(_same_context_pairs(selected, int(context)))
        except RuntimeError as error:
            raise RuntimeError(f"{class_name} {error}") from error
    scale = _robust_scale(code)
    distance = np.asarray(
        [_scaled_distance(code[first], code[second], scale) for first, second, _ in pairs],
        dtype=np.float32,
    )
    d90, d99 = float(np.quantile(distance, 0.90)), float(np.quantile(distance, 0.99))
    return {
        "code": code,
        "pairs": pairs,
        "robust_scale": scale,
        "shape_severity": tail_gap_severity(d90, d99),
        "physical_severity": tail_gap_severity(
            float(np.quantile(amplitude, 0.90)),
            float(np.quantile(amplitude, 0.99)),
        ),
        "pair_distance": distance,
        "events": int(len(indices)),
    }


def _broad_severity(physical: dict[str, float]) -> dict[str, float]:
    a99 = float(physical["a99"])
    return {
        "subtle": a99 + 0.5,
        "medium": a99 + 1.0,
        "strong": a99 + 1.5,
        "a90": float(physical["a90"]),
        "a99": a99,
    }
