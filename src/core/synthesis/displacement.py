"""Displacement for synthesis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from core.geometry.normal_residual_chart import (
    weighted_quantile,
)
from core.geometry.support_residual_chart import (
    SupportSeparatedChartConfig,
    SupportSeparatedNormalResidualChart,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_chart(
    path: Path, device: torch.device
) -> tuple[SupportSeparatedNormalResidualChart, dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "support_separated_normal_residual_chart_checkpoint_v3":
        raise RuntimeError("invalid support-separated chart checkpoint")
    config = SupportSeparatedChartConfig(**payload["config"])
    if config.pooled_context:
        raise RuntimeError("no-Flow panel requires the pointwise-only chart")
    model = SupportSeparatedNormalResidualChart(config)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval(), payload


def _training_indices(
    events: dict[str, np.ndarray], payload: dict[str, object], class_index: int
) -> np.ndarray:
    split = payload["split"]
    selected = np.zeros(len(events["context_id"]), dtype=bool)
    for source in range(4):
        group = split["groups"][f"class{class_index}_source{source}"]
        contexts = np.asarray(group["train_contexts"], dtype=np.int64)
        selected |= (events["source_index"] == source) & np.isin(events["context_id"], contexts)
    heldout = split.get("carrier_holdout")
    if heldout is not None:
        selected &= events["source_index"] != int(heldout)
        selected &= events["target_index"] != int(heldout)
    return np.flatnonzero(selected)


def _normalized_numpy_profile(
    raw: np.ndarray, window: np.ndarray, device: torch.device
) -> np.ndarray:
    emitted = np.asarray(raw * window, dtype=np.float32)
    value = torch.from_numpy(np.abs(emitted)[None]).to(device)
    weight = torch.from_numpy(window[None]).to(device)
    scale = float(weighted_quantile(value, weight, 0.95)[0])
    return emitted / max(scale, 1.0e-8)


def _manual_profile(
    relative: np.ndarray,
    window: np.ndarray,
    angle: float,
    major_width: float,
    minor_width: float,
    device: torch.device,
) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    major = cosine * relative[:, 0] + sine * relative[:, 1]
    minor = -sine * relative[:, 0] + cosine * relative[:, 1]
    raw = np.exp(
        -0.5 * (np.square(major / float(major_width)) + np.square(minor / float(minor_width)))
    )
    return _normalized_numpy_profile(raw, window, device)


def _append_displacement(
    rows: dict[str, list[np.ndarray]],
    targets: dict[str, list[np.ndarray]],
    arm: str,
    clean: np.ndarray,
    support: np.ndarray,
    support_normal: np.ndarray,
    spacing: np.ndarray,
    profile: np.ndarray,
    severity: float,
) -> float:
    height = float(severity) * spacing[support] * profile
    displacement = np.zeros_like(clean)
    displacement[support] = height[:, None] * support_normal
    rows[arm].append(displacement)
    magnitude = np.linalg.norm(displacement, axis=1) / np.maximum(spacing, 1.0e-8)
    targets[arm].append(np.log1p(magnitude).astype(np.float32))
    return float(np.max(np.linalg.norm(displacement, axis=1)))
