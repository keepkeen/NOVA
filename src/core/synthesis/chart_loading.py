"""Chart loading for synthesis."""

from __future__ import annotations

from pathlib import Path

import torch

from core.geometry.support_residual_chart import (
    SupportSeparatedNormalResidualChart,
)
from core.synthesis.displacement import (
    _load_chart,
)


def _load_residual_chart(
    path: Path, device: torch.device
) -> tuple[SupportSeparatedNormalResidualChart, dict[str, object]]:
    model, payload = _load_chart(path, device)
    if payload.get("target_mode") != "fixed_residual_shape":
        raise RuntimeError(f"{path}: expected a self-normalized residual-shape chart")
    return model, payload
