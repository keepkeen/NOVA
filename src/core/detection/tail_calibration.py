"""Fixed conditional-tail scoring for the target-safe LCO covariance field."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LCOConditionalTailCalibration:
    """Global normal-only calibration frozen before successor Stage-B update 1."""

    q90: float
    q99: float
    minimum_scale: float = 1.0e-6

    def __post_init__(self) -> None:
        values = (float(self.q90), float(self.q99), float(self.minimum_scale))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("conditional-tail calibration must be finite")
        if float(self.q99) <= float(self.q90):
            raise ValueError("conditional-tail q99 must exceed q90")
        if float(self.minimum_scale) <= 0.0:
            raise ValueError("conditional-tail minimum scale must be positive")

    @property
    def scale(self) -> float:
        return max(float(self.q99) - float(self.q90), float(self.minimum_scale))

    def as_dict(self) -> dict[str, float]:
        return {
            "q90": float(self.q90),
            "q99": float(self.q99),
            "minimum_scale": float(self.minimum_scale),
            "scale": float(self.scale),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> LCOConditionalTailCalibration:
        return cls(
            q90=float(payload["q90"]),
            q99=float(payload["q99"]),
            minimum_scale=float(payload.get("minimum_scale", 1.0e-6)),
        )


def chi_square3_log_survival(mahalanobis: torch.Tensor) -> torch.Tensor:
    """Stable log survival of a chi-square variate with three degrees of freedom."""

    value = torch.as_tensor(mahalanobis)
    if not value.is_floating_point():
        value = value.float()
    nonnegative = value.clamp_min(0.0)
    safe = nonnegative.clamp_min(torch.finfo(nonnegative.dtype).tiny)
    root = torch.sqrt(0.5 * safe)
    scaled = torch.special.erfcx(root) + torch.sqrt((2.0 / math.pi) * safe)
    result = -0.5 * safe + torch.log(scaled)
    return torch.where(nonnegative == 0.0, torch.zeros_like(result), result)


def best_reference_tail_energy(
    mahalanobis: torch.Tensor,
    reference_valid: torch.Tensor | None = None,
    *,
    reference_dim: int = -2,
) -> torch.Tensor:
    """Return `-log chi2_3_sf(min_valid_reference_mahalanobis)`."""

    value = torch.as_tensor(mahalanobis)
    if reference_valid is None:
        valid = torch.ones_like(value, dtype=torch.bool)
    else:
        valid = torch.as_tensor(reference_valid, device=value.device, dtype=torch.bool)
        if valid.shape != value.shape:
            raise ValueError("conditional-tail reference-valid shape mismatch")
    if not bool(valid.any(dim=reference_dim).all()):
        raise ValueError("conditional-tail score requires one valid reference per point")
    best = value.masked_fill(~valid, torch.inf).amin(dim=reference_dim)
    return -chi_square3_log_survival(best)


def calibrated_tail_z(
    raw_tail: torch.Tensor,
    calibration: LCOConditionalTailCalibration,
) -> torch.Tensor:
    return (raw_tail - float(calibration.q99)) / float(calibration.scale)


def conditional_tail_point_score(
    raw_tail: torch.Tensor,
    calibration: LCOConditionalTailCalibration,
) -> torch.Tensor:
    return F.softplus(calibrated_tail_z(raw_tail, calibration))


def top_fraction_mean(values: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    if values.ndim < 1:
        raise ValueError("top-fraction mean requires at least one dimension")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("top-fraction must be in (0, 1]")
    count = max(1, int(round(int(values.shape[-1]) * float(fraction))))
    return torch.topk(values, k=count, dim=-1, largest=True, sorted=False).values.mean(-1)
