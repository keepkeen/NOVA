"""Protected residual-magnitude head for frozen normal detectors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ProtectedRepairHeadConfig:
    feature_dim: int = 64
    hidden_dim: int = 64
    depth: int = 2
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if min(self.feature_dim, self.hidden_dim, self.depth) <= 0:
            raise ValueError("repair-head dimensions must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("repair-head epsilon must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ProtectedRepairHead(nn.Module):
    """Zero-initialized scalar regression head over frozen point context."""

    def __init__(self, config: ProtectedRepairHeadConfig = ProtectedRepairHeadConfig()) -> None:
        super().__init__()
        self.config = config
        layers: list[nn.Module] = []
        for layer_index in range(config.depth):
            layers.extend(
                [
                    nn.Linear(
                        config.feature_dim if layer_index == 0 else config.hidden_dim,
                        config.hidden_dim,
                    ),
                    nn.SiLU(),
                ]
            )
        self.trunk = nn.Sequential(*layers)
        self.output = nn.Linear(config.hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, point_context: Tensor) -> Tensor:
        if point_context.shape[-1] != self.config.feature_dim:
            raise ValueError("repair point-context dimension mismatch")
        return self.output(self.trunk(point_context)).squeeze(-1)


def posterior_weighted_point_context(output: Mapping[str, Tensor]) -> Tensor:
    """Reduce the frozen normal model's reference-wise context per point."""

    context = output["context"]
    posterior = output["posterior"]
    if context.shape[:-1] != posterior.shape:
        raise ValueError("normal context/posterior shape mismatch")
    return torch.sum(context * posterior[..., None], dim=2)


def residual_magnitude_target(displacement: Tensor, spacing: Tensor) -> Tensor:
    if displacement.shape[:-1] != spacing.shape or int(displacement.shape[-1]) != 3:
        raise ValueError("repair target shape mismatch")
    return torch.log1p(torch.linalg.vector_norm(displacement, dim=-1) / spacing.clamp_min(1.0e-8))


def balanced_repair_huber_loss(
    synthetic_prediction: Tensor,
    synthetic_target: Tensor,
    normal_prediction: Tensor,
    *,
    moved: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Average moved and normal regression equally, independent of point count."""

    if synthetic_prediction.shape != synthetic_target.shape:
        raise ValueError("synthetic repair prediction/target mismatch")
    moved_mask = synthetic_target > 0.0 if moved is None else moved.bool()
    if moved_mask.shape != synthetic_target.shape or not bool(moved_mask.any()):
        raise ValueError("repair loss needs at least one moved synthetic point")
    moved_loss = F.huber_loss(synthetic_prediction[moved_mask], synthetic_target[moved_mask])
    normal_loss = F.huber_loss(normal_prediction, torch.zeros_like(normal_prediction))
    loss = moved_loss + normal_loss
    return loss, {"moved_huber": moved_loss, "normal_huber": normal_loss}


def calibrate_q99(values: Tensor) -> Tensor:
    flat = values.detach().abs().reshape(-1).float()
    if flat.numel() == 0 or not bool(torch.isfinite(flat).all()):
        raise ValueError("cannot calibrate empty or non-finite scores")
    return torch.quantile(flat, 0.99).clamp_min(1.0e-8)


def protected_score_fusion(
    normal_score: Tensor,
    repair_score: Tensor,
    normal_q99: Tensor | float,
    repair_q99: Tensor | float,
) -> Tensor:
    normal_scale = torch.as_tensor(
        normal_q99, device=normal_score.device, dtype=normal_score.dtype
    ).clamp_min(1.0e-8)
    repair_scale = torch.as_tensor(
        repair_q99, device=repair_score.device, dtype=repair_score.dtype
    ).clamp_min(1.0e-8)
    return torch.maximum(normal_score / normal_scale, repair_score.abs() / repair_scale)


__all__ = [
    "ProtectedRepairHead",
    "ProtectedRepairHeadConfig",
    "balanced_repair_huber_loss",
    "calibrate_q99",
    "posterior_weighted_point_context",
    "protected_score_fusion",
    "residual_magnitude_target",
]
