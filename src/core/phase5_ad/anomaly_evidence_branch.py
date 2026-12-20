"""Independent anomaly evidence for paired synthetic supervision."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)


@dataclass(frozen=True)
class AnomalyEvidenceConfig:
    hidden_dim: int = 64
    depth: int = 2
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if min(self.hidden_dim, self.depth) <= 0:
            raise ValueError("anomaly-evidence dimensions must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("anomaly-evidence epsilon must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _mlp(input_dim: int, config: AnomalyEvidenceConfig) -> nn.Sequential:
    layers: list[nn.Module] = []
    for layer_index in range(config.depth):
        layers.extend(
            [
                nn.Linear(input_dim if layer_index == 0 else config.hidden_dim, config.hidden_dim),
                nn.SiLU(),
            ]
        )
    layers.append(nn.Linear(config.hidden_dim, 1))
    model = nn.Sequential(*layers)
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def leave_one_reference_out_statistics(value: Tensor) -> Tensor:
    """Average mean/max/std statistics over all 3-of-4 reference masks."""

    if value.ndim != 5 or int(value.shape[2]) != 4:
        raise ValueError("per-reference features must be BxQx4xNxC")
    rows = []
    for heldout in range(4):
        index = [reference for reference in range(4) if reference != heldout]
        selected = value[:, :, index]
        rows.append(
            torch.cat(
                [
                    selected.mean(dim=2),
                    selected.max(dim=2).values,
                    selected.std(dim=2, unbiased=False),
                ],
                dim=-1,
            )
        )
    return torch.stack(rows, dim=2).mean(dim=2)


def all_leave_one_reference_out_statistics(value: Tensor) -> Tensor:
    """Average mean/max/std over every (R-1)-of-R reference mask."""

    if value.ndim != 5 or int(value.shape[2]) < 2:
        raise ValueError("per-reference features must be BxQxRxNxC with R>=2")
    references = int(value.shape[2])
    denominator = float(references - 1)
    total = value.sum(dim=2)
    square = value.square().sum(dim=2)
    mean = total / float(references)
    largest = torch.topk(value, k=2, dim=2).values
    maximum = (float(references - 1) * largest[:, :, 0] + largest[:, :, 1]) / float(references)
    std_total = torch.zeros_like(mean)
    for heldout in range(references):
        selected_mean = (total - value[:, :, heldout]) / denominator
        variance = (square - value[:, :, heldout].square()) / denominator - selected_mean.square()
        std_total += variance.clamp_min(0.0).sqrt()
    return torch.cat([mean, maximum, std_total / float(references)], dim=-1)


def masked_reference_statistics(value: Tensor, valid: Tensor) -> Tensor:
    """Mean/max/std over every valid reference in an arbitrary-size bank."""

    if value.ndim != 5:
        raise ValueError("per-reference features must be BxQxRxNxC")
    if valid.ndim == 3:
        valid = valid[..., None]
    if valid.ndim != 4 or valid.shape[:3] != value.shape[:3]:
        raise ValueError("reference-valid mask must be BxQxR or BxQxRxN")
    if int(valid.shape[-1]) not in (1, int(value.shape[-2])):
        raise ValueError("reference-valid point dimension mismatch")
    mask = valid.to(dtype=torch.bool)[..., None]
    count = mask.sum(dim=2).clamp_min(1)
    if not bool((mask.sum(dim=2) > 0).all()):
        raise ValueError("every query point needs at least one valid reference")
    mean = (value * mask).sum(dim=2) / count
    maximum = value.masked_fill(~mask, -torch.inf).max(dim=2).values
    variance = ((value - mean[:, :, None]).square() * mask).sum(dim=2) / count
    return torch.cat([mean, maximum, variance.clamp_min(0.0).sqrt()], dim=-1)


def rich_all_reference_feature(
    output: dict[str, Tensor], *, include_displacement: bool = True
) -> Tensor:
    """Rich point feature aggregated over the complete masked reference bank."""

    context = output["context"]
    if context.ndim != 5:
        raise ValueError("frozen context must be BxQxRxNxC")
    valid = output["reference_valid"]
    context_feature = masked_reference_statistics(context, valid)
    query_scalar = output["query_context"]["scalar"]
    if query_scalar.shape[:-1] != context.shape[:2] + context.shape[3:4]:
        raise ValueError("query scalar/context shape mismatch")
    scalar_rows = []
    for name in ("mahalanobis", "logdet"):
        scalar_rows.append(masked_reference_statistics(output[name][..., None], valid))
    if include_displacement:
        displacement = torch.linalg.vector_norm(output["fixed_displacement"], dim=-1)
        scalar_rows.append(masked_reference_statistics(displacement[..., None], valid))

    posterior = output["posterior"]
    if posterior.shape != context.shape[:-1]:
        raise ValueError("posterior/context shape mismatch")
    if valid.ndim == 3:
        point_valid = valid[..., None].expand_as(posterior)
    else:
        point_valid = valid.expand_as(posterior)
    probability = posterior.masked_fill(~point_valid, 0.0)
    entropy = -(probability.clamp_min(1.0e-8).log() * probability).sum(dim=2)
    valid_count = point_valid.sum(dim=2).clamp_min(1)
    entropy_scale = valid_count.to(entropy.dtype).log().clamp_min(1.0)
    normalized_entropy = entropy / entropy_scale
    posterior_max = probability.max(dim=2).values
    posterior_mean = probability.sum(dim=2) / valid_count
    posterior_std = (
        (
            ((probability - posterior_mean[:, :, None]).square() * point_valid).sum(dim=2)
            / valid_count
        )
        .clamp_min(0.0)
        .sqrt()
    )
    posterior_feature = torch.stack([normalized_entropy, posterior_max, posterior_std], dim=-1)
    return torch.cat([query_scalar, context_feature, *scalar_rows, posterior_feature], dim=-1)


def rich_leave_one_reference_out_feature(
    output: dict[str, Tensor], *, include_displacement: bool = True
) -> Tensor:
    """Historical rich feature, generalized to an arbitrary reference bank.

    The input is evaluated once with every reference valid.  Per-reference
    tensors are independent of the mixture mask; only posterior entropy needs
    analytic renormalization for each held-out reference.
    """

    context = output["context"]
    if context.ndim != 5 or int(context.shape[2]) < 2:
        raise ValueError("frozen context must be BxQxRxNxC with R>=2")
    valid = output["reference_valid"]
    if valid.ndim == 3:
        valid = valid[..., None].expand(context.shape[:-1])
    if valid.shape != context.shape[:-1] or not bool(valid.all()):
        raise ValueError("analytic LOO feature requires every reference valid")
    query_scalar = output["query_context"]["scalar"]
    if query_scalar.shape[:-1] != context.shape[:2] + context.shape[3:4]:
        raise ValueError("query scalar/context shape mismatch")
    rows = [all_leave_one_reference_out_statistics(context)]
    for name in ("mahalanobis", "logdet"):
        rows.append(all_leave_one_reference_out_statistics(output[name][..., None]))
    if include_displacement:
        displacement = torch.linalg.vector_norm(output["fixed_displacement"], dim=-1)
        rows.append(all_leave_one_reference_out_statistics(displacement[..., None]))

    posterior = output["posterior"]
    references = int(posterior.shape[2])
    probability = posterior.clamp_min(1.0e-8)
    probability_log = probability * probability.log()
    total = probability_log.sum(dim=2, keepdim=True)
    remaining = (1.0 - posterior).clamp_min(1.0e-8)
    entropy = -(total - probability_log) / remaining + remaining.log()
    entropy_feature = torch.stack(
        [
            entropy.mean(dim=2),
            entropy.max(dim=2).values,
            entropy.std(dim=2, unbiased=False),
        ],
        dim=-1,
    )
    return torch.cat([query_scalar, *rows, entropy_feature], dim=-1)


def remove_fixed_displacement_statistics(feature: Tensor) -> Tensor:
    """Drop the three displacement-statistic channels from a rich feature."""

    if int(feature.shape[-1]) != 236:
        raise ValueError("expected the 236-dimensional full rich feature")
    return torch.cat([feature[..., :-6], feature[..., -3:]], dim=-1)


def raw_all_reference_distance_feature(output: dict[str, Tensor]) -> Tensor:
    """Nearest fixed query-to-reference displacement over the complete bank."""

    displacement = torch.linalg.vector_norm(output["fixed_displacement"], dim=-1)
    valid = output["reference_valid"]
    if valid.ndim == 3:
        valid = valid[..., None]
    if valid.ndim != 4 or valid.shape[:3] != displacement.shape[:3]:
        raise ValueError("reference-valid/displacement shape mismatch")
    nearest = displacement.masked_fill(~valid, torch.inf).min(dim=2).values
    if not bool(torch.isfinite(nearest).all()):
        raise ValueError("each query point needs a valid reference")
    return nearest[..., None]


def posterior_mean_feature(output: dict[str, Tensor], *, roles: int = 3) -> Tensor:
    """Average posterior-weighted context over four explicit LOO query copies."""

    context = output["context"]
    posterior = output["posterior"]
    if context.shape[:-1] != posterior.shape or int(context.shape[1]) != roles * 4:
        raise ValueError("LOO posterior/context shape mismatch")
    reduced = torch.sum(context * posterior[..., None], dim=2)
    batch, _, points, channels = reduced.shape
    return reduced.reshape(batch, roles, 4, points, channels).mean(dim=2)


def raw_reference_distance_feature(output: dict[str, Tensor], *, roles: int = 3) -> Tensor:
    """Average the nearest valid reference distance over four LOO views."""

    displacement = torch.linalg.vector_norm(output["fixed_displacement"], dim=-1)
    batch, queries, references, points = displacement.shape
    if queries != roles * 4 or references != 4:
        raise ValueError("LOO displacement shape mismatch")
    displacement = displacement.reshape(batch, roles, 4, references, points)
    valid = output["reference_valid"]
    if valid.ndim == 3:
        valid = valid.reshape(batch, roles, 4, references)[..., None]
    elif valid.ndim == 4:
        valid = valid.reshape(batch, roles, 4, references, points)
    else:
        raise ValueError("LOO reference-valid shape mismatch")
    nearest = displacement.masked_fill(~valid, torch.inf).min(dim=3).values
    if not bool(torch.isfinite(nearest).all()):
        raise ValueError("each LOO view needs a valid reference")
    return nearest.mean(dim=2)[..., None]


def rich_frozen_feature(
    output: dict[str, Tensor], *, roles: int = 3, include_displacement: bool = True
) -> Tensor:
    """Keep query geometry and per-reference variation instead of posterior mean only."""

    context = output["context"]
    if int(context.shape[1]) != roles * 4 or int(context.shape[2]) != 4:
        raise ValueError("LOO frozen context shape mismatch")
    batch, _, references, points, channels = context.shape
    per_reference = context.reshape(batch, roles, 4, references, points, channels)[:, :, 0]
    context_feature = leave_one_reference_out_statistics(per_reference)
    query_scalar = output["query_context"]["scalar"]
    query_scalar = query_scalar.reshape(batch, roles, 4, points, query_scalar.shape[-1])[:, :, 0]
    scalar_rows = []
    for name in ("mahalanobis", "logdet"):
        value = output[name].reshape(batch, roles, 4, references, points)[:, :, 0]
        scalar_rows.append(leave_one_reference_out_statistics(value[..., None]))
    if include_displacement:
        displacement = torch.linalg.vector_norm(output["fixed_displacement"], dim=-1)
        displacement = displacement.reshape(batch, roles, 4, references, points)[:, :, 0]
        scalar_rows.append(leave_one_reference_out_statistics(displacement[..., None]))
    posterior = output["posterior"].reshape(batch, roles, 4, references, points)
    entropy = -(posterior.clamp_min(1.0e-8) * posterior.clamp_min(1.0e-8).log()).sum(dim=3)
    entropy = torch.stack(
        [entropy.mean(dim=2), entropy.max(dim=2).values, entropy.std(dim=2, unbiased=False)],
        dim=-1,
    )
    return torch.cat([query_scalar, context_feature, *scalar_rows, entropy], dim=-1)


class FrozenFeatureEvidenceHead(nn.Module):
    """Small scalar head used only to probe a fixed point feature."""

    def __init__(self, feature_dim: int, config: AnomalyEvidenceConfig) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.config = config
        self.head = _mlp(self.feature_dim, config)

    def forward(self, feature: Tensor) -> Tensor:
        if int(feature.shape[-1]) != self.feature_dim:
            raise ValueError("frozen evidence feature dimension mismatch")
        return self.head(feature).squeeze(-1)


class IndependentAnomalyEvidenceBranch(nn.Module):
    """Trainable local/context copy with no covariance head in the evidence path."""

    def __init__(
        self,
        base: LeaveCenterOutEquivariantCovarianceField,
        config: AnomalyEvidenceConfig = AnomalyEvidenceConfig(),
    ) -> None:
        super().__init__()
        self.config = config
        lco_config = LeaveCenterOutCovarianceConfig.from_mapping(base.config.as_dict())
        self.backbone = LeaveCenterOutEquivariantCovarianceField(
            lco_config,
            baseline_sigma=float(base.baseline_sigma.detach().cpu()),
        )
        self.backbone.local.load_state_dict(copy.deepcopy(base.local.state_dict()))
        self.backbone.context.load_state_dict(copy.deepcopy(base.context.state_dict()))
        self.backbone.covariance_head.requires_grad_(False)
        input_dim = lco_config.scalar_dim + 3 * lco_config.hidden_dim
        self.head = _mlp(input_dim, config)

    def forward(
        self,
        query_roles: Tensor,
        references: Tensor,
        query_local_index: Tensor,
        reference_local_index: Tensor,
        cross_reference_index: Tensor,
    ) -> Tensor:
        query = self.backbone.encode_query_context(query_roles, query_local_index)
        reference = self.backbone.encode_reference_context(references, reference_local_index)
        predicted = self.backbone.predict_covariance(
            query,
            reference,
            cross_reference_index[..., 0],
        )
        feature = torch.cat(
            [query["scalar"], leave_one_reference_out_statistics(predicted["context"])],
            dim=-1,
        )
        return self.head(feature).squeeze(-1)


def paired_anomaly_evidence_loss(
    evidence: Tensor,
    displacement_magnitude: Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Continuous paired ranking plus clean/scan zero anchor."""

    if evidence.ndim != 3 or int(evidence.shape[1]) != 3:
        raise ValueError("evidence roles must be anomaly/clean/scan")
    if displacement_magnitude.shape != evidence[:, 0].shape:
        raise ValueError("paired evidence displacement shape mismatch")
    weight = displacement_magnitude.clamp_min(0.0)
    if not bool((weight.sum(dim=1) > 0.0).all()):
        raise ValueError("paired evidence needs positive displacement weight")
    difference = evidence[:, 0] - evidence[:, 1]
    pair = (F.softplus(-difference) * weight).sum() / weight.sum().clamp_min(epsilon)
    null = 0.5 * evidence[:, 1].square().mean() + 0.5 * evidence[:, 2].square().mean()
    return pair + null, {
        "pair": pair,
        "null": null,
        "weighted_margin": (difference * weight).sum() / weight.sum().clamp_min(epsilon),
    }


def paired_anomaly_evidence_tail_null_loss(
    evidence: Tensor,
    displacement_magnitude: Tensor,
    *,
    tail_points: int = 16,
    epsilon: float = 1.0e-8,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Paired ranking with a clean/scan null objective at the object tail."""

    if evidence.ndim != 3 or int(evidence.shape[1]) != 3:
        raise ValueError("evidence roles must be anomaly/clean/scan")
    if displacement_magnitude.shape != evidence[:, 0].shape:
        raise ValueError("paired evidence displacement shape mismatch")
    if not 1 <= int(tail_points) <= int(evidence.shape[-1]):
        raise ValueError("tail-null points must fit the evidence map")
    weight = displacement_magnitude.clamp_min(0.0)
    if not bool((weight.sum(dim=1) > 0.0).all()):
        raise ValueError("paired evidence needs positive displacement weight")
    difference = evidence[:, 0] - evidence[:, 1]
    pair = (F.softplus(-difference) * weight).sum() / weight.sum().clamp_min(epsilon)
    clean_tail = torch.topk(evidence[:, 1].square(), int(tail_points), dim=-1).values
    scan_tail = torch.topk(evidence[:, 2].square(), int(tail_points), dim=-1).values
    null = 0.5 * clean_tail.mean() + 0.5 * scan_tail.mean()
    return pair + null, {
        "pair": pair,
        "null": null,
        "weighted_margin": (difference * weight).sum() / weight.sum().clamp_min(epsilon),
    }


def normal_tail_exceedance(
    evidence: Tensor,
    q95: Tensor | float,
    q99: Tensor | float,
    *,
    epsilon: float = 1.0e-8,
) -> Tensor:
    q95_value = torch.as_tensor(q95, device=evidence.device, dtype=evidence.dtype)
    q99_value = torch.as_tensor(q99, device=evidence.device, dtype=evidence.dtype)
    scale = (q99_value - q95_value).clamp_min(epsilon)
    return torch.relu((evidence - q99_value) / scale)


def topk_mean_evidence(evidence: Tensor, points: int) -> Tensor:
    """Pool an evidence map at an explicit synthetic-support scale."""

    if evidence.ndim < 1 or not 1 <= int(points) <= int(evidence.shape[-1]):
        raise ValueError("top-k evidence points must fit the last dimension")
    return torch.topk(evidence, int(points), dim=-1).values.mean(dim=-1)


__all__ = [
    "AnomalyEvidenceConfig",
    "all_leave_one_reference_out_statistics",
    "FrozenFeatureEvidenceHead",
    "IndependentAnomalyEvidenceBranch",
    "leave_one_reference_out_statistics",
    "normal_tail_exceedance",
    "paired_anomaly_evidence_loss",
    "paired_anomaly_evidence_tail_null_loss",
    "posterior_mean_feature",
    "remove_fixed_displacement_statistics",
    "rich_leave_one_reference_out_feature",
    "raw_reference_distance_feature",
    "rich_frozen_feature",
    "topk_mean_evidence",
]
