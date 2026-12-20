"""Fixed no-training Object aggregation panel for calibrated LCO responses."""

from __future__ import annotations

import torch

from .e3_lco_spatial_conditional_tail import (
    spatial_object_score,
    spatial_point_map,
    zero_anchored_spatial_point_map,
)


RAW_CANDIDATE = "independent"
POINT_CANDIDATE = "k16_twohop_mean_z"
OBJECT_CANDIDATE = "k8_q0p75_z"

POOLING_NAMES = (
    "raw_mean",
    "raw_max",
    "raw_top1pct_mean",
    "point_k16_mean",
    "point_k16_max",
    "point_k16_top1pct_mean",
    "object_k8_mean",
    "object_k8_max",
    "object_k8_top1pct_mean",
    "spatial_v2",
)


def _sum_component_maps(
    components: tuple[torch.Tensor, ...],
    local_index: torch.Tensor,
    candidate: str,
) -> torch.Tensor:
    if not components:
        raise ValueError("Object pooling panel requires at least one score component")
    mapped = [spatial_point_map(value, local_index, candidate) for value in components]
    return torch.stack(mapped, dim=0).sum(dim=0)


def object_pooling_panel(
    *components: torch.Tensor,
    local_index: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Pool fixed raw/K16/K8 maps without changing their calibrated responses."""

    values = tuple(torch.as_tensor(value) for value in components)
    raw = _sum_component_maps(values, local_index, RAW_CANDIDATE)
    point = _sum_component_maps(values, local_index, POINT_CANDIDATE)
    object_map = _sum_component_maps(values, local_index, OBJECT_CANDIDATE)
    return {
        "raw_mean": raw.mean(dim=-1),
        "raw_max": spatial_object_score(raw, "max"),
        "raw_top1pct_mean": spatial_object_score(raw, "top1pct_mean"),
        "point_k16_mean": point.mean(dim=-1),
        "point_k16_max": spatial_object_score(point, "max"),
        "point_k16_top1pct_mean": spatial_object_score(point, "top1pct_mean"),
        "object_k8_mean": object_map.mean(dim=-1),
        "object_k8_max": spatial_object_score(object_map, "max"),
        "object_k8_top1pct_mean": spatial_object_score(object_map, "top1pct_mean"),
        "spatial_v2": spatial_object_score(object_map, "top0p1pct_median"),
    }


def object_pooling_panel_with_evidence(
    normal_component: torch.Tensor,
    evidence: torch.Tensor,
    *,
    local_index: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Pool a normal logit plus one zero-anchored non-negative evidence map."""

    normal = torch.as_tensor(normal_component)
    tail = torch.as_tensor(evidence)

    def fused(candidate: str) -> torch.Tensor:
        return spatial_point_map(normal, local_index, candidate) + (
            zero_anchored_spatial_point_map(tail, local_index, candidate)
        )

    raw = fused(RAW_CANDIDATE)
    point = fused(POINT_CANDIDATE)
    object_map = fused(OBJECT_CANDIDATE)
    return {
        "raw_mean": raw.mean(dim=-1),
        "raw_max": spatial_object_score(raw, "max"),
        "raw_top1pct_mean": spatial_object_score(raw, "top1pct_mean"),
        "point_k16_mean": point.mean(dim=-1),
        "point_k16_max": spatial_object_score(point, "max"),
        "point_k16_top1pct_mean": spatial_object_score(point, "top1pct_mean"),
        "object_k8_mean": object_map.mean(dim=-1),
        "object_k8_max": spatial_object_score(object_map, "max"),
        "object_k8_top1pct_mean": spatial_object_score(object_map, "top1pct_mean"),
        "spatial_v2": spatial_object_score(object_map, "top0p1pct_median"),
    }
