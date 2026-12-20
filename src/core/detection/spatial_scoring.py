"""Differentiable spatial scoring for LCO conditional-tail detectors.

The module contains no dataset access and no class-specific state.  It turns a
per-point calibrated conditional-tail statistic into neighbourhood-consistent
point maps and fixed object-level cluster statistics.  The cached local graph
is treated as immutable input; target coordinates and anomaly labels are never
fed into the covariance predictor.
"""

from __future__ import annotations

import re

import torch
from torch.nn import functional as F

_MEAN_RE = re.compile(r"^k(?P<k>\d+)_mean_z$")
_MEAN_POINT_RE = re.compile(r"^k(?P<k>\d+)_mean_point$")
_GEOMETRIC_RE = re.compile(r"^k(?P<k>\d+)_geometric$")
_TWOHOP_RE = re.compile(r"^k(?P<k>\d+)_twohop_mean_z$")
_SELF_MEAN_RE = re.compile(r"^k(?P<k>\d+)_self(?P<weight>0(?:\.\d+)?|1(?:\.0+)?)_mean_z$")
_QUANTILE_RE = re.compile(r"^k(?P<k>\d+)_q(?P<q>\d+p\d+)_z$")
_TOP_MEAN_RE = re.compile(r"^top(?P<pct>\d+(?:p\d+)?)pct_mean$")
_TOP_MEDIAN_RE = re.compile(r"^top(?P<pct>\d+(?:p\d+)?)pct_median$")
_LOG_TOP_MEAN_RE = re.compile(r"^log1p_top(?P<pct>\d+(?:p\d+)?)pct_mean$")


def _flatten_graph_inputs(
    values: torch.Tensor,
    local_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    source = torch.as_tensor(values)
    index = torch.as_tensor(local_index, device=source.device, dtype=torch.long)
    if source.ndim < 1 or index.ndim != source.ndim + 1:
        raise ValueError("spatial score expects values [..., N] and graph [..., N, K]")
    if tuple(index.shape[:-2]) != tuple(source.shape[:-1]):
        raise ValueError("spatial score leading dimensions do not match")
    points = int(source.shape[-1])
    if int(index.shape[-2]) != points or int(index.shape[-1]) < 1:
        raise ValueError("spatial score graph shape mismatch")
    if int(index.min()) < 0 or int(index.max()) >= points:
        raise ValueError("spatial score graph index outside carrier")
    leading = tuple(int(value) for value in source.shape[:-1])
    return source.reshape(-1, points), index.reshape(-1, points, index.shape[-1]), leading


def gather_local_values(
    values: torch.Tensor,
    local_index: torch.Tensor,
    *,
    neighbours: int | None = None,
) -> torch.Tensor:
    """Gather the first ``neighbours`` cached local values for every point."""

    flat, index, leading = _flatten_graph_inputs(values, local_index)
    count = int(index.shape[-1]) if neighbours is None else int(neighbours)
    if not 1 <= count <= int(index.shape[-1]):
        raise ValueError("invalid spatial neighbour count")
    index = index[..., :count]
    batch = torch.arange(flat.shape[0], device=flat.device)[:, None, None]
    gathered = flat[batch, index]
    return gathered.reshape(*leading, flat.shape[-1], count)


def local_mean(
    values: torch.Tensor,
    local_index: torch.Tensor,
    *,
    neighbours: int,
) -> torch.Tensor:
    return gather_local_values(values, local_index, neighbours=neighbours).mean(dim=-1)


def local_quantile(
    values: torch.Tensor,
    local_index: torch.Tensor,
    *,
    neighbours: int,
    quantile: float,
) -> torch.Tensor:
    q = float(quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError("spatial quantile must be in [0, 1]")
    gathered = gather_local_values(values, local_index, neighbours=neighbours)
    return torch.quantile(gathered.float(), q, dim=-1).to(dtype=gathered.dtype)


def _percent_to_fraction(token: str) -> float:
    value = float(token.replace("p", ".")) / 100.0
    if not 0.0 < value <= 1.0:
        raise ValueError("object pool percentage must be in (0, 100]")
    return value


def spatial_point_map(
    calibrated_z: torch.Tensor,
    local_index: torch.Tensor,
    candidate: str,
) -> torch.Tensor:
    """Build one fixed spatial point map from calibrated tail ``z``.

    Candidate names intentionally match the frozen upper-bound panel, making
    the selected rule serialisable without executable configuration objects.
    """

    name = str(candidate)
    z = torch.as_tensor(calibrated_z)
    independent = F.softplus(z)
    if name == "k8_k16_mean_geometric":
        left = F.softplus(local_mean(z, local_index, neighbours=8))
        right = F.softplus(local_mean(z, local_index, neighbours=16))
        return torch.sqrt(left.clamp_min(0.0) * right.clamp_min(0.0))
    match = _MEAN_POINT_RE.fullmatch(name)
    if match:
        return local_mean(independent, local_index, neighbours=int(match.group("k")))
    match = _GEOMETRIC_RE.fullmatch(name)
    if match:
        neighbour = local_mean(independent, local_index, neighbours=int(match.group("k")))
        return torch.sqrt(independent.clamp_min(0.0) * neighbour.clamp_min(0.0))
    try:
        return F.softplus(spatial_point_latent(z, local_index, name))
    except ValueError as error:
        raise ValueError(f"unsupported spatial point candidate: {candidate}") from error


def zero_anchored_spatial_point_map(
    nonnegative_evidence: torch.Tensor,
    local_index: torch.Tensor,
    candidate: str,
) -> torch.Tensor:
    """Spatially map tail evidence while preserving an exact zero response.

    ``spatial_point_map`` is defined for calibrated logits and therefore maps a
    zero input to ``softplus(0)``.  One-sided evidence has already been
    thresholded and must instead contribute exactly zero below its normal tail.
    Subtracting the map's zero-input response preserves the spatial rule without
    adding a common ``log(2)`` floor to every query.
    """

    evidence = torch.as_tensor(nonnegative_evidence)
    if bool((evidence < 0.0).any()):
        raise ValueError("zero-anchored evidence must be non-negative")
    mapped = spatial_point_map(evidence, local_index, candidate)
    baseline = spatial_point_map(torch.zeros_like(evidence), local_index, candidate)
    return (mapped - baseline).clamp_min(0.0)


def spatial_point_latent(
    calibrated_z: torch.Tensor,
    local_index: torch.Tensor,
    candidate: str,
) -> torch.Tensor:
    """Return the pre-softplus latent for a calibrated-z spatial candidate."""

    z = torch.as_tensor(calibrated_z)
    name = str(candidate)
    if name == "independent":
        return z
    match = _MEAN_RE.fullmatch(name)
    if match:
        return local_mean(z, local_index, neighbours=int(match.group("k")))
    match = _TWOHOP_RE.fullmatch(name)
    if match:
        neighbours = int(match.group("k"))
        first = local_mean(z, local_index, neighbours=neighbours)
        return local_mean(first, local_index, neighbours=neighbours)
    match = _SELF_MEAN_RE.fullmatch(name)
    if match:
        neighbours = int(match.group("k"))
        weight = float(match.group("weight"))
        neighbour = local_mean(z, local_index, neighbours=neighbours)
        return weight * z + (1.0 - weight) * neighbour
    match = _QUANTILE_RE.fullmatch(name)
    if match:
        quantile = float(match.group("q").replace("p", "."))
        return local_quantile(
            z,
            local_index,
            neighbours=int(match.group("k")),
            quantile=quantile,
        )
    raise ValueError(f"unsupported spatial point latent: {candidate}")


def top_fraction_mean(values: torch.Tensor, fraction: float) -> torch.Tensor:
    source = torch.as_tensor(values)
    if source.ndim < 1:
        raise ValueError("object pooling requires a point dimension")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("top fraction must be in (0, 1]")
    count = max(1, int(round(int(source.shape[-1]) * float(fraction))))
    return torch.topk(source, k=count, dim=-1, largest=True, sorted=False).values.mean(dim=-1)


def top_fraction_median(values: torch.Tensor, fraction: float) -> torch.Tensor:
    source = torch.as_tensor(values)
    if source.ndim < 1:
        raise ValueError("object pooling requires a point dimension")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError("top fraction must be in (0, 1]")
    count = max(1, int(round(int(source.shape[-1]) * float(fraction))))
    top = torch.topk(source, k=count, dim=-1, largest=True, sorted=False).values
    return top.median(dim=-1).values


def spatial_object_score(point_score: torch.Tensor, pooling: str) -> torch.Tensor:
    """Apply one class-agnostic fixed cluster/object pooling rule."""

    source = torch.as_tensor(point_score)
    name = str(pooling)
    if name == "max":
        return source.amax(dim=-1)
    match = _TOP_MEAN_RE.fullmatch(name)
    if match:
        return top_fraction_mean(source, _percent_to_fraction(match.group("pct")))
    match = _TOP_MEDIAN_RE.fullmatch(name)
    if match:
        return top_fraction_median(source, _percent_to_fraction(match.group("pct")))
    match = _LOG_TOP_MEAN_RE.fullmatch(name)
    if match:
        return top_fraction_mean(
            torch.log1p(source.clamp_min(0.0)),
            _percent_to_fraction(match.group("pct")),
        )
    raise ValueError(f"unsupported spatial object pooling: {pooling}")


def spatial_label_masks(
    labels: torch.Tensor,
    local_index: torch.Tensor,
    *,
    neighbours: int,
) -> dict[str, torch.Tensor]:
    """Return changed centres, clean far points and the local support fraction.

    A negative point is considered *far* only when its selected neighbourhood
    contains no exact positive.  This prevents a spatially smoothed detector
    from being penalised for the legitimate halo around a changed patch.
    """

    source = torch.as_tensor(labels, dtype=torch.bool)
    local = gather_local_values(source.float(), local_index, neighbours=neighbours).mean(dim=-1)
    changed = source
    far = (~source) & (local == 0.0)
    return {
        "changed": changed,
        "far": far,
        "support_fraction": local,
    }


def spatial_candidate_label_masks(
    labels: torch.Tensor,
    local_index: torch.Tensor,
    candidate: str,
) -> dict[str, torch.Tensor]:
    """Return halo-safe masks matching one selected point-map receptive field."""

    source = torch.as_tensor(labels, dtype=torch.bool)
    name = str(candidate)
    if name == "independent":
        support = source.float()
    elif name == "k8_k16_mean_geometric":
        support = local_mean(source.float(), local_index, neighbours=16)
    else:
        match = _TWOHOP_RE.fullmatch(name)
        if match:
            neighbours = int(match.group("k"))
            first = local_mean(source.float(), local_index, neighbours=neighbours)
            support = local_mean(first, local_index, neighbours=neighbours)
        else:
            one_hop = (
                _MEAN_RE.fullmatch(name)
                or _MEAN_POINT_RE.fullmatch(name)
                or _GEOMETRIC_RE.fullmatch(name)
                or _SELF_MEAN_RE.fullmatch(name)
                or _QUANTILE_RE.fullmatch(name)
            )
            if one_hop is None:
                raise ValueError(f"unsupported spatial label candidate: {candidate}")
            support = local_mean(
                source.float(),
                local_index,
                neighbours=int(one_hop.group("k")),
            )
    changed = source
    far = (~source) & (support == 0.0)
    return {
        "changed": changed,
        "far": far,
        "support_fraction": support,
    }
