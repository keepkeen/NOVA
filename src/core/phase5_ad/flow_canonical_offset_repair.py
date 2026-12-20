# ruff: noqa: UP045
"""Raw-XYZ spatial counterfactual offset repair for flow-synthesized anomalies.

The detector consumes only normalized point coordinates from one observed query
patch and four aligned normal-reference patches. Local geometry is learned by
Point-Transformer blocks; no hand-built normals, curvature, residual channels,
or category identifiers are model inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

QUERY_ROLES = ("anomaly", "exact_clean", "normal")
REFERENCE_COUNT = 4


@dataclass(frozen=True)
class FCORModelConfig:
    width: int = 96
    depth: int = 4
    neighbours: int = 16
    heads: int = 4
    dropout: float = 0.05
    max_offset: float = 0.35

    def __post_init__(self) -> None:
        if self.width <= 0 or self.width % self.heads != 0:
            raise ValueError("FCOR width must be positive and divisible by heads")
        if self.depth <= 0 or self.neighbours <= 0:
            raise ValueError("FCOR depth and neighbours must be positive")
        if not 0.0 <= self.dropout < 1.0 or self.max_offset <= 0.0:
            raise ValueError("invalid FCOR dropout/max_offset")

    def as_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "depth": self.depth,
            "neighbours": self.neighbours,
            "heads": self.heads,
            "dropout": self.dropout,
            "max_offset": self.max_offset,
        }

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> FCORModelConfig:
        return cls(
            width=int(row.get("width", 96)),
            depth=int(row.get("depth", 4)),
            neighbours=int(row.get("neighbours", 16)),
            heads=int(row.get("heads", 4)),
            dropout=float(row.get("dropout", 0.05)),
            max_offset=float(row.get("max_offset", 0.35)),
        )


@dataclass(frozen=True)
class FCORLossConfig:
    canonical_weight: float = 1.0
    residual_weight: float = 0.35
    cycle_weight: float = 0.75
    direction_weight: float = 0.15
    zero_weight: float = 0.60
    tail_weight: float = 0.50
    pair_weight: float = 0.75
    far_weight: float = 0.20
    object_fraction: float = 0.01
    object_margin: float = 0.025
    smooth_l1_beta: float = 0.02

    def __post_init__(self) -> None:
        for name in (
            "canonical_weight",
            "residual_weight",
            "cycle_weight",
            "direction_weight",
            "zero_weight",
            "tail_weight",
            "pair_weight",
            "far_weight",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 < self.object_fraction <= 1.0:
            raise ValueError("object_fraction must be in (0, 1]")
        if self.object_margin < 0.0 or self.smooth_l1_beta <= 0.0:
            raise ValueError("invalid FCOR margin/beta")

    def as_dict(self) -> dict[str, Any]:
        return {name: float(getattr(self, name)) for name in self.__dataclass_fields__}

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> FCORLossConfig:
        return cls(
            **{
                name: float(row.get(name, field.default))
                for name, field in cls.__dataclass_fields__.items()
            }
        )


def top_fraction_mean(values: torch.Tensor, fraction: float) -> torch.Tensor:
    if values.ndim < 1 or values.shape[-1] <= 0:
        raise ValueError("top_fraction_mean requires a non-empty point dimension")
    k = max(1, int(round(int(values.shape[-1]) * float(fraction))))
    return torch.topk(values, k=k, dim=-1, largest=True, sorted=False).values.mean(dim=-1)


def batched_knn_indices(points: torch.Tensor, neighbours: int) -> torch.Tensor:
    """Deterministic Euclidean KNN from raw coordinates only."""
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"expected BxNx3 points, got {tuple(points.shape)}")
    n = int(points.shape[1])
    if n <= 0:
        raise ValueError("point patch is empty")
    k = min(max(int(neighbours), 1), n)
    with torch.no_grad():
        distance = torch.cdist(points.float(), points.float())
        return torch.topk(distance, k=k, dim=-1, largest=False, sorted=True).indices


def gather_neighbours(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or index.ndim != 3 or values.shape[:2] != index.shape[:2]:
        raise ValueError("invalid neighbour gather tensors")
    batch = torch.arange(values.shape[0], device=values.device)[:, None, None]
    return values[batch, index]


class LocalPointTransformerBlock(nn.Module):
    """Extension-free local Point Transformer with learned relative positions."""

    def __init__(self, channels: int, heads: int, dropout: float) -> None:
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.head_dim = channels // heads
        self.norm1 = nn.LayerNorm(channels)
        self.q = nn.Linear(channels, channels, bias=False)
        self.k = nn.Linear(channels, channels, bias=False)
        self.v = nn.Linear(channels, channels, bias=False)
        self.position = nn.Sequential(
            nn.Linear(3, channels), nn.GELU(), nn.Linear(channels, channels)
        )
        self.attention = nn.Sequential(
            nn.Linear(self.head_dim, self.head_dim),
            nn.GELU(),
            nn.Linear(self.head_dim, 1, bias=False),
        )
        self.projection = nn.Sequential(nn.Linear(channels, channels), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        points: torch.Tensor,
        features: torch.Tensor,
        neighbour_index: torch.Tensor,
    ) -> torch.Tensor:
        x = self.norm1(features)
        neighbour_x = gather_neighbours(x, neighbour_index)
        neighbour_points = gather_neighbours(points, neighbour_index)
        relative = points[:, :, None, :] - neighbour_points
        shape = (
            points.shape[0],
            points.shape[1],
            neighbour_index.shape[2],
            self.heads,
            self.head_dim,
        )
        position = self.position(relative).reshape(shape)
        query = self.q(x).reshape(points.shape[0], points.shape[1], self.heads, self.head_dim)
        key = self.k(neighbour_x).reshape(shape)
        value = self.v(neighbour_x).reshape(shape)
        logits = self.attention(query[:, :, None, :, :] - key + position).squeeze(-1)
        weights = torch.softmax(logits, dim=2)
        mixed = torch.sum(weights[..., None] * (value + position), dim=2)
        mixed = mixed.reshape(points.shape[0], points.shape[1], self.channels)
        features = features + self.projection(mixed)
        return features + self.ffn(self.norm2(features))


class RawXYZSpatialEncoder(nn.Module):
    """Learn local shape directly from XYZ; no derived feature channels."""

    def __init__(self, config: FCORModelConfig) -> None:
        super().__init__()
        self.config = config
        width = config.width
        self.embedding = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.LayerNorm(width))
        self.blocks = nn.ModuleList(
            [
                LocalPointTransformerBlock(width, config.heads, config.dropout)
                for _ in range(config.depth)
            ]
        )
        self.global_projection = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.LayerNorm(width)
        )

    def forward(
        self,
        points: torch.Tensor,
        neighbour_index: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if points.ndim != 3 or points.shape[-1] != 3:
            raise ValueError(f"expected BxNx3 raw XYZ, got {tuple(points.shape)}")
        index = (
            batched_knn_indices(points, self.config.neighbours)
            if neighbour_index is None
            else torch.as_tensor(neighbour_index, device=points.device, dtype=torch.long)
        )
        if index.ndim != 3 or index.shape[:2] != points.shape[:2]:
            raise ValueError("precomputed neighbour index must be BxNxK")
        features = self.embedding(points)
        for block in self.blocks:
            features = block(points, features, index)
        global_token = self.global_projection(
            torch.cat([features.mean(dim=1), features.amax(dim=1)], dim=-1)
        )
        return features, global_token


class FlowCanonicalOffsetRepair(nn.Module):
    """Reference-conditioned raw-spatial inverse repair predictor."""

    def __init__(self, config: Optional[FCORModelConfig] = None) -> None:
        super().__init__()
        self.config = config or FCORModelConfig()
        width = self.config.width
        self.encoder = RawXYZSpatialEncoder(self.config)
        self.query_position = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.reference_attention = nn.MultiheadAttention(
            width, self.config.heads, dropout=self.config.dropout, batch_first=True
        )
        self.fusion = nn.Sequential(
            nn.Linear(width * 3, width * 2),
            nn.GELU(),
            nn.LayerNorm(width * 2),
            nn.Dropout(self.config.dropout),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.LayerNorm(width),
        )
        self.canonical_head = nn.Linear(width, 3)
        self.residual_head = nn.Linear(width, 3)
        for head in (self.canonical_head, self.residual_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        query_roles: torch.Tensor,
        references: torch.Tensor,
        *,
        reference_valid: Optional[torch.Tensor] = None,
        set_neighbour_index: Optional[torch.Tensor] = None,
        reference_match_index: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if query_roles.ndim != 4 or query_roles.shape[-1] != 3:
            raise ValueError("query_roles must be BxQxNx3")
        if (
            references.ndim != 4
            or references.shape[1] != REFERENCE_COUNT
            or references.shape[-1] != 3
        ):
            raise ValueError("references must be Bx4xNx3")
        batch, roles, points, _ = query_roles.shape
        if references.shape[0] != batch or references.shape[2] != points or roles <= 0:
            raise ValueError("query/reference patch shapes must align")
        sets = torch.cat([query_roles, references], dim=1)
        flat_sets = sets.reshape(batch * (roles + REFERENCE_COUNT), points, 3)
        flat_neighbour = None
        if set_neighbour_index is not None:
            set_neighbour_index = torch.as_tensor(
                set_neighbour_index, device=query_roles.device, dtype=torch.long
            )
            expected = (batch, roles + REFERENCE_COUNT, points)
            if set_neighbour_index.ndim != 4 or tuple(set_neighbour_index.shape[:3]) != expected:
                raise ValueError("set_neighbour_index must be Bx(Q+4)xNxK")
            flat_neighbour = set_neighbour_index.reshape(
                batch * (roles + REFERENCE_COUNT), points, -1
            )
        point_features, _ = self.encoder(flat_sets, flat_neighbour)
        point_features = point_features.reshape(batch, roles + REFERENCE_COUNT, points, -1)
        query_features = point_features[:, :roles]
        reference_features = point_features[:, roles:]

        if reference_valid is None:
            reference_valid = torch.ones(
                (batch, roles, REFERENCE_COUNT),
                device=query_roles.device,
                dtype=torch.bool,
            )
        else:
            reference_valid = torch.as_tensor(
                reference_valid, device=query_roles.device, dtype=torch.bool
            )
            if tuple(reference_valid.shape) == (batch, REFERENCE_COUNT):
                reference_valid = reference_valid[:, None, :].expand(-1, roles, -1)
            if tuple(reference_valid.shape) != (batch, roles, REFERENCE_COUNT):
                raise ValueError("reference_valid must be Bx4 or BxQx4")
        if bool((~reference_valid).all(dim=2).any()):
            raise ValueError("every query role must retain at least one reference")

        if reference_match_index is None:
            matches = []
            with torch.no_grad():
                for role in range(roles):
                    role_matches = []
                    for reference in range(REFERENCE_COUNT):
                        distance = torch.cdist(
                            query_roles[:, role].float(), references[:, reference].float()
                        )
                        role_matches.append(torch.argmin(distance, dim=-1))
                    matches.append(torch.stack(role_matches, dim=1))
            reference_match_index = torch.stack(matches, dim=1)
        else:
            reference_match_index = torch.as_tensor(
                reference_match_index, device=query_roles.device, dtype=torch.long
            )
        if tuple(reference_match_index.shape) != (batch, roles, REFERENCE_COUNT, points):
            raise ValueError("reference_match_index must be BxQx4xN")
        if int(reference_match_index.min()) < 0 or int(reference_match_index.max()) >= points:
            raise ValueError("reference match index is out of range")

        batch_index = torch.arange(batch, device=query_roles.device)[:, None, None, None]
        reference_index = torch.arange(REFERENCE_COUNT, device=query_roles.device)[
            None, None, :, None
        ]
        matched_reference = reference_features[batch_index, reference_index, reference_match_index]
        # Advanced indexing returns BxQx4xNxC; reorder to one four-token set per point.
        matched_reference = matched_reference.permute(0, 1, 3, 2, 4).contiguous()
        query_token = query_features + self.query_position(query_roles)
        query_flat = query_token.reshape(batch * roles * points, 1, -1)
        reference_flat = matched_reference.reshape(batch * roles * points, REFERENCE_COUNT, -1)
        key_padding = (
            (~reference_valid)[:, :, None, :]
            .expand(-1, -1, points, -1)
            .reshape(batch * roles * points, REFERENCE_COUNT)
        )
        context, _ = self.reference_attention(
            query_flat,
            reference_flat,
            reference_flat,
            key_padding_mask=key_padding,
            need_weights=False,
        )
        context = context.reshape(batch, roles, points, -1)
        fused = self.fusion(torch.cat([query_features, context, query_features - context], dim=-1))
        bound = self.config.max_offset
        canonical = bound * torch.tanh(self.canonical_head(fused))
        residual = bound * torch.tanh(self.residual_head(fused))
        total = canonical + residual
        return {
            "canonical_offset": canonical,
            "residual_offset": residual,
            "total_offset": total,
            "point_score": torch.linalg.vector_norm(total, dim=-1),
            "query_features": query_features,
            "matched_reference_features": matched_reference,
        }


def _weighted_vector_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    loss = F.smooth_l1_loss(prediction, target, beta=beta, reduction="none")
    return (loss * weights[..., None]).sum() / (weights.sum().clamp_min(1.0e-8) * 3.0)


def fcor_loss(
    output: Mapping[str, torch.Tensor],
    *,
    canonical_target: torch.Tensor,
    residual_target: torch.Tensor,
    point_weight: torch.Tensor,
    core_mask: torch.Tensor,
    config: Optional[FCORLossConfig] = None,
    use_positive_supervision: bool = True,
    use_residual_supervision: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact-pair repair loss for anomaly/clean/normal query roles."""
    cfg = config or FCORLossConfig()
    canonical = output["canonical_offset"]
    residual = output["residual_offset"]
    total_offset = output["total_offset"]
    point_score = output["point_score"]
    if canonical.ndim != 4 or canonical.shape[1] != len(QUERY_ROLES):
        raise ValueError("FCOR output must contain anomaly/clean/normal roles")
    batch, _, points, _ = canonical.shape
    if tuple(canonical_target.shape) != (batch, points, 3):
        raise ValueError("FCOR canonical target shape mismatch")
    if tuple(residual_target.shape) != (batch, points, 3):
        raise ValueError("FCOR residual target shape mismatch")
    if tuple(point_weight.shape) != (batch, points) or tuple(core_mask.shape) != (batch, points):
        raise ValueError("FCOR weight/core shape mismatch")
    weight = point_weight.to(dtype=canonical.dtype).clamp_min(0.0)
    core = core_mask.bool()
    raw_target = canonical_target + residual_target
    zero = total_offset.sum() * 0.0
    if use_positive_supervision:
        canonical_loss = _weighted_vector_loss(
            canonical[:, 0], canonical_target, weight, cfg.smooth_l1_beta
        )
        residual_loss = (
            _weighted_vector_loss(residual[:, 0], residual_target, weight, cfg.smooth_l1_beta)
            if use_residual_supervision
            else zero
        )
        cycle_loss = _weighted_vector_loss(
            total_offset[:, 0], raw_target, weight, cfg.smooth_l1_beta
        )
        direction_loss = (
            (
                1.0
                - F.cosine_similarity(
                    total_offset[:, 0][core], raw_target[core], dim=-1, eps=1.0e-6
                )
            ).mean()
            if bool(core.any())
            else zero
        )
    else:
        canonical_loss = residual_loss = cycle_loss = direction_loss = zero
    zero_loss = total_offset[:, 1:].abs().mean()
    tail_loss = top_fraction_mean(point_score[:, 1:], cfg.object_fraction).mean()
    anomaly_object = top_fraction_mean(point_score[:, 0], cfg.object_fraction)
    negative_object = torch.maximum(
        top_fraction_mean(point_score[:, 1], cfg.object_fraction),
        top_fraction_mean(point_score[:, 2], cfg.object_fraction),
    )
    pair_loss = (
        F.relu(cfg.object_margin + negative_object - anomaly_object).mean()
        if use_positive_supervision
        else zero
    )
    far = weight <= 0.0
    far_loss = total_offset[:, 0][far].abs().mean() if bool(far.any()) else zero
    total = (
        cfg.canonical_weight * canonical_loss
        + cfg.residual_weight * residual_loss
        + cfg.cycle_weight * cycle_loss
        + cfg.direction_weight * direction_loss
        + cfg.zero_weight * zero_loss
        + cfg.tail_weight * tail_loss
        + cfg.pair_weight * pair_loss
        + cfg.far_weight * far_loss
    )
    components = {
        "total": total.detach(),
        "canonical": canonical_loss.detach(),
        "residual": residual_loss.detach(),
        "cycle": cycle_loss.detach(),
        "direction": direction_loss.detach(),
        "zero": zero_loss.detach(),
        "tail": tail_loss.detach(),
        "pair": pair_loss.detach(),
        "far": far_loss.detach(),
        "anomaly_object": anomaly_object.mean().detach(),
        "negative_object": negative_object.mean().detach(),
    }
    return total, components


def canonical_inverse_offset(
    anomaly_points: np.ndarray,
    clean_points: np.ndarray,
    clean_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split exact inverse offset into normal-canonical and residual parts."""
    anomaly = np.asarray(anomaly_points, dtype=np.float32).reshape(-1, 3)
    clean = np.asarray(clean_points, dtype=np.float32).reshape(-1, 3)
    normal = np.asarray(clean_normals, dtype=np.float32).reshape(-1, 3)
    if anomaly.shape != clean.shape or normal.shape != clean.shape:
        raise ValueError("canonical inverse-offset arrays must align")
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-8)
    raw = clean - anomaly
    magnitude = np.linalg.norm(raw, axis=1, keepdims=True)
    signed = np.sign(np.sum(raw * normal, axis=1, keepdims=True))
    signed[signed == 0.0] = 1.0
    canonical = signed * magnitude * normal
    residual = raw - canonical
    if not np.all(np.isfinite(canonical)) or not np.all(np.isfinite(residual)):
        raise RuntimeError("canonical inverse offset contains non-finite values")
    return canonical.astype(np.float32), residual.astype(np.float32)


@dataclass(frozen=True)
class ReferencePatchFrame:
    origin: np.ndarray
    axes: np.ndarray
    scale: float

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=np.float32).reshape(3)
        axes = np.asarray(self.axes, dtype=np.float32).reshape(3, 3)
        scale = float(self.scale)
        if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(axes)):
            raise ValueError("reference frame contains non-finite values")
        if scale <= 0.0 or not np.isfinite(scale):
            raise ValueError("reference frame scale must be finite and positive")
        gram = axes.T.astype(np.float64) @ axes.astype(np.float64)
        if float(np.max(np.abs(gram - np.eye(3)))) > 1.0e-4:
            raise ValueError("reference frame axes are not orthonormal")
        if float(np.linalg.det(axes.astype(np.float64))) < 0.999:
            raise ValueError("reference frame must be right-handed")

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        xyz = np.asarray(points, dtype=np.float32)
        output = ((xyz - np.asarray(self.origin)[None, :]) @ np.asarray(self.axes)) / self.scale
        if not np.all(np.isfinite(output)):
            raise RuntimeError("reference-frame transform produced non-finite values")
        return output.astype(np.float32)

    def transform_vectors(self, vectors: np.ndarray) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float32)
        output = (values @ np.asarray(self.axes)) / self.scale
        if not np.all(np.isfinite(output)):
            raise RuntimeError("reference-frame vector transform produced non-finite values")
        return output.astype(np.float32)


def _orient_axis(axis: np.ndarray) -> np.ndarray:
    value = np.asarray(axis, dtype=np.float64).reshape(3)
    index = int(np.argmax(np.abs(value)))
    if value[index] < 0.0:
        value *= -1.0
    return value


def build_reference_patch_frame(
    anchor: np.ndarray,
    reference_patches: np.ndarray,
    *,
    reference_object_center: np.ndarray,
) -> ReferencePatchFrame:
    """Build a deterministic common frame using normal-reference XYZ only."""
    origin = np.asarray(anchor, dtype=np.float32).reshape(3)
    refs = np.asarray(reference_patches, dtype=np.float32)
    if refs.ndim != 3 or refs.shape[0] != REFERENCE_COUNT or refs.shape[-1] != 3:
        raise ValueError("reference_patches must be 4xKx3")
    flat = refs.reshape(-1, 3).astype(np.float64)
    centered = flat - origin.astype(np.float64)[None, :]
    covariance = centered.T @ centered / max(int(centered.shape[0]), 1)
    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalue)[::-1]
    first = _orient_axis(eigenvector[:, order[0]])
    second = _orient_axis(eigenvector[:, order[1]])
    second = second - float(np.dot(first, second)) * first
    second /= max(float(np.linalg.norm(second)), 1.0e-12)
    third = np.cross(first, second)
    outward = origin.astype(np.float64) - np.asarray(
        reference_object_center, dtype=np.float64
    ).reshape(3)
    if float(np.dot(third, outward)) < 0.0:
        second *= -1.0
        third *= -1.0
    axes = np.stack([first, second, third], axis=1)
    if float(np.linalg.det(axes)) < 0.0:
        axes[:, 1] *= -1.0
        axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    distance = np.linalg.norm(centered, axis=1)
    scale = max(float(np.quantile(distance, 0.95)), 1.0e-6)
    return ReferencePatchFrame(origin=origin, axes=axes.astype(np.float32), scale=scale)


def deterministic_farthest_indices(points: np.ndarray, count: int) -> np.ndarray:
    """Deterministic FPS with a centroid-farthest first point."""
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    target = min(max(int(count), 1), int(xyz.shape[0]))
    if xyz.shape[0] <= 0:
        raise ValueError("cannot sample an empty point set")
    center = xyz.mean(axis=0, dtype=np.float64)
    first = int(np.argmax(np.linalg.norm(xyz - center[None, :], axis=1)))
    selected = np.empty((target,), dtype=np.int64)
    selected[0] = first
    minimum = np.sum((xyz - xyz[first]) ** 2, axis=1)
    for index in range(1, target):
        selected[index] = int(np.argmax(minimum))
        distance = np.sum((xyz - xyz[selected[index]]) ** 2, axis=1)
        minimum = np.minimum(minimum, distance)
    return selected


def deterministic_active_anchors(
    points: np.ndarray,
    active_mask: np.ndarray,
    count: int,
) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    active = np.flatnonzero(np.asarray(active_mask, dtype=bool).reshape(-1))
    if active.size <= 0:
        raise ValueError("positive patch record has no active points")
    local = deterministic_farthest_indices(xyz[active], count)
    return active[local]
