"""Non-collapsing E(3) conditional reference-mixture normality field.

This module is the independently preregistered successor to QCNF v1.  It keeps
equivariant vector state alive through every hierarchy level, treats the four
normal references as alternative mixture components, predicts a per-point
normal displacement distribution from geometry context, and scores a fixed
raw-XYZ observation by conditional regret against one frozen all-class
baseline.  There is deliberately no learned energy head.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _gather_scalar(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``BxNxC`` values with arbitrary batched index tails."""

    if values.ndim != 3 or indices.ndim < 2:
        raise ValueError("scalar gather expects BxNxC values and batched indices")
    if int(values.shape[0]) != int(indices.shape[0]):
        raise ValueError("scalar gather batch mismatch")
    shape = [int(values.shape[0])] + [1] * (indices.ndim - 1)
    batch = torch.arange(values.shape[0], device=values.device).reshape(shape)
    return values[batch.expand_as(indices), indices]


def _gather_vector(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather ``BxNxVx3`` equivariant states with arbitrary index tails."""

    if values.ndim != 4 or int(values.shape[-1]) != 3 or indices.ndim < 2:
        raise ValueError("vector gather expects BxNxVx3 values and batched indices")
    if int(values.shape[0]) != int(indices.shape[0]):
        raise ValueError("vector gather batch mismatch")
    shape = [int(values.shape[0])] + [1] * (indices.ndim - 1)
    batch = torch.arange(values.shape[0], device=values.device).reshape(shape)
    return values[batch.expand_as(indices), indices]


def _inverse_distance_weights(distance2: torch.Tensor) -> torch.Tensor:
    exact = distance2 <= 1.0e-12
    exact_count = exact.sum(dim=-1, keepdim=True)
    inverse = torch.reciprocal(distance2.clamp_min(1.0e-12))
    inverse = inverse / inverse.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    exact_weight = exact.to(distance2.dtype) / exact_count.clamp_min(1).to(distance2.dtype)
    return torch.where(exact_count > 0, exact_weight, inverse)


def _top_fraction_mean(values: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    if values.ndim < 1 or int(values.shape[-1]) <= 0:
        raise ValueError("top-fraction mean needs a non-empty point axis")
    count = max(1, int(round(int(values.shape[-1]) * float(fraction))))
    return torch.topk(values, k=count, dim=-1, largest=True, sorted=False).values.mean(dim=-1)


class VectorChannelLinear(nn.Module):
    """Bias-free channel mixing for equivariant vectors."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(output_channels), int(input_channels)))
        nn.init.orthogonal_(self.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim < 3 or int(value.shape[-1]) != 3:
            raise ValueError("vector linear expects ...xVx3")
        return torch.einsum("...vc,ov->...oc", value, self.weight)


class VectorGlobalRMSNorm(nn.Module):
    """Equivariant vector normalisation without directional bias."""

    def __init__(self, channels: int, epsilon: float = 1.0e-6) -> None:
        super().__init__()
        self.epsilon = float(epsilon)
        self.log_gain = nn.Parameter(torch.zeros(int(channels)))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 4 or int(value.shape[-1]) != 3:
            raise ValueError("vector norm expects BxNxVx3")
        rms = value.square().mean(dim=(1, 2, 3), keepdim=True).add(self.epsilon).sqrt()
        gain = F.softplus(self.log_gain).reshape(1, 1, -1, 1)
        return value / rms * gain


class ScalarVectorEdgeBlock(nn.Module):
    """Invariant scalar update plus retained equivariant vector update."""

    def __init__(
        self,
        scalar_dim: int,
        vector_dim: int,
        radial_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        scalar = int(scalar_dim)
        vector = int(vector_dim)
        radial = int(radial_dim)
        self.vector_dim = vector
        invariant_size = scalar * 2 + vector * 5 + radial
        self.radial = nn.Sequential(
            nn.Linear(1, radial),
            nn.SiLU(),
            nn.Linear(radial, radial),
            nn.SiLU(),
        )
        self.message = nn.Sequential(
            nn.Linear(invariant_size, scalar * 2),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(scalar * 2, scalar),
            nn.SiLU(),
        )
        self.scalar_update = nn.Sequential(
            nn.Linear(scalar * 2, scalar * 2),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(scalar * 2, scalar),
        )
        self.vector_gate = nn.Linear(scalar, vector * 3)
        self.vector_mix = VectorChannelLinear(vector, vector)
        self.scalar_norm = nn.LayerNorm(scalar)
        self.vector_norm = VectorGlobalRMSNorm(vector)

    def forward(
        self,
        query_scalar: torch.Tensor,
        query_vector: torch.Tensor,
        support_scalar: torch.Tensor,
        support_vector: torch.Tensor,
        indices: torch.Tensor,
        query_xyz: torch.Tensor,
        support_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index = torch.as_tensor(indices, device=query_xyz.device, dtype=torch.long)
        neighbour_scalar = _gather_scalar(support_scalar, index)
        neighbour_vector = _gather_vector(support_vector, index)
        neighbour_xyz = _gather_scalar(support_xyz, index)
        edge = neighbour_xyz - query_xyz[:, :, None]
        distance2 = edge.square().sum(dim=-1)
        unit = edge / distance2.clamp_min(1.0e-12).sqrt()[..., None]

        query_scalar_edge = query_scalar[:, :, None].expand_as(neighbour_scalar)
        query_vector_edge = query_vector[:, :, None].expand_as(neighbour_vector)
        vector_features = torch.cat(
            [
                torch.linalg.vector_norm(query_vector_edge, dim=-1),
                torch.linalg.vector_norm(neighbour_vector, dim=-1),
                (query_vector_edge * neighbour_vector).sum(dim=-1),
                torch.einsum("bnkvc,bnkc->bnkv", query_vector_edge, unit),
                torch.einsum("bnkvc,bnkc->bnkv", neighbour_vector, unit),
            ],
            dim=-1,
        )
        message = self.message(
            torch.cat(
                [
                    query_scalar_edge,
                    neighbour_scalar,
                    vector_features,
                    self.radial(torch.log1p(distance2)[..., None]),
                ],
                dim=-1,
            )
        )
        aggregate = message.mean(dim=2)
        updated_scalar = self.scalar_norm(
            query_scalar + self.scalar_update(torch.cat([query_scalar, aggregate], dim=-1))
        )

        gates = self.vector_gate(message).reshape(*message.shape[:-1], self.vector_dim, 3)
        mixed_neighbour = self.vector_mix(neighbour_vector)
        vector_message = (
            torch.tanh(gates[..., 0])[..., None] * mixed_neighbour
            + torch.tanh(gates[..., 1])[..., None] * query_vector_edge
            + torch.tanh(gates[..., 2])[..., None] * unit[..., None, :]
        ).mean(dim=2)
        updated_vector = self.vector_norm(query_vector + vector_message)
        return updated_scalar, updated_vector


@dataclass(frozen=True)
class E3ReferenceMixtureFieldConfig:
    scalar_dim: int = 64
    vector_dim: int = 8
    token_dim: int = 64
    radial_dim: int = 32
    full_layers: int = 2
    coarse_layers: int = 2
    full_neighbours: int = 16
    coarse_points: int = 512
    coarse_neighbours: int = 16
    interpolation_neighbours: int = 3
    reference_neighbours: int = 4
    cross_chunk_points: int = 2048
    dropout: float = 0.05
    sigma_log_ratio_limit: float = 2.0
    mu_scale_limit: float = 4.0

    def __post_init__(self) -> None:
        dimensions = (
            self.scalar_dim,
            self.vector_dim,
            self.token_dim,
            self.radial_dim,
            self.full_layers,
            self.coarse_layers,
            self.full_neighbours,
            self.coarse_points,
            self.coarse_neighbours,
            self.interpolation_neighbours,
            self.reference_neighbours,
            self.cross_chunk_points,
        )
        if min(int(value) for value in dimensions) <= 0:
            raise ValueError("ECRMF dimensions must be positive")
        if int(self.full_layers) + int(self.coarse_layers) != 4:
            raise ValueError("ECRMF is frozen to two full and two coarse layers")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if float(self.sigma_log_ratio_limit) <= 0.0:
            raise ValueError("sigma ratio limit must be positive")
        if float(self.mu_scale_limit) <= 0.0:
            raise ValueError("mu scale limit must be positive")

    def as_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in (
                "scalar_dim",
                "vector_dim",
                "token_dim",
                "radial_dim",
                "full_layers",
                "coarse_layers",
                "full_neighbours",
                "coarse_points",
                "coarse_neighbours",
                "interpolation_neighbours",
                "reference_neighbours",
                "cross_chunk_points",
                "dropout",
                "sigma_log_ratio_limit",
                "mu_scale_limit",
            )
        }

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> E3ReferenceMixtureFieldConfig:
        defaults = cls().as_dict()
        defaults.update({name: row[name] for name in defaults if name in row})
        return cls(**defaults)


class HierarchicalScalarVectorEncoder(nn.Module):
    """Shared raw-XYZ hierarchy that never discards equivariant state."""

    def __init__(self, config: E3ReferenceMixtureFieldConfig) -> None:
        super().__init__()
        self.config = config
        scalar = int(config.scalar_dim)
        vector = int(config.vector_dim)
        token = int(config.token_dim)
        # radius, local distance mean/std/max, centred/local-edge dot product
        self.scalar_seed = nn.Sequential(
            nn.Linear(5, scalar * 2),
            nn.SiLU(),
            nn.Linear(scalar * 2, scalar),
            nn.LayerNorm(scalar),
        )
        self.vector_seed = nn.Sequential(
            nn.Linear(5, scalar),
            nn.SiLU(),
            nn.Linear(scalar, vector * 2),
        )
        self.full_blocks = nn.ModuleList(
            [
                ScalarVectorEdgeBlock(scalar, vector, config.radial_dim, config.dropout)
                for _ in range(config.full_layers)
            ]
        )
        self.coarse_blocks = nn.ModuleList(
            [
                ScalarVectorEdgeBlock(scalar, vector, config.radial_dim, config.dropout)
                for _ in range(config.coarse_layers)
            ]
        )
        self.pool_logit = nn.Sequential(
            nn.Linear(scalar + vector, scalar),
            nn.SiLU(),
            nn.Linear(scalar, 1),
        )
        self.token_head = nn.Sequential(
            nn.Linear(scalar * 3 + vector * 3, token * 2),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(token * 2, token),
            nn.LayerNorm(token),
        )
        self.scalar_fusion = nn.Sequential(
            nn.Linear(scalar * 2 + token, scalar * 2),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(scalar * 2, scalar),
            nn.LayerNorm(scalar),
        )
        self.vector_fusion_gate = nn.Sequential(
            nn.Linear(scalar * 2 + token, scalar),
            nn.SiLU(),
            nn.Linear(scalar, vector * 2),
        )
        self.vector_norm = VectorGlobalRMSNorm(vector)

    @staticmethod
    def _initial_geometry(
        xyz: torch.Tensor,
        local_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        centroid = xyz.mean(dim=1, keepdim=True)
        centred = xyz - centroid
        neighbours = _gather_scalar(xyz, local_index)
        edges = neighbours - xyz[:, :, None]
        distance = torch.linalg.vector_norm(edges, dim=-1)
        local_mean_edge = edges.mean(dim=2)
        local_distance_mean = distance.mean(dim=-1)
        local_distance_std = distance.std(dim=-1, unbiased=False)
        local_distance_max = distance.amax(dim=-1)
        radius = torch.linalg.vector_norm(centred, dim=-1)
        alignment = (centred * local_mean_edge).sum(dim=-1)
        invariant = torch.stack(
            [
                torch.log1p(radius),
                torch.log1p(local_distance_mean),
                torch.log1p(local_distance_std),
                torch.log1p(local_distance_max),
                alignment,
            ],
            dim=-1,
        )
        vector_bases = torch.stack([centred, local_mean_edge], dim=-2)
        return invariant, vector_bases, centred

    @staticmethod
    def _interpolate(
        xyz: torch.Tensor,
        coarse_xyz: torch.Tensor,
        coarse_scalar: torch.Tensor,
        coarse_vector: torch.Tensor,
        interpolation_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        neighbour_xyz = _gather_scalar(coarse_xyz, interpolation_index)
        distance2 = (neighbour_xyz - xyz[:, :, None]).square().sum(dim=-1)
        weight = _inverse_distance_weights(distance2)
        scalar = (_gather_scalar(coarse_scalar, interpolation_index) * weight[..., None]).sum(dim=2)
        vector = (_gather_vector(coarse_vector, interpolation_index) * weight[..., None, None]).sum(
            dim=2
        )
        return scalar, vector

    def forward(
        self,
        xyz: torch.Tensor,
        *,
        local_index: torch.Tensor,
        coarse_index: torch.Tensor,
        coarse_local_index: torch.Tensor,
        interpolation_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if xyz.ndim != 3 or int(xyz.shape[-1]) != 3:
            raise ValueError("ECRMF encoder expects BxNx3 raw XYZ")
        # Full float32 is part of the frozen anti-collapse contract.
        xyz = xyz.float()
        local = torch.as_tensor(local_index, device=xyz.device, dtype=torch.long)
        coarse = torch.as_tensor(coarse_index, device=xyz.device, dtype=torch.long)
        coarse_local = torch.as_tensor(coarse_local_index, device=xyz.device, dtype=torch.long)
        interpolation = torch.as_tensor(interpolation_index, device=xyz.device, dtype=torch.long)
        batch, points, _ = xyz.shape
        if tuple(local.shape[:2]) != (batch, points):
            raise ValueError("full graph shape mismatch")
        if tuple(coarse.shape) != (batch, self.config.coarse_points):
            raise ValueError("coarse FPS shape mismatch")
        if tuple(coarse_local.shape[:2]) != (batch, self.config.coarse_points):
            raise ValueError("coarse graph shape mismatch")
        if tuple(interpolation.shape[:2]) != (batch, points):
            raise ValueError("interpolation graph shape mismatch")

        invariant, vector_bases, _ = self._initial_geometry(xyz, local)
        scalar = self.scalar_seed(invariant)
        coefficients = self.vector_seed(invariant).reshape(batch, points, self.config.vector_dim, 2)
        vector = self.vector_norm(torch.einsum("bnvk,bnkc->bnvc", coefficients, vector_bases))
        for block in self.full_blocks:
            scalar, vector = block(scalar, vector, scalar, vector, local, xyz, xyz)

        coarse_xyz = _gather_scalar(xyz, coarse)
        coarse_scalar = _gather_scalar(scalar, coarse)
        coarse_vector = _gather_vector(vector, coarse)
        for block in self.coarse_blocks:
            coarse_scalar, coarse_vector = block(
                coarse_scalar,
                coarse_vector,
                coarse_scalar,
                coarse_vector,
                coarse_local,
                coarse_xyz,
                coarse_xyz,
            )

        coarse_vector_norm = torch.linalg.vector_norm(coarse_vector, dim=-1)
        attention = torch.softmax(
            self.pool_logit(torch.cat([coarse_scalar, coarse_vector_norm], dim=-1)).squeeze(-1),
            dim=1,
        )
        pooled_scalar = (coarse_scalar * attention[..., None]).sum(dim=1)
        pooled_vector = (coarse_vector * attention[..., None, None]).sum(dim=1)
        token = self.token_head(
            torch.cat(
                [
                    pooled_scalar,
                    coarse_scalar.mean(dim=1),
                    coarse_scalar.std(dim=1, unbiased=False),
                    coarse_vector_norm.mean(dim=1),
                    coarse_vector_norm.std(dim=1, unbiased=False),
                    torch.linalg.vector_norm(pooled_vector, dim=-1),
                ],
                dim=-1,
            )
        )

        interpolated_scalar, interpolated_vector = self._interpolate(
            xyz,
            coarse_xyz,
            coarse_scalar,
            coarse_vector,
            interpolation,
        )
        token_full = token[:, None].expand(batch, points, token.shape[-1])
        fusion_input = torch.cat([scalar, interpolated_scalar, token_full], dim=-1)
        point_scalar = self.scalar_fusion(fusion_input)
        gates = torch.tanh(self.vector_fusion_gate(fusion_input)).reshape(
            batch, points, self.config.vector_dim, 2
        )
        point_vector = self.vector_norm(
            vector * (1.0 + gates[..., 0, None]) + interpolated_vector * gates[..., 1, None]
        )
        return {
            "point_scalar": point_scalar,
            "point_vector": point_vector,
            "global_token": token,
            "global_vector": pooled_vector,
            "coarse_scalar": coarse_scalar,
            "coarse_vector": coarse_vector,
            "pool_attention": attention,
        }


class E3ReferenceMixtureNormalityField(nn.Module):
    """One shared all-class conditional field with per-point alternatives."""

    def __init__(
        self,
        config: E3ReferenceMixtureFieldConfig | None = None,
        *,
        baseline_sigma: float = 0.02,
    ) -> None:
        super().__init__()
        self.config = config or E3ReferenceMixtureFieldConfig()
        if not math.isfinite(float(baseline_sigma)) or float(baseline_sigma) <= 0.0:
            raise ValueError("baseline sigma must be finite and positive")
        self.register_buffer(
            "baseline_sigma",
            torch.tensor(float(baseline_sigma), dtype=torch.float32),
        )
        self.encoder = HierarchicalScalarVectorEncoder(self.config)
        scalar = int(self.config.scalar_dim)
        vector = int(self.config.vector_dim)
        token = int(self.config.token_dim)
        context_input = scalar + token * 3 + vector * 4
        self.context = nn.Sequential(
            nn.Linear(context_input, scalar * 2),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(scalar * 2, scalar),
            nn.LayerNorm(scalar),
        )
        self.router_head = nn.Sequential(
            nn.Linear(scalar, scalar),
            nn.SiLU(),
            nn.Linear(scalar, 1),
        )
        self.sigma_head = nn.Sequential(
            nn.Linear(scalar, scalar),
            nn.SiLU(),
            nn.Linear(scalar, 1),
        )
        self.mean_coefficient_head = nn.Sequential(
            nn.Linear(scalar, scalar * 2),
            nn.SiLU(),
            nn.Linear(scalar * 2, vector * 3),
        )

    def set_baseline_sigma(self, value: float) -> None:
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError("baseline sigma must be finite and positive")
        self.baseline_sigma.fill_(float(value))

    def encode_query_carriers(
        self,
        query_roles: torch.Tensor,
        *,
        query_local_index: torch.Tensor,
        query_coarse_index: torch.Tensor,
        query_coarse_local_index: torch.Tensor,
        query_interpolation_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if query_roles.ndim != 4 or int(query_roles.shape[-1]) != 3:
            raise ValueError("query roles must be BxQxNx3")
        batch, roles, points, _ = query_roles.shape
        encoded = self.encoder(
            query_roles.reshape(batch * roles, points, 3),
            local_index=query_local_index.reshape(batch * roles, points, -1),
            coarse_index=query_coarse_index.reshape(batch * roles, self.config.coarse_points),
            coarse_local_index=query_coarse_local_index.reshape(
                batch * roles,
                self.config.coarse_points,
                self.config.coarse_neighbours,
            ),
            interpolation_index=query_interpolation_index.reshape(
                batch * roles,
                points,
                self.config.interpolation_neighbours,
            ),
        )
        return {
            "point_scalar": encoded["point_scalar"].reshape(
                batch, roles, points, self.config.scalar_dim
            ),
            "point_vector": encoded["point_vector"].reshape(
                batch, roles, points, self.config.vector_dim, 3
            ),
            "global_token": encoded["global_token"].reshape(batch, roles, self.config.token_dim),
            "global_vector": encoded["global_vector"].reshape(
                batch, roles, self.config.vector_dim, 3
            ),
        }

    def encode_reference_carriers(
        self,
        references: torch.Tensor,
        *,
        reference_local_index: torch.Tensor,
        reference_coarse_index: torch.Tensor,
        reference_coarse_local_index: torch.Tensor,
        reference_interpolation_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if references.ndim != 4 or int(references.shape[-1]) != 3:
            raise ValueError("references must be BxRxNx3")
        batch, count, points, _ = references.shape
        encoded = self.encoder(
            references.reshape(batch * count, points, 3),
            local_index=reference_local_index.reshape(batch * count, points, -1),
            coarse_index=reference_coarse_index.reshape(batch * count, self.config.coarse_points),
            coarse_local_index=reference_coarse_local_index.reshape(
                batch * count,
                self.config.coarse_points,
                self.config.coarse_neighbours,
            ),
            interpolation_index=reference_interpolation_index.reshape(
                batch * count,
                points,
                self.config.interpolation_neighbours,
            ),
        )
        return {
            "point_scalar": encoded["point_scalar"].reshape(
                batch, count, points, self.config.scalar_dim
            ),
            "point_vector": encoded["point_vector"].reshape(
                batch, count, points, self.config.vector_dim, 3
            ),
            "global_token": encoded["global_token"].reshape(batch, count, self.config.token_dim),
            "global_vector": encoded["global_vector"].reshape(
                batch, count, self.config.vector_dim, 3
            ),
        }

    def combine_encoded_geometry(
        self,
        query_roles: torch.Tensor,
        references: torch.Tensor,
        query_encoded: Mapping[str, torch.Tensor],
        reference_encoded: Mapping[str, torch.Tensor],
        *,
        cross_reference_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        query_xyz = query_roles.float()
        reference_xyz = references.float()
        query_token = query_encoded["global_token"].float()
        query_global_vector = query_encoded["global_vector"].float()
        reference_scalar = reference_encoded["point_scalar"].float()
        reference_vector = reference_encoded["point_vector"].float()
        reference_token = reference_encoded["global_token"].float()
        reference_global_vector = reference_encoded["global_vector"].float()
        index = torch.as_tensor(cross_reference_index, device=query_xyz.device, dtype=torch.long)
        batch, roles, points, _ = query_xyz.shape
        reference_count = int(reference_xyz.shape[1])
        expected = (
            batch,
            roles,
            reference_count,
            points,
            self.config.reference_neighbours,
        )
        if tuple(index.shape) != expected:
            raise ValueError(f"cross-reference graph mismatch: {index.shape} != {expected}")

        context_chunks: list[torch.Tensor] = []
        displacement_chunks: list[torch.Tensor] = []
        reference_vector_chunks: list[torch.Tensor] = []
        for start in range(0, points, self.config.cross_chunk_points):
            stop = min(points, start + self.config.cross_chunk_points)
            chunk = stop - start
            chunk_index = index[:, :, :, start:stop]
            flat_index = chunk_index.reshape(
                batch * roles * reference_count,
                chunk,
                self.config.reference_neighbours,
            )
            repeated_xyz = (
                reference_xyz[:, None]
                .expand(
                    batch,
                    roles,
                    reference_count,
                    reference_xyz.shape[2],
                    3,
                )
                .reshape(batch * roles * reference_count, reference_xyz.shape[2], 3)
            )
            repeated_scalar = (
                reference_scalar[:, None]
                .expand(
                    batch,
                    roles,
                    reference_count,
                    reference_scalar.shape[2],
                    self.config.scalar_dim,
                )
                .reshape(
                    batch * roles * reference_count,
                    reference_scalar.shape[2],
                    self.config.scalar_dim,
                )
            )
            repeated_vector = (
                reference_vector[:, None]
                .expand(
                    batch,
                    roles,
                    reference_count,
                    reference_vector.shape[2],
                    self.config.vector_dim,
                    3,
                )
                .reshape(
                    batch * roles * reference_count,
                    reference_vector.shape[2],
                    self.config.vector_dim,
                    3,
                )
            )
            neighbour_xyz = _gather_scalar(repeated_xyz, flat_index).reshape(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.reference_neighbours,
                3,
            )
            neighbour_scalar = _gather_scalar(repeated_scalar, flat_index).reshape(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.reference_neighbours,
                self.config.scalar_dim,
            )
            neighbour_vector = _gather_vector(repeated_vector, flat_index).reshape(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.reference_neighbours,
                self.config.vector_dim,
                3,
            )
            query_chunk_xyz = query_xyz[:, :, None, start:stop, None]
            displacement = neighbour_xyz - query_chunk_xyz
            distance2 = displacement.square().sum(dim=-1)
            weights = _inverse_distance_weights(distance2)
            matched_scalar = (neighbour_scalar * weights[..., None]).sum(dim=-2)
            matched_vector = (neighbour_vector * weights[..., None, None]).sum(dim=-3)
            # K4 supplies predictor context only. The observed displacement is
            # the deterministic first/K1 match and cannot be learned or routed.
            fixed_displacement = displacement[..., 0, :]

            query_token_chunk = query_token[:, :, None, None].expand(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.token_dim,
            )
            reference_token_chunk = reference_token[:, None, :, None].expand(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.token_dim,
            )
            query_global_vector_chunk = query_global_vector[:, :, None, None].expand(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.vector_dim,
                3,
            )
            reference_global_vector_chunk = reference_global_vector[:, None, :, None].expand(
                batch,
                roles,
                reference_count,
                chunk,
                self.config.vector_dim,
                3,
            )
            vector_invariants = torch.cat(
                [
                    torch.linalg.vector_norm(matched_vector, dim=-1),
                    torch.linalg.vector_norm(reference_global_vector_chunk, dim=-1),
                    torch.linalg.vector_norm(query_global_vector_chunk, dim=-1),
                    (reference_global_vector_chunk * query_global_vector_chunk).sum(dim=-1),
                ],
                dim=-1,
            )
            # The fixed displacement is intentionally absent from this context.
            context = self.context(
                torch.cat(
                    [
                        matched_scalar,
                        query_token_chunk,
                        reference_token_chunk,
                        torch.abs(query_token_chunk - reference_token_chunk),
                        vector_invariants,
                    ],
                    dim=-1,
                )
            )
            context_chunks.append(context)
            displacement_chunks.append(fixed_displacement)
            reference_vector_chunks.append(matched_vector)

        return {
            "query_point_scalar": query_encoded["point_scalar"].float(),
            "query_point_vector": query_encoded["point_vector"].float(),
            "query_token": query_token,
            "query_global_vector": query_global_vector,
            "reference_token": reference_token,
            "reference_global_vector": reference_global_vector,
            "per_reference_context": torch.cat(context_chunks, dim=3),
            "matched_reference_vector": torch.cat(reference_vector_chunks, dim=3),
            "fixed_displacement": torch.cat(displacement_chunks, dim=3),
        }

    @staticmethod
    def _valid_mask(
        context: torch.Tensor,
        reference_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, roles, references, points, _ = context.shape
        if reference_valid is None:
            valid = torch.ones(
                (batch, roles, references, points),
                device=context.device,
                dtype=torch.bool,
            )
        else:
            valid = torch.as_tensor(reference_valid, device=context.device, dtype=torch.bool)
            if tuple(valid.shape) == (batch, references):
                valid = valid[:, None, :, None].expand(batch, roles, references, points)
            elif tuple(valid.shape) == (batch, roles, references):
                valid = valid[..., None].expand(batch, roles, references, points)
            if tuple(valid.shape) != (batch, roles, references, points):
                raise ValueError("reference-valid mask shape mismatch")
        if bool((~valid).all(dim=2).any()):
            raise ValueError("every query point must retain at least one reference")
        return valid

    def field_from_encoded(
        self,
        encoded: Mapping[str, torch.Tensor],
        reference_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        context = encoded["per_reference_context"]
        fixed_displacement = encoded["fixed_displacement"]
        matched_reference_vector = encoded["matched_reference_vector"]
        valid = self._valid_mask(context, reference_valid)
        batch, roles, references, points, _ = context.shape

        prior_logit = self.router_head(context).squeeze(-1)
        # Prior mass is normalised over the full four-reference set once.  A
        # missing-reference subset masks terms without renormalising, making
        # adding a valid explanation monotonically non-worsening.
        prior_log_probability = torch.log_softmax(prior_logit, dim=2)
        log_sigma_ratio = float(self.config.sigma_log_ratio_limit) * torch.tanh(
            self.sigma_head(context).squeeze(-1)
        )
        sigma = self.baseline_sigma * torch.exp(log_sigma_ratio)

        coefficients = torch.tanh(self.mean_coefficient_head(context)).reshape(
            batch,
            roles,
            references,
            points,
            self.config.vector_dim,
            3,
        )
        query_global_vector = encoded["query_global_vector"][:, :, None, None].expand(
            batch,
            roles,
            references,
            points,
            self.config.vector_dim,
            3,
        )
        reference_global_vector = encoded["reference_global_vector"][:, None, :, None].expand(
            batch,
            roles,
            references,
            points,
            self.config.vector_dim,
            3,
        )
        mean_raw = (
            coefficients[..., 0, None] * matched_reference_vector
            + coefficients[..., 1, None] * reference_global_vector
            + coefficients[..., 2, None] * query_global_vector
        ).sum(dim=-2)
        mean_norm = torch.linalg.vector_norm(mean_raw, dim=-1, keepdim=True)
        mean_limit = float(self.config.mu_scale_limit) * self.baseline_sigma
        mean_scale = mean_limit * torch.tanh(mean_norm / mean_limit.clamp_min(1e-12))
        mean_scale = mean_scale / mean_norm.clamp_min(1.0e-12)
        mean = mean_raw * mean_scale

        normalised = (fixed_displacement - mean) / sigma[..., None]
        component_nll = (
            0.5 * normalised.square().sum(dim=-1)
            + 3.0 * torch.log(sigma)
            + 1.5 * math.log(2.0 * math.pi)
        )
        baseline_normalised = fixed_displacement / self.baseline_sigma
        baseline_component_nll = (
            0.5 * baseline_normalised.square().sum(dim=-1)
            + 3.0 * torch.log(self.baseline_sigma)
            + 1.5 * math.log(2.0 * math.pi)
        )
        conditional_terms = prior_log_probability - component_nll
        conditional_terms = conditional_terms.masked_fill(~valid, -torch.inf)
        conditional_nll = -torch.logsumexp(conditional_terms, dim=2)
        baseline_terms = -math.log(float(references)) - baseline_component_nll
        baseline_terms = baseline_terms.masked_fill(~valid, -torch.inf)
        baseline_nll = -torch.logsumexp(baseline_terms, dim=2)
        point_energy = conditional_nll - baseline_nll
        point_score = F.softplus(point_energy)
        posterior_logit = conditional_terms
        posterior = torch.softmax(posterior_logit, dim=2)
        prior = torch.exp(prior_log_probability) * valid.to(context.dtype)

        return {
            **encoded,
            "reference_valid": valid,
            "prior_logit": prior_logit,
            "prior_log_probability": prior_log_probability,
            "prior": prior,
            "posterior": posterior,
            "mean": mean,
            "sigma": sigma,
            "log_sigma_ratio": log_sigma_ratio,
            "component_nll": component_nll,
            "baseline_component_nll": baseline_component_nll,
            "conditional_nll": conditional_nll,
            "baseline_nll": baseline_nll,
            "mixture_gain": baseline_nll - conditional_nll,
            "point_energy": point_energy,
            "point_score": point_score,
        }

    def forward(
        self,
        query_roles: torch.Tensor,
        references: torch.Tensor,
        *,
        reference_valid: torch.Tensor | None,
        query_local_index: torch.Tensor,
        reference_local_index: torch.Tensor,
        cross_reference_index: torch.Tensor,
        query_coarse_index: torch.Tensor,
        query_coarse_local_index: torch.Tensor,
        query_interpolation_index: torch.Tensor,
        reference_coarse_index: torch.Tensor,
        reference_coarse_local_index: torch.Tensor,
        reference_interpolation_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        query_encoded = self.encode_query_carriers(
            query_roles,
            query_local_index=query_local_index,
            query_coarse_index=query_coarse_index,
            query_coarse_local_index=query_coarse_local_index,
            query_interpolation_index=query_interpolation_index,
        )
        reference_encoded = self.encode_reference_carriers(
            references,
            reference_local_index=reference_local_index,
            reference_coarse_index=reference_coarse_index,
            reference_coarse_local_index=reference_coarse_local_index,
            reference_interpolation_index=reference_interpolation_index,
        )
        encoded = self.combine_encoded_geometry(
            query_roles,
            references,
            query_encoded,
            reference_encoded,
            cross_reference_index=cross_reference_index,
        )
        return self.field_from_encoded(encoded, reference_valid)


@dataclass(frozen=True)
class ECRMFObjectiveConfig:
    temperature: float = 0.10
    clean_gain_margin: float = 0.01
    subset_gain_margin: float = 0.0
    subset_max_degradation: float = 0.50
    clean_gain_weight: float = 1.00
    anomaly_positive_weight: float = 1.00
    negative_weight: float = 0.50
    point_pair_weight: float = 0.50
    object_pair_weight: float = 0.75
    router_distillation_weight: float = 0.10
    subset_weight: float = 0.10
    sigma_ratio_weight: float = 0.01
    anti_collapse_weight: float = 0.05
    scalar_std_floor: float = 1.0e-4
    vector_rms_floor: float = 1.0e-3
    token_relative_floor: float = 1.0e-4
    router_spatial_std_floor: float = 1.0e-4
    mean_spatial_std_floor: float = 1.0e-4
    sigma_spatial_std_floor: float = 1.0e-5

    def __post_init__(self) -> None:
        if float(self.temperature) <= 0.0:
            raise ValueError("temperature must be positive")
        if float(self.clean_gain_margin) <= 0.0:
            raise ValueError("clean gain margin must be positive")
        if float(self.subset_max_degradation) <= 0.0:
            raise ValueError("subset degradation bound must be positive")

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in self.__dataclass_fields__}


def reference_token_relative_separation(token: torch.Tensor) -> torch.Tensor:
    if token.ndim != 3:
        raise ValueError("reference token must be BxRxH")
    rows: list[torch.Tensor] = []
    for left in range(int(token.shape[1])):
        for right in range(left + 1, int(token.shape[1])):
            numerator = torch.linalg.vector_norm(token[:, left] - token[:, right], dim=-1)
            denominator = 0.5 * (
                torch.linalg.vector_norm(token[:, left], dim=-1)
                + torch.linalg.vector_norm(token[:, right], dim=-1)
            ).clamp_min(1.0e-6)
            rows.append(numerator / denominator)
    if not rows:
        return token.sum() * 0.0
    return torch.stack(rows, dim=-1).mean()


def representation_diagnostics(
    output: Mapping[str, torch.Tensor],
    *,
    role_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    scalar = output["query_point_scalar"]
    vector = output["query_point_vector"]
    batch, roles = int(scalar.shape[0]), int(scalar.shape[1])
    if role_mask is None:
        selected = torch.ones((batch, roles), device=scalar.device, dtype=torch.bool)
    else:
        selected = torch.as_tensor(role_mask, device=scalar.device, dtype=torch.bool)
        if tuple(selected.shape) == (roles,):
            selected = selected[None].expand(batch, roles)
        if tuple(selected.shape) != (batch, roles):
            raise ValueError("role mask shape mismatch")
    selected_scalar = scalar[selected]
    selected_vector = vector[selected]
    selected_prior = output["prior"][selected]
    selected_mean = output["mean"][selected]
    selected_sigma = output["sigma"][selected]
    return {
        "scalar_spatial_std": selected_scalar.std(dim=1, unbiased=False).mean(),
        "vector_rms": selected_vector.square().mean().sqrt(),
        "reference_token_relative_separation": reference_token_relative_separation(
            output["reference_token"]
        ),
        "router_spatial_std": selected_prior.std(dim=-1, unbiased=False).mean(),
        "mean_spatial_std": selected_mean.std(dim=-2, unbiased=False).mean(),
        "sigma_spatial_std": selected_sigma.std(dim=-1, unbiased=False).mean(),
    }


def _anti_collapse_penalty(
    diagnostics: Mapping[str, torch.Tensor],
    config: ECRMFObjectiveConfig,
) -> torch.Tensor:
    floors = {
        "scalar_spatial_std": config.scalar_std_floor,
        "vector_rms": config.vector_rms_floor,
        "reference_token_relative_separation": config.token_relative_floor,
        "router_spatial_std": config.router_spatial_std_floor,
        "mean_spatial_std": config.mean_spatial_std_floor,
        "sigma_spatial_std": config.sigma_spatial_std_floor,
    }
    return torch.stack(
        [F.relu(float(floors[name]) - diagnostics[name]).square() for name in floors]
    ).sum()


def _soft_margin(value: torch.Tensor, temperature: float) -> torch.Tensor:
    return float(temperature) * F.softplus(value / float(temperature))


def ecrmf_pair_loss(
    model: E3ReferenceMixtureNormalityField,
    output: Mapping[str, torch.Tensor],
    *,
    anomaly_mask: torch.Tensor,
    anomaly_role: int = 0,
    clean_role: int = 1,
    config: ECRMFObjectiveConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Frozen aligned anomaly/clean objective with no learned score bypass."""

    cfg = config or ECRMFObjectiveConfig()
    energy = output["point_energy"]
    score = output["point_score"]
    mask = torch.as_tensor(anomaly_mask, device=energy.device, dtype=torch.bool)
    if tuple(mask.shape) != (int(energy.shape[0]), int(energy.shape[-1])):
        raise ValueError("anomaly mask must be BxN")
    if not bool(mask.any()) or not bool((~mask).any()):
        raise ValueError("every pair must contain positive and far points")
    anomaly_energy = energy[:, int(anomaly_role)]
    clean_energy = energy[:, int(clean_role)]
    clean_gain = output["mixture_gain"][:, int(clean_role)]
    positive = _soft_margin(-anomaly_energy[mask], cfg.temperature).mean()
    negative_values = torch.cat([clean_energy.reshape(-1), anomaly_energy[~mask]])
    negative = _soft_margin(negative_values, cfg.temperature).mean()
    point_pair = _soft_margin(clean_energy[mask] - anomaly_energy[mask], cfg.temperature).mean()
    object_anomaly = _top_fraction_mean(score[:, int(anomaly_role)], 0.01)
    object_clean = _top_fraction_mean(score[:, int(clean_role)], 0.01)
    object_pair = _soft_margin(object_clean - object_anomaly, cfg.temperature).mean()
    clean_gain_loss = F.relu(float(cfg.clean_gain_margin) - clean_gain).mean()

    posterior = output["posterior"][:, int(clean_role)].detach().clamp_min(1.0e-8)
    prior = output["prior"][:, int(clean_role)].clamp_min(1.0e-8)
    router_distillation = (posterior * (torch.log(posterior) - torch.log(prior))).sum(dim=1).mean()

    full_conditional = output["conditional_nll"][:, int(clean_role)]
    full_gain = output["mixture_gain"][:, int(clean_role)]
    subset_degradation_rows: list[torch.Tensor] = []
    subset_gain_rows: list[torch.Tensor] = []
    monotonic_rows: list[torch.Tensor] = []
    references = int(output["prior"].shape[2])
    for drop in range(references):
        valid = torch.ones(
            (int(energy.shape[0]), int(energy.shape[1]), references),
            device=energy.device,
            dtype=torch.bool,
        )
        valid[:, :, drop] = False
        subset = model.field_from_encoded(output, valid)
        subset_conditional = subset["conditional_nll"][:, int(clean_role)]
        degradation = subset_conditional - full_conditional
        monotonic_rows.append(F.relu(-degradation).mean())
        subset_degradation_rows.append(
            F.relu(degradation - float(cfg.subset_max_degradation)).mean()
        )
        subset_gain_rows.append(
            F.relu(
                float(cfg.subset_gain_margin) - subset["mixture_gain"][:, int(clean_role)]
            ).mean()
        )
    monotonic = torch.stack(monotonic_rows).mean()
    subset_degradation = torch.stack(subset_degradation_rows).mean()
    subset_gain = torch.stack(subset_gain_rows).mean()
    subset_loss = monotonic + subset_degradation + subset_gain
    sigma_ratio = output["log_sigma_ratio"][:, int(clean_role)].square().mean()
    diagnostics = representation_diagnostics(
        output,
        role_mask=torch.tensor(
            [index == int(clean_role) for index in range(int(energy.shape[1]))],
            device=energy.device,
        ),
    )
    anti_collapse = _anti_collapse_penalty(diagnostics, cfg)

    total = (
        float(cfg.clean_gain_weight) * clean_gain_loss
        + float(cfg.anomaly_positive_weight) * positive
        + float(cfg.negative_weight) * negative
        + float(cfg.point_pair_weight) * point_pair
        + float(cfg.object_pair_weight) * object_pair
        + float(cfg.router_distillation_weight) * router_distillation
        + float(cfg.subset_weight) * subset_loss
        + float(cfg.sigma_ratio_weight) * sigma_ratio
        + float(cfg.anti_collapse_weight) * anti_collapse
    )
    return total, {
        "total": total.detach(),
        "clean_gain": full_gain.mean().detach(),
        "clean_gain_loss": clean_gain_loss.detach(),
        "anomaly_positive": positive.detach(),
        "negative": negative.detach(),
        "point_pair": point_pair.detach(),
        "object_pair": object_pair.detach(),
        "router_distillation": router_distillation.detach(),
        "subset_monotonic": monotonic.detach(),
        "subset_degradation": subset_degradation.detach(),
        "subset_gain": subset_gain.detach(),
        "sigma_ratio": sigma_ratio.detach(),
        "anti_collapse": anti_collapse.detach(),
        "object_anomaly": object_anomaly.mean().detach(),
        "object_clean": object_clean.mean().detach(),
        **{name: value.detach() for name, value in diagnostics.items()},
    }


def ecrmf_clean_feasibility_loss(
    model: E3ReferenceMixtureNormalityField,
    output: Mapping[str, torch.Tensor],
    *,
    clean_role: int = 0,
    config: ECRMFObjectiveConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clean-only 64-update feasibility objective used before production."""

    cfg = config or ECRMFObjectiveConfig()
    gain = output["mixture_gain"][:, int(clean_role)]
    gain_loss = F.relu(float(cfg.clean_gain_margin) - gain).mean()
    posterior = output["posterior"][:, int(clean_role)].detach().clamp_min(1.0e-8)
    prior = output["prior"][:, int(clean_role)].clamp_min(1.0e-8)
    router_distillation = (posterior * (torch.log(posterior) - torch.log(prior))).sum(dim=1).mean()
    sigma_ratio = output["log_sigma_ratio"][:, int(clean_role)].square().mean()
    roles = int(output["point_energy"].shape[1])
    diagnostics = representation_diagnostics(
        output,
        role_mask=torch.tensor(
            [index == int(clean_role) for index in range(roles)],
            device=gain.device,
        ),
    )
    anti_collapse = _anti_collapse_penalty(diagnostics, cfg)
    total = (
        gain_loss
        + float(cfg.router_distillation_weight) * router_distillation
        + float(cfg.sigma_ratio_weight) * sigma_ratio
        + float(cfg.anti_collapse_weight) * anti_collapse
    )
    return total, {
        "total": total.detach(),
        "clean_gain": gain.mean().detach(),
        "positive_gain_fraction": (gain > 0.0).float().mean().detach(),
        "clean_gain_loss": gain_loss.detach(),
        "router_distillation": router_distillation.detach(),
        "sigma_ratio": sigma_ratio.detach(),
        "anti_collapse": anti_collapse.detach(),
        **{name: value.detach() for name, value in diagnostics.items()},
    }


__all__ = [
    "E3ReferenceMixtureFieldConfig",
    "E3ReferenceMixtureNormalityField",
    "ECRMFObjectiveConfig",
    "HierarchicalScalarVectorEncoder",
    "ScalarVectorEdgeBlock",
    "VectorChannelLinear",
    "ecrmf_clean_feasibility_loss",
    "ecrmf_pair_loss",
    "reference_token_relative_separation",
    "representation_diagnostics",
]
