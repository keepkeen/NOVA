"""Rank-honest normal-residual chart with masked ridge projection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F

from core.geometry.normal_residual_chart import (
    NormalResidualEvent,
    event_frame,
    weighted_quantile,
)


@dataclass(frozen=True)
class RankHonestChartConfig:
    chart_dim: int = 4
    context_hidden: int = 128
    basis_hidden: int = 128
    ridge: float = 1.0e-3
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if min(self.chart_dim, self.context_hidden, self.basis_hidden) <= 0:
            raise ValueError("rank-honest chart dimensions must be positive")
        if min(self.ridge, self.epsilon) <= 0.0:
            raise ValueError("rank-honest chart constants must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def align_normals_to_reference(
    points: np.ndarray,
    normals: np.ndarray,
    reference_points: np.ndarray,
    reference_normals: np.ndarray,
) -> np.ndarray:
    """Orient one carrier's normals against a shared reference carrier."""

    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    normal = np.asarray(normals, dtype=np.float64).reshape(-1, 3).copy()
    reference_xyz = np.asarray(reference_points, dtype=np.float64).reshape(-1, 3)
    reference_normal = np.asarray(reference_normals, dtype=np.float64).reshape(-1, 3)
    _, index = cKDTree(reference_xyz).query(xyz, k=1, workers=-1)
    matched = reference_normal[np.asarray(index, dtype=np.int64)]
    flip = np.einsum("ni,ni->n", normal, matched) < 0.0
    normal[flip] *= -1.0
    return np.ascontiguousarray(normal, dtype=np.float32)


def signed_mutual_nearest_correspondence(
    source: np.ndarray,
    target: np.ndarray,
    source_normals: np.ndarray,
    target_normals: np.ndarray,
    *,
    minimum_normal_cosine: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mutual nearest matches with consistently signed normal compatibility."""

    source_xyz = np.asarray(source, dtype=np.float64).reshape(-1, 3)
    target_xyz = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    _, forward = cKDTree(target_xyz).query(source_xyz, k=1, workers=-1)
    _, reverse = cKDTree(source_xyz).query(target_xyz, k=1, workers=-1)
    forward = np.asarray(forward, dtype=np.int64)
    reverse = np.asarray(reverse, dtype=np.int64)
    cosine = np.einsum(
        "ni,ni->n",
        np.asarray(source_normals, dtype=np.float64),
        np.asarray(target_normals, dtype=np.float64)[forward],
    )
    valid = (reverse[forward] == np.arange(source_xyz.shape[0])) & (
        cosine >= float(minimum_normal_cosine)
    )
    return forward, np.ascontiguousarray(valid), np.asarray(cosine, dtype=np.float32)


def build_point_to_plane_event_from_support(
    source: np.ndarray,
    target: np.ndarray,
    source_normals: np.ndarray,
    target_normals: np.ndarray,
    source_spacing: np.ndarray,
    correspondence: np.ndarray,
    correspondence_valid: np.ndarray,
    support: np.ndarray,
    window: np.ndarray,
    *,
    center_index: int,
    epsilon: float = 1.0e-6,
) -> NormalResidualEvent:
    """Build a signed source-normal height to the matched target tangent plane."""

    support = np.asarray(support, dtype=np.int64)
    window = np.asarray(window, dtype=np.float32)
    if support.ndim != 1 or window.shape != support.shape:
        raise ValueError("rank-honest event support/window shape mismatch")
    source_xyz = np.asarray(source, dtype=np.float32)
    target_xyz = np.asarray(target, dtype=np.float32)
    source_normal = np.asarray(source_normals, dtype=np.float32)
    target_normal = np.asarray(target_normals, dtype=np.float32)
    match = np.asarray(correspondence, dtype=np.int64)[support]
    frame, radius = event_frame(source_xyz, source_normal, support, int(center_index))
    relative = (source_xyz[support] - source_xyz[int(center_index)]) / float(radius)
    matched_normal = target_normal[match]
    denominator = np.einsum("ni,ni->n", source_normal[support], matched_normal)
    safe_denominator = np.where(np.abs(denominator) >= epsilon, denominator, 1.0)
    displacement = target_xyz[match] - source_xyz[support]
    height = np.einsum("ni,ni->n", displacement, matched_normal) / safe_denominator
    spacing = np.asarray(source_spacing, dtype=np.float32)[support]
    signed = height / np.maximum(spacing, epsilon)
    valid = np.asarray(correspondence_valid, dtype=bool)[support] & (denominator >= float(epsilon))
    return NormalResidualEvent(
        relative_xyz_event=np.ascontiguousarray(relative @ frame.T, dtype=np.float32),
        normal_event=np.ascontiguousarray(source_normal[support] @ frame.T, dtype=np.float32),
        window=np.ascontiguousarray(window, dtype=np.float32),
        signed_normal_residual=np.ascontiguousarray(signed, dtype=np.float32),
        local_spacing=np.ascontiguousarray(spacing, dtype=np.float32),
        valid_correspondence=np.ascontiguousarray(valid),
        support_indices=np.ascontiguousarray(support, dtype=np.int64),
        center_index=int(center_index),
    )


class RankHonestNormalResidualChart(nn.Module):
    """Predict raw shared basis channels; never complete rank with per-event QR."""

    def __init__(self, config: RankHonestChartConfig = RankHonestChartConfig()) -> None:
        super().__init__()
        self.config = config
        self.context_encoder = nn.Sequential(
            nn.Linear(6, config.context_hidden),
            nn.SiLU(),
            nn.Linear(config.context_hidden, config.context_hidden),
            nn.SiLU(),
        )
        self.basis_decoder = nn.Sequential(
            nn.Linear(6 + config.context_hidden, config.basis_hidden),
            nn.SiLU(),
            nn.Linear(config.basis_hidden, config.basis_hidden),
            nn.SiLU(),
            nn.Linear(config.basis_hidden, config.chart_dim),
        )

    def forward(
        self,
        relative_xyz_event: Tensor,
        normal_event: Tensor,
        window: Tensor,
    ) -> dict[str, Tensor]:
        if relative_xyz_event.ndim != 3 or relative_xyz_event.shape != normal_event.shape:
            raise ValueError("rank-honest chart geometry must be BxKx3")
        if window.shape != relative_xyz_event.shape[:2]:
            raise ValueError("rank-honest chart window must be BxK")
        geometry = torch.cat([relative_xyz_event, normal_event], dim=-1)
        point_context = self.context_encoder(geometry)
        context = point_context.masked_fill(window[..., None] <= 0.0, -torch.inf).max(dim=1).values
        if not bool(torch.isfinite(context).all()):
            raise ValueError("rank-honest chart requires positive support")
        expanded = context[:, None].expand(-1, geometry.shape[1], -1)
        basis = window[..., None] * self.basis_decoder(torch.cat([geometry, expanded], dim=-1))
        gram = torch.einsum("bkd,bk,bke->bde", basis, window, basis)
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        effective_rank = eigenvalues.sum(dim=-1).square() / eigenvalues.square().sum(
            dim=-1
        ).clamp_min(self.config.epsilon)
        eigenvalue_ratio = eigenvalues[..., 0] / eigenvalues[..., -1].clamp_min(self.config.epsilon)
        return {
            "basis": basis,
            "context": context,
            "raw_gram": gram,
            "raw_gram_eigenvalues": eigenvalues,
            "raw_effective_rank": effective_rank,
            "raw_eigenvalue_ratio": eigenvalue_ratio,
        }

    def project(self, basis: Tensor, weight: Tensor, residual: Tensor) -> Tensor:
        if basis.shape[:2] != residual.shape or weight.shape != residual.shape:
            raise ValueError("rank-honest projection shape mismatch")
        gram = torch.einsum("bkd,bk,bke->bde", basis, weight, basis)
        right = torch.einsum("bkd,bk,bk->bd", basis, weight, residual)
        identity = torch.eye(basis.shape[-1], device=basis.device, dtype=basis.dtype).expand(
            basis.shape[0], -1, -1
        )
        return torch.linalg.solve(gram + self.config.ridge * identity, right[..., None]).squeeze(-1)

    @staticmethod
    def reconstruct(basis: Tensor, code: Tensor) -> Tensor:
        return torch.einsum("bkd,bd->bk", basis, code)

    def reconstruction_loss(
        self,
        basis: Tensor,
        window: Tensor,
        target: Tensor,
        valid: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        weight = window * valid.to(window.dtype)
        code = self.project(basis, weight, target)
        reconstruction = self.reconstruct(basis, code)
        point = F.huber_loss(reconstruction, target, reduction="none")
        loss = (point * weight).sum() / weight.sum().clamp_min(self.config.epsilon)
        return loss, {
            "code": code,
            "reconstruction": reconstruction,
            "weight": weight,
        }

    def fixed_smooth_basis(self, relative_xyz_event: Tensor, window: Tensor) -> Tensor:
        x = relative_xyz_event[..., 0]
        y = relative_xyz_event[..., 1]
        polynomial = torch.stack([torch.ones_like(x), x, y, x.square() + y.square()], dim=-1)
        return window[..., None] * polynomial

    def transform_basis(self, basis: Tensor, code_second_moment_sqrt: Tensor) -> Tensor:
        return torch.einsum("bkd,de->bke", basis, code_second_moment_sqrt.to(basis))

    def normalized_profile(
        self, basis: Tensor, direction: Tensor, window: Tensor
    ) -> tuple[Tensor, Tensor]:
        direction = F.normalize(direction, dim=-1, eps=self.config.epsilon)
        profile = self.reconstruct(basis, direction)
        scale = weighted_quantile(
            profile.abs(), window, 0.95, epsilon=self.config.epsilon
        ).clamp_min(self.config.epsilon)
        return profile / scale[:, None], scale


def origin_preserving_code_whitening(
    code: Tensor, *, epsilon: float = 1.0e-6
) -> tuple[Tensor, Tensor, Tensor]:
    """Whiten raw train codes once without subtracting their mean."""

    if code.ndim != 2 or int(code.shape[0]) < int(code.shape[1]):
        raise ValueError("global code whitening needs an NxD train matrix")
    second_moment = code.T @ code / float(code.shape[0])
    eigenvalues, eigenvectors = torch.linalg.eigh(second_moment.double())
    eigenvalues = eigenvalues.clamp_min(float(epsilon))
    square_root = (eigenvectors * eigenvalues.sqrt()[None]) @ eigenvectors.T
    inverse_square_root = (eigenvectors * eigenvalues.rsqrt()[None]) @ eigenvectors.T
    return (
        second_moment.float(),
        square_root.float(),
        inverse_square_root.float(),
    )


__all__ = [
    "RankHonestChartConfig",
    "RankHonestNormalResidualChart",
    "align_normals_to_reference",
    "build_point_to_plane_event_from_support",
    "origin_preserving_code_whitening",
    "signed_mutual_nearest_correspondence",
]
