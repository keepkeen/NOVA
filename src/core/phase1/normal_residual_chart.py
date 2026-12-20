"""Carrier-adaptive charts of local signed normal residuals.

The chart is defined directly on a canonical point carrier.  It predicts only
scalar normal-height bases inside a fixed compact graph support.  There is no
point-space direction replacement, scale search, or post-smoothing path.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NormalResidualChartConfig:
    chart_dim: int = 8
    context_hidden: int = 128
    basis_hidden: int = 128
    whitening_epsilon: float = 1.0e-5
    quantile_epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if min(self.chart_dim, self.context_hidden, self.basis_hidden) <= 0:
            raise ValueError("chart dimensions must be positive")
        if min(self.whitening_epsilon, self.quantile_epsilon) <= 0.0:
            raise ValueError("chart epsilons must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class NormalResidualEvent:
    relative_xyz_event: np.ndarray
    normal_event: np.ndarray
    window: np.ndarray
    signed_normal_residual: np.ndarray
    local_spacing: np.ndarray
    valid_correspondence: np.ndarray
    support_indices: np.ndarray
    center_index: int


def estimate_oriented_normals(
    points: np.ndarray, *, neighbours: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate locally coherent PCA normals and nearest-neighbour spacing."""

    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if xyz.shape[0] <= neighbours:
        raise ValueError("point carrier is smaller than the normal neighbourhood")
    distance, index = cKDTree(xyz).query(xyz, k=int(neighbours) + 1, workers=-1)
    local = np.asarray(index[:, 1:], dtype=np.int64)
    edge = xyz[local] - xyz[:, None]
    covariance = np.einsum("nki,nkj->nij", edge, edge, optimize=True)
    covariance /= float(local.shape[1])
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = np.asarray(eigenvectors[:, :, 0], dtype=np.float64)

    visited = np.zeros(xyz.shape[0], dtype=bool)
    for seed in range(xyz.shape[0]):
        if visited[seed]:
            continue
        visited[seed] = True
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbour in local[current]:
                neighbour = int(neighbour)
                if visited[neighbour]:
                    continue
                if float(np.dot(normal[current], normal[neighbour])) < 0.0:
                    normal[neighbour] *= -1.0
                visited[neighbour] = True
                stack.append(neighbour)
    radial = xyz - np.mean(xyz, axis=0, keepdims=True)
    if float(np.median(np.einsum("ni,ni->n", normal, radial))) < 0.0:
        normal *= -1.0
    spacing = np.median(np.asarray(distance[:, 1:], dtype=np.float64), axis=1)
    if not np.isfinite(spacing).all() or bool(np.any(spacing <= 0.0)):
        raise RuntimeError("unable to estimate positive local spacing")
    return normal.astype(np.float32), spacing.astype(np.float32), local


def mutual_nearest_correspondence(
    carrier: np.ndarray,
    target: np.ndarray,
    carrier_normals: np.ndarray,
    target_normals: np.ndarray,
    *,
    minimum_normal_cosine: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return A-to-B indices and a mutual, normal-compatible validity mask."""

    source = np.asarray(carrier, dtype=np.float64).reshape(-1, 3)
    destination = np.asarray(target, dtype=np.float64).reshape(-1, 3)
    _, forward = cKDTree(destination).query(source, k=1, workers=-1)
    _, reverse = cKDTree(source).query(destination, k=1, workers=-1)
    forward = np.asarray(forward, dtype=np.int64)
    reverse = np.asarray(reverse, dtype=np.int64)
    mutual = reverse[forward] == np.arange(source.shape[0])
    cosine = np.abs(
        np.einsum(
            "ni,ni->n",
            np.asarray(carrier_normals, dtype=np.float64),
            np.asarray(target_normals, dtype=np.float64)[forward],
        )
    )
    valid = mutual & (cosine >= float(minimum_normal_cosine))
    return forward, valid


def build_surface_graph(
    points: np.ndarray, *, neighbours: int = 16
) -> tuple[csr_matrix, np.ndarray]:
    """Build a symmetric Euclidean KNN graph for intrinsic event supports."""

    xyz = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    distance, index = cKDTree(xyz).query(xyz, k=int(neighbours) + 1, workers=-1)
    neighbours_index = np.asarray(index[:, 1:], dtype=np.int64)
    neighbours_distance = np.asarray(distance[:, 1:], dtype=np.float64)
    rows = np.repeat(np.arange(xyz.shape[0]), int(neighbours))
    graph = csr_matrix(
        (neighbours_distance.reshape(-1), (rows, neighbours_index.reshape(-1))),
        shape=(xyz.shape[0], xyz.shape[0]),
    )
    graph = graph.maximum(graph.T)
    return graph, neighbours_index


def graph_event_support(
    graph: csr_matrix, center_index: int, *, support_points: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the K graph-nearest points and a compact quartic window."""

    distance = np.asarray(
        dijkstra(graph, directed=False, indices=int(center_index)), dtype=np.float64
    )
    return graph_event_support_from_distance(distance, support_points=support_points)


def graph_event_support_from_distance(
    distance: np.ndarray, *, support_points: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select a compact support from one precomputed graph-distance row."""

    distance = np.asarray(distance, dtype=np.float64).reshape(-1)
    if support_points <= 1 or support_points > int(distance.size):
        raise ValueError("invalid event support size")
    finite = np.flatnonzero(np.isfinite(distance))
    if finite.size < support_points:
        raise RuntimeError("surface graph component is smaller than event support")
    order = finite[np.argsort(distance[finite], kind="stable")[:support_points]]
    selected_distance = distance[order]
    radius = max(float(selected_distance[-1]), 1.0e-12)
    normalized = np.minimum(selected_distance / radius, 1.0)
    window = np.square(np.maximum(1.0 - np.square(normalized), 0.0))
    return order.astype(np.int64), normalized.astype(np.float32), window.astype(np.float32)


def event_frame(
    points: np.ndarray,
    normals: np.ndarray,
    support_indices: np.ndarray,
    center_index: int,
) -> tuple[np.ndarray, float]:
    """Construct a deterministic local frame using only carrier geometry."""

    xyz = np.asarray(points, dtype=np.float64)
    normal = np.asarray(normals, dtype=np.float64)[int(center_index)]
    normal /= max(float(np.linalg.norm(normal)), 1.0e-12)
    support = xyz[np.asarray(support_indices, dtype=np.int64)]
    relative = support - xyz[int(center_index)]
    tangent = relative - np.einsum("ni,i->n", relative, normal)[:, None] * normal
    tangent_norm = np.linalg.norm(tangent, axis=1)
    tangent_index = int(np.argmax(tangent_norm))
    if float(tangent_norm[tangent_index]) <= 1.0e-12:
        raise RuntimeError("event support has no observable tangent direction")
    first = tangent[tangent_index] / tangent_norm[tangent_index]
    second = np.cross(normal, first)
    second /= max(float(np.linalg.norm(second)), 1.0e-12)
    frame = np.stack([first, second, normal], axis=0)
    radius = max(float(np.quantile(np.linalg.norm(relative, axis=1), 0.95)), 1.0e-12)
    return frame.astype(np.float32), radius


def build_normal_residual_event(
    carrier: np.ndarray,
    target: np.ndarray,
    carrier_normals: np.ndarray,
    target_normals: np.ndarray,
    carrier_spacing: np.ndarray,
    graph: csr_matrix,
    correspondence: np.ndarray,
    correspondence_valid: np.ndarray,
    *,
    center_index: int,
    support_points: int = 512,
) -> NormalResidualEvent:
    """Construct one normal-only signed residual training event."""

    support, _, window = graph_event_support(
        graph, int(center_index), support_points=int(support_points)
    )
    return build_normal_residual_event_from_support(
        carrier,
        target,
        carrier_normals,
        carrier_spacing,
        correspondence,
        correspondence_valid,
        support,
        window,
        center_index=center_index,
    )


def build_normal_residual_event_from_support(
    carrier: np.ndarray,
    target: np.ndarray,
    carrier_normals: np.ndarray,
    carrier_spacing: np.ndarray,
    correspondence: np.ndarray,
    correspondence_valid: np.ndarray,
    support: np.ndarray,
    window: np.ndarray,
    *,
    center_index: int,
) -> NormalResidualEvent:
    """Construct an event from a precomputed compact graph support."""

    support = np.asarray(support, dtype=np.int64)
    window = np.asarray(window, dtype=np.float32)
    if support.ndim != 1 or window.shape != support.shape:
        raise ValueError("precomputed event support/window shape mismatch")
    frame, radius = event_frame(carrier, carrier_normals, support, int(center_index))
    carrier_xyz = np.asarray(carrier, dtype=np.float32)
    target_xyz = np.asarray(target, dtype=np.float32)
    relative = (carrier_xyz[support] - carrier_xyz[int(center_index)]) / float(radius)
    relative_event = relative @ frame.T
    normal_event = np.asarray(carrier_normals, dtype=np.float32)[support] @ frame.T
    matched = target_xyz[np.asarray(correspondence, dtype=np.int64)[support]]
    displacement = matched - carrier_xyz[support]
    spacing = np.asarray(carrier_spacing, dtype=np.float32)[support]
    signed = np.einsum(
        "ni,ni->n", displacement, np.asarray(carrier_normals, dtype=np.float32)[support]
    ) / np.maximum(spacing, 1.0e-8)
    valid = np.asarray(correspondence_valid, dtype=bool)[support]
    return NormalResidualEvent(
        relative_xyz_event=np.ascontiguousarray(relative_event, dtype=np.float32),
        normal_event=np.ascontiguousarray(normal_event, dtype=np.float32),
        window=np.ascontiguousarray(window, dtype=np.float32),
        signed_normal_residual=np.ascontiguousarray(signed, dtype=np.float32),
        local_spacing=np.ascontiguousarray(spacing, dtype=np.float32),
        valid_correspondence=np.ascontiguousarray(valid),
        support_indices=np.ascontiguousarray(support, dtype=np.int64),
        center_index=int(center_index),
    )


def weighted_quantile(
    values: Tensor, weights: Tensor, quantile: float, *, epsilon: float = 1.0e-8
) -> Tensor:
    """Compute a deterministic weighted quantile along the last dimension."""

    if values.shape != weights.shape or values.ndim < 1:
        raise ValueError("weighted quantile inputs must have identical shapes")
    if not 0.0 <= float(quantile) <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    order = torch.argsort(values, dim=-1)
    sorted_values = torch.gather(values, -1, order)
    sorted_weights = torch.gather(weights.clamp_min(0.0), -1, order)
    cumulative = torch.cumsum(sorted_weights, dim=-1)
    total = cumulative[..., -1].clamp_min(float(epsilon))
    target = float(quantile) * total
    position = torch.searchsorted(
        cumulative.contiguous(), target.unsqueeze(-1).contiguous(), right=False
    ).squeeze(-1)
    position = position.clamp_max(values.shape[-1] - 1)
    return torch.gather(sorted_values, -1, position.unsqueeze(-1)).squeeze(-1)


class NormalResidualChart(nn.Module):
    """Predict a whitened local scalar-height basis for one carrier event."""

    def __init__(self, config: NormalResidualChartConfig = NormalResidualChartConfig()) -> None:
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
        if (
            relative_xyz_event.ndim != 3
            or relative_xyz_event.shape != normal_event.shape
            or int(relative_xyz_event.shape[-1]) != 3
        ):
            raise ValueError("chart geometry must be BxKx3")
        if window.shape != relative_xyz_event.shape[:2]:
            raise ValueError("chart window must be BxK")
        geometry = torch.cat([relative_xyz_event, normal_event], dim=-1)
        point_context = self.context_encoder(geometry)
        masked_context = point_context.masked_fill(window[..., None] <= 0.0, -torch.inf)
        context = masked_context.max(dim=1).values
        if not bool(torch.isfinite(context).all()):
            raise ValueError("every chart event needs positive compact support")
        expanded = context[:, None].expand(-1, geometry.shape[1], -1)
        unwindowed = self.basis_decoder(torch.cat([geometry, expanded], dim=-1))
        raw_basis = window[..., None] * unwindowed
        gram = torch.einsum("bkd,bk,bke->bde", raw_basis, window, raw_basis)
        eigenvalues = torch.linalg.eigvalsh(gram)
        square_root_weight = torch.sqrt(window.clamp_min(0.0))
        weighted_raw = square_root_weight[..., None] * raw_basis
        orthonormal, triangular = torch.linalg.qr(weighted_raw, mode="reduced")
        sign = torch.where(
            torch.diagonal(triangular, dim1=-2, dim2=-1) >= 0.0,
            1.0,
            -1.0,
        )
        orthonormal = orthonormal * sign[:, None]
        basis = (
            orthonormal
            / square_root_weight.clamp_min(float(self.config.whitening_epsilon))[..., None]
        )
        basis = basis.masked_fill(window[..., None] <= 0.0, 0.0)
        whitened_gram = torch.einsum("bkd,bk,bke->bde", basis, window, basis)
        return {
            "basis": basis,
            "raw_basis": raw_basis,
            "context": context,
            "gram": whitened_gram,
            "raw_gram": gram,
            "raw_gram_eigenvalues": eigenvalues,
        }

    @staticmethod
    def project(basis: Tensor, window: Tensor, residual: Tensor) -> Tensor:
        if basis.shape[:2] != residual.shape or window.shape != residual.shape:
            raise ValueError("chart projection shape mismatch")
        return torch.einsum("bkd,bk,bk->bd", basis, window, residual)

    @staticmethod
    def reconstruct(basis: Tensor, code: Tensor) -> Tensor:
        if basis.shape[0] != code.shape[0] or basis.shape[-1] != code.shape[-1]:
            raise ValueError("chart reconstruction shape mismatch")
        return torch.einsum("bkd,bd->bk", basis, code)

    def reconstruction_loss(
        self,
        basis: Tensor,
        window: Tensor,
        target: Tensor,
        valid: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        weight = window if valid is None else window * valid.to(window.dtype)
        code = self.project(basis, weight, target)
        reconstruction = self.reconstruct(basis, code)
        point = F.huber_loss(reconstruction, target, reduction="none")
        loss = (point * weight).sum() / weight.sum().clamp_min(float(self.config.quantile_epsilon))
        return loss, {"code": code, "reconstruction": reconstruction, "weight": weight}

    def normalized_profile(
        self, basis: Tensor, direction: Tensor, window: Tensor
    ) -> tuple[Tensor, Tensor]:
        direction = F.normalize(direction, dim=-1, eps=self.config.quantile_epsilon)
        profile = self.reconstruct(basis, direction)
        scale = weighted_quantile(
            profile.abs(), window, 0.95, epsilon=self.config.quantile_epsilon
        ).clamp_min(self.config.quantile_epsilon)
        return profile / scale[:, None], scale

    def deform_support(
        self,
        basis: Tensor,
        direction: Tensor,
        window: Tensor,
        spacing: Tensor,
        clean_normal: Tensor,
        severity: Tensor,
    ) -> dict[str, Tensor]:
        profile, profile_scale = self.normalized_profile(basis, direction, window)
        if spacing.shape != profile.shape or clean_normal.shape[:2] != profile.shape:
            raise ValueError("chart deformation geometry shape mismatch")
        height = severity.reshape(-1, 1) * spacing * profile
        displacement = height[..., None] * clean_normal
        realized = weighted_quantile(
            (height / spacing.clamp_min(self.config.quantile_epsilon)).abs(),
            window,
            0.95,
            epsilon=self.config.quantile_epsilon,
        )
        return {
            "profile": profile,
            "profile_scale": profile_scale,
            "height": height,
            "displacement": displacement,
            "realized_severity": realized,
        }


__all__ = [
    "NormalResidualChart",
    "NormalResidualChartConfig",
    "NormalResidualEvent",
    "build_normal_residual_event",
    "build_normal_residual_event_from_support",
    "build_surface_graph",
    "estimate_oriented_normals",
    "event_frame",
    "graph_event_support",
    "graph_event_support_from_distance",
    "mutual_nearest_correspondence",
    "weighted_quantile",
]
