"""Support-separated normal-residual charts and spatial split helpers."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from core.geometry.normal_residual_chart import weighted_quantile as _weighted_quantile


@dataclass(frozen=True)
class SupportSeparatedChartConfig:
    chart_dim: int = 4
    context_hidden: int = 128
    basis_hidden: int = 128
    pooled_context: bool = True
    ridge: float = 1.0e-3
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if not 1 <= self.chart_dim <= 6:
            raise ValueError("support-separated chart_dim must be between one and six")
        if min(self.context_hidden, self.basis_hidden) <= 0:
            raise ValueError("support-separated hidden dimensions must be positive")
        if min(self.ridge, self.epsilon) <= 0.0:
            raise ValueError("support-separated constants must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def weighted_ridge_code(
    basis: Tensor,
    weight: Tensor,
    target: Tensor,
    *,
    ridge: float,
) -> Tensor:
    """Solve the masked weighted least-squares code for an unwindowed basis."""

    if basis.shape[:2] != target.shape or weight.shape != target.shape:
        raise ValueError("weighted ridge inputs have incompatible shapes")
    gram = torch.einsum("bkd,bk,bke->bde", basis, weight, basis)
    right = torch.einsum("bkd,bk,bk->bd", basis, weight, target)
    identity = torch.eye(basis.shape[-1], device=basis.device, dtype=basis.dtype).expand(
        basis.shape[0], -1, -1
    )
    return torch.linalg.solve(gram + float(ridge) * identity, right[..., None]).squeeze(-1)


def reconstruct_basis(basis: Tensor, code: Tensor) -> Tensor:
    return torch.einsum("bkd,bd->bk", basis, code)


def weighted_basis_spectrum(basis: Tensor, weight: Tensor, *, epsilon: float) -> dict[str, Tensor]:
    gram = torch.einsum("bkd,bk,bke->bde", basis, weight, basis)
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    effective_rank = eigenvalues.sum(dim=-1).square() / eigenvalues.square().sum(dim=-1).clamp_min(
        float(epsilon)
    )
    ratio = eigenvalues[..., 0] / eigenvalues[..., -1].clamp_min(float(epsilon))
    return {
        "raw_gram": gram,
        "raw_gram_eigenvalues": eigenvalues,
        "raw_effective_rank": effective_rank,
        "raw_eigenvalue_ratio": ratio,
    }


def fixed_smooth_basis(relative_xyz_event: Tensor, dimension: int) -> Tensor:
    """Return an unwindowed deterministic basis with matched channel capacity."""

    if not 1 <= int(dimension) <= 6:
        raise ValueError("fixed smooth basis supports one to six channels")
    x = relative_xyz_event[..., 0]
    y = relative_xyz_event[..., 1]
    fields = (
        torch.ones_like(x),
        x,
        y,
        x.square() + y.square(),
        x * y,
        x.square() - y.square(),
    )
    return torch.stack(fields[: int(dimension)], dim=-1)


def fixed_residual_decomposition(
    relative_xyz_event: Tensor,
    weight: Tensor,
    target: Tensor,
    *,
    ridge: float,
    dimension: int = 4,
) -> dict[str, Tensor]:
    """Split a profile into its fixed low-order fit and unexplained residual."""

    basis = fixed_smooth_basis(relative_xyz_event, int(dimension))
    code = weighted_ridge_code(basis, weight, target, ridge=float(ridge))
    reconstruction = reconstruct_basis(basis, code)
    return {
        "basis": basis,
        "code": code,
        "reconstruction": reconstruction,
        "residual": target - reconstruction,
    }


def fixed_residual_shape_decomposition(
    relative_xyz_event: Tensor,
    weight: Tensor,
    target: Tensor,
    *,
    ridge: float,
    dimension: int = 4,
    quantile: float = 0.95,
    epsilon: float = 1.0e-8,
) -> dict[str, Tensor]:
    """Separate low-order shape from a self-normalized high-order residual."""

    decomposition = fixed_residual_decomposition(
        relative_xyz_event,
        weight,
        target,
        ridge=float(ridge),
        dimension=int(dimension),
    )
    full_amplitude = _weighted_quantile(
        target.abs(), weight, float(quantile), epsilon=float(epsilon)
    ).clamp_min(float(epsilon))
    residual_amplitude = _weighted_quantile(
        decomposition["residual"].abs(),
        weight,
        float(quantile),
        epsilon=float(epsilon),
    ).clamp_min(float(epsilon))
    return {
        **decomposition,
        "full_amplitude": full_amplitude,
        "residual_amplitude": residual_amplitude,
        "normalized_low_order": decomposition["reconstruction"] / full_amplitude[:, None],
        "normalized_residual_shape": decomposition["residual"] / residual_amplitude[:, None],
        "residual_to_full_amplitude": residual_amplitude / full_amplitude,
    }


def observable_code_projection(
    basis: Tensor,
    weight: Tensor,
    code: Tensor,
    *,
    relative_eigenvalue_threshold: float = 1.0e-3,
    epsilon: float = 1.0e-8,
) -> dict[str, Tensor]:
    """Drop code components that are geometrically invisible for this event basis."""

    if basis.shape[:2] != weight.shape or basis.shape[0] != code.shape[0]:
        raise ValueError("observable code projection shape mismatch")
    gram = torch.einsum("bkd,bk,bke->bde", basis, weight, basis)
    eigenvalues, eigenvectors = torch.linalg.eigh(gram.double())
    maximum = eigenvalues[..., -1:].clamp_min(float(epsilon))
    observable = eigenvalues > float(relative_eigenvalue_threshold) * maximum
    local = torch.matmul(eigenvectors.transpose(-1, -2), code.double().unsqueeze(-1)).squeeze(-1)
    local = local * observable.to(local.dtype)
    projected = torch.matmul(eigenvectors, local.unsqueeze(-1)).squeeze(-1)
    return {
        "code": projected.to(code.dtype),
        "gram": gram,
        "eigenvalues": eigenvalues.to(basis.dtype),
        "observable_modes": observable.sum(dim=-1),
    }


def tail_gap_severity(
    a90: float,
    a99: float,
    *,
    subtle_gap: float = 0.25,
    medium_gap: float = 0.75,
    strong_gap: float = 1.50,
) -> dict[str, float]:
    """Express anomaly strength by distance beyond the normal amplitude tail."""

    if not np.isfinite(a90) or not np.isfinite(a99) or float(a99) <= float(a90):
        raise ValueError("tail-gap severity requires finite a99 greater than a90")
    gap = float(a99) - float(a90)
    return {
        "subtle": float(a99) + float(subtle_gap) * gap,
        "medium": float(a99) + float(medium_gap) * gap,
        "strong": float(a99) + float(strong_gap) * gap,
        "a90": float(a90),
        "a99": float(a99),
        "tail_gap": gap,
    }


def tail_contrast_profile(
    low_order: Tensor,
    residual: Tensor,
    weight: Tensor,
    target_ratio: Tensor | float,
    *,
    quantile: float = 0.95,
    epsilon: float = 1.0e-8,
) -> dict[str, Tensor]:
    """Add low/high-order fields at a controlled weighted-energy ratio."""

    if low_order.shape != residual.shape or weight.shape != low_order.shape:
        raise ValueError("tail-contrast profile shapes must match")
    denominator = weight.sum(dim=-1).clamp_min(float(epsilon))
    low_energy = ((weight * low_order.square()).sum(dim=-1) / denominator).sqrt()
    residual_energy = ((weight * residual.square()).sum(dim=-1) / denominator).sqrt()
    ratio = torch.as_tensor(target_ratio, device=low_order.device, dtype=low_order.dtype).expand_as(
        low_energy
    )
    gamma = ratio * low_energy / residual_energy.clamp_min(float(epsilon))
    scaled_residual = gamma[:, None] * residual
    combined = low_order + scaled_residual
    amplitude = _weighted_quantile(
        combined.abs(), weight, float(quantile), epsilon=float(epsilon)
    ).clamp_min(float(epsilon))
    scaled_residual_norm = (weight * scaled_residual.square()).sum(dim=-1).sqrt()
    low_order_norm = (weight * low_order.square()).sum(dim=-1).sqrt()
    realized = scaled_residual_norm / low_order_norm.clamp_min(float(epsilon))
    return {
        "profile": combined / amplitude[:, None],
        "gamma": gamma,
        "amplitude": amplitude,
        "realized_ratio": realized,
        "low_energy": low_energy,
        "residual_energy": residual_energy,
    }


class _GeometryConditionedFields(nn.Module):
    def __init__(self, config: SupportSeparatedChartConfig, fields: int) -> None:
        super().__init__()
        self.config = config
        if config.pooled_context:
            self.context_encoder: nn.Module | None = nn.Sequential(
                nn.Linear(6, config.context_hidden),
                nn.SiLU(),
                nn.Linear(config.context_hidden, config.context_hidden),
                nn.SiLU(),
            )
        else:
            self.context_encoder = None
        decoder_input = 6 + (config.context_hidden if config.pooled_context else 0)
        self.field_decoder = nn.Sequential(
            nn.Linear(decoder_input, config.basis_hidden),
            nn.SiLU(),
            nn.Linear(config.basis_hidden, config.basis_hidden),
            nn.SiLU(),
            nn.Linear(config.basis_hidden, int(fields)),
        )

    def encode_context(self, geometry: Tensor, window: Tensor) -> Tensor:
        if self.context_encoder is None:
            return geometry.new_zeros((geometry.shape[0], 0))
        point_context = self.context_encoder(geometry)
        context = point_context.masked_fill(window[..., None] <= 0.0, -torch.inf).max(dim=1).values
        if not bool(torch.isfinite(context).all()):
            raise ValueError("support-separated chart requires positive support")
        return context

    def decode_fields(self, geometry: Tensor, context: Tensor) -> Tensor:
        expected = self.config.context_hidden if self.config.pooled_context else 0
        if context.shape != (geometry.shape[0], expected):
            raise ValueError("support-separated context shape mismatch")
        if not self.config.pooled_context:
            return self.field_decoder(geometry)
        expanded = context[:, None].expand(-1, geometry.shape[1], -1)
        return self.field_decoder(torch.cat([geometry, expanded], dim=-1))


class SupportSeparatedNormalResidualChart(nn.Module):
    """Generic unwindowed style basis; the support window is only a fit/emission mask."""

    def __init__(self, config: SupportSeparatedChartConfig = SupportSeparatedChartConfig()) -> None:
        super().__init__()
        self.config = config
        self.fields = _GeometryConditionedFields(config, config.chart_dim)

    def forward(
        self,
        relative_xyz_event: Tensor,
        normal_event: Tensor,
        window: Tensor,
        *,
        context_override: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if relative_xyz_event.ndim != 3 or relative_xyz_event.shape != normal_event.shape:
            raise ValueError("support-separated chart geometry must be BxKx3")
        if window.shape != relative_xyz_event.shape[:2]:
            raise ValueError("support-separated chart window must be BxK")
        geometry = torch.cat([relative_xyz_event, normal_event], dim=-1)
        context = self.fields.encode_context(geometry, window)
        basis = self.fields.decode_fields(
            geometry, context if context_override is None else context_override
        )
        return {"basis": basis, "context": context}

    def fit(
        self, basis: Tensor, window: Tensor, target: Tensor, valid: Tensor
    ) -> dict[str, Tensor]:
        weight = window * valid.to(window.dtype)
        code = weighted_ridge_code(basis, weight, target, ridge=self.config.ridge)
        reconstruction = reconstruct_basis(basis, code)
        return {
            "code": code,
            "reconstruction": reconstruction,
            "weight": weight,
            **weighted_basis_spectrum(basis, weight, epsilon=self.config.epsilon),
        }

    def normalized_emitted_profile(
        self, basis: Tensor, code: Tensor, window: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Decode a style and apply the support envelope exactly once."""

        if basis.shape[:2] != window.shape or basis.shape[0] != code.shape[0]:
            raise ValueError("support-separated deformation shape mismatch")
        raw = reconstruct_basis(basis, code)
        emitted = window * raw
        scale = _weighted_quantile(
            emitted.abs(), window, 0.95, epsilon=self.config.epsilon
        ).clamp_min(self.config.epsilon)
        return emitted / scale[:, None], scale

    def deform_support(
        self,
        basis: Tensor,
        code: Tensor,
        window: Tensor,
        spacing: Tensor,
        clean_normal: Tensor,
        severity: Tensor,
    ) -> dict[str, Tensor]:
        profile, profile_scale = self.normalized_emitted_profile(basis, code, window)
        if spacing.shape != profile.shape or clean_normal.shape[:2] != profile.shape:
            raise ValueError("support-separated deformation geometry shape mismatch")
        height = severity.reshape(-1, 1) * spacing * profile
        displacement = height[..., None] * clean_normal
        realized = _weighted_quantile(
            (height / spacing.clamp_min(self.config.epsilon)).abs(),
            window,
            0.95,
            epsilon=self.config.epsilon,
        )
        return {
            "profile": profile,
            "profile_scale": profile_scale,
            "height": height,
            "displacement": displacement,
            "realized_severity": realized,
        }


class AffineOneModeNormalResidualChart(nn.Module):
    """Predict a context mean profile plus one scalar-controlled style field."""

    def __init__(
        self,
        config: SupportSeparatedChartConfig = SupportSeparatedChartConfig(chart_dim=2),
    ) -> None:
        super().__init__()
        if config.chart_dim != 2:
            raise ValueError("affine mean-plus-one-mode chart has exactly two fields")
        self.config = config
        self.fields = _GeometryConditionedFields(config, 2)

    def forward(
        self,
        relative_xyz_event: Tensor,
        normal_event: Tensor,
        window: Tensor,
        *,
        context_override: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if relative_xyz_event.ndim != 3 or relative_xyz_event.shape != normal_event.shape:
            raise ValueError("affine chart geometry must be BxKx3")
        if window.shape != relative_xyz_event.shape[:2]:
            raise ValueError("affine chart window must be BxK")
        geometry = torch.cat([relative_xyz_event, normal_event], dim=-1)
        context = self.fields.encode_context(geometry, window)
        fields = self.fields.decode_fields(
            geometry, context if context_override is None else context_override
        )
        return {
            "mean_profile": fields[..., 0],
            "style_axis": fields[..., 1],
            "basis": fields,
            "context": context,
        }

    def fit(
        self,
        mean_profile: Tensor,
        style_axis: Tensor,
        window: Tensor,
        target: Tensor,
        valid: Tensor,
    ) -> dict[str, Tensor]:
        weight = window * valid.to(window.dtype)
        numerator = (weight * style_axis * (target - mean_profile)).sum(dim=1)
        denominator = (weight * style_axis.square()).sum(dim=1) + self.config.ridge
        coefficient = numerator / denominator
        reconstruction = mean_profile + coefficient[:, None] * style_axis
        basis = torch.stack([mean_profile, style_axis], dim=-1)
        return {
            "code": coefficient[:, None],
            "reconstruction": reconstruction,
            "weight": weight,
            **weighted_basis_spectrum(basis, weight, epsilon=self.config.epsilon),
        }


def weighted_huber_reconstruction_loss(
    reconstruction: Tensor,
    target: Tensor,
    weight: Tensor,
    *,
    epsilon: float,
) -> Tensor:
    point = F.huber_loss(reconstruction, target, reduction="none")
    return (point * weight).sum() / weight.sum().clamp_min(float(epsilon))


def spatially_disjoint_context_split(
    *,
    class_index: np.ndarray,
    source_index: np.ndarray,
    context_id: np.ndarray,
    support_indices: np.ndarray,
    validation_contexts_per_source: int = 3,
    maximum_overlap: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Select validation contexts and exclude train supports that overlap them."""

    class_array = np.asarray(class_index, dtype=np.int64)
    source_array = np.asarray(source_index, dtype=np.int64)
    context_array = np.asarray(context_id, dtype=np.int64)
    support_array = np.asarray(support_indices, dtype=np.int64)
    train_contexts: set[tuple[int, int]] = set()
    validation_contexts: set[tuple[int, int]] = set()
    groups: dict[str, object] = {}
    for class_value in np.unique(class_array):
        for source_value in np.unique(source_array[class_array == class_value]):
            selected_rows = np.flatnonzero(
                (class_array == class_value) & (source_array == source_value)
            )
            contexts = sorted(np.unique(context_array[selected_rows]).tolist())
            supports = []
            for context in contexts:
                row = selected_rows[context_array[selected_rows] == context][0]
                supports.append(set(map(int, support_array[row].tolist())))
            overlap = np.zeros((len(contexts), len(contexts)), dtype=np.float64)
            for left in range(len(contexts)):
                for right in range(left + 1):
                    denominator = max(len(supports[left]), 1)
                    value = len(supports[left] & supports[right]) / denominator
                    overlap[left, right] = overlap[right, left] = value
            best: tuple[int, tuple[int, ...], tuple[int, ...]] | None = None
            for validation_local in itertools.combinations(
                range(len(contexts)), int(validation_contexts_per_source)
            ):
                if any(
                    overlap[left, right] > float(maximum_overlap)
                    for left, right in itertools.combinations(validation_local, 2)
                ):
                    continue
                train_local = tuple(
                    index
                    for index in range(len(contexts))
                    if index not in validation_local
                    and max(overlap[index, value] for value in validation_local)
                    <= float(maximum_overlap)
                )
                candidate = (len(train_local), validation_local, train_local)
                if best is None or candidate[0] > best[0]:
                    best = candidate
            if best is None or not best[2]:
                raise RuntimeError("unable to construct a spatially disjoint context split")
            _, validation_local, train_local = best
            for index in validation_local:
                validation_contexts.add((int(class_value), int(contexts[index])))
            for index in train_local:
                train_contexts.add((int(class_value), int(contexts[index])))
            key = f"class{int(class_value)}_source{int(source_value)}"
            groups[key] = {
                "train_contexts": [int(contexts[index]) for index in train_local],
                "validation_contexts": [int(contexts[index]) for index in validation_local],
                "train_context_count": len(train_local),
                "validation_context_count": len(validation_local),
                "maximum_cross_overlap": float(
                    max(
                        overlap[train_index, validation_index]
                        for train_index in train_local
                        for validation_index in validation_local
                    )
                ),
            }
    train = np.asarray(
        [
            index
            for index, key in enumerate(zip(class_array, context_array, strict=True))
            if (int(key[0]), int(key[1])) in train_contexts
        ],
        dtype=np.int64,
    )
    validation = np.asarray(
        [
            index
            for index, key in enumerate(zip(class_array, context_array, strict=True))
            if (int(key[0]), int(key[1])) in validation_contexts
        ],
        dtype=np.int64,
    )
    return (
        train,
        validation,
        {
            "maximum_allowed_overlap": float(maximum_overlap),
            "validation_contexts_per_source": int(validation_contexts_per_source),
            "train_events": int(len(train)),
            "validation_events": int(len(validation)),
            "groups": groups,
        },
    )


def truncated_centered_pca(
    code: Tensor,
    *,
    maximum_rank: int,
    relative_eigenvalue_threshold: float = 1.0e-4,
) -> dict[str, Tensor | int]:
    """Fit centered PCA and drop unobservable code modes instead of clamping them."""

    if code.ndim != 2 or len(code) < 2:
        raise ValueError("truncated PCA requires an NxD code matrix")
    mean = code.mean(dim=0)
    centered = code - mean
    covariance = centered.T @ centered / float(len(code))
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order].clamp_min(0.0)
    eigenvectors = eigenvectors[:, order]
    observable = eigenvalues > (
        float(relative_eigenvalue_threshold) * eigenvalues[0].clamp_min(1.0e-12)
    )
    rank = min(int(observable.sum()), int(maximum_rank))
    if rank <= 0:
        raise ValueError("truncated PCA found no observable code mode")
    return {
        "mean": mean.float(),
        "components": eigenvectors[:, :rank].float(),
        "eigenvalues": eigenvalues.float(),
        "rank": rank,
    }


__all__ = [
    "AffineOneModeNormalResidualChart",
    "SupportSeparatedChartConfig",
    "SupportSeparatedNormalResidualChart",
    "fixed_residual_decomposition",
    "fixed_residual_shape_decomposition",
    "fixed_smooth_basis",
    "observable_code_projection",
    "reconstruct_basis",
    "spatially_disjoint_context_split",
    "truncated_centered_pca",
    "tail_gap_severity",
    "tail_contrast_profile",
    "weighted_basis_spectrum",
    "weighted_huber_reconstruction_loss",
    "weighted_ridge_code",
]
