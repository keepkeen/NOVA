"""Target-safe E(3)-equivariant conditional covariance for normal residuals.

The predictor intentionally excludes the query target coordinate and the
observed K1 residual.  It conditions only on the other K15 points in the frozen
query K16 graph, matched normal-reference K15 geometry, and their target-safe
local-centroid relation.  Mean is fixed to zero and the reference prior is
uniform so normal-only covariance feasibility is causally identifiable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LeaveCenterOutCovarianceConfig:
    """Frozen architecture contract for the normal-only covariance probe."""

    scalar_dim: int = 32
    radial_dim: int = 16
    hidden_dim: int = 64
    full_neighbours: int = 16
    reference_neighbours: int = 4
    chunk_points: int = 2048
    dropout: float = 0.0
    iso_log_ratio_limit: float = math.log(4.0)
    max_anisotropic_variance_ratio: float = 8.0
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        for name in (
            "scalar_dim",
            "radial_dim",
            "hidden_dim",
            "full_neighbours",
            "reference_neighbours",
            "chunk_points",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if int(self.full_neighbours) < 2:
            raise ValueError("leave-center-out graph needs at least one visible neighbour")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if float(self.iso_log_ratio_limit) <= 0.0:
            raise ValueError("iso_log_ratio_limit must be positive")
        if float(self.max_anisotropic_variance_ratio) <= 0.0:
            raise ValueError("max anisotropic variance ratio must be positive")
        if float(self.epsilon) <= 0.0:
            raise ValueError("epsilon must be positive")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> LeaveCenterOutCovarianceConfig:
        return cls(**dict(payload))


def _batch_gather(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Gather BxNxC point rows with a BxMxK index tensor."""

    if points.ndim < 3 or index.ndim != 3:
        raise ValueError("batch gather expects BxNx... and BxMxK")
    if int(points.shape[0]) != int(index.shape[0]):
        raise ValueError("batch gather batch mismatch")
    batch = torch.arange(points.shape[0], device=points.device)[:, None, None]
    return points[batch, index]


def _matched_reference_gather(
    values: torch.Tensor,
    index: torch.Tensor,
) -> torch.Tensor:
    """Gather BxRxNx... values with BxQxRxM reference indices."""

    if values.ndim < 3 or index.ndim != 4:
        raise ValueError("matched gather expects BxRxNx... and BxQxRxN")
    batch, references, points = values.shape[:3]
    if int(index.shape[0]) != int(batch) or int(index.shape[2]) != int(references):
        raise ValueError("matched reference gather shape mismatch")
    if int(index.min()) < 0 or int(index.max()) >= int(points):
        raise ValueError("matched reference index outside reference carrier")
    batch_index = torch.arange(batch, device=values.device)[:, None, None, None]
    reference_index = torch.arange(references, device=values.device)[None, None, :, None]
    return values[batch_index, reference_index, index]


class LeaveCenterOutLocalGeometry(nn.Module):
    """Shared target-safe local encoder for query and normal references."""

    def __init__(self, config: LeaveCenterOutCovarianceConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.radial = nn.Sequential(
            nn.Linear(1, config.radial_dim),
            nn.SiLU(),
            nn.Linear(config.radial_dim, config.radial_dim),
            nn.SiLU(),
        )
        self.scalar = nn.Sequential(
            nn.Linear(config.radial_dim * 3 + 2, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.scalar_dim),
            nn.LayerNorm(config.scalar_dim),
        )

    def visible_indices(
        self,
        local_index: torch.Tensor,
        points: int,
    ) -> torch.Tensor:
        index = torch.as_tensor(local_index, dtype=torch.long)
        if index.ndim != 3 or int(index.shape[1]) != int(points):
            raise ValueError("local graph must be BxNxK")
        if int(index.shape[2]) != int(self.config.full_neighbours):
            raise ValueError("local graph K differs from frozen contract")
        if int(index.min()) < 0 or int(index.max()) >= int(points):
            raise ValueError("local graph index outside point carrier")
        centre = torch.arange(points, device=index.device).reshape(1, points, 1)
        nonself = index != centre
        visible = int(self.config.full_neighbours) - 1
        if not bool((nonself.sum(dim=-1) == visible).all()):
            raise ValueError("every K16 row must contain exactly one self index")
        return index[nonself].reshape(index.shape[0], points, visible)

    def _chunk(
        self,
        xyz: torch.Tensor,
        visible_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        visible_xyz = _batch_gather(xyz, visible_index)
        centroid = visible_xyz.mean(dim=2)
        centred = visible_xyz - centroid[:, :, None]
        distance2 = centred.square().sum(dim=-1)
        radial = self.radial(torch.log1p(distance2)[..., None])
        moment = torch.einsum("bnki,bnkj->bnij", centred, centred) / float(visible_index.shape[-1])
        trace = moment.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        shape = moment / trace.clamp_min(self.config.epsilon)[..., None, None]
        frobenius = shape.square().sum(dim=(-2, -1)).sqrt()
        scalar = self.scalar(
            torch.cat(
                [
                    radial.mean(dim=2),
                    radial.std(dim=2, unbiased=False),
                    radial.max(dim=2).values,
                    torch.log1p(trace)[..., None],
                    frobenius[..., None],
                ],
                dim=-1,
            )
        )
        return {
            "scalar": scalar,
            "centroid": centroid,
            "moment": moment,
            "shape": shape,
            "trace": trace,
            "frobenius": frobenius,
        }

    def forward(
        self,
        xyz: torch.Tensor,
        local_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if xyz.ndim != 3 or int(xyz.shape[-1]) != 3:
            raise ValueError("local geometry expects BxNx3")
        batch, points, _ = xyz.shape
        index = torch.as_tensor(local_index, device=xyz.device, dtype=torch.long)
        visible = self.visible_indices(index, points)
        rows: dict[str, list[torch.Tensor]] = {
            "scalar": [],
            "centroid": [],
            "moment": [],
            "shape": [],
            "trace": [],
            "frobenius": [],
        }
        checkpoint_keys = tuple(rows)
        for start in range(0, points, int(self.config.chunk_points)):
            stop = min(start + int(self.config.chunk_points), points)
            visible_chunk = visible[:, start:stop]
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                values = checkpoint(
                    lambda carrier, index: tuple(
                        self._chunk(carrier, index)[key] for key in checkpoint_keys
                    ),
                    xyz,
                    visible_chunk,
                    use_reentrant=False,
                )
                current = dict(zip(checkpoint_keys, values, strict=True))
            else:
                current = self._chunk(xyz, visible_chunk)
            for key in rows:
                rows[key].append(current[key])
        output = {key: torch.cat(value, dim=1) for key, value in rows.items()}
        output["visible_index"] = visible
        if int(output["scalar"].shape[0]) != int(batch):
            raise RuntimeError("leave-center-out local batch drift")
        return output


class LeaveCenterOutEquivariantCovarianceField(nn.Module):
    """Zero-mean, uniform-mixture, target-safe anisotropic normal field."""

    def __init__(
        self,
        config: LeaveCenterOutCovarianceConfig | None = None,
        *,
        baseline_sigma: float,
    ) -> None:
        super().__init__()
        self.config = config or LeaveCenterOutCovarianceConfig()
        if not math.isfinite(float(baseline_sigma)) or float(baseline_sigma) <= 0.0:
            raise ValueError("baseline sigma must be finite and positive")
        self.register_buffer(
            "baseline_sigma", torch.tensor(float(baseline_sigma), dtype=torch.float32)
        )
        self.local = LeaveCenterOutLocalGeometry(self.config)
        invariants = 8
        self.context = nn.Sequential(
            nn.Linear(self.config.scalar_dim * 2 + invariants, self.config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(),
        )
        self.covariance_head = nn.Linear(self.config.hidden_dim, 4)
        nn.init.normal_(self.covariance_head.weight, mean=0.0, std=1.0e-3)
        with torch.no_grad():
            self.covariance_head.bias.copy_(torch.tensor([0.0, -8.0, -8.0, -8.0]))

    @staticmethod
    def _identity(
        value: torch.Tensor,
    ) -> torch.Tensor:
        return torch.eye(3, device=value.device, dtype=value.dtype)

    def encode_query_context(
        self,
        query_roles: torch.Tensor,
        query_local_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if query_roles.ndim != 4 or int(query_roles.shape[-1]) != 3:
            raise ValueError("query roles must be BxQxNx3")
        batch, roles, points, _ = query_roles.shape
        flat = query_roles.float().reshape(batch * roles, points, 3)
        index = torch.as_tensor(query_local_index, device=flat.device, dtype=torch.long).reshape(
            batch * roles, points, -1
        )
        local = self.local(flat, index)
        shapes = {
            "scalar": (batch, roles, points, self.config.scalar_dim),
            "centroid": (batch, roles, points, 3),
            "moment": (batch, roles, points, 3, 3),
            "shape": (batch, roles, points, 3, 3),
            "trace": (batch, roles, points),
            "frobenius": (batch, roles, points),
            "visible_index": (
                batch,
                roles,
                points,
                self.config.full_neighbours - 1,
            ),
        }
        return {key: local[key].reshape(shape) for key, shape in shapes.items()}

    def encode_reference_context(
        self,
        references: torch.Tensor,
        reference_local_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if references.ndim != 4 or int(references.shape[-1]) != 3:
            raise ValueError("references must be BxRxNx3")
        batch, references_count, points, _ = references.shape
        flat = references.float().reshape(batch * references_count, points, 3)
        index = torch.as_tensor(
            reference_local_index, device=flat.device, dtype=torch.long
        ).reshape(batch * references_count, points, -1)
        local = self.local(flat, index)
        shapes = {
            "scalar": (
                batch,
                references_count,
                points,
                self.config.scalar_dim,
            ),
            "centroid": (batch, references_count, points, 3),
            "moment": (batch, references_count, points, 3, 3),
            "shape": (batch, references_count, points, 3, 3),
            "trace": (batch, references_count, points),
            "frobenius": (batch, references_count, points),
            "visible_index": (
                batch,
                references_count,
                points,
                self.config.full_neighbours - 1,
            ),
        }
        return {key: local[key].reshape(shape) for key, shape in shapes.items()}

    def _matched_reference_context(
        self,
        reference_context: Mapping[str, torch.Tensor],
        k1_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            key: _matched_reference_gather(reference_context[key], k1_index)
            for key in ("scalar", "centroid", "moment", "shape", "trace", "frobenius")
        }

    def predict_covariance(
        self,
        query_context: Mapping[str, torch.Tensor],
        reference_context: Mapping[str, torch.Tensor],
        k1_index: torch.Tensor,
        *,
        query_permutation: torch.Tensor | None = None,
        remove_query_context: bool = False,
    ) -> dict[str, torch.Tensor]:
        matched = self._matched_reference_context(reference_context, k1_index)
        query_scalar = query_context["scalar"]
        query_shape = query_context["shape"]
        query_trace = query_context["trace"]
        query_frobenius = query_context["frobenius"]
        query_centroid = query_context["centroid"]
        points = int(query_scalar.shape[2])
        if query_permutation is not None:
            permutation = torch.as_tensor(
                query_permutation, device=query_scalar.device, dtype=torch.long
            )
            if permutation.shape != (points,):
                raise ValueError("query permutation must contain one index per point")
            query_scalar = query_scalar[:, :, permutation]
            query_shape = query_shape[:, :, permutation]
            query_trace = query_trace[:, :, permutation]
            query_frobenius = query_frobenius[:, :, permutation]
            query_centroid = query_centroid[:, :, permutation]
        batch, roles, _, scalar_dim = query_scalar.shape
        references_count = int(k1_index.shape[2])
        identity = self._identity(query_scalar)
        if remove_query_context:
            query_scalar = torch.zeros_like(query_scalar)
            query_shape = identity.reshape(1, 1, 1, 3, 3).expand_as(query_shape) / 3.0
            query_trace = torch.zeros_like(query_trace)
            query_frobenius = torch.full_like(query_frobenius, 1.0 / math.sqrt(3.0))
        query_scalar_expanded = query_scalar[:, :, None].expand(
            batch, roles, references_count, points, scalar_dim
        )
        query_shape_expanded = query_shape[:, :, None].expand(
            batch, roles, references_count, points, 3, 3
        )
        query_centroid_expanded = query_centroid[:, :, None].expand(
            batch, roles, references_count, points, 3
        )
        query_trace_expanded = query_trace[:, :, None].expand(
            batch, roles, references_count, points
        )
        query_frobenius_expanded = query_frobenius[:, :, None].expand(
            batch, roles, references_count, points
        )
        gap = matched["centroid"] - query_centroid_expanded
        if remove_query_context:
            gap = torch.zeros_like(gap)
        gap2 = gap.square().sum(dim=-1)
        gap_shape = (
            torch.einsum("...i,...j->...ij", gap, gap)
            / gap2.clamp_min(self.config.epsilon)[..., None, None]
        )
        gap_shape = torch.where(
            (gap2 > self.config.epsilon)[..., None, None],
            gap_shape,
            torch.zeros_like(gap_shape),
        )
        shape_alignment = (query_shape_expanded * matched["shape"]).sum(dim=(-2, -1))
        invariant = torch.stack(
            [
                torch.log1p(query_trace_expanded),
                torch.log1p(matched["trace"]),
                query_frobenius_expanded,
                matched["frobenius"],
                shape_alignment,
                torch.log1p(gap2),
                (query_shape_expanded * gap_shape).sum(dim=(-2, -1)),
                (matched["shape"] * gap_shape).sum(dim=(-2, -1)),
            ],
            dim=-1,
        )
        context = self.context(
            torch.cat([query_scalar_expanded, matched["scalar"], invariant], dim=-1)
        )
        raw = self.covariance_head(context)
        iso_log_ratio = float(self.config.iso_log_ratio_limit) * torch.tanh(raw[..., 0])
        iso_variance = self.baseline_sigma.square() * torch.exp(2.0 * iso_log_ratio)
        anisotropic_ratio = float(self.config.max_anisotropic_variance_ratio) * torch.sigmoid(
            raw[..., 1:]
        )
        anisotropic_variance = self.baseline_sigma.square() * anisotropic_ratio
        covariance = iso_variance[..., None, None] * identity
        covariance = covariance + anisotropic_variance[..., 0, None, None] * query_shape_expanded
        covariance = covariance + anisotropic_variance[..., 1, None, None] * matched["shape"]
        covariance = covariance + anisotropic_variance[..., 2, None, None] * gap_shape
        return {
            "covariance": covariance,
            "context": context,
            "raw_covariance_parameters": raw,
            "iso_log_ratio": iso_log_ratio,
            "iso_variance": iso_variance,
            "anisotropic_variance_ratio": anisotropic_ratio,
            "query_shape": query_shape_expanded,
            "reference_shape": matched["shape"],
            "gap_shape": gap_shape,
            "centroid_gap": gap,
        }

    def _component_nll(
        self,
        displacement: torch.Tensor,
        covariance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cholesky, info = torch.linalg.cholesky_ex(covariance)
        if bool((info != 0).any()):
            raise RuntimeError("predicted covariance is not SPD")
        solved = torch.cholesky_solve(displacement[..., None], cholesky).squeeze(-1)
        mahalanobis = (displacement * solved).sum(dim=-1)
        logdet = 2.0 * torch.log(cholesky.diagonal(dim1=-2, dim2=-1)).sum(dim=-1)
        nll = 0.5 * (mahalanobis + logdet + 3.0 * math.log(2.0 * math.pi))
        return nll, mahalanobis, logdet

    def score_from_covariance(
        self,
        displacement: torch.Tensor,
        covariance: torch.Tensor,
        reference_valid: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        component_nll, mahalanobis, logdet = self._component_nll(displacement, covariance)
        batch, roles, references_count, points = component_nll.shape
        if reference_valid is None:
            valid = torch.ones(
                (batch, roles, references_count, points),
                dtype=torch.bool,
                device=component_nll.device,
            )
        else:
            source = torch.as_tensor(reference_valid, device=component_nll.device, dtype=torch.bool)
            if source.shape != (batch, roles, references_count):
                raise ValueError("reference-valid shape mismatch")
            valid = source[..., None].expand(batch, roles, references_count, points)
        log_prior = -math.log(float(references_count))
        terms = (log_prior - component_nll).masked_fill(~valid, -torch.inf)
        conditional_nll = -torch.logsumexp(terms, dim=2)
        baseline_normalised = displacement / self.baseline_sigma
        baseline_component_nll = (
            0.5 * baseline_normalised.square().sum(dim=-1)
            + 3.0 * torch.log(self.baseline_sigma)
            + 1.5 * math.log(2.0 * math.pi)
        )
        baseline_terms = (log_prior - baseline_component_nll).masked_fill(~valid, -torch.inf)
        baseline_nll = -torch.logsumexp(baseline_terms, dim=2)
        posterior = torch.softmax(terms, dim=2)
        return {
            "component_nll": component_nll,
            "conditional_nll": conditional_nll,
            "baseline_component_nll": baseline_component_nll,
            "baseline_nll": baseline_nll,
            "mixture_gain": baseline_nll - conditional_nll,
            "posterior": posterior,
            "mahalanobis": mahalanobis,
            "logdet": logdet,
            "reference_valid": valid,
        }

    def trace_matched_isotropic_covariance(
        self,
        covariance: torch.Tensor,
    ) -> torch.Tensor:
        trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / 3.0
        return trace[..., None, None] * self._identity(covariance)

    def forward_training_score(
        self,
        query_roles: torch.Tensor,
        references: torch.Tensor,
        *,
        reference_valid: torch.Tensor | None,
        query_local_index: torch.Tensor,
        reference_local_index: torch.Tensor,
        cross_reference_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return only the exact mixture terms consumed by normal-only training."""

        if query_roles.ndim != 4 or references.ndim != 4:
            raise ValueError("query/reference carriers must be BxQ/RxNx3")
        if int(query_roles.shape[0]) != int(references.shape[0]):
            raise ValueError("query/reference batch mismatch")
        cross = torch.as_tensor(
            cross_reference_index,
            device=query_roles.device,
            dtype=torch.long,
        )
        if cross.ndim != 5 or int(cross.shape[-1]) != int(self.config.reference_neighbours):
            raise ValueError("cross-reference graph shape drift")
        k1 = cross[..., 0]
        query_context = self.encode_query_context(query_roles, query_local_index)
        reference_context = self.encode_reference_context(references, reference_local_index)
        predicted = self.predict_covariance(query_context, reference_context, k1)
        matched_reference_xyz = _matched_reference_gather(references, k1)
        fixed_displacement = (matched_reference_xyz - query_roles[:, :, None]).detach()
        score = self.score_from_covariance(
            fixed_displacement,
            predicted["covariance"],
            reference_valid,
        )
        return {
            "conditional_nll": score["conditional_nll"],
            "mixture_gain": score["mixture_gain"],
            "mahalanobis": score["mahalanobis"],
            "reference_valid": score["reference_valid"],
        }

    def forward_evidence_features(
        self,
        query_roles: torch.Tensor,
        references: torch.Tensor,
        *,
        reference_valid: torch.Tensor | None,
        query_local_index: torch.Tensor,
        reference_local_index: torch.Tensor,
        cross_reference_index: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return the exact normal/evidence tensors without diagnostic eigensolves."""

        if query_roles.ndim != 4 or references.ndim != 4:
            raise ValueError("query/reference carriers must be BxQ/RxNx3")
        if int(query_roles.shape[0]) != int(references.shape[0]):
            raise ValueError("query/reference batch mismatch")
        cross = torch.as_tensor(
            cross_reference_index,
            device=query_roles.device,
            dtype=torch.long,
        )
        if cross.ndim != 5 or int(cross.shape[-1]) != int(self.config.reference_neighbours):
            raise ValueError("cross-reference graph shape drift")
        k1 = cross[..., 0]
        query_context = self.encode_query_context(query_roles, query_local_index)
        reference_context = self.encode_reference_context(references, reference_local_index)
        predicted = self.predict_covariance(query_context, reference_context, k1)
        matched_reference_xyz = _matched_reference_gather(references, k1)
        fixed_displacement = (matched_reference_xyz - query_roles[:, :, None]).detach()
        score = self.score_from_covariance(
            fixed_displacement,
            predicted["covariance"],
            reference_valid,
        )
        return {
            **predicted,
            **score,
            "fixed_displacement": fixed_displacement,
            "query_context": query_context,
            "reference_context": reference_context,
            "k1_index": k1,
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
        query_permutation: torch.Tensor | None = None,
        remove_query_context: bool = False,
    ) -> dict[str, torch.Tensor]:
        if query_roles.ndim != 4 or references.ndim != 4:
            raise ValueError("query/reference carriers must be BxQ/RxNx3")
        if int(query_roles.shape[0]) != int(references.shape[0]):
            raise ValueError("query/reference batch mismatch")
        cross = torch.as_tensor(
            cross_reference_index,
            device=query_roles.device,
            dtype=torch.long,
        )
        if cross.ndim != 5 or int(cross.shape[-1]) != int(self.config.reference_neighbours):
            raise ValueError("cross-reference graph shape drift")
        k1 = cross[..., 0]
        query_context = self.encode_query_context(query_roles, query_local_index)
        reference_context = self.encode_reference_context(references, reference_local_index)
        predicted = self.predict_covariance(
            query_context,
            reference_context,
            k1,
            query_permutation=query_permutation,
            remove_query_context=remove_query_context,
        )
        matched_reference_xyz = _matched_reference_gather(references, k1)
        fixed_displacement = (matched_reference_xyz - query_roles[:, :, None]).detach()
        score = self.score_from_covariance(
            fixed_displacement,
            predicted["covariance"],
            reference_valid,
        )
        isotropic_covariance = self.trace_matched_isotropic_covariance(predicted["covariance"])
        isotropic_score = self.score_from_covariance(
            fixed_displacement,
            isotropic_covariance,
            reference_valid,
        )
        eigenvalues = torch.linalg.eigvalsh(predicted["covariance"])
        anisotropy_ratio = eigenvalues[..., -1] / eigenvalues[..., 0].clamp_min(self.config.epsilon)
        return {
            **predicted,
            **score,
            "fixed_displacement": fixed_displacement,
            "zero_mean": torch.zeros_like(fixed_displacement),
            "uniform_prior": torch.full_like(
                score["component_nll"],
                1.0 / float(references.shape[1]),
            ),
            "isotropic_covariance": isotropic_covariance,
            "isotropic_conditional_nll": isotropic_score["conditional_nll"],
            "anisotropic_gain": (isotropic_score["conditional_nll"] - score["conditional_nll"]),
            "covariance_eigenvalues": eigenvalues,
            "anisotropy_ratio": anisotropy_ratio,
            "query_context": query_context,
            "reference_context": reference_context,
            "k1_index": k1,
        }
