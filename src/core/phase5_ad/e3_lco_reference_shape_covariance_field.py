"""Reference-shape-only projection of the LCO covariance field.

The module preserves the exact encoder/context/head parameterisation and state
dict of :class:`LeaveCenterOutEquivariantCovarianceField`, but restricts the
SPD basis used for likelihood scoring to

``isotropic_variance * I + reference_shape_variance * reference_shape``.

This lets a frozen full-field checkpoint be evaluated or continued without a
lossy parameter conversion while removing the query-shape and centroid-gap
rank-one paths that showed no transferable Real3D utility.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutEquivariantCovarianceField,
)

REFERENCE_SHAPE_BASIS_CONTRACT = "isotropic_plus_matched_reference_shape_v1"


class ReferenceShapeOnlyCovarianceField(LeaveCenterOutEquivariantCovarianceField):
    """State-compatible LCO field scored with the reference-shape SPD basis."""

    basis_contract = REFERENCE_SHAPE_BASIS_CONTRACT

    def predict_covariance(
        self,
        query_context: Mapping[str, torch.Tensor],
        reference_context: Mapping[str, torch.Tensor],
        k1_index: torch.Tensor,
        *,
        query_permutation: torch.Tensor | None = None,
        remove_query_context: bool = False,
    ) -> dict[str, torch.Tensor]:
        predicted = super().predict_covariance(
            query_context,
            reference_context,
            k1_index,
            query_permutation=query_permutation,
            remove_query_context=remove_query_context,
        )
        identity = self._identity(predicted["iso_variance"])
        reference_ratio = predicted["anisotropic_variance_ratio"][..., 1]
        reference_variance = self.baseline_sigma.square() * reference_ratio
        covariance = predicted["iso_variance"][..., None, None] * identity
        covariance = covariance + reference_variance[..., None, None] * predicted["reference_shape"]
        return {
            **predicted,
            "covariance": covariance,
            "active_reference_shape_variance": reference_variance,
            "basis_contract": REFERENCE_SHAPE_BASIS_CONTRACT,
        }
