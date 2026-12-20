"""Gradients for training."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from core.detection.leave_center_out_covariance import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from core.training import training_units as parent

FORMAT = "real3d12_ecrmf_lco_equivariant_covariance_feasibility_result_v1"
SEED = parent.SEED
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
GRADIENT_CLIP = 1.0
GRAPH_AMENDMENT_SHA256 = "0a1e8e23b1b3fb5e9c6dd02329bd2c35a5ce3e431fea40c7000977712dbe52e1"
MODEL_CONFIG = LeaveCenterOutCovarianceConfig()


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [row.clone() for row in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(list(state["torch_cuda"]))


def _forward(
    model: LeaveCenterOutEquivariantCovarianceField,
    batch: Mapping[str, torch.Tensor],
    **kwargs: object,
) -> dict[str, torch.Tensor]:
    with torch.autocast(device_type=batch["query_roles"].device.type, enabled=False):
        return model(
            batch["query_roles"].float(),
            batch["references"].float(),
            reference_valid=batch["reference_valid"],
            query_local_index=batch["query_local_index"],
            reference_local_index=batch["reference_local_index"],
            cross_reference_index=batch["cross_reference_index"],
            **kwargs,
        )


def _gradient_audit(
    model: LeaveCenterOutEquivariantCovarianceField,
) -> dict[str, Any]:
    required = {"local": False, "context": False, "covariance_head": False}
    nonfinite: list[str] = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not bool(torch.isfinite(gradient).all()):
            nonfinite.append(name)
            continue
        positive = float(gradient.abs().sum()) > 0.0
        for group in required:
            if name.startswith(group + ".") and positive:
                required[group] = True
    return {
        "required_groups": required,
        "all_required_groups_positive_finite": all(required.values()),
        "nonfinite_gradient_names": nonfinite,
    }
