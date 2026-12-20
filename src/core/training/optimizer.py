"""Optimizer for training."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import torch

from core.training import digests as old_compare
from core.training import gradients as normal
from core.training import training_units as parent

FORMAT = "real3d12_ecrmf_lco_covariance_synthesis_source_comparison_training_v1"
STAGE_A_BRANCH_FORMAT = "real3d12_ecrmf_lco_covariance_shared_stage_a_branch_v1"

SEED = normal.SEED
CLASSES = tuple(parent.CLASSES)
STAGE_A_UPDATES = 768
STAGE_B_EPOCHS = 8
STAGE_B_UPDATES_PER_EPOCH = 192
STAGE_B_UPDATES = 1536
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
INITIAL_LR = 3.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
CLEAN_GAIN_MARGIN = 0.05
GRAPH_AMENDMENT_SHA256 = normal.GRAPH_AMENDMENT_SHA256


def _model_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    return old_compare._model_state_sha256(state)


def _payload_sha256(payload: Any) -> str:
    return old_compare._torch_payload_sha256(payload)


def _rng_sha256(state: Mapping[str, Any]) -> str:
    return _payload_sha256(state)


class StageBCosineAdamW:
    """Fresh branch-local AdamW with a frozen 1536-update cosine schedule."""

    def __init__(self, parameters: Any) -> None:
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=INITIAL_LR,
            weight_decay=WEIGHT_DECAY,
        )
        self.used_learning_rates: list[float] = []

    @staticmethod
    def _learning_rate(update: int) -> float:
        return INITIAL_LR * 0.5 * (1.0 + math.cos(math.pi * int(update) / STAGE_B_UPDATES))

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def step(self) -> float:
        update = len(self.used_learning_rates)
        if update >= STAGE_B_UPDATES:
            raise RuntimeError("Stage-B optimizer exceeds frozen 1536-update schedule")
        lr = self._learning_rate(update)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.used_learning_rates.append(lr)
        next_lr = self._learning_rate(update + 1)
        for group in self.optimizer.param_groups:
            group["lr"] = next_lr
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "used_learning_rates": list(self.used_learning_rates),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if set(payload) != {"optimizer", "used_learning_rates"}:
            raise RuntimeError("Stage-B optimizer state schema drift")
        used = [float(value) for value in payload["used_learning_rates"]]
        expected = [self._learning_rate(index) for index in range(len(used))]
        if len(used) > STAGE_B_UPDATES or any(
            abs(left - right) > 1.0e-15 for left, right in zip(used, expected)
        ):
            raise RuntimeError("Stage-B optimizer cosine history drift")
        self.optimizer.load_state_dict(copy.deepcopy(dict(payload["optimizer"])))
        self.used_learning_rates = used
        for group in self.optimizer.param_groups:
            group["lr"] = self._learning_rate(len(used))

    def audit(self) -> dict[str, Any]:
        expected = [self._learning_rate(index) for index in range(len(self.used_learning_rates))]
        return {
            "updates": len(self.used_learning_rates),
            "formula_max_abs_error": max(
                [abs(a - b) for a, b in zip(self.used_learning_rates, expected)] or [0.0]
            ),
            "strictly_nonincreasing": all(
                right <= left
                for left, right in zip(self.used_learning_rates, self.used_learning_rates[1:])
            ),
            "next_learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }
