"""Refinement for training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from core.detection.leave_center_out_covariance import (
    LeaveCenterOutEquivariantCovarianceField,
)
from core.detection.tail_calibration import (
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
    conditional_tail_point_score,
    top_fraction_mean,
)
from core.training import gradients as normal
from core.training import optimizer as predecessor
from core.training import training_units as parent

FORMAT = "real3d12_ecrmf_lco_conditional_tail_flow_repair_training_v1"

SEED = 20260812
CLASSES = tuple(parent.CLASSES)
STAGE_B_EPOCHS = 8
STAGE_B_UPDATES_PER_EPOCH = 192
STAGE_B_UPDATES = 1536
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
INITIAL_LR = 3.0e-4
GRADIENT_CLIP = 1.0
TEMPERATURE = 0.10
CLEAN_GAIN_MARGIN = 0.05
NORMAL_OBJECT_TARGET = 1.0
PARENT_BRANCH_SHA256 = "5093ad4219f16d8f8682129aae201474820f795553bab44835d56ce8d0e211cb"
PARENT_MODEL_STATE_SHA256 = "7e7a98ee142ae5e49dc3d55c6e0edf0635d66a6f7b43428d4051ed48855ae0be"
PARENT_RNG_STATE_SHA256 = "235c77d75952fc7d4a6da1e87c379d7649c9e54cf8f16dfb772367625167773d"


@dataclass(frozen=True)
class Config:
    flow_cache_root: str
    flow_cache_manifest: str
    flow_cache_audit: str
    flow_selection: str
    parent_stage_a_branch: str
    normal_preregistration: str
    graph_amendment: str
    successor_preregistration: str
    output_dir: str
    classes: tuple[str, ...]
    mode: str
    seed: int = SEED
    device: str = "cuda:0"
    log_every: int = 24


def _sha256(path: Path) -> str:
    return parent._sha256(Path(path))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    parent._write_json(path, payload)


def _model_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    return predecessor._model_state_sha256(state)


def _payload_sha256(payload: Any) -> str:
    return predecessor._payload_sha256(payload)


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(parent._sanitize(payload), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _capture_rng_state() -> dict[str, Any]:
    return normal._capture_rng_state()


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    normal._restore_rng_state(state)


def _soft_margin(value: torch.Tensor) -> torch.Tensor:
    return TEMPERATURE * F.softplus(value / TEMPERATURE)


def _load_parent_branch(cfg: Config) -> dict[str, Any]:
    branch = torch.load(Path(cfg.parent_stage_a_branch), map_location="cpu", weights_only=False)
    if (
        branch.get("format") != predecessor.STAGE_A_BRANCH_FORMAT
        or branch.get("status") != "COMPLETE / NORMAL FEASIBILITY PASSED"
        or int(branch.get("stage_a_updates", -1)) != predecessor.STAGE_A_UPDATES
        or branch.get("model_state_sha256") != PARENT_MODEL_STATE_SHA256
        or branch.get("rng_state_sha256") != PARENT_RNG_STATE_SHA256
        or not all(branch.get("gates", {}).values())
        or branch.get("model_config") != normal.MODEL_CONFIG.as_dict()
    ):
        raise RuntimeError("invalid frozen parent LCO Stage-A branch")
    if _model_state_sha256(branch["model_state"]) != PARENT_MODEL_STATE_SHA256:
        raise RuntimeError("parent model-state payload SHA drift")
    if predecessor._rng_sha256(branch["rng_state"]) != PARENT_RNG_STATE_SHA256:
        raise RuntimeError("parent RNG-state payload SHA drift")
    return branch


def _restore_model_optimizer(
    branch: Mapping[str, Any],
    device: torch.device,
) -> tuple[
    LeaveCenterOutEquivariantCovarianceField,
    predecessor.StageBCosineAdamW,
    dict[str, Any],
]:
    model = LeaveCenterOutEquivariantCovarianceField(
        normal.MODEL_CONFIG,
        baseline_sigma=float(branch["baseline_sigma"]),
    ).to(device)
    model.load_state_dict(branch["model_state"], strict=True)
    optimizer = predecessor.StageBCosineAdamW(model.parameters())
    _restore_rng_state(branch["rng_state"])
    audit = {
        "model_state_sha256": _model_state_sha256(model.state_dict()),
        "optimizer_state_sha256": _payload_sha256(optimizer.state_dict()),
        "rng_state_sha256": predecessor._rng_sha256(_capture_rng_state()),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "optimizer_moment_parameter_count": len(optimizer.optimizer.state),
        "next_learning_rate": float(optimizer.optimizer.param_groups[0]["lr"]),
    }
    if (
        audit["model_state_sha256"] != PARENT_MODEL_STATE_SHA256
        or audit["rng_state_sha256"] != PARENT_RNG_STATE_SHA256
        or audit["optimizer_updates"] != 0
        or audit["optimizer_moment_parameter_count"] != 0
        or audit["next_learning_rate"] != INITIAL_LR
    ):
        raise RuntimeError(f"conditional-tail initial branch audit failed: {audit}")
    return model, optimizer, audit


def _model_output(
    model: LeaveCenterOutEquivariantCovarianceField,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return normal._forward(model, batch)


def _raw_tail(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return best_reference_tail_energy(
        output["mahalanobis"],
        output["reference_valid"],
        reference_dim=2,
    )


def _raw_k1(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(output["fixed_displacement"], dim=-1).amin(dim=2)


def _score_rows(
    output: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
) -> dict[str, torch.Tensor]:
    raw_tail = _raw_tail(output)
    return {
        "raw_tail": raw_tail,
        "z": calibrated_tail_z(raw_tail, calibration),
        "point_score": conditional_tail_point_score(raw_tail, calibration),
        "raw_k1": _raw_k1(output),
    }


def _scan_loss(
    output: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows = _score_rows(output, calibration)
    z = rows["z"][:, 0]
    object_scan = top_fraction_mean(rows["point_score"][:, 0], 0.01)
    gain = output["mixture_gain"][:, 0]
    gain_loss = F.relu(CLEAN_GAIN_MARGIN - gain).mean()
    point_negative = _soft_margin(z).mean()
    scan_tail = _soft_margin(object_scan - NORMAL_OBJECT_TARGET).mean()
    total = gain_loss + 0.25 * point_negative + scan_tail
    return total, {
        "total": total.detach(),
        "normal_gain": gain.mean().detach(),
        "gain_loss": gain_loss.detach(),
        "point_negative": point_negative.detach(),
        "scan_tail": scan_tail.detach(),
        "object_scan": object_scan.mean().detach(),
        "anisotropic_gain_normal": output["anisotropic_gain"][:, 0].mean().detach(),
    }
