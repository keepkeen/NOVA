#!/usr/bin/env python3
"""Train matched spatial conditional-tail v2 upper-bound arms."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from core.phase5_ad.e3_lco_conditional_tail import (
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
)
from core.phase5_ad.e3_lco_reference_shape_covariance_field import (
    REFERENCE_SHAPE_BASIS_CONTRACT,
    ReferenceShapeOnlyCovarianceField,
)
from core.phase5_ad.e3_lco_spatial_conditional_tail import (
    spatial_candidate_label_masks,
    spatial_object_score,
    spatial_point_latent,
    spatial_point_map,
)
from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import run_real3d12_ecrmf_lco_conditional_tail_flow_repair as parent
from entries import run_real3d12_ecrmf_leave_center_out_covariance_feasibility as normal
from entries import select_real3d12_ecrmf_lco_spatial_tail_v2_score as selector

FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_training_v1"
CALIBRATION_FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_calibration_v1"
PREFLIGHT_FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_preflight_v1"
LAST_FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_last_v1"
CHECKPOINT_FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_checkpoint_v1"

SEED = 20260812
CLASSES = tuple(parent.CLASSES)
ARMS = ("full", "reference_shape")
EPOCHS = 4
UPDATES_PER_EPOCH = 192
TOTAL_UPDATES = EPOCHS * UPDATES_PER_EPOCH
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
INITIAL_LR = 3.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
TEMPERATURE = 0.10
CLEAN_GAIN_MARGIN = 0.05
POSITIVE_MARGIN = 1.0
PAIR_MARGIN = 0.5
OBJECT_MARGIN = 0.5
CALIBRATION_POINT_STRIDE = 8

PARENT_CHECKPOINT_SHA256 = "f1ca54e62df4bc451fca7960807ba4598527d227d72c4dabb632e02ae051e114"
PARENT_AUDIT_SHA256 = "aec45cf3e13518988b92497134548f39cb3b5856fee07f1b9d9bbb9fc41b5d77"
TRAINING_PROTOCOL_SHA256 = "a656f5af0d6aee5b88f5eebcbebdd8d5711950e106861a2a2844d77f857cfb9a"


@dataclass(frozen=True)
class Config:
    flow_cache_root: str
    flow_cache_manifest: str
    flow_cache_audit: str
    flow_selection: str
    parent_checkpoint: str
    parent_last: str
    parent_calibration: str
    parent_audit: str
    score_selection: str
    training_protocol: str
    output_dir: str
    classes: tuple[str, ...]
    arm: str
    mode: str
    seed: int = SEED
    device: str = "cuda:0"
    log_every: int = 24


def _parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-cache-root", required=True)
    parser.add_argument("--flow-cache-manifest", required=True)
    parser.add_argument("--flow-cache-audit", required=True)
    parser.add_argument("--flow-selection", required=True)
    parser.add_argument("--parent-checkpoint", required=True)
    parser.add_argument("--parent-last", required=True)
    parser.add_argument("--parent-calibration", required=True)
    parser.add_argument("--parent-audit", required=True)
    parser.add_argument("--score-selection", required=True)
    parser.add_argument("--training-protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--mode", choices=("calibrate", "preflight", "train"), required=True)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return Config(**values)


def _sha256(path: Path) -> str:
    return parent._sha256(Path(path))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(parent.parent._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _soft_margin(value: torch.Tensor) -> torch.Tensor:
    return TEMPERATURE * F.softplus(value / TEMPERATURE)


def _arm_root(cfg: Config) -> Path:
    return Path(cfg.output_dir) / "arms" / cfg.arm


def _validate(cfg: Config) -> torch.device:
    if cfg.classes != CLASSES or cfg.arm not in ARMS or int(cfg.seed) != SEED:
        raise RuntimeError("spatial-v2 class/arm/seed contract drift")
    frozen = {
        Path(cfg.parent_checkpoint): PARENT_CHECKPOINT_SHA256,
        Path(cfg.parent_audit): PARENT_AUDIT_SHA256,
        Path(cfg.training_protocol): TRAINING_PROTOCOL_SHA256,
        Path(cfg.flow_cache_manifest): parent.FLOW_MANIFEST_SHA256,
        Path(cfg.flow_cache_audit): parent.FLOW_AUDIT_SHA256,
        Path(cfg.flow_selection): parent.FLOW_SELECTION_SHA256,
    }
    for path, expected in frozen.items():
        if _sha256(path) != expected:
            raise RuntimeError(f"spatial-v2 frozen SHA drift: {path}")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("spatial-v2 training requires CUDA")
    return device


def _load_selection(cfg: Config) -> dict[str, Any]:
    row = json.loads(Path(cfg.score_selection).read_text(encoding="utf-8"))
    if (
        row.get("format") != selector.FORMAT
        or row.get("status") != "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1"
        or row.get("point_candidate") != selector.EXPECTED_POINT_CANDIDATE
        or row.get("object_candidate") != selector.EXPECTED_OBJECT_CANDIDATE
        or row.get("object_pooling") != selector.EXPECTED_OBJECT_POOLING
        or row.get("point_selection_rule") != selector.POINT_SELECTION_RULE
        or row.get("object_selection_rule") != selector.OBJECT_SELECTION_RULE
        or row.get("selection_rule") != selector.SELECTION_RULE
        or row.get("rank_fusion_considered") is not False
        or row.get("class_specific_rule_considered") is not False
        or row.get("training_protocol_sha256") != TRAINING_PROTOCOL_SHA256
        or row.get("cluster_result_sha256") != selector.EXPECTED_CLUSTER_RESULT_SHA256
        or row.get("score_amendment_sha256") != selector.EXPECTED_SCORE_AMENDMENT_SHA256
    ):
        raise RuntimeError("invalid spatial-v2 score selection")
    return row


def _normal_store(cfg: Config) -> normal.NormalOnlyStore:
    return normal.NormalOnlyStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )


def _flow_store(cfg: Config) -> parent.parent.E3RMFStore:
    return parent.parent.E3RMFStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )


def _model_for_arm(
    arm: str,
    config: LeaveCenterOutCovarianceConfig,
    baseline_sigma: float,
) -> LeaveCenterOutEquivariantCovarianceField:
    if arm == "full":
        return LeaveCenterOutEquivariantCovarianceField(config, baseline_sigma=baseline_sigma)
    if arm == "reference_shape":
        return ReferenceShapeOnlyCovarianceField(config, baseline_sigma=baseline_sigma)
    raise ValueError(f"unknown spatial-v2 arm: {arm}")


def _load_parent_payloads(cfg: Config) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint = torch.load(Path(cfg.parent_checkpoint), map_location="cpu", weights_only=False)
    last = torch.load(Path(cfg.parent_last), map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format") != parent.CHECKPOINT_FORMAT
        or checkpoint.get("status") != "COMPLETE / FIXED EPOCH 8"
        or int(checkpoint.get("stage_b_updates", -1)) != parent.STAGE_B_UPDATES
        or checkpoint.get("checkpoint_rule") != "fixed_stageB_epoch8_no_selection"
        or last.get("format") != parent.LAST_FORMAT
        or int(last.get("epoch", -1)) != parent.STAGE_B_EPOCHS
    ):
        raise RuntimeError("invalid spatial-v2 parent checkpoint lineage")
    if parent._model_state_sha256(checkpoint["model_state"]) != parent._model_state_sha256(
        last["model_state"]
    ):
        raise RuntimeError("parent checkpoint/last model-state mismatch")
    parent_calibration_sha = _sha256(Path(cfg.parent_calibration))
    if checkpoint.get("calibration_sha256") != parent_calibration_sha:
        raise RuntimeError("parent calibration SHA drift")
    return checkpoint, last


def _fresh_model_optimizer(
    cfg: Config,
    device: torch.device,
) -> tuple[
    LeaveCenterOutEquivariantCovarianceField,
    CosineAdamW,
    dict[str, Any],
]:
    checkpoint, last = _load_parent_payloads(cfg)
    model_config = LeaveCenterOutCovarianceConfig.from_mapping(checkpoint["model_config"])
    model = _model_for_arm(cfg.arm, model_config, float(checkpoint["baseline_sigma"])).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    parent._restore_rng_state(last["rng_state"])
    optimizer = CosineAdamW(model.parameters())
    audit = {
        "model_state_sha256": parent._model_state_sha256(model.state_dict()),
        "optimizer_state_sha256": parent._payload_sha256(optimizer.state_dict()),
        "rng_state_sha256": parent.predecessor._rng_sha256(parent._capture_rng_state()),
        "optimizer_updates": 0,
        "optimizer_moment_parameter_count": len(optimizer.optimizer.state),
        "next_learning_rate": float(optimizer.optimizer.param_groups[0]["lr"]),
        "basis_contract": (
            "full_query_reference_gap_v1" if cfg.arm == "full" else REFERENCE_SHAPE_BASIS_CONTRACT
        ),
    }
    if audit["optimizer_moment_parameter_count"] != 0 or audit["next_learning_rate"] != INITIAL_LR:
        raise RuntimeError("spatial-v2 fresh optimizer audit failed")
    return model, optimizer, audit


class CosineAdamW:
    """Fresh matched 768-update AdamW schedule for both spatial-v2 arms."""

    def __init__(self, parameters: Any) -> None:
        self.optimizer = torch.optim.AdamW(parameters, lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
        self.used_learning_rates: list[float] = []

    @staticmethod
    def _learning_rate(update: int) -> float:
        return INITIAL_LR * 0.5 * (1.0 + math.cos(math.pi * int(update) / TOTAL_UPDATES))

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def step(self) -> float:
        update = len(self.used_learning_rates)
        if update >= TOTAL_UPDATES:
            raise RuntimeError("spatial-v2 optimizer exceeds frozen schedule")
        learning_rate = self._learning_rate(update)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.optimizer.step()
        self.used_learning_rates.append(learning_rate)
        for group in self.optimizer.param_groups:
            group["lr"] = self._learning_rate(update + 1)
        return learning_rate

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "used_learning_rates": list(self.used_learning_rates),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        used = [float(value) for value in payload["used_learning_rates"]]
        expected = [self._learning_rate(index) for index in range(len(used))]
        if len(used) > TOTAL_UPDATES or any(
            abs(left - right) > 1.0e-15 for left, right in zip(used, expected)
        ):
            raise RuntimeError("spatial-v2 optimizer history drift")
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


def _forward(
    model: LeaveCenterOutEquivariantCovarianceField,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return normal._forward(model, batch)


def _raw_tail(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return best_reference_tail_energy(
        output["mahalanobis"], output["reference_valid"], reference_dim=2
    )


def _score_rows(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    raw = _raw_tail(output)
    z = calibrated_tail_z(raw, calibration)
    local_index = batch["query_local_index"]
    point_score = spatial_point_map(z, local_index, str(selection["point_candidate"]))
    object_point = spatial_point_map(z, local_index, str(selection["object_candidate"]))
    object_score = spatial_object_score(object_point, str(selection["object_pooling"]))
    point_latent = spatial_point_latent(z, local_index, str(selection["point_candidate"]))
    return {
        "raw_tail": raw,
        "z": z,
        "point_latent": point_latent,
        "point_score": point_score,
        "object_point": object_point,
        "object_score": object_score,
    }


def _load_parent_partitions(cfg: Config) -> dict[str, Any]:
    row = json.loads(Path(cfg.parent_calibration).read_text(encoding="utf-8"))
    if (
        row.get("format") != parent.CALIBRATION_FORMAT
        or row.get("status") != "COMPLETE / FROZEN BEFORE STAGE-B UPDATE 1"
        or set(row.get("partitions", {})) != set(CLASSES)
    ):
        raise RuntimeError("invalid parent normal calibration partition")
    return dict(row["partitions"])


@torch.inference_mode()
def _calibrate(cfg: Config, device: torch.device) -> Path:
    output_path = _arm_root(cfg) / "calibration.json"
    if output_path.is_file():
        return output_path
    selection = _load_selection(cfg)
    partitions = _load_parent_partitions(cfg)
    model, _, initial_audit = _fresh_model_optimizer(cfg, device)
    model.eval()
    store = _normal_store(cfg)
    raw_rows: list[np.ndarray] = []
    for cell in store.cells:
        indices = [int(value) for value in partitions[cell.class_name]["calibration_indices"]]
        for start in range(0, len(indices), 4):
            batch = cell.batch("val", indices[start : start + 4], device)
            raw = _raw_tail(_forward(model, batch))
            raw_rows.append(raw[..., ::CALIBRATION_POINT_STRIDE].cpu().numpy().reshape(-1))
    raw_values = np.concatenate(raw_rows).astype(np.float64)
    calibration = LCOConditionalTailCalibration(
        q90=float(np.quantile(raw_values, 0.90)),
        q99=float(np.quantile(raw_values, 0.99)),
    )
    object_scores: list[float] = []
    for cell in store.cells:
        indices = [int(value) for value in partitions[cell.class_name]["calibration_indices"]]
        for start in range(0, len(indices), 4):
            batch = cell.batch("val", indices[start : start + 4], device)
            rows = _score_rows(_forward(model, batch), batch, calibration, selection)
            object_scores.extend(float(value) for value in rows["object_score"][0].cpu())
    object_target_q95 = float(np.quantile(np.asarray(object_scores), 0.95))
    result = {
        "format": CALIBRATION_FORMAT,
        "status": "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1",
        "arm": cfg.arm,
        "calibration": calibration.as_dict(),
        "normal_object_target_q95": object_target_q95,
        "normal_object_score_count": len(object_scores),
        "calibration_point_stride": CALIBRATION_POINT_STRIDE,
        "partitions": partitions,
        "score_selection_sha256": _sha256(Path(cfg.score_selection)),
        "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "initial_audit": initial_audit,
        "official_labels_loaded": False,
    }
    _write_json(output_path, result)
    return output_path


def _load_calibration(
    cfg: Config,
) -> tuple[dict[str, Any], LCOConditionalTailCalibration]:
    path = _arm_root(cfg) / "calibration.json"
    row = json.loads(path.read_text(encoding="utf-8"))
    if (
        row.get("format") != CALIBRATION_FORMAT
        or row.get("status") != "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1"
        or row.get("arm") != cfg.arm
        or row.get("score_selection_sha256") != _sha256(Path(cfg.score_selection))
    ):
        raise RuntimeError("invalid spatial-v2 calibration")
    return row, LCOConditionalTailCalibration.from_mapping(row["calibration"])


def _pair_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    normal_object_target: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows = _score_rows(output, batch, calibration, selection)
    latent = rows["point_latent"]
    if latent.ndim != 3 or int(latent.shape[1]) != 3:
        raise ValueError("spatial-v2 pair loss expects anomaly/clean/scan roles")
    labels = torch.as_tensor(batch["labels"][:, 0], device=latent.device, dtype=torch.bool)
    masks = spatial_candidate_label_masks(
        labels,
        batch["query_local_index"][:, 0],
        str(selection["point_candidate"]),
    )
    changed = masks["changed"]
    far = masks["far"]
    if not bool(changed.any()) or not bool(far.any()):
        raise RuntimeError("spatial-v2 pair requires changed and far points")
    anomaly, clean = latent[:, 0], latent[:, 1]
    positive = _soft_margin(POSITIVE_MARGIN - anomaly[changed]).mean()
    negative = _soft_margin(torch.cat([clean.reshape(-1), anomaly[far]])).mean()
    point_pair = _soft_margin(PAIR_MARGIN + clean[changed] - anomaly[changed]).mean()
    object_anomaly = rows["object_score"][:, 0]
    object_clean = rows["object_score"][:, 1]
    object_scan = rows["object_score"][:, 2]
    object_clean_pair = _soft_margin(OBJECT_MARGIN + object_clean - object_anomaly).mean()
    object_scan_pair = _soft_margin(OBJECT_MARGIN + object_scan - object_anomaly).mean()
    clean_tail = _soft_margin(object_clean - float(normal_object_target)).mean()
    scan_tail = _soft_margin(object_scan - float(normal_object_target)).mean()
    normal_gain = torch.cat(
        [
            output["mixture_gain"][:, 1].reshape(-1),
            output["mixture_gain"][:, 2].reshape(-1),
        ]
    )
    gain_loss = F.relu(CLEAN_GAIN_MARGIN - normal_gain).mean()
    total = (
        gain_loss
        + positive
        + 0.50 * negative
        + 0.50 * point_pair
        + 0.50 * object_clean_pair
        + object_scan_pair
        + 0.25 * clean_tail
        + 0.75 * scan_tail
    )
    return total, {
        "total": total.detach(),
        "normal_gain": normal_gain.mean().detach(),
        "gain_loss": gain_loss.detach(),
        "positive": positive.detach(),
        "negative": negative.detach(),
        "point_pair": point_pair.detach(),
        "object_clean_pair": object_clean_pair.detach(),
        "object_scan_pair": object_scan_pair.detach(),
        "clean_tail": clean_tail.detach(),
        "scan_tail": scan_tail.detach(),
        "object_anomaly": object_anomaly.mean().detach(),
        "object_clean": object_clean.mean().detach(),
        "object_scan": object_scan.mean().detach(),
        "changed_fraction": changed.float().mean().detach(),
        "far_fraction": far.float().mean().detach(),
    }


def _scan_loss(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    normal_object_target: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows = _score_rows(output, batch, calibration, selection)
    latent = rows["point_latent"][:, 0]
    object_scan = rows["object_score"][:, 0]
    gain = output["mixture_gain"][:, 0]
    gain_loss = F.relu(CLEAN_GAIN_MARGIN - gain).mean()
    point_negative = _soft_margin(latent).mean()
    scan_tail = _soft_margin(object_scan - float(normal_object_target)).mean()
    total = gain_loss + 0.25 * point_negative + scan_tail
    return total, {
        "total": total.detach(),
        "normal_gain": gain.mean().detach(),
        "gain_loss": gain_loss.detach(),
        "point_negative": point_negative.detach(),
        "scan_tail": scan_tail.detach(),
        "object_scan": object_scan.mean().detach(),
    }


def _unit_loss(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: parent.parent.E3RMFStore,
    unit: parent.parent.Unit,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    normal_object_target: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cell = store.cells[unit.class_id]
    if unit.kind == "pair":
        scan = parent._paired_scan_index(cell, unit.indices, epoch)
        indices = tuple(int(value) for value in unit.indices) + (scan,)
        batch = cell.batch("train", indices, device)
        output = _forward(model, batch)
        return _pair_loss(output, batch, calibration, selection, normal_object_target)
    if unit.kind == "scan":
        batch = cell.batch("train", unit.indices, device)
        output = _forward(model, batch)
        return _scan_loss(output, batch, calibration, selection, normal_object_target)
    raise RuntimeError(f"unexpected spatial-v2 unit: {unit.kind}")


def _preflight(cfg: Config, device: torch.device) -> Path:
    output_path = _arm_root(cfg) / "preflight.json"
    if output_path.is_file():
        return output_path
    selection = _load_selection(cfg)
    calibration_payload, calibration = _load_calibration(cfg)
    normal_object_target = float(calibration_payload["normal_object_target_q95"])
    model, optimizer, initial_audit = _fresh_model_optimizer(cfg, device)
    store = _flow_store(cfg)
    pairing = parent._scan_pairing_audit(store)
    if not pairing["all_bijections"]:
        raise RuntimeError("spatial-v2 scan pairing is not bijective")
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    logical = store.order("B", 1, SEED)[:LOGICAL_BATCH_SIZE]
    sums: defaultdict[str, float] = defaultdict(float)
    kinds: list[str] = []
    for unit in logical:
        loss, parts = _unit_loss(
            model,
            store,
            unit,
            epoch=1,
            calibration=calibration,
            selection=selection,
            normal_object_target=normal_object_target,
            device=device,
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite spatial-v2 preflight loss")
        (loss / GRADIENT_ACCUMULATION).backward()
        kinds.append(unit.kind)
        for key, value in parts.items():
            sums[key] += float(value) / GRADIENT_ACCUMULATION
    gradient = normal._gradient_audit(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
    if (
        not gradient["all_required_groups_positive_finite"]
        or gradient["nonfinite_gradient_names"]
        or not bool(torch.isfinite(norm))
        or optimizer.used_learning_rates
    ):
        raise RuntimeError("spatial-v2 backward preflight failed")
    result = {
        "format": PREFLIGHT_FORMAT,
        "status": "COMPLETE / PASSED",
        "arm": cfg.arm,
        "initial_audit": initial_audit,
        "scan_pairing": pairing,
        "unit_kinds": kinds,
        "loss_parts": dict(sums),
        "gradient_audit": gradient,
        "gradient_norm_before_clip": float(norm),
        "optimizer_updates": 0,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "official_labels_loaded": False,
    }
    _write_json(output_path, result)
    return output_path


def _checkpoint_payload(
    cfg: Config,
    model: LeaveCenterOutEquivariantCovarianceField,
    calibration_payload: Mapping[str, Any],
    selection: Mapping[str, Any],
    epoch: int,
    optimizer_updates: int,
) -> dict[str, Any]:
    checkpoint, _ = _load_parent_payloads(cfg)
    return {
        "format": CHECKPOINT_FORMAT,
        "status": "COMPLETE / TEST-DRIVEN EPOCH ENDPOINT",
        "seed": SEED,
        "arm": cfg.arm,
        "epoch": int(epoch),
        "optimizer_updates": int(optimizer_updates),
        "model_config": checkpoint["model_config"],
        "model_state": model.state_dict(),
        "baseline_sigma": float(checkpoint["baseline_sigma"]),
        "basis_contract": (
            "full_query_reference_gap_v1" if cfg.arm == "full" else REFERENCE_SHAPE_BASIS_CONTRACT
        ),
        "calibration": calibration_payload["calibration"],
        "normal_object_target_q95": float(calibration_payload["normal_object_target_q95"]),
        "score_selection": {
            key: selection[key]
            for key in (
                "point_candidate",
                "object_candidate",
                "object_pooling",
                "cluster_result_sha256",
                "score_amendment_sha256",
                "point_selection_rule",
                "object_selection_rule",
            )
        },
        "score_selection_sha256": _sha256(Path(cfg.score_selection)),
        "training_protocol_sha256": TRAINING_PROTOCOL_SHA256,
        "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "parent_last_sha256": _sha256(Path(cfg.parent_last)),
        "parent_calibration_sha256": _sha256(Path(cfg.parent_calibration)),
        "parent_audit_sha256": PARENT_AUDIT_SHA256,
        "test_driven": True,
        "confirmatory_claim_allowed": False,
    }


def _save_epoch_checkpoint(
    cfg: Config,
    model: LeaveCenterOutEquivariantCovarianceField,
    calibration_payload: Mapping[str, Any],
    selection: Mapping[str, Any],
    epoch: int,
    optimizer_updates: int,
) -> Path:
    path = _arm_root(cfg) / "training" / f"epoch{int(epoch)}.pt"
    torch.save(
        _checkpoint_payload(
            cfg,
            model,
            calibration_payload,
            selection,
            epoch,
            optimizer_updates,
        ),
        path,
    )
    return path


def _train_epoch(
    cfg: Config,
    model: LeaveCenterOutEquivariantCovarianceField,
    store: parent.parent.E3RMFStore,
    optimizer: CosineAdamW,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    selection: Mapping[str, Any],
    normal_object_target: float,
    device: torch.device,
) -> dict[str, Any]:
    model.train()
    order = store.order("B", epoch, SEED)
    if len(order) != UPDATES_PER_EPOCH * LOGICAL_BATCH_SIZE:
        raise RuntimeError("spatial-v2 unit order length drift")
    sums: defaultdict[str, float] = defaultdict(float)
    max_gradient_norm = 0.0
    updates = 0
    for start in range(0, len(order), LOGICAL_BATCH_SIZE):
        optimizer.zero_grad()
        for unit in order[start : start + LOGICAL_BATCH_SIZE]:
            loss, parts = _unit_loss(
                model,
                store,
                unit,
                epoch=epoch,
                calibration=calibration,
                selection=selection,
                normal_object_target=normal_object_target,
                device=device,
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite spatial-v2 training loss")
            (loss / GRADIENT_ACCUMULATION).backward()
            for key, value in parts.items():
                sums[key] += float(value) / GRADIENT_ACCUMULATION
        gradient = normal._gradient_audit(model)
        if (
            not gradient["all_required_groups_positive_finite"]
            or gradient["nonfinite_gradient_names"]
        ):
            raise RuntimeError(f"spatial-v2 gradient audit failed: {gradient}")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(norm)):
            raise RuntimeError("non-finite spatial-v2 gradient norm")
        max_gradient_norm = max(max_gradient_norm, float(norm))
        optimizer.step()
        updates += 1
        if cfg.log_every > 0 and updates % cfg.log_every == 0:
            print(
                f"[lco-spatial-v2-{cfg.arm}] epoch={epoch} "
                f"update={updates}/{UPDATES_PER_EPOCH} "
                f"loss={sums['total'] / updates:.6f} "
                f"gain={sums['normal_gain'] / updates:.6f}",
                flush=True,
            )
    return {
        "epoch": epoch,
        "updates": updates,
        "mean": {key: value / updates for key, value in sums.items()},
        "max_gradient_norm_before_clip": max_gradient_norm,
    }


def _train(cfg: Config, device: torch.device) -> Path:
    root = _arm_root(cfg) / "training"
    manifest_path = root / "training_manifest.json"
    if manifest_path.is_file():
        return manifest_path
    root.mkdir(parents=True, exist_ok=True)
    selection = _load_selection(cfg)
    calibration_payload, calibration = _load_calibration(cfg)
    normal_object_target = float(calibration_payload["normal_object_target_q95"])
    store = _flow_store(cfg)
    last_path = root / "last.pt"
    start_epoch = 1
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if (
            last.get("format") != LAST_FORMAT
            or last.get("arm") != cfg.arm
            or last.get("score_selection_sha256") != _sha256(Path(cfg.score_selection))
        ):
            raise RuntimeError("invalid spatial-v2 resume checkpoint")
        checkpoint, _ = _load_parent_payloads(cfg)
        model = _model_for_arm(
            cfg.arm,
            LeaveCenterOutCovarianceConfig.from_mapping(checkpoint["model_config"]),
            float(checkpoint["baseline_sigma"]),
        ).to(device)
        model.load_state_dict(last["model_state"], strict=True)
        optimizer = CosineAdamW(model.parameters())
        optimizer.load_state_dict(last["optimizer_state"])
        parent._restore_rng_state(last["rng_state"])
        history = list(last["history"])
        initial_audit = dict(last["initial_audit"])
        start_epoch = int(last["epoch"]) + 1
    else:
        model, optimizer, initial_audit = _fresh_model_optimizer(cfg, device)
        history = []
        _save_epoch_checkpoint(
            cfg,
            model,
            calibration_payload,
            selection,
            epoch=0,
            optimizer_updates=0,
        )
    started = time.time()
    for epoch in range(start_epoch, EPOCHS + 1):
        row = _train_epoch(
            cfg,
            model,
            store,
            optimizer,
            epoch=epoch,
            calibration=calibration,
            selection=selection,
            normal_object_target=normal_object_target,
            device=device,
        )
        history.append(row)
        _save_epoch_checkpoint(
            cfg,
            model,
            calibration_payload,
            selection,
            epoch=epoch,
            optimizer_updates=len(optimizer.used_learning_rates),
        )
        torch.save(
            {
                "format": LAST_FORMAT,
                "arm": cfg.arm,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": parent._capture_rng_state(),
                "history": history,
                "initial_audit": initial_audit,
                "score_selection_sha256": _sha256(Path(cfg.score_selection)),
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != TOTAL_UPDATES:
        raise RuntimeError("spatial-v2 training did not complete 768 updates")
    endpoints = {
        str(epoch): {
            "path": str((root / f"epoch{epoch}.pt").resolve()),
            "sha256": _sha256(root / f"epoch{epoch}.pt"),
        }
        for epoch in range(0, EPOCHS + 1)
    }
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / MATCHED TEST-DRIVEN ENDPOINTS",
        "arm": cfg.arm,
        "optimizer_updates": TOTAL_UPDATES,
        "optimizer_audit": optimizer.audit(),
        "initial_audit": initial_audit,
        "history": history,
        "endpoints": endpoints,
        "score_selection_sha256": _sha256(Path(cfg.score_selection)),
        "training_protocol_sha256": TRAINING_PROTOCOL_SHA256,
        "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "parent_last_sha256": _sha256(Path(cfg.parent_last)),
        "parent_calibration_sha256": _sha256(Path(cfg.parent_calibration)),
        "parent_audit_sha256": PARENT_AUDIT_SHA256,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def run(cfg: Config) -> Path:
    device = _validate(cfg)
    _load_selection(cfg)
    if cfg.mode == "calibrate":
        return _calibrate(cfg, device)
    if cfg.mode == "preflight":
        return _preflight(cfg, device)
    if cfg.mode == "train":
        return _train(cfg, device)
    raise RuntimeError(f"unsupported spatial-v2 mode: {cfg.mode}")


def main(argv: Sequence[str] | None = None) -> None:
    print(run(_parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
