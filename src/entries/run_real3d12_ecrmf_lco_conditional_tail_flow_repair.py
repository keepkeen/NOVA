#!/usr/bin/env python3
"""Fixed Flow Stage-B repair with calibrated LCO conditional-tail scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
    conditional_tail_point_score,
    top_fraction_mean,
)
from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import (  # noqa: E402
    run_real3d12_ecrmf_lco_covariance_synthesis_source_comparison as predecessor,
)
from entries import (  # noqa: E402
    run_real3d12_ecrmf_leave_center_out_covariance_feasibility as normal,
)
from entries import run_real3d12_flow_archive_ecrmf as parent  # noqa: E402

FORMAT = "real3d12_ecrmf_lco_conditional_tail_flow_repair_training_v1"
CALIBRATION_FORMAT = "real3d12_ecrmf_lco_conditional_tail_calibration_v1"
PREFLIGHT_FORMAT = "real3d12_ecrmf_lco_conditional_tail_preflight_v1"
LAST_FORMAT = "real3d12_ecrmf_lco_conditional_tail_last_epoch_v1"
CHECKPOINT_FORMAT = "real3d12_ecrmf_lco_conditional_tail_flow_checkpoint_v1"
AUDIT_FORMAT = "real3d12_ecrmf_lco_conditional_tail_nonofficial_audit_v1"
FINAL_FORMAT = "real3d12_ecrmf_lco_conditional_tail_flow_fixed_endpoint_v1"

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
POSITIVE_MARGIN = 1.0
PAIR_MARGIN = 0.5
OBJECT_MARGIN = 0.5
NORMAL_OBJECT_TARGET = 1.0
CALIBRATION_OBJECTS_PER_CLASS = 32
CALIBRATION_POINT_STRIDE = 8
HELDOUT_HARD_NORMALS_PER_CLASS = 16
SCORE_CONTRACT = (
    "point=softplus_global_q90q99_best_reference_chi2_3_tail;object=top1pct_mean(point)"
)
PREREGISTRATION_SHA256 = "9a3ed3dc574da8b92398a557ee68efb49258e97fd58d1aa0a5ce44e7bbd52802"
PARENT_BRANCH_SHA256 = "5093ad4219f16d8f8682129aae201474820f795553bab44835d56ce8d0e211cb"
PARENT_MODEL_STATE_SHA256 = "7e7a98ee142ae5e49dc3d55c6e0edf0635d66a6f7b43428d4051ed48855ae0be"
PARENT_RNG_STATE_SHA256 = "235c77d75952fc7d4a6da1e87c379d7649c9e54cf8f16dfb772367625167773d"
FLOW_MANIFEST_SHA256 = "cb3b19cdb8bb6f389767dbac3d80d64067e6c67a2445c6c0dbdd3e79cec05917"
FLOW_AUDIT_SHA256 = "1a6aee57b2dcbaaf0aa687707fd8c2cd8fc74b53808dee20d02b838d2c311aaf"
FLOW_SELECTION_SHA256 = "fc69b8ec34dec8f302fb81ffc3b50bbdcd53ef31039b492c8a64de8ecb72713c"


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


def _parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-cache-root", required=True)
    parser.add_argument("--flow-cache-manifest", required=True)
    parser.add_argument("--flow-cache-audit", required=True)
    parser.add_argument("--flow-selection", required=True)
    parser.add_argument("--parent-stage-a-branch", required=True)
    parser.add_argument("--normal-preregistration", required=True)
    parser.add_argument("--graph-amendment", required=True)
    parser.add_argument("--successor-preregistration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, required=True)
    parser.add_argument(
        "--mode",
        choices=("calibrate", "preflight", "train", "audit", "finalize"),
        required=True,
    )
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return Config(**values)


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


def _validate_contracts(cfg: Config) -> torch.device:
    if cfg.classes != CLASSES or int(cfg.seed) != SEED:
        raise RuntimeError("conditional-tail class/seed contract drift")
    frozen = {
        Path(cfg.normal_preregistration): normal.PREREGISTRATION_SHA256,
        Path(cfg.graph_amendment): normal.GRAPH_AMENDMENT_SHA256,
        Path(cfg.successor_preregistration): PREREGISTRATION_SHA256,
        Path(cfg.flow_cache_manifest): FLOW_MANIFEST_SHA256,
        Path(cfg.flow_cache_audit): FLOW_AUDIT_SHA256,
        Path(cfg.flow_selection): FLOW_SELECTION_SHA256,
        Path(cfg.parent_stage_a_branch): PARENT_BRANCH_SHA256,
    }
    for path, expected in frozen.items():
        if _sha256(path) != expected:
            raise RuntimeError(f"conditional-tail frozen SHA drift: {path}")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("conditional-tail production requires CUDA")
    return device


def _flow_store(cfg: Config) -> parent.E3RMFStore:
    return parent.E3RMFStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )


def _normal_store(cfg: Config) -> normal.NormalOnlyStore:
    return normal.NormalOnlyStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )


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


def _sorted_heldout_indices(cell: Any) -> list[int]:
    return sorted(
        normal._validation_clean_indices(cell),
        key=lambda index: hashlib.sha256(
            f"20260813|lco-tail-calibration|{cell.class_name}|{index}".encode()
        ).hexdigest(),
    )


def _calibrate(cfg: Config, device: torch.device) -> Path:
    output = Path(cfg.output_dir) / "calibration.json"
    if output.is_file():
        return output
    branch = _load_parent_branch(cfg)
    model, _, initial_audit = _restore_model_optimizer(branch, device)
    model.eval()
    store = _normal_store(cfg)
    tails: list[np.ndarray] = []
    partitions: dict[str, Any] = {}
    with torch.inference_mode():
        for cell in store.cells:
            ordered = _sorted_heldout_indices(cell)
            calibration_indices = ordered[:CALIBRATION_OBJECTS_PER_CLASS]
            gate_candidates = ordered[CALIBRATION_OBJECTS_PER_CLASS:]
            if len(calibration_indices) != 32 or len(gate_candidates) != 64:
                raise RuntimeError(f"{cell.class_name}: calibration partition drift")
            for start in range(0, len(calibration_indices), 4):
                indices = calibration_indices[start : start + 4]
                raw = _raw_tail(_model_output(model, cell.batch("val", indices, device)))
                tails.append(raw[..., ::CALIBRATION_POINT_STRIDE].cpu().numpy().reshape(-1))
            raw_objects: list[tuple[float, int]] = []
            for start in range(0, len(gate_candidates), 4):
                indices = gate_candidates[start : start + 4]
                raw_k1 = _raw_k1(_model_output(model, cell.batch("val", indices, device)))
                values = top_fraction_mean(raw_k1, 0.01)[0]
                raw_objects.extend(
                    (float(score), int(index)) for score, index in zip(values.cpu(), indices)
                )
            ranked = sorted(raw_objects, key=lambda row: (-row[0], row[1]))
            partitions[cell.class_name] = {
                "calibration_indices": calibration_indices,
                "heldout_hard_normal_indices": [
                    index for _, index in ranked[:HELDOUT_HARD_NORMALS_PER_CLASS]
                ],
                "heldout_normal_gate_indices": [
                    index for _, index in ranked[HELDOUT_HARD_NORMALS_PER_CLASS:]
                ],
                "heldout_hard_raw_k1_object_scores": [
                    float(score) for score, _ in ranked[:HELDOUT_HARD_NORMALS_PER_CLASS]
                ],
            }
    values = np.concatenate(tails).astype(np.float64)
    calibration = LCOConditionalTailCalibration(
        q90=float(np.quantile(values, 0.90)),
        q99=float(np.quantile(values, 0.99)),
    )
    result = {
        "format": CALIBRATION_FORMAT,
        "status": "COMPLETE / FROZEN BEFORE STAGE-B UPDATE 1",
        "calibration": calibration.as_dict(),
        "point_stride": CALIBRATION_POINT_STRIDE,
        "calibration_objects_per_class": CALIBRATION_OBJECTS_PER_CLASS,
        "heldout_hard_normals_per_class": HELDOUT_HARD_NORMALS_PER_CLASS,
        "partitions": partitions,
        "parent_branch_sha256": PARENT_BRANCH_SHA256,
        "parent_model_state_sha256": PARENT_MODEL_STATE_SHA256,
        "parent_rng_state_sha256": PARENT_RNG_STATE_SHA256,
        "initial_audit": initial_audit,
        "official_labels_loaded": False,
    }
    _write_json(output, result)
    return output


def _load_calibration(
    cfg: Config,
) -> tuple[dict[str, Any], LCOConditionalTailCalibration]:
    path = Path(cfg.output_dir) / "calibration.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("format") != CALIBRATION_FORMAT
        or payload.get("status") != "COMPLETE / FROZEN BEFORE STAGE-B UPDATE 1"
        or payload.get("parent_branch_sha256") != PARENT_BRANCH_SHA256
        or set(payload.get("partitions", {})) != set(CLASSES)
    ):
        raise RuntimeError("invalid conditional-tail calibration artifact")
    return payload, LCOConditionalTailCalibration.from_mapping(payload["calibration"])


def _pair_scan_tables(
    cell: Any,
) -> tuple[list[tuple[int, int]], list[int], dict[tuple[int, int], int]]:
    pairs = sorted(
        tuple(int(value) for value in unit.indices)
        for unit in cell.stage_b_units
        if unit.kind == "pair"
    )
    scans = sorted(int(unit.indices[0]) for unit in cell.stage_b_units if unit.kind == "scan")
    if len(pairs) != 64 or len(scans) != 64 or len(set(pairs)) != 64 or len(set(scans)) != 64:
        raise RuntimeError(f"{cell.class_name}: pair/scan table drift")
    return pairs, scans, {pair: index for index, pair in enumerate(pairs)}


def _paired_scan_index(cell: Any, pair: Sequence[int], epoch: int) -> int:
    _, scans, ranks = _pair_scan_tables(cell)
    key = tuple(int(value) for value in pair)
    if key not in ranks:
        raise RuntimeError(f"{cell.class_name}: unknown Flow pair for scan mapping")
    return scans[(ranks[key] + 17 * (int(epoch) - 1)) % len(scans)]


def _scan_pairing_audit(store: parent.E3RMFStore) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    for cell in store.cells:
        pairs, scans, _ = _pair_scan_tables(cell)
        per_class[cell.class_name] = {
            str(epoch): sorted(_paired_scan_index(cell, pair, epoch) for pair in pairs) == scans
            for epoch in range(1, STAGE_B_EPOCHS + 1)
        }
    return {
        "per_class_epoch_bijection": per_class,
        "all_bijections": all(value for row in per_class.values() for value in row.values()),
    }


def _pair_loss(
    output: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
    calibration: LCOConditionalTailCalibration,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows = _score_rows(output, calibration)
    z = rows["z"]
    score = rows["point_score"]
    if z.ndim != 3 or int(z.shape[1]) != 3:
        raise ValueError("conditional-tail pair loss expects anomaly/clean/scan roles")
    mask = torch.as_tensor(labels[:, 0], device=z.device, dtype=torch.bool)
    if not bool(mask.any()) or not bool((~mask).any()):
        raise RuntimeError("conditional-tail pair requires changed and far points")
    anomaly, clean = z[:, 0], z[:, 1]
    positive = _soft_margin(POSITIVE_MARGIN - anomaly[mask]).mean()
    negative = _soft_margin(torch.cat([clean.reshape(-1), anomaly[~mask]])).mean()
    point_pair = _soft_margin(PAIR_MARGIN + clean[mask] - anomaly[mask]).mean()
    object_anomaly = top_fraction_mean(score[:, 0], 0.01)
    object_clean = top_fraction_mean(score[:, 1], 0.01)
    object_scan = top_fraction_mean(score[:, 2], 0.01)
    object_clean_pair = _soft_margin(OBJECT_MARGIN + object_clean - object_anomaly).mean()
    object_scan_pair = _soft_margin(OBJECT_MARGIN + object_scan - object_anomaly).mean()
    clean_tail = _soft_margin(object_clean - NORMAL_OBJECT_TARGET).mean()
    scan_tail = _soft_margin(object_scan - NORMAL_OBJECT_TARGET).mean()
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
        "anisotropic_gain_normal": torch.cat(
            [
                output["anisotropic_gain"][:, 1].reshape(-1),
                output["anisotropic_gain"][:, 2].reshape(-1),
            ]
        )
        .mean()
        .detach(),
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


def _unit_loss(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: parent.E3RMFStore,
    unit: parent.Unit,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cell = store.cells[unit.class_id]
    if unit.kind == "pair":
        scan = _paired_scan_index(cell, unit.indices, epoch)
        indices = tuple(int(value) for value in unit.indices) + (scan,)
        batch = cell.batch("train", indices, device)
        return _pair_loss(_model_output(model, batch), batch["labels"], calibration)
    if unit.kind == "scan":
        batch = cell.batch("train", unit.indices, device)
        return _scan_loss(_model_output(model, batch), calibration)
    raise RuntimeError(f"unexpected conditional-tail Stage-B unit: {unit.kind}")


def _preflight(cfg: Config, device: torch.device) -> Path:
    output = Path(cfg.output_dir) / "preflight.json"
    if output.is_file():
        return output
    _, calibration = _load_calibration(cfg)
    branch = _load_parent_branch(cfg)
    store = _flow_store(cfg)
    model, optimizer, initial_audit = _restore_model_optimizer(branch, device)
    pairing = _scan_pairing_audit(store)
    if not pairing["all_bijections"]:
        raise RuntimeError("conditional-tail scan pairing is not bijective")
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
            device=device,
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite conditional-tail preflight loss")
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
        or len(optimizer.used_learning_rates) != 0
    ):
        raise RuntimeError("conditional-tail backward preflight failed")
    result = {
        "format": PREFLIGHT_FORMAT,
        "status": "COMPLETE / PASSED",
        "initial_audit": initial_audit,
        "scan_pairing": pairing,
        "unit_kinds": kinds,
        "loss_parts": dict(sums),
        "gradient_audit": gradient,
        "gradient_norm_before_clip": float(norm),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "official_labels_loaded": False,
    }
    _write_json(output, result)
    return output


def _train_epoch(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: parent.E3RMFStore,
    optimizer: predecessor.StageBCosineAdamW,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    device: torch.device,
    log_every: int,
) -> dict[str, Any]:
    model.train()
    order = store.order("B", epoch, SEED)
    if len(order) != STAGE_B_UPDATES_PER_EPOCH * LOGICAL_BATCH_SIZE:
        raise RuntimeError("conditional-tail Stage-B unit order length drift")
    sums: defaultdict[str, float] = defaultdict(float)
    updates = 0
    all_required = True
    max_gradient_norm = 0.0
    for start in range(0, len(order), LOGICAL_BATCH_SIZE):
        optimizer.zero_grad()
        for unit in order[start : start + LOGICAL_BATCH_SIZE]:
            loss, parts = _unit_loss(
                model,
                store,
                unit,
                epoch=epoch,
                calibration=calibration,
                device=device,
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite conditional-tail Stage-B loss")
            (loss / GRADIENT_ACCUMULATION).backward()
            for key, value in parts.items():
                sums[key] += float(value) / GRADIENT_ACCUMULATION
        gradient = normal._gradient_audit(model)
        if (
            not gradient["all_required_groups_positive_finite"]
            or gradient["nonfinite_gradient_names"]
        ):
            raise RuntimeError(f"conditional-tail gradient audit failed: {gradient}")
        all_required = all_required and bool(gradient["all_required_groups_positive_finite"])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(norm)):
            raise RuntimeError("non-finite conditional-tail gradient norm")
        max_gradient_norm = max(max_gradient_norm, float(norm))
        optimizer.step()
        updates += 1
        if log_every > 0 and updates % log_every == 0:
            print(
                f"[lco-tail-flow] epoch={epoch} update={updates}/{STAGE_B_UPDATES_PER_EPOCH} "
                f"loss={sums['total'] / updates:.6f} gain={sums['normal_gain'] / updates:.6f}",
                flush=True,
            )
    return {
        "epoch": epoch,
        "updates": updates,
        "mean": {key: value / updates for key, value in sums.items()},
        "all_required_gradient_groups": all_required,
        "max_gradient_norm_before_clip": max_gradient_norm,
    }


def _train(cfg: Config, device: torch.device) -> Path:
    root = Path(cfg.output_dir) / "training"
    manifest_path = root / "training_manifest.json"
    if manifest_path.is_file():
        return manifest_path
    root.mkdir(parents=True, exist_ok=True)
    calibration_payload, calibration = _load_calibration(cfg)
    calibration_sha = _sha256(Path(cfg.output_dir) / "calibration.json")
    branch = _load_parent_branch(cfg)
    store = _flow_store(cfg)
    last_path = root / "last.pt"
    start_epoch = 1
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if (
            last.get("format") != LAST_FORMAT
            or last.get("calibration_sha256") != calibration_sha
            or last.get("parent_branch_sha256") != PARENT_BRANCH_SHA256
        ):
            raise RuntimeError("invalid conditional-tail resume checkpoint")
        model = LeaveCenterOutEquivariantCovarianceField(
            normal.MODEL_CONFIG,
            baseline_sigma=float(branch["baseline_sigma"]),
        ).to(device)
        model.load_state_dict(last["model_state"], strict=True)
        optimizer = predecessor.StageBCosineAdamW(model.parameters())
        optimizer.load_state_dict(last["optimizer_state"])
        _restore_rng_state(last["rng_state"])
        history = list(last["history"])
        initial_audit = dict(last["initial_audit"])
        start_epoch = int(last["epoch"]) + 1
        if len(optimizer.used_learning_rates) != (start_epoch - 1) * STAGE_B_UPDATES_PER_EPOCH:
            raise RuntimeError("conditional-tail resume update drift")
    else:
        model, optimizer, initial_audit = _restore_model_optimizer(branch, device)
        history = []
    started = time.time()
    for epoch in range(start_epoch, STAGE_B_EPOCHS + 1):
        row = _train_epoch(
            model,
            store,
            optimizer,
            epoch=epoch,
            calibration=calibration,
            device=device,
            log_every=cfg.log_every,
        )
        history.append(row)
        torch.save(
            {
                "format": LAST_FORMAT,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": _capture_rng_state(),
                "history": history,
                "initial_audit": initial_audit,
                "calibration_sha256": calibration_sha,
                "parent_branch_sha256": PARENT_BRANCH_SHA256,
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != STAGE_B_UPDATES:
        raise RuntimeError("conditional-tail Stage-B did not complete 1536 updates")
    checkpoint_path = root / "final.pt"
    payload = {
        "format": CHECKPOINT_FORMAT,
        "status": "COMPLETE / FIXED EPOCH 8",
        "seed": SEED,
        "model_config": normal.MODEL_CONFIG.as_dict(),
        "model_state": model.state_dict(),
        "baseline_sigma": float(branch["baseline_sigma"]),
        "stage_a_updates": predecessor.STAGE_A_UPDATES,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_b_updates": STAGE_B_UPDATES,
        "checkpoint_rule": "fixed_stageB_epoch8_no_selection",
        "score_contract": SCORE_CONTRACT,
        "calibration": calibration.as_dict(),
        "calibration_sha256": calibration_sha,
        "calibration_partition_sha256": _json_sha256(calibration_payload["partitions"]),
        "successor_preregistration_sha256": PREREGISTRATION_SHA256,
        "parent_branch_sha256": PARENT_BRANCH_SHA256,
        "parent_model_state_sha256": PARENT_MODEL_STATE_SHA256,
        "parent_rng_state_sha256": PARENT_RNG_STATE_SHA256,
        "checkpoint_selected_using_validation": False,
        "official_path_argument_present": False,
        "official_labels_loaded": False,
    }
    torch.save(payload, checkpoint_path)
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / FIXED CHECKPOINT",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "optimizer_updates": STAGE_B_UPDATES,
        "optimizer_audit": optimizer.audit(),
        "initial_audit": initial_audit,
        "history": history,
        "all_required_gradient_groups": all(
            bool(row["all_required_gradient_groups"]) for row in history
        ),
        "calibration_sha256": calibration_sha,
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def _metric(
    labels: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    row = parent._metric(
        np.asarray(labels, dtype=np.uint8),
        np.asarray(scores, dtype=np.float64),
    )
    return {"auroc": float(row["auroc"]), "ap": float(row["ap"])}


def _safe_spearman(left: Sequence[float], right: Sequence[float]) -> float:
    value = float(spearmanr(left, right).statistic)
    return value if math.isfinite(value) else 0.0


def _load_fixed_model(
    cfg: Config,
    device: torch.device,
) -> tuple[
    LeaveCenterOutEquivariantCovarianceField,
    dict[str, Any],
    LCOConditionalTailCalibration,
]:
    row = torch.load(
        Path(cfg.output_dir) / "training" / "final.pt",
        map_location="cpu",
        weights_only=False,
    )
    if (
        row.get("format") != CHECKPOINT_FORMAT
        or row.get("status") != "COMPLETE / FIXED EPOCH 8"
        or int(row.get("stage_b_updates", -1)) != STAGE_B_UPDATES
        or row.get("checkpoint_rule") != "fixed_stageB_epoch8_no_selection"
        or row.get("score_contract") != SCORE_CONTRACT
        or row.get("successor_preregistration_sha256") != PREREGISTRATION_SHA256
        or row.get("parent_branch_sha256") != PARENT_BRANCH_SHA256
        or row.get("checkpoint_selected_using_validation") is not False
    ):
        raise RuntimeError("invalid fixed conditional-tail checkpoint")
    model = LeaveCenterOutEquivariantCovarianceField(
        normal.MODEL_CONFIG,
        baseline_sigma=float(row["baseline_sigma"]),
    ).to(device)
    model.load_state_dict(row["model_state"], strict=True)
    model.eval()
    return model, row, LCOConditionalTailCalibration.from_mapping(row["calibration"])


@torch.inference_mode()
def _synthetic_validation(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: parent.E3RMFStore,
    calibration: LCOConditionalTailCalibration,
    *,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    per_class: dict[str, Any] = {}
    objects: dict[str, dict[str, list[float]]] = {}
    for cell in store.cells:
        point_labels: list[np.ndarray] = []
        point_scores: list[np.ndarray] = []
        raw_point_scores: list[np.ndarray] = []
        object_labels: list[int] = []
        object_scores: list[float] = []
        raw_object_scores: list[float] = []
        anomaly_objects: list[float] = []
        anomaly_raw_objects: list[float] = []
        pair_wins: list[float] = []
        for pair in cell.validation_pairs:
            batch = cell.batch("val", pair, device)
            rows = _score_rows(_model_output(model, batch), calibration)
            labels = batch["labels"][0, 0].cpu().numpy().astype(np.uint8)
            clean_labels = np.zeros_like(labels)
            anomaly = rows["point_score"][0, 0]
            clean = rows["point_score"][0, 1]
            raw_anomaly = rows["raw_k1"][0, 0]
            raw_clean = rows["raw_k1"][0, 1]
            oa = float(top_fraction_mean(anomaly, 0.01))
            oc = float(top_fraction_mean(clean, 0.01))
            ora = float(top_fraction_mean(raw_anomaly, 0.01))
            orc = float(top_fraction_mean(raw_clean, 0.01))
            point_labels.extend([labels, clean_labels])
            point_scores.extend([anomaly.cpu().numpy(), clean.cpu().numpy()])
            raw_point_scores.extend([raw_anomaly.cpu().numpy(), raw_clean.cpu().numpy()])
            object_labels.extend([1, 0])
            object_scores.extend([oa, oc])
            raw_object_scores.extend([ora, orc])
            anomaly_objects.append(oa)
            anomaly_raw_objects.append(ora)
            pair_wins.append(float(oa > oc))
        labels_point = np.concatenate(point_labels)
        per_class[cell.class_name] = {
            "point": _metric(labels_point, np.concatenate(point_scores)),
            "object": _metric(object_labels, object_scores),
            "raw_k1_point": _metric(labels_point, np.concatenate(raw_point_scores)),
            "raw_k1_object": _metric(object_labels, raw_object_scores),
            "pair_object_win_fraction": float(np.mean(pair_wins)),
            "object_score_raw_k1_spearman": _safe_spearman(object_scores, raw_object_scores),
            "pairs": len(cell.validation_pairs),
        }
        objects[cell.class_name] = {
            "anomaly": anomaly_objects,
            "anomaly_raw_k1": anomaly_raw_objects,
        }

    def mean(metric_name: str, field: str) -> float:
        return float(np.mean([per_class[name][metric_name][field] for name in CLASSES]))

    macro = {
        "point_auroc": mean("point", "auroc"),
        "point_ap": mean("point", "ap"),
        "object_auroc": mean("object", "auroc"),
        "object_ap": mean("object", "ap"),
        "raw_k1_point_auroc": mean("raw_k1_point", "auroc"),
        "raw_k1_point_ap": mean("raw_k1_point", "ap"),
        "raw_k1_object_auroc": mean("raw_k1_object", "auroc"),
        "raw_k1_object_ap": mean("raw_k1_object", "ap"),
        "pair_object_win_fraction": float(
            np.mean([per_class[name]["pair_object_win_fraction"] for name in CLASSES])
        ),
        "mean_class_object_score_raw_k1_spearman": float(
            np.mean([per_class[name]["object_score_raw_k1_spearman"] for name in CLASSES])
        ),
    }
    macro["tail_minus_raw_k1_point_auroc"] = macro["point_auroc"] - macro["raw_k1_point_auroc"]
    macro["tail_minus_raw_k1_object_auroc"] = macro["object_auroc"] - macro["raw_k1_object_auroc"]
    return {"macro": macro, "per_class": per_class}, objects


@torch.inference_mode()
def _heldout_audit(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: normal.NormalOnlyStore,
    calibration_payload: Mapping[str, Any],
    calibration: LCOConditionalTailCalibration,
    synthetic_objects: Mapping[str, Mapping[str, list[float]]],
    *,
    device: torch.device,
) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    shuffle_sum = 0.0
    remove_sum = 0.0
    points_seen = 0
    leakage = 0.0
    classes_separated = 0
    tail_labels: list[int] = []
    tail_scores: list[float] = []
    raw_labels: list[int] = []
    raw_scores: list[float] = []
    for cell in store.cells:
        partition = calibration_payload["partitions"][cell.class_name]
        hard_indices = [int(value) for value in partition["heldout_hard_normal_indices"]]
        gate_indices = [int(value) for value in partition["heldout_normal_gate_indices"]]
        hard_scores: list[float] = []
        hard_raw_scores: list[float] = []
        for start in range(0, len(hard_indices), 4):
            indices = hard_indices[start : start + 4]
            rows = _score_rows(
                _model_output(model, cell.batch("val", indices, device)),
                calibration,
            )
            hard_scores.extend(
                float(value) for value in top_fraction_mean(rows["point_score"], 0.01)[0].cpu()
            )
            hard_raw_scores.extend(
                float(value) for value in top_fraction_mean(rows["raw_k1"], 0.01)[0].cpu()
            )
        for start in range(0, len(gate_indices), 4):
            indices = gate_indices[start : start + 4]
            output = _model_output(model, cell.batch("val", indices, device))
            correct = _raw_tail(output)
            permutation = torch.roll(
                torch.arange(correct.shape[-1], device=device),
                shifts=correct.shape[-1] // 3,
            )
            shuffled = normal._variant_score(model, output, query_permutation=permutation)
            removed = normal._variant_score(model, output, remove_query_context=True)
            shuffled_tail = best_reference_tail_energy(
                shuffled["mahalanobis"],
                shuffled["reference_valid"],
                reference_dim=2,
            )
            removed_tail = best_reference_tail_energy(
                removed["mahalanobis"],
                removed["reference_valid"],
                reference_dim=2,
            )
            shuffle_sum += float((shuffled_tail - correct).sum())
            remove_sum += float((removed_tail - correct).sum())
            points_seen += int(correct.numel())
        leakage = max(
            leakage,
            normal._target_leakage_probe(model, cell, gate_indices[0], device),
        )
        anomaly = [float(value) for value in synthetic_objects[cell.class_name]["anomaly"]]
        anomaly_raw = [
            float(value) for value in synthetic_objects[cell.class_name]["anomaly_raw_k1"]
        ]
        hard_p95 = float(np.quantile(hard_scores, 0.95))
        anomaly_median = float(np.median(anomaly))
        separated = anomaly_median > hard_p95
        classes_separated += int(separated)
        per_class[cell.class_name] = {
            "anomaly_vs_hard": _metric(
                [1] * len(anomaly) + [0] * len(hard_scores),
                anomaly + hard_scores,
            ),
            "raw_k1_anomaly_vs_hard": _metric(
                [1] * len(anomaly_raw) + [0] * len(hard_raw_scores),
                anomaly_raw + hard_raw_scores,
            ),
            "anomaly_object_median": anomaly_median,
            "hard_normal_object_p95": hard_p95,
            "anomaly_median_gt_hard_p95": separated,
        }
        tail_labels.extend([1] * len(anomaly) + [0] * len(hard_scores))
        tail_scores.extend(anomaly + hard_scores)
        raw_labels.extend([1] * len(anomaly_raw) + [0] * len(hard_raw_scores))
        raw_scores.extend(anomaly_raw + hard_raw_scores)
    macro_tail = float(np.mean([per_class[name]["anomaly_vs_hard"]["auroc"] for name in CLASSES]))
    macro_raw = float(
        np.mean([per_class[name]["raw_k1_anomaly_vs_hard"]["auroc"] for name in CLASSES])
    )
    return {
        "macro_anomaly_vs_hard_object_auroc": macro_tail,
        "macro_raw_k1_anomaly_vs_hard_object_auroc": macro_raw,
        "tail_minus_raw_k1_anomaly_vs_hard_object_auroc": macro_tail - macro_raw,
        "micro_anomaly_vs_hard": _metric(tail_labels, tail_scores),
        "micro_raw_k1_anomaly_vs_hard": _metric(raw_labels, raw_scores),
        "classes_anomaly_median_gt_hard_p95": classes_separated,
        "shuffled_query_context_raw_tail_degradation": shuffle_sum / points_seen,
        "removed_query_context_raw_tail_degradation": remove_sum / points_seen,
        "target_perturbation_covariance_max_abs": leakage,
        "per_class": per_class,
    }


def _gate_rows(
    synthetic: Mapping[str, Any],
    heldout: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
) -> dict[str, bool]:
    macro = synthetic["macro"]
    return {
        "synthetic_macro_point_auroc": float(macro["point_auroc"]) >= 0.90,
        "synthetic_macro_point_ap": float(macro["point_ap"]) >= 0.45,
        "synthetic_macro_object_auroc": float(macro["object_auroc"]) >= 0.85,
        "synthetic_macro_object_ap": float(macro["object_ap"]) >= 0.87,
        "synthetic_pair_object_win_fraction": float(macro["pair_object_win_fraction"]) >= 0.95,
        "tail_minus_raw_k1_point_auroc": float(macro["tail_minus_raw_k1_point_auroc"]) >= 0.01,
        "tail_minus_raw_k1_object_auroc": float(macro["tail_minus_raw_k1_object_auroc"]) >= 0.02,
        "anomaly_vs_hard_object_auroc": float(heldout["macro_anomaly_vs_hard_object_auroc"])
        >= 0.80,
        "tail_minus_raw_k1_anomaly_vs_hard_object_auroc": float(
            heldout["tail_minus_raw_k1_anomaly_vs_hard_object_auroc"]
        )
        >= 0.03,
        "classes_anomaly_median_gt_hard_p95": int(heldout["classes_anomaly_median_gt_hard_p95"])
        >= 9,
        "shuffled_query_context_raw_tail_degradation": float(
            heldout["shuffled_query_context_raw_tail_degradation"]
        )
        > 0.05,
        "removed_query_context_raw_tail_degradation": float(
            heldout["removed_query_context_raw_tail_degradation"]
        )
        > 0.05,
        "target_perturbation_covariance_max_abs": float(
            heldout["target_perturbation_covariance_max_abs"]
        )
        <= 1.0e-7,
        "all_required_gradient_groups": bool(training_manifest["all_required_gradient_groups"]),
        "all_values_finite": all(
            math.isfinite(float(value))
            for value in (
                *macro.values(),
                heldout["macro_anomaly_vs_hard_object_auroc"],
                heldout["tail_minus_raw_k1_anomaly_vs_hard_object_auroc"],
                heldout["shuffled_query_context_raw_tail_degradation"],
                heldout["removed_query_context_raw_tail_degradation"],
                heldout["target_perturbation_covariance_max_abs"],
            )
        ),
        "all_12_classes_present": set(synthetic["per_class"]) == set(CLASSES)
        and set(heldout["per_class"]) == set(CLASSES),
    }


def _audit(cfg: Config, device: torch.device) -> Path:
    output = Path(cfg.output_dir) / "nonofficial_audit" / "result.json"
    if output.is_file():
        return output
    model, checkpoint, calibration = _load_fixed_model(cfg, device)
    calibration_payload, loaded_calibration = _load_calibration(cfg)
    if calibration.as_dict() != loaded_calibration.as_dict():
        raise RuntimeError("checkpoint/calibration value drift")
    synthetic, synthetic_objects = _synthetic_validation(
        model, _flow_store(cfg), calibration, device=device
    )
    normal_store = _normal_store(cfg)
    heldout = _heldout_audit(
        model,
        normal_store,
        calibration_payload,
        calibration,
        synthetic_objects,
        device=device,
    )
    training_manifest = json.loads(
        (Path(cfg.output_dir) / "training" / "training_manifest.json").read_text()
    )
    gates = _gate_rows(synthetic, heldout, training_manifest)
    result = {
        "format": AUDIT_FORMAT,
        "status": "COMPLETE / PASSED" if all(gates.values()) else "COMPLETE / REJECTED",
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "synthetic_validation": synthetic,
        "heldout_normal_and_hard_tail": heldout,
        "bound_audit": predecessor._bound_audit(model, normal_store, device=device),
        "checkpoint_sha256": _sha256(Path(cfg.output_dir) / "training" / "final.pt"),
        "checkpoint_selected_using_validation": False,
        "real3d_opened": False,
        "official_labels_loaded": False,
        "score_contract": SCORE_CONTRACT,
        "calibration": calibration.as_dict(),
        "checkpoint_lineage": {
            "parent_branch_sha256": checkpoint["parent_branch_sha256"],
            "parent_model_state_sha256": checkpoint["parent_model_state_sha256"],
            "parent_rng_state_sha256": checkpoint["parent_rng_state_sha256"],
        },
    }
    _write_json(output, result)
    if not all(gates.values()):
        _write_json(Path(cfg.output_dir) / "scientific_failure.json", result)
    return output


def _finalize(cfg: Config) -> Path:
    output = Path(cfg.output_dir) / "fixed_endpoint.json"
    if output.is_file():
        return output
    training = json.loads(
        (Path(cfg.output_dir) / "training" / "training_manifest.json").read_text()
    )
    audit_path = Path(cfg.output_dir) / "nonofficial_audit" / "result.json"
    audit = json.loads(audit_path.read_text())
    result = {
        "format": FINAL_FORMAT,
        "status": (
            "COMPLETE / NONOFFICIAL PASS / REAL3D AUTHORIZED"
            if audit["all_gates_passed"]
            else "COMPLETE / NONOFFICIAL REJECTED / REAL3D FORBIDDEN"
        ),
        "real3d_authorized": bool(audit["all_gates_passed"]),
        "checkpoint": training["checkpoint"],
        "checkpoint_sha256": training["checkpoint_sha256"],
        "training_manifest_sha256": _sha256(
            Path(cfg.output_dir) / "training" / "training_manifest.json"
        ),
        "nonofficial_audit": str(audit_path.resolve()),
        "nonofficial_audit_sha256": _sha256(audit_path),
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
    }
    _write_json(output, result)
    return output


def run(cfg: Config) -> Path:
    device = _validate_contracts(cfg)
    if cfg.mode == "calibrate":
        return _calibrate(cfg, device)
    if cfg.mode == "preflight":
        return _preflight(cfg, device)
    if cfg.mode == "train":
        return _train(cfg, device)
    if cfg.mode == "audit":
        return _audit(cfg, device)
    if cfg.mode == "finalize":
        return _finalize(cfg)
    raise RuntimeError(cfg.mode)


def main(argv: Sequence[str] | None = None) -> None:
    print(run(_parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
