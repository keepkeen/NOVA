#!/usr/bin/env python3
"""Matched Flow/F15 detector training with the frozen LCO covariance field."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import (  # noqa: E402
    run_real3d12_ecrmf_leave_center_out_covariance_feasibility as normal,
)
from entries import run_real3d12_ecrmf_synthesis_source_comparison as old_compare  # noqa: E402
from entries import run_real3d12_flow_archive_ecrmf as parent  # noqa: E402

FORMAT = "real3d12_ecrmf_lco_covariance_synthesis_source_comparison_training_v1"
CHECKPOINT_FORMAT = "real3d12_ecrmf_lco_covariance_detector_checkpoint_v1"
STAGE_A_BRANCH_FORMAT = "real3d12_ecrmf_lco_covariance_shared_stage_a_branch_v1"
STAGE_A_LAST_FORMAT = "real3d12_ecrmf_lco_covariance_stage_a_last_epoch_v1"
STAGE_B_LAST_FORMAT = "real3d12_ecrmf_lco_covariance_stage_b_last_epoch_v1"
STAGE_A_PREFLIGHT_FORMAT = "real3d12_ecrmf_lco_covariance_stage_a_preflight_v1"
STAGE_B_PREFLIGHT_FORMAT = "real3d12_ecrmf_lco_covariance_stage_b_preflight_v1"

FLOW_ARM = "flow-archive-LCO-COV-v1"
F15_ARM = "F15-LCO-COV-v1"
ARMS = (FLOW_ARM, F15_ARM)
SEED = normal.SEED
CLASSES = tuple(parent.CLASSES)
STAGE_A_EPOCHS = 4
STAGE_A_UPDATES_PER_EPOCH = 192
STAGE_A_UPDATES = 768
STAGE_B_EPOCHS = 8
STAGE_B_UPDATES_PER_EPOCH = 192
STAGE_B_UPDATES = 1536
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
INITIAL_LR = 3.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
TEMPERATURE = 0.10
CLEAN_GAIN_MARGIN = 0.05
SCORE_CONTRACT = "point=softplus_conditional_regret;object=top1pct_mean(point)"
NORMAL_PREREGISTRATION_SHA256 = normal.PREREGISTRATION_SHA256
GRAPH_AMENDMENT_SHA256 = normal.GRAPH_AMENDMENT_SHA256
DETECTOR_PREREGISTRATION_SHA256 = "ccebac5af0f3c9db1715f5ebe87ed672fa8cd7450a750e257932c5deb14eb8c1"


@dataclass(frozen=True)
class Config:
    flow_cache_root: str
    flow_cache_manifest: str
    flow_selection: str
    f15_cache_root: str
    f15_cache_manifest: str
    normal_preregistration: str
    graph_amendment: str
    detector_preregistration: str
    output_dir: str
    classes: tuple[str, ...]
    mode: str
    arm: str = ""
    seed: int = SEED
    device: str = "cuda:0"
    log_every: int = 24


def _parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-cache-root", required=True)
    parser.add_argument("--flow-cache-manifest", required=True)
    parser.add_argument("--flow-selection", required=True)
    parser.add_argument("--f15-cache-root", required=True)
    parser.add_argument("--f15-cache-manifest", required=True)
    parser.add_argument("--normal-preregistration", required=True)
    parser.add_argument("--graph-amendment", required=True)
    parser.add_argument("--detector-preregistration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, required=True)
    parser.add_argument(
        "--mode",
        choices=("stage-a-preflight", "stage-a", "stage-b-preflight", "train-arm", "finalize"),
        required=True,
    )
    parser.add_argument("--arm", choices=("", FLOW_ARM, F15_ARM), default="")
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
    return old_compare._model_state_sha256(state)


def _payload_sha256(payload: Any) -> str:
    return old_compare._torch_payload_sha256(payload)


def _capture_rng_state() -> dict[str, Any]:
    return normal._capture_rng_state()


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    normal._restore_rng_state(state)


def _rng_sha256(state: Mapping[str, Any]) -> str:
    return _payload_sha256(state)


def _top_fraction_mean(values: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    count = max(1, int(round(int(values.shape[-1]) * float(fraction))))
    return torch.topk(values, k=count, dim=-1, largest=True, sorted=False).values.mean(-1)


def _point_energy(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return output["conditional_nll"] - output["baseline_nll"]


def _point_score(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return F.softplus(_point_energy(output))


def _soft_margin(value: torch.Tensor) -> torch.Tensor:
    return TEMPERATURE * F.softplus(value / TEMPERATURE)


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


def _validate_documents(cfg: Config) -> torch.device:
    if cfg.classes != CLASSES or int(cfg.seed) != SEED:
        raise RuntimeError("LCO detector class/seed contract drift")
    if int(cfg.log_every) < 0:
        raise ValueError("log-every must be non-negative")
    frozen = {
        Path(cfg.normal_preregistration): NORMAL_PREREGISTRATION_SHA256,
        Path(cfg.graph_amendment): GRAPH_AMENDMENT_SHA256,
        Path(cfg.detector_preregistration): DETECTOR_PREREGISTRATION_SHA256,
    }
    for path, expected in frozen.items():
        if _sha256(path) != expected:
            raise RuntimeError(f"frozen detector document SHA drift: {path}")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("LCO detector production requires CUDA")
    return device


def _normal_store(cfg: Config) -> normal.NormalOnlyStore:
    return normal.NormalOnlyStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )


def _anomaly_stores(
    cfg: Config,
) -> tuple[parent.E3RMFStore, old_compare.BranchStore, old_compare.BranchStore]:
    branch_path = Path(cfg.output_dir) / "shared_stage_a" / "branch.pt"
    branch = torch.load(branch_path, map_location="cpu", weights_only=False)
    if branch.get("status") != "COMPLETE / NORMAL FEASIBILITY PASSED":
        raise RuntimeError("anomaly caches forbidden before Stage-A feasibility PASS")
    flow_store = parent.E3RMFStore(
        Path(cfg.flow_cache_root),
        Path(cfg.flow_cache_manifest),
        Path(cfg.flow_selection),
        cfg.classes,
    )
    flow_branch = old_compare._flow_branch_store(flow_store)
    f15_cfg = SimpleNamespace(
        f15_cache_root=cfg.f15_cache_root,
        f15_cache_manifest=cfg.f15_cache_manifest,
        classes=cfg.classes,
    )
    f15_branch = old_compare._f15_branch_store(f15_cfg, flow_store)
    if _schedule_signature(flow_branch) != _schedule_signature(f15_branch):
        raise RuntimeError("Flow/F15 Stage-B class-kind schedule mismatch")
    return flow_store, flow_branch, f15_branch


def _schedule_signature(store: old_compare.BranchStore) -> str:
    digest = hashlib.sha256()
    for epoch in range(1, STAGE_B_EPOCHS + 1):
        for unit in store.order("B", epoch, SEED):
            digest.update(f"{epoch}|{unit.class_id}|{unit.kind}\n".encode())
    return digest.hexdigest()


def _gradient_audit(model: LeaveCenterOutEquivariantCovarianceField) -> dict[str, Any]:
    return normal._gradient_audit(model)


def _forward(
    model: LeaveCenterOutEquivariantCovarianceField,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return normal._forward(model, batch)


def _pair_loss(
    output: Mapping[str, torch.Tensor],
    labels: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    energy = _point_energy(output)
    score = F.softplus(energy)
    if energy.ndim != 3 or int(energy.shape[1]) != 2:
        raise ValueError("pair loss expects anomaly/clean roles")
    mask = torch.as_tensor(labels[:, 0], device=energy.device, dtype=torch.bool)
    if not bool(mask.any()) or not bool((~mask).any()):
        raise RuntimeError("pair must contain changed and far anomaly points")
    anomaly = energy[:, 0]
    clean = energy[:, 1]
    positive = _soft_margin(-anomaly[mask]).mean()
    negative = _soft_margin(torch.cat([clean.reshape(-1), anomaly[~mask]])).mean()
    point_pair = _soft_margin(clean[mask] - anomaly[mask]).mean()
    object_anomaly = _top_fraction_mean(score[:, 0])
    object_clean = _top_fraction_mean(score[:, 1])
    object_pair = _soft_margin(object_clean - object_anomaly).mean()
    clean_gain = output["mixture_gain"][:, 1]
    clean_gain_loss = F.relu(CLEAN_GAIN_MARGIN - clean_gain).mean()
    total = clean_gain_loss + positive + 0.50 * negative + 0.50 * point_pair + 0.75 * object_pair
    return total, {
        "total": total.detach(),
        "clean_gain": clean_gain.mean().detach(),
        "clean_gain_loss": clean_gain_loss.detach(),
        "positive": positive.detach(),
        "negative": negative.detach(),
        "point_pair": point_pair.detach(),
        "object_pair": object_pair.detach(),
        "object_anomaly": object_anomaly.mean().detach(),
        "object_clean": object_clean.mean().detach(),
        "anisotropic_gain_clean": output["anisotropic_gain"][:, 1].mean().detach(),
    }


def _scan_loss(
    output: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    energy = _point_energy(output)[:, 0]
    gain = output["mixture_gain"][:, 0]
    gain_loss = F.relu(CLEAN_GAIN_MARGIN - gain).mean()
    negative = _soft_margin(energy).mean()
    total = gain_loss + 0.50 * negative
    return total, {
        "total": total.detach(),
        "clean_gain": gain.mean().detach(),
        "clean_gain_loss": gain_loss.detach(),
        "negative": negative.detach(),
        "anisotropic_gain_clean": output["anisotropic_gain"][:, 0].mean().detach(),
    }


def _stage_b_unit_loss(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: old_compare.BranchStore,
    unit: parent.Unit,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch = store.cells[unit.class_id].batch("train", unit.indices, device)
    output = _forward(model, batch)
    if unit.kind == "pair":
        return _pair_loss(output, batch["labels"])
    if unit.kind == "scan":
        return _scan_loss(output)
    raise RuntimeError(f"unexpected Stage-B unit kind: {unit.kind}")


def _train_stage_b_epoch(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: old_compare.BranchStore,
    optimizer: StageBCosineAdamW,
    *,
    epoch: int,
    device: torch.device,
    log_every: int,
    preflight_only: bool = False,
) -> dict[str, Any]:
    model.train()
    order = store.order("B", epoch, SEED)
    if len(order) != STAGE_B_UPDATES_PER_EPOCH * LOGICAL_BATCH_SIZE:
        raise RuntimeError("Stage-B unit order length drift")
    sums: defaultdict[str, float] = defaultdict(float)
    audits: list[dict[str, Any]] = []
    updates = 0
    for start in range(0, len(order), LOGICAL_BATCH_SIZE):
        optimizer.zero_grad()
        logical = order[start : start + LOGICAL_BATCH_SIZE]
        kinds: list[str] = []
        for unit in logical:
            loss, parts = _stage_b_unit_loss(model, store, unit, device)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite LCO Stage-B loss")
            (loss / GRADIENT_ACCUMULATION).backward()
            kinds.append(unit.kind)
            for key, value in parts.items():
                sums[key] += float(value) / GRADIENT_ACCUMULATION
        audit = _gradient_audit(model)
        if not audit["all_required_groups_positive_finite"] or audit["nonfinite_gradient_names"]:
            raise RuntimeError(f"LCO Stage-B gradient audit failed: {audit}")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(norm)):
            raise RuntimeError("non-finite LCO Stage-B gradient norm")
        lr = optimizer.step()
        updates += 1
        audits.append(
            {
                "epoch": epoch,
                "update": len(optimizer.used_learning_rates),
                "unit_kinds": kinds,
                "gradient_norm_before_clip": float(norm),
                "learning_rate": lr,
                **audit,
            }
        )
        if log_every > 0 and updates % log_every == 0:
            print(
                f"[lco-detector] epoch={epoch} update={updates}/{STAGE_B_UPDATES_PER_EPOCH} "
                f"loss={sums['total'] / updates:.6f} gain={sums['clean_gain'] / updates:.6f}",
                flush=True,
            )
        if preflight_only:
            break
    return {
        "epoch": epoch,
        "updates": updates,
        "mean": {key: value / max(updates, 1) for key, value in sums.items()},
        "gradient_audits": audits,
    }


def _stage_a_branch_path(cfg: Config) -> Path:
    return Path(cfg.output_dir) / "shared_stage_a" / "branch.pt"


def _stage_a_preflight(cfg: Config, device: torch.device) -> Path:
    output = Path(cfg.output_dir) / "stage_a_preflight"
    result_path = output / "preflight.json"
    if result_path.is_file():
        return result_path
    output.mkdir(parents=True, exist_ok=False)
    store = _normal_store(cfg)
    parent._seed_everything(SEED)
    model = LeaveCenterOutEquivariantCovarianceField(
        normal.MODEL_CONFIG,
        baseline_sigma=store.baseline_sigma,
    ).to(device)
    optimizer = normal.CosineAdamW(model.parameters())
    # Production is frozen to cuda:0. PyTorch 2.5.1 on the A100 runtime can
    # reject the torch.device overload here in an otherwise healthy process;
    # this is diagnostics-only and occurs before Stage-B update 1.
    torch.cuda.reset_peak_memory_stats()
    row = normal._train_epoch(
        model,
        store,
        optimizer,
        epoch=1,
        device=device,
        log_every=0,
        preflight_only=True,
    )
    leakage = normal._target_leakage_probe(
        model,
        store.cells[0],
        normal._validation_clean_indices(store.cells[0])[0],
        device,
    )
    result = {
        "format": STAGE_A_PREFLIGHT_FORMAT,
        "status": "COMPLETE / PASSED",
        "row": row,
        "target_perturbation_covariance_max_abs": leakage,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "anomaly_cache_opened": False,
        "official_labels_loaded": False,
    }
    _write_json(result_path, result)
    return result_path


def _stage_a(cfg: Config, device: torch.device) -> Path:
    root = Path(cfg.output_dir) / "shared_stage_a"
    branch_path = root / "branch.pt"
    if branch_path.is_file():
        return branch_path
    root.mkdir(parents=True, exist_ok=True)
    store = _normal_store(cfg)
    parent._seed_everything(SEED)
    model = LeaveCenterOutEquivariantCovarianceField(
        normal.MODEL_CONFIG,
        baseline_sigma=store.baseline_sigma,
    ).to(device)
    optimizer = normal.CosineAdamW(model.parameters())
    history: list[dict[str, Any]] = []
    start_epoch = 1
    last_path = root / "last.pt"
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last.get("format") != STAGE_A_LAST_FORMAT:
            raise RuntimeError("invalid LCO detector Stage-A resume checkpoint")
        model.load_state_dict(last["model_state"], strict=True)
        optimizer.load_state_dict(last["optimizer_state"])
        _restore_rng_state(last["rng_state"])
        history = list(last["history"])
        start_epoch = int(last["epoch"]) + 1
        if len(optimizer.used_learning_rates) != (start_epoch - 1) * STAGE_A_UPDATES_PER_EPOCH:
            raise RuntimeError("LCO detector Stage-A resume update drift")
    started = time.time()
    for epoch in range(start_epoch, STAGE_A_EPOCHS + 1):
        row = normal._train_epoch(
            model,
            store,
            optimizer,
            epoch=epoch,
            device=device,
            log_every=cfg.log_every,
        )
        history.append(row)
        torch.save(
            {
                "format": STAGE_A_LAST_FORMAT,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": _capture_rng_state(),
                "history": history,
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != STAGE_A_UPDATES:
        raise RuntimeError("LCO detector Stage-A update contract not completed")
    feasibility = normal.evaluate_heldout(model, store, device=device)
    gates = normal._gate_rows(feasibility, history)
    result = {
        "format": "real3d12_ecrmf_lco_covariance_detector_stage_a_result_v1",
        "status": "COMPLETE / PASSED" if all(gates.values()) else "COMPLETE / REJECTED",
        "history": history,
        "heldout_evaluation": feasibility,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "anomaly_cache_opened": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(root / "result.json", result)
    if not all(gates.values()):
        _write_json(Path(cfg.output_dir) / "scientific_failure.json", result)
        return root / "result.json"
    model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    rng_state = _capture_rng_state()
    branch = {
        "format": STAGE_A_BRANCH_FORMAT,
        "status": "COMPLETE / NORMAL FEASIBILITY PASSED",
        "seed": SEED,
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_a_updates": STAGE_A_UPDATES,
        "model_config": normal.MODEL_CONFIG.as_dict(),
        "model_state": model_state,
        "model_state_sha256": _model_state_sha256(model_state),
        "rng_state": rng_state,
        "rng_state_sha256": _rng_sha256(rng_state),
        "baseline_sigma": store.baseline_sigma,
        "feasibility": feasibility,
        "gates": gates,
        "normal_preregistration_sha256": NORMAL_PREREGISTRATION_SHA256,
        "graph_amendment_sha256": GRAPH_AMENDMENT_SHA256,
        "detector_preregistration_sha256": DETECTOR_PREREGISTRATION_SHA256,
        "anomaly_cache_opened": False,
        "official_labels_loaded": False,
    }
    torch.save(branch, branch_path)
    return branch_path


def _load_stage_a_branch(cfg: Config) -> dict[str, Any]:
    path = _stage_a_branch_path(cfg)
    branch = torch.load(path, map_location="cpu", weights_only=False)
    if (
        branch.get("format") != STAGE_A_BRANCH_FORMAT
        or branch.get("status") != "COMPLETE / NORMAL FEASIBILITY PASSED"
        or int(branch.get("stage_a_updates", -1)) != STAGE_A_UPDATES
        or not all(branch.get("gates", {}).values())
        or branch.get("model_config") != normal.MODEL_CONFIG.as_dict()
        or branch.get("detector_preregistration_sha256") != DETECTOR_PREREGISTRATION_SHA256
    ):
        raise RuntimeError("invalid LCO detector shared Stage-A branch")
    return branch


def _restore_branch_model(
    branch: Mapping[str, Any],
    device: torch.device,
) -> tuple[LeaveCenterOutEquivariantCovarianceField, StageBCosineAdamW, dict[str, Any]]:
    model = LeaveCenterOutEquivariantCovarianceField(
        normal.MODEL_CONFIG,
        baseline_sigma=float(branch["baseline_sigma"]),
    ).to(device)
    model.load_state_dict(branch["model_state"], strict=True)
    optimizer = StageBCosineAdamW(model.parameters())
    _restore_rng_state(branch["rng_state"])
    audit = {
        "model_state_sha256": _model_state_sha256(model.state_dict()),
        "optimizer_state_sha256": _payload_sha256(optimizer.state_dict()),
        "rng_state_sha256": _rng_sha256(_capture_rng_state()),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "next_learning_rate": float(optimizer.optimizer.param_groups[0]["lr"]),
    }
    if (
        audit["model_state_sha256"] != branch["model_state_sha256"]
        or audit["rng_state_sha256"] != branch["rng_state_sha256"]
        or audit["optimizer_updates"] != 0
        or abs(audit["next_learning_rate"] - INITIAL_LR) > 1.0e-15
    ):
        raise RuntimeError(f"LCO Stage-B branch restore drift: {audit}")
    return model, optimizer, audit


def _stage_b_preflight(cfg: Config, device: torch.device) -> Path:
    output = Path(cfg.output_dir) / "stage_b_preflight.json"
    if output.is_file():
        return output
    branch = _load_stage_a_branch(cfg)
    _, flow, f15 = _anomaly_stores(cfg)
    stores = {FLOW_ARM: flow, F15_ARM: f15}
    signatures = {arm: _schedule_signature(store) for arm, store in stores.items()}
    if len(set(signatures.values())) != 1:
        raise RuntimeError("Stage-B schedules differ before preflight")
    rows: dict[str, Any] = {}
    initial: dict[str, Any] = {}
    # Diagnostics only; production is frozen to cuda:0 and this runtime rejects
    # the torch.device overload for CUDA peak-memory helpers.
    torch.cuda.reset_peak_memory_stats()
    for arm, store in stores.items():
        model, optimizer, restore = _restore_branch_model(branch, device)
        initial[arm] = restore
        pair = next(unit for unit in store.order("B", 1, SEED) if unit.kind == "pair")
        optimizer.zero_grad()
        loss, parts = _stage_b_unit_loss(model, store, pair, device)
        loss.backward()
        audit = _gradient_audit(model)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if (
            not bool(torch.isfinite(loss))
            or not bool(torch.isfinite(norm))
            or not audit["all_required_groups_positive_finite"]
            or audit["nonfinite_gradient_names"]
        ):
            raise RuntimeError(f"{arm}: Stage-B backward preflight failed")
        rows[arm] = {
            "restore": restore,
            "pair_loss": float(loss),
            "parts": {key: float(value) for key, value in parts.items()},
            "gradient_norm_before_clip": float(norm),
            "gradient_audit": audit,
        }
    equality = {
        key: initial[FLOW_ARM][key] == initial[F15_ARM][key]
        for key in (
            "model_state_sha256",
            "optimizer_state_sha256",
            "rng_state_sha256",
            "optimizer_updates",
            "next_learning_rate",
        )
    }
    equality["schedule_signature"] = signatures[FLOW_ARM] == signatures[F15_ARM]
    if not all(equality.values()):
        raise RuntimeError(f"LCO branch initial-state equality failed: {equality}")
    result = {
        "format": STAGE_B_PREFLIGHT_FORMAT,
        "status": "COMPLETE / PASSED",
        "rows": rows,
        "branch_initial_state_equality": equality,
        "schedule_signature": signatures[FLOW_ARM],
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "official_labels_loaded": False,
    }
    _write_json(output, result)
    return output


@torch.inference_mode()
def _synthetic_validation(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: old_compare.BranchStore,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    per_class: dict[str, Any] = {}
    for cell in store.cells:
        point_labels: list[np.ndarray] = []
        point_scores: list[np.ndarray] = []
        object_labels: list[int] = []
        object_scores: list[float] = []
        pair_wins: list[float] = []
        for pair in cell.validation_pairs:
            batch = cell.batch("val", pair, device)
            output = _forward(model, batch)
            score = _point_score(output)[0]
            labels = batch["labels"][0]
            anomaly_label = labels[0].detach().cpu().numpy().astype(np.uint8)
            clean_label = np.zeros_like(anomaly_label)
            point_labels.extend([anomaly_label, clean_label])
            point_scores.extend(
                [
                    score[0].detach().cpu().numpy(),
                    score[1].detach().cpu().numpy(),
                ]
            )
            object_anomaly = float(_top_fraction_mean(score[0]))
            object_clean = float(_top_fraction_mean(score[1]))
            object_labels.extend([1, 0])
            object_scores.extend([object_anomaly, object_clean])
            pair_wins.append(float(object_anomaly > object_clean))
        labels_point = np.concatenate(point_labels)
        scores_point = np.concatenate(point_scores)
        labels_object = np.asarray(object_labels, dtype=np.uint8)
        scores_object = np.asarray(object_scores, dtype=np.float64)
        per_class[cell.class_name] = {
            "point": parent._metric(labels_point, scores_point),
            "object": parent._metric(labels_object, scores_object),
            "pair_object_win_fraction": float(np.mean(pair_wins)),
            "pairs": len(cell.validation_pairs),
        }
    macro = {
        "point_auroc": float(np.mean([row["point"]["auroc"] for row in per_class.values()])),
        "point_ap": float(np.mean([row["point"]["ap"] for row in per_class.values()])),
        "object_auroc": float(np.mean([row["object"]["auroc"] for row in per_class.values()])),
        "object_ap": float(np.mean([row["object"]["ap"] for row in per_class.values()])),
        "pair_object_win_fraction": float(
            np.mean([row["pair_object_win_fraction"] for row in per_class.values()])
        ),
    }
    return {"macro": macro, "per_class": per_class, "checkpoint_selection_performed": False}


@torch.inference_mode()
def _bound_audit(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: normal.NormalOnlyStore,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    iso: list[np.ndarray] = []
    aniso: list[np.ndarray] = []
    eigen: list[np.ndarray] = []
    for cell in store.cells:
        ids = sorted(
            cell.validation_clean_indices,
            key=lambda value: hashlib.sha256(
                f"{SEED}|detector-bound-audit|{cell.class_name}|{value}".encode()
            ).hexdigest(),
        )[:4]
        batch = cell.batch("val", ids, device)
        output = _forward(model, batch)
        iso.append(output["iso_log_ratio"][..., ::16].detach().cpu().numpy().reshape(-1))
        aniso.append(
            output["anisotropic_variance_ratio"][..., ::16, :].detach().cpu().numpy().reshape(-1, 3)
        )
        eigen.append(output["anisotropy_ratio"][..., ::16].detach().cpu().numpy().reshape(-1))
    iso_v = np.concatenate(iso)
    aniso_v = np.concatenate(aniso)
    eigen_v = np.concatenate(eigen)
    limit = float(normal.MODEL_CONFIG.iso_log_ratio_limit)
    upper = float(normal.MODEL_CONFIG.max_anisotropic_variance_ratio)
    return {
        "sample_rule": "4 heldout clean objects/class by SHA; every 16th point; all references",
        "iso_log_ratio_mean": float(iso_v.mean()),
        "iso_near_lower_fraction": float(np.mean(iso_v < -0.99 * limit)),
        "iso_near_upper_fraction": float(np.mean(iso_v > 0.99 * limit)),
        "anisotropic_ratio_mean": [float(value) for value in aniso_v.mean(axis=0)],
        "anisotropic_near_upper_fraction": [
            float(np.mean(aniso_v[:, index] > 0.99 * upper)) for index in range(3)
        ],
        "median_anisotropy_ratio": float(np.median(eigen_v)),
        "p90_anisotropy_ratio": float(np.quantile(eigen_v, 0.9)),
        "official_labels_loaded": False,
    }


def _arm_store(
    arm: str,
    flow: old_compare.BranchStore,
    f15: old_compare.BranchStore,
) -> old_compare.BranchStore:
    if arm == FLOW_ARM:
        return flow
    if arm == F15_ARM:
        return f15
    raise ValueError(arm)


def _train_arm(cfg: Config, device: torch.device) -> Path:
    if cfg.arm not in ARMS:
        raise RuntimeError("train-arm mode requires a frozen arm")
    branch = _load_stage_a_branch(cfg)
    _, flow, f15 = _anomaly_stores(cfg)
    store = _arm_store(cfg.arm, flow, f15)
    root = Path(cfg.output_dir) / ("flow" if cfg.arm == FLOW_ARM else "f15")
    manifest_path = root / "training_manifest.json"
    if manifest_path.is_file():
        return manifest_path
    root.mkdir(parents=True, exist_ok=True)
    last_path = root / "last.pt"
    start_epoch = 1
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last.get("format") != STAGE_B_LAST_FORMAT or last.get("arm") != cfg.arm:
            raise RuntimeError("invalid LCO Stage-B resume checkpoint")
        model = LeaveCenterOutEquivariantCovarianceField(
            normal.MODEL_CONFIG,
            baseline_sigma=float(branch["baseline_sigma"]),
        ).to(device)
        model.load_state_dict(last["model_state"], strict=True)
        optimizer = StageBCosineAdamW(model.parameters())
        optimizer.load_state_dict(last["optimizer_state"])
        _restore_rng_state(last["rng_state"])
        history = list(last["history"])
        initial_audit = dict(last["initial_audit"])
        start_epoch = int(last["epoch"]) + 1
        if len(optimizer.used_learning_rates) != (start_epoch - 1) * STAGE_B_UPDATES_PER_EPOCH:
            raise RuntimeError("LCO Stage-B resume update drift")
    else:
        model, optimizer, initial_audit = _restore_branch_model(branch, device)
        history = []
    started = time.time()
    for epoch in range(start_epoch, STAGE_B_EPOCHS + 1):
        row = _train_stage_b_epoch(
            model,
            store,
            optimizer,
            epoch=epoch,
            device=device,
            log_every=cfg.log_every,
        )
        history.append(row)
        torch.save(
            {
                "format": STAGE_B_LAST_FORMAT,
                "arm": cfg.arm,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": _capture_rng_state(),
                "history": history,
                "initial_audit": initial_audit,
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != STAGE_B_UPDATES:
        raise RuntimeError("LCO Stage-B did not complete exactly 1536 updates")
    synthetic = _synthetic_validation(model, store, device=device)
    normal_store = _normal_store(cfg)
    heldout_normal = normal.evaluate_heldout(model, normal_store, device=device)
    bound_audit = _bound_audit(model, normal_store, device=device)
    checkpoint_path = root / "final.pt"
    payload = {
        "format": CHECKPOINT_FORMAT,
        "arm": cfg.arm,
        "seed": SEED,
        "model_config": normal.MODEL_CONFIG.as_dict(),
        "model_state": model.state_dict(),
        "baseline_sigma": float(branch["baseline_sigma"]),
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_a_updates": STAGE_A_UPDATES,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_b_updates": STAGE_B_UPDATES,
        "checkpoint_rule": "fixed_stageB_epoch8_no_validation_selection",
        "score_contract": SCORE_CONTRACT,
        "detector_preregistration_sha256": DETECTOR_PREREGISTRATION_SHA256,
        "graph_amendment_sha256": GRAPH_AMENDMENT_SHA256,
        "shared_stage_a_model_state_sha256": branch["model_state_sha256"],
        "stage_b_initial_audit": initial_audit,
        "synthetic_validation": synthetic,
        "heldout_normal": heldout_normal,
        "bound_audit": bound_audit,
        "checkpoint_selected_using_validation": False,
        "official_path_argument_present": False,
        "official_labels_loaded": False,
    }
    torch.save(payload, checkpoint_path)
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / FIXED CHECKPOINT",
        "arm": cfg.arm,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "stage_a_updates": STAGE_A_UPDATES,
        "stage_b_updates": STAGE_B_UPDATES,
        "optimizer_updates": STAGE_B_UPDATES,
        "optimizer_audit": optimizer.audit(),
        "initial_audit": initial_audit,
        "schedule_signature": _schedule_signature(store),
        "synthetic_validation": synthetic,
        "heldout_normal_macro": heldout_normal["macro"],
        "bound_audit": bound_audit,
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def _finalize(cfg: Config) -> Path:
    root = Path(cfg.output_dir)
    output = root / "training_manifest.json"
    if output.is_file():
        return output
    branch = _load_stage_a_branch(cfg)
    preflight = json.loads((root / "stage_b_preflight.json").read_text())
    flow = json.loads((root / "flow" / "training_manifest.json").read_text())
    f15 = json.loads((root / "f15" / "training_manifest.json").read_text())
    if (
        preflight.get("status") != "COMPLETE / PASSED"
        or not all(preflight.get("branch_initial_state_equality", {}).values())
        or flow.get("status") != "COMPLETE / FIXED CHECKPOINT"
        or f15.get("status") != "COMPLETE / FIXED CHECKPOINT"
        or flow.get("schedule_signature") != f15.get("schedule_signature")
        or flow.get("schedule_signature") != preflight.get("schedule_signature")
        or flow.get("initial_audit") != f15.get("initial_audit")
    ):
        raise RuntimeError("LCO detector comparison is not a matched two-arm endpoint")
    result = {
        "format": FORMAT,
        "status": "COMPLETE / TWO FIXED CHECKPOINTS",
        "seed": SEED,
        "flow": flow,
        "f15": f15,
        "shared_stage_a": {
            "branch": str(_stage_a_branch_path(cfg).resolve()),
            "branch_sha256": _sha256(_stage_a_branch_path(cfg)),
            "model_state_sha256": branch["model_state_sha256"],
            "rng_state_sha256": branch["rng_state_sha256"],
            "gates": branch["gates"],
        },
        "branch_initial_state_equality": preflight["branch_initial_state_equality"],
        "stage_b_schedule_signature": preflight["schedule_signature"],
        "real3d12_required_for_both": True,
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
    }
    _write_json(output, result)
    return output


def run(cfg: Config) -> Path:
    device = _validate_documents(cfg)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    if cfg.mode == "stage-a-preflight":
        return _stage_a_preflight(cfg, device)
    if cfg.mode == "stage-a":
        return _stage_a(cfg, device)
    if cfg.mode == "stage-b-preflight":
        return _stage_b_preflight(cfg, device)
    if cfg.mode == "train-arm":
        return _train_arm(cfg, device)
    if cfg.mode == "finalize":
        return _finalize(cfg)
    raise AssertionError(cfg.mode)


def main(argv: Sequence[str] | None = None) -> None:
    path = run(_parse_args(argv))
    print(path, flush=True)


if __name__ == "__main__":
    main()
