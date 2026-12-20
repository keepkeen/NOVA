#!/usr/bin/env python3
"""Train a strictly normal-only 1536-update control from the frozen Stage-A branch."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from core.phase5_ad.e3_lco_conditional_tail import LCOConditionalTailCalibration
from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import build_real3d12_flow_anomaly_count_pool as count_pool
from entries import run_real3d12_ecrmf_lco_conditional_tail_flow_repair as tail
from entries import run_real3d12_ecrmf_leave_center_out_covariance_feasibility as normal
from entries import run_real3d12_flow_archive_ecrmf as parent

FORMAT = "real3d12_flow_synthesis_matched_update_normal_control_training_v1"
PREFLIGHT_FORMAT = "real3d12_flow_synthesis_matched_update_normal_control_preflight_v1"
LAST_FORMAT = "real3d12_flow_synthesis_matched_update_normal_control_last_v1"
CHECKPOINT_FORMAT = "real3d12_flow_synthesis_matched_update_normal_control_checkpoint_v1"

PROTOCOL_SHA256 = "c925e19ed735d4da7a3a6d0c4b57042d84349db6c67d9151fc94d5f9918927b7"
STAGE_A_CALIBRATION_SHA256 = "d948f56d090dc2f6fc9625b95587b319737d57cee0d9f45bbb1ea3b9f28652c4"
POOL_MANIFEST_SHA256 = "0503dfa17edb52cf09970777442655d6dfee1269111330c9c7b2a75c950fbaa8"
POOL_AUDIT_SHA256 = "bab4e585c99c7b71da5f998643327e14bed1382f482b5bec8274ad6ee560e015"
POOL_PLAN_SHA256 = "d9374c02649e4cece44be1d418b2dc516711ebe2c187279db95ca3f00d2be25b"


@dataclass(frozen=True)
class Config:
    pool_root: str
    pool_manifest: str
    pool_audit: str
    pool_plan: str
    parent_stage_a_branch: str
    stage_a_calibration: str
    protocol: str
    output_dir: str
    classes: tuple[str, ...]
    mode: str
    seed: int = tail.SEED
    device: str = "cuda:0"
    log_every: int = 24


def _parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", required=True)
    parser.add_argument("--pool-manifest", required=True)
    parser.add_argument("--pool-audit", required=True)
    parser.add_argument("--pool-plan", required=True)
    parser.add_argument("--parent-stage-a-branch", required=True)
    parser.add_argument("--stage-a-calibration", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=tail.CLASSES, required=True)
    parser.add_argument("--mode", choices=("preflight", "train"), required=True)
    parser.add_argument("--seed", type=int, choices=(tail.SEED,), default=tail.SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    row = vars(parser.parse_args(argv))
    row["classes"] = tuple(str(value) for value in row["classes"])
    return Config(**row)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tail._write_json(path, payload)


def _sha256(path: Path) -> str:
    return tail._sha256(path)


class MatchedNormalCell:
    """Normal-only cell with Flow-shaped unit identities but no anomaly arrays."""

    def __init__(self, root: Path, class_name: str) -> None:
        self.root = Path(root) / class_name
        self.class_name = str(class_name)
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest.get("format") != count_pool.FORMAT
            or manifest.get("class_name") != self.class_name
            or int(manifest.get("anomaly_pairs", -1)) != count_pool.MAX_COUNT
            or int(manifest.get("scan_hard", -1)) != count_pool.SCAN_HARD_PER_CLASS
            or manifest.get("official_labels_loaded") is not False
        ):
            raise RuntimeError(f"{self.class_name}: invalid verified count pool")
        rows = json.loads((self.root / "rows.json").read_text(encoding="utf-8"))["rows"]

        clean_by_pair: dict[str, int] = {}
        scans_by_rank: dict[int, int] = {}
        for row in rows:
            if not bool(row.get("active_for_training")):
                continue
            role = str(row.get("pair_role"))
            if role == "clean" and int(row.get("nested_rank", -1)) < 64:
                pair_id = str(row.get("pair_id"))
                if not pair_id or pair_id in clean_by_pair:
                    raise RuntimeError(f"{self.class_name}: clean pair identity drift")
                clean_by_pair[pair_id] = int(row["index"])
            elif role == "negative":
                rank = int(row.get("scan_rank", -1))
                if not 0 <= rank < 64 or rank in scans_by_rank:
                    raise RuntimeError(f"{self.class_name}: scan-rank drift")
                scans_by_rank[rank] = int(row["index"])

        self.clean_indices = tuple(clean_by_pair[key] for key in sorted(clean_by_pair))
        self.scan_indices = tuple(scans_by_rank[rank] for rank in range(64))
        if (
            len(self.clean_indices) != 64
            or len(set(self.clean_indices)) != 64
            or len(self.scan_indices) != 64
            or len(set(self.scan_indices)) != 64
            or set(self.clean_indices) & set(self.scan_indices)
        ):
            raise RuntimeError(f"{self.class_name}: matched normal count drift")

        self.stage_b_units = tuple(
            [parent.Unit(-1, "clean_triplet", (rank,)) for rank in range(64)]
            + [parent.Unit(-1, "scan", (index,)) for index in self.scan_indices]
        )
        self.xyz = np.load(self.root / "xyz.npy", mmap_mode="r", allow_pickle=False)
        self.local = np.load(self.root / "local.npy", mmap_mode="r", allow_pickle=False)
        self.cross = np.load(self.root / "cross.npy", mmap_mode="r", allow_pickle=False)
        reference_root = self.root / "references"
        self.reference_xyz = np.load(reference_root / "xyz.npy", mmap_mode="r", allow_pickle=False)
        self.reference_local = np.load(
            reference_root / "local.npy", mmap_mode="r", allow_pickle=False
        )

    @staticmethod
    def _tensor(
        value: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.from_numpy(np.array(value, copy=True)).to(device=device, dtype=dtype)

    def batch(
        self,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        index = np.asarray(tuple(int(value) for value in indices), dtype=np.int64)
        allowed = set(self.clean_indices) | set(self.scan_indices)
        if not len(index) or not set(index.tolist()).issubset(allowed):
            raise RuntimeError(f"{self.class_name}: non-normal pool row requested")
        return {
            "query_roles": self._tensor(self.xyz[index][None], device, torch.float32),
            "references": self._tensor(self.reference_xyz[None], device, torch.float32),
            "reference_valid": torch.ones((1, len(index), 4), device=device, dtype=torch.bool),
            "query_local_index": self._tensor(self.local[index][None], device, torch.long),
            "reference_local_index": self._tensor(self.reference_local[None], device, torch.long),
            "cross_reference_index": self._tensor(self.cross[index][None], device, torch.long),
        }


class MatchedNormalStore:
    """Exact Stage-B-sized normal-only store with historical Stage-B shuffling."""

    def __init__(self, cfg: Config) -> None:
        manifest = json.loads(Path(cfg.pool_manifest).read_text(encoding="utf-8"))
        audit = json.loads(Path(cfg.pool_audit).read_text(encoding="utf-8"))
        plan = json.loads(Path(cfg.pool_plan).read_text(encoding="utf-8"))
        if (
            manifest.get("format") != count_pool.FORMAT
            or manifest.get("status") != "COMPLETE / PASSED"
            or manifest.get("official_labels_loaded") is not False
            or list(manifest.get("classes", [])) != list(cfg.classes)
            or manifest.get("plan_sha256") != POOL_PLAN_SHA256
            or audit.get("status") != "COMPLETE / PASSED"
            or audit.get("official_labels_loaded") is not False
            or plan.get("format") != count_pool.PLAN_FORMAT
            or plan.get("status") != "COMPLETE / FROZEN"
            or plan.get("official_labels_loaded") is not False
        ):
            raise RuntimeError("invalid verified count-pool transport")
        self.class_names = tuple(cfg.classes)
        self.cells = [
            MatchedNormalCell(Path(cfg.pool_root), class_name) for class_name in self.class_names
        ]
        self.labels_file_opened = False
        self.anomaly_members_loaded = False
        if self.labels_file_opened or self.anomaly_members_loaded:
            raise RuntimeError("matched normal store opened anomaly-specific data")

    def order(self, epoch: int, seed: int) -> list[parent.Unit]:
        per_class: list[list[parent.Unit]] = []
        for class_id, cell in enumerate(self.cells):
            rows = [parent.Unit(class_id, unit.kind, unit.indices) for unit in cell.stage_b_units]
            rng = np.random.default_rng(int(seed) + 1009 * int(epoch) + 7919 * class_id + 1_000_003)
            rng.shuffle(rows)
            per_class.append(rows)
        class_order = list(range(len(per_class)))
        random.Random(int(seed) + 17 * int(epoch) + 37).shuffle(class_order)
        return [per_class[class_id][offset] for offset in range(128) for class_id in class_order]


def matched_triplet_indices(
    cell: MatchedNormalCell,
    rank: int,
    epoch: int,
) -> tuple[int, int, int]:
    j = int(rank)
    e = int(epoch)
    if not 0 <= j < 64 or not 1 <= e <= tail.STAGE_B_EPOCHS:
        raise ValueError("invalid matched normal rank/epoch")
    first = cell.clean_indices[j]
    second = cell.clean_indices[(j + 17 * e) % 64]
    scan = cell.scan_indices[(j + 17 * (e - 1)) % 64]
    if first == second:
        raise RuntimeError("matched clean roles are not pair-disjoint")
    return first, second, scan


def matched_mapping_audit(store: MatchedNormalStore) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    all_passed = True
    for cell in store.cells:
        epochs: dict[str, Any] = {}
        for epoch in range(1, tail.STAGE_B_EPOCHS + 1):
            triplets = [matched_triplet_indices(cell, rank, epoch) for rank in range(64)]
            second = [row[1] for row in triplets]
            scans = [row[2] for row in triplets]
            passed = (
                all(row[0] != row[1] for row in triplets)
                and sorted(second) == sorted(cell.clean_indices)
                and sorted(scans) == sorted(cell.scan_indices)
            )
            epochs[str(epoch)] = {
                "pair_disjoint": all(row[0] != row[1] for row in triplets),
                "second_clean_bijection": sorted(second) == sorted(cell.clean_indices),
                "scan_bijection": sorted(scans) == sorted(cell.scan_indices),
                "passed": passed,
            }
            all_passed = all_passed and passed
        per_class[cell.class_name] = epochs
    return {"all_passed": all_passed, "per_class": per_class}


def _load_calibration(path: Path) -> tuple[dict[str, Any], LCOConditionalTailCalibration]:
    if _sha256(path) != STAGE_A_CALIBRATION_SHA256:
        raise RuntimeError("Stage-A calibration SHA drift")
    row = json.loads(path.read_text(encoding="utf-8"))
    if "calibration" not in row or row.get("official_labels_loaded") not in (False, None):
        raise RuntimeError("invalid Stage-A calibration")
    return row, LCOConditionalTailCalibration.from_mapping(row["calibration"])


def _validate(cfg: Config) -> torch.device:
    if cfg.classes != tail.CLASSES or cfg.seed != tail.SEED or cfg.log_every < 0:
        raise RuntimeError("matched normal control configuration drift")
    frozen = {
        Path(cfg.protocol): PROTOCOL_SHA256,
        Path(cfg.parent_stage_a_branch): tail.PARENT_BRANCH_SHA256,
        Path(cfg.stage_a_calibration): STAGE_A_CALIBRATION_SHA256,
        Path(cfg.pool_manifest): POOL_MANIFEST_SHA256,
        Path(cfg.pool_audit): POOL_AUDIT_SHA256,
        Path(cfg.pool_plan): POOL_PLAN_SHA256,
    }
    for path, expected in frozen.items():
        if _sha256(path) != expected:
            raise RuntimeError(f"matched normal frozen SHA drift: {path}")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("matched normal control requires CUDA")
    return device


def normal_triplet_loss(
    output: Mapping[str, torch.Tensor],
    calibration: LCOConditionalTailCalibration,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rows = tail._score_rows(output, calibration)
    z = rows["z"]
    if z.ndim != 3 or int(z.shape[1]) != 3:
        raise ValueError("matched normal triplet loss expects three normal roles")
    objects = tail.top_fraction_mean(rows["point_score"], 0.01)
    gain = output["mixture_gain"]
    gain_loss = F.relu(tail.CLEAN_GAIN_MARGIN - gain).mean()
    point_negative = tail._soft_margin(z).mean()
    normal_tail = tail._soft_margin(objects - tail.NORMAL_OBJECT_TARGET).mean()
    total = gain_loss + 0.25 * point_negative + normal_tail
    return total, {
        "total": total.detach(),
        "normal_gain": gain.mean().detach(),
        "gain_loss": gain_loss.detach(),
        "point_negative": point_negative.detach(),
        "normal_tail": normal_tail.detach(),
        "object_normal": objects.mean().detach(),
        "anisotropic_gain_normal": output["anisotropic_gain"].mean().detach(),
    }


def _unit_loss(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: MatchedNormalStore,
    unit: parent.Unit,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cell = store.cells[unit.class_id]
    if unit.kind == "clean_triplet":
        indices = matched_triplet_indices(cell, int(unit.indices[0]), epoch)
        batch = cell.batch(indices, device)
        return normal_triplet_loss(tail._model_output(model, batch), calibration)
    if unit.kind == "scan":
        batch = cell.batch(unit.indices, device)
        return tail._scan_loss(tail._model_output(model, batch), calibration)
    raise RuntimeError(f"unexpected matched normal unit: {unit.kind}")


def _preflight(cfg: Config, device: torch.device) -> Path:
    path = Path(cfg.output_dir) / "preflight.json"
    if path.is_file():
        return path
    branch = tail._load_parent_branch(
        tail.Config(
            flow_cache_root=cfg.pool_root,
            flow_cache_manifest=cfg.pool_manifest,
            flow_cache_audit=cfg.pool_audit,
            flow_selection=cfg.pool_plan,
            parent_stage_a_branch=cfg.parent_stage_a_branch,
            normal_preregistration=cfg.protocol,
            graph_amendment=cfg.protocol,
            successor_preregistration=cfg.protocol,
            output_dir=cfg.output_dir,
            classes=cfg.classes,
            mode="preflight",
            seed=cfg.seed,
            device=cfg.device,
            log_every=cfg.log_every,
        )
    )
    _, calibration = _load_calibration(Path(cfg.stage_a_calibration))
    store = MatchedNormalStore(cfg)
    mapping = matched_mapping_audit(store)
    if not mapping["all_passed"]:
        raise RuntimeError("matched normal mapping audit failed")
    model, optimizer, initial = tail._restore_model_optimizer(branch, device)
    logical = store.order(1, cfg.seed)[: tail.LOGICAL_BATCH_SIZE]
    optimizer.zero_grad()
    sums: defaultdict[str, float] = defaultdict(float)
    kinds: list[str] = []
    torch.cuda.reset_peak_memory_stats()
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
            raise RuntimeError("non-finite matched normal preflight loss")
        (loss / tail.GRADIENT_ACCUMULATION).backward()
        for key, value in parts.items():
            sums[key] += float(value) / tail.GRADIENT_ACCUMULATION
        kinds.append(unit.kind)
    gradient = normal._gradient_audit(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tail.GRADIENT_CLIP)
    if (
        not gradient["all_required_groups_positive_finite"]
        or gradient["nonfinite_gradient_names"]
        or not bool(torch.isfinite(norm))
    ):
        raise RuntimeError("matched normal preflight gradient failure")
    result = {
        "format": PREFLIGHT_FORMAT,
        "status": "COMPLETE / PASSED BEFORE UPDATE 1",
        "initial_audit": initial,
        "mapping_audit": mapping,
        "unit_kind_counts": dict(Counter(unit.kind for unit in store.order(1, cfg.seed))),
        "logical_unit_kinds": kinds,
        "loss_parts": dict(sums),
        "gradient_audit": gradient,
        "gradient_norm_before_clip": float(norm),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "labels_file_opened": store.labels_file_opened,
        "anomaly_members_loaded": store.anomaly_members_loaded,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "official_labels_loaded": False,
    }
    _write_json(path, result)
    return path


def _train_epoch(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: MatchedNormalStore,
    optimizer: tail.predecessor.StageBCosineAdamW,
    *,
    epoch: int,
    calibration: LCOConditionalTailCalibration,
    device: torch.device,
    log_every: int,
) -> dict[str, Any]:
    model.train()
    order = store.order(epoch, tail.SEED)
    if len(order) != tail.STAGE_B_UPDATES_PER_EPOCH * tail.LOGICAL_BATCH_SIZE:
        raise RuntimeError("matched normal Stage-B order length drift")
    sums: defaultdict[str, float] = defaultdict(float)
    updates = 0
    max_gradient_norm = 0.0
    all_required = True
    for start in range(0, len(order), tail.LOGICAL_BATCH_SIZE):
        optimizer.zero_grad()
        for unit in order[start : start + tail.LOGICAL_BATCH_SIZE]:
            loss, parts = _unit_loss(
                model,
                store,
                unit,
                epoch=epoch,
                calibration=calibration,
                device=device,
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite matched normal training loss")
            (loss / tail.GRADIENT_ACCUMULATION).backward()
            for key, value in parts.items():
                sums[key] += float(value) / tail.GRADIENT_ACCUMULATION
        gradient = normal._gradient_audit(model)
        if (
            not gradient["all_required_groups_positive_finite"]
            or gradient["nonfinite_gradient_names"]
        ):
            raise RuntimeError(f"matched normal gradient audit failed: {gradient}")
        all_required = all_required and bool(gradient["all_required_groups_positive_finite"])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tail.GRADIENT_CLIP)
        if not bool(torch.isfinite(norm)):
            raise RuntimeError("non-finite matched normal gradient norm")
        max_gradient_norm = max(max_gradient_norm, float(norm))
        optimizer.step()
        updates += 1
        if log_every > 0 and updates % log_every == 0:
            print(
                f"[matched-normal] epoch={epoch} "
                f"update={updates}/{tail.STAGE_B_UPDATES_PER_EPOCH} "
                f"loss={sums['total'] / updates:.6f} "
                f"gain={sums['normal_gain'] / updates:.6f}",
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
    calibration_payload, calibration = _load_calibration(Path(cfg.stage_a_calibration))

    tail_cfg = tail.Config(
        flow_cache_root=cfg.pool_root,
        flow_cache_manifest=cfg.pool_manifest,
        flow_cache_audit=cfg.pool_audit,
        flow_selection=cfg.pool_plan,
        parent_stage_a_branch=cfg.parent_stage_a_branch,
        normal_preregistration=cfg.protocol,
        graph_amendment=cfg.protocol,
        successor_preregistration=cfg.protocol,
        output_dir=cfg.output_dir,
        classes=cfg.classes,
        mode="train",
        seed=cfg.seed,
        device=cfg.device,
        log_every=cfg.log_every,
    )
    branch = tail._load_parent_branch(tail_cfg)
    store = MatchedNormalStore(cfg)
    mapping = matched_mapping_audit(store)
    if not mapping["all_passed"]:
        raise RuntimeError("matched normal mapping audit failed")

    last_path = root / "last.pt"
    start_epoch = 1
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if (
            last.get("format") != LAST_FORMAT
            or last.get("protocol_sha256") != PROTOCOL_SHA256
            or last.get("parent_branch_sha256") != tail.PARENT_BRANCH_SHA256
            or last.get("calibration_sha256") != STAGE_A_CALIBRATION_SHA256
        ):
            raise RuntimeError("invalid matched normal resume checkpoint")
        model = LeaveCenterOutEquivariantCovarianceField(
            normal.MODEL_CONFIG,
            baseline_sigma=float(branch["baseline_sigma"]),
        ).to(device)
        model.load_state_dict(last["model_state"], strict=True)
        optimizer = tail.predecessor.StageBCosineAdamW(model.parameters())
        optimizer.load_state_dict(last["optimizer_state"])
        tail._restore_rng_state(last["rng_state"])
        history = list(last["history"])
        initial = dict(last["initial_audit"])
        start_epoch = int(last["epoch"]) + 1
    else:
        model, optimizer, initial = tail._restore_model_optimizer(branch, device)
        history = []

    started = time.time()
    for epoch in range(start_epoch, tail.STAGE_B_EPOCHS + 1):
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
                "rng_state": tail._capture_rng_state(),
                "history": history,
                "initial_audit": initial,
                "protocol_sha256": PROTOCOL_SHA256,
                "parent_branch_sha256": tail.PARENT_BRANCH_SHA256,
                "calibration_sha256": STAGE_A_CALIBRATION_SHA256,
            },
            last_path,
        )

    if len(optimizer.used_learning_rates) != tail.STAGE_B_UPDATES:
        raise RuntimeError("matched normal control did not complete 1536 updates")
    checkpoint_path = root / "final.pt"
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "status": "COMPLETE / FIXED EPOCH 8 MATCHED NORMAL CONTROL",
        "seed": tail.SEED,
        "model_config": normal.MODEL_CONFIG.as_dict(),
        "model_state": model.state_dict(),
        "model_state_sha256": tail._model_state_sha256(model.state_dict()),
        "baseline_sigma": float(branch["baseline_sigma"]),
        "stage_a_updates": tail.predecessor.STAGE_A_UPDATES,
        "stage_b_epochs": tail.STAGE_B_EPOCHS,
        "stage_b_updates": tail.STAGE_B_UPDATES,
        "checkpoint_rule": "fixed_epoch8_no_selection",
        "calibration": calibration.as_dict(),
        "calibration_sha256": STAGE_A_CALIBRATION_SHA256,
        "calibration_source": str(Path(cfg.stage_a_calibration).resolve()),
        "protocol_sha256": PROTOCOL_SHA256,
        "parent_branch_sha256": tail.PARENT_BRANCH_SHA256,
        "parent_model_state_sha256": tail.PARENT_MODEL_STATE_SHA256,
        "parent_rng_state_sha256": tail.PARENT_RNG_STATE_SHA256,
        "normal_roles_per_class": {"clean": 64, "scan": 64},
        "mapping_audit": mapping,
        "labels_file_opened": store.labels_file_opened,
        "anomaly_members_loaded": store.anomaly_members_loaded,
        "official_path_argument_present": False,
        "official_labels_loaded": False,
        "checkpoint_selected_using_validation": False,
    }
    torch.save(checkpoint, checkpoint_path)
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / FIXED MATCHED NORMAL CHECKPOINT",
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "model_state_sha256": checkpoint["model_state_sha256"],
        "optimizer_updates": tail.STAGE_B_UPDATES,
        "optimizer_audit": optimizer.audit(),
        "initial_audit": initial,
        "history": history,
        "mapping_audit": mapping,
        "unit_kind_counts": dict(Counter(unit.kind for unit in store.order(1, cfg.seed))),
        "labels_file_opened": store.labels_file_opened,
        "anomaly_members_loaded": store.anomaly_members_loaded,
        "calibration_sha256": STAGE_A_CALIBRATION_SHA256,
        "calibration_payload_sha256": tail._json_sha256(calibration_payload),
        "protocol_sha256": PROTOCOL_SHA256,
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def run(cfg: Config) -> Path:
    device = _validate(cfg)
    if cfg.mode == "preflight":
        return _preflight(cfg, device)
    return _train(cfg, device)


def main(argv: Sequence[str] | None = None) -> None:
    path = run(_parse_args(argv))
    print(path, flush=True)


if __name__ == "__main__":
    main()
