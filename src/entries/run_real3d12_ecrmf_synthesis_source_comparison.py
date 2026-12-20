#!/usr/bin/env python3
"""Run one shared ECRMF Stage A and matched Flow/F15 Stage-B branches."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_reference_mixture_normality_field import (  # noqa: E402
    E3ReferenceMixtureNormalityField,
)
from entries import build_real3d12_f15_ecrmf_cache as f15_cache  # noqa: E402
from entries import run_real3d12_flow_archive_ecrmf as trainer  # noqa: E402

FORMAT = "real3d12_ecrmf_synthesis_source_comparison_training_v1"
BRANCH_FORMAT = "real3d12_ecrmf_shared_stageA_branch_v1"
FLOW_ARM = trainer.ARM
F15_ARM = "F15-ECRMF-v1"
ARMS = (FLOW_ARM, F15_ARM)
COMPARISON_PREREGISTRATION_SHA256 = (
    "2a92ffa911c6fb75a1197201717008476b52e61d7ba5b4212472a6d68f804c4a"
)


@dataclass(frozen=True)
class ComparisonConfig:
    flow_cache_root: str
    flow_cache_manifest: str
    flow_selection: str
    f15_cache_root: str
    f15_cache_manifest: str
    preregistration: str
    amendment: str
    data_amendment: str
    label_amendment: str
    comparison_preregistration: str
    output_dir: str
    classes: tuple[str, ...]
    seed: int = trainer.SEED
    device: str = "cuda:0"
    log_every: int = 24
    preflight_only: bool = False


def _parse_args(argv: Sequence[str] | None = None) -> ComparisonConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-cache-root", required=True)
    parser.add_argument("--flow-cache-manifest", required=True)
    parser.add_argument("--flow-selection", required=True)
    parser.add_argument("--f15-cache-root", required=True)
    parser.add_argument("--f15-cache-manifest", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--amendment", required=True)
    parser.add_argument("--data-amendment", required=True)
    parser.add_argument("--label-amendment", required=True)
    parser.add_argument("--comparison-preregistration", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--classes",
        nargs="+",
        choices=trainer.CLASSES,
        required=True,
    )
    parser.add_argument("--seed", type=int, choices=(trainer.SEED,), default=trainer.SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    parser.add_argument("--preflight-only", action="store_true")
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return ComparisonConfig(**values)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    trainer._write_json(path, payload)


def _model_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode())
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _update_content_digest(digest: Any, value: Any) -> None:
    if isinstance(value, Mapping):
        digest.update(b"mapping\0")
        for key in sorted(value, key=lambda item: repr(item)):
            _update_content_digest(digest, key)
            _update_content_digest(digest, value[key])
        return
    if isinstance(value, list) or isinstance(value, tuple):
        digest.update(type(value).__name__.encode() + b"\0")
        for item in value:
            _update_content_digest(digest, item)
        return
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"torch\0")
        digest.update(str(tensor.dtype).encode() + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
        digest.update(tensor.numpy().tobytes())
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"numpy\0")
        digest.update(array.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0")
        digest.update(array.view(np.uint8).reshape(-1).tobytes())
        return
    if isinstance(value, np.generic):
        _update_content_digest(digest, value.item())
        return
    if (
        value is None
        or isinstance(value, str)
        or isinstance(value, bytes)
        or isinstance(value, bool)
        or isinstance(value, int)
        or isinstance(value, float)
    ):
        digest.update(type(value).__name__.encode() + b"\0")
        digest.update(repr(value).encode() + b"\0")
        return
    raise TypeError(f"unsupported deterministic digest value: {type(value)!r}")


def _torch_payload_sha256(payload: Any) -> str:
    digest = hashlib.sha256()
    _update_content_digest(digest, payload)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [row.clone() for row in torch.cuda.get_rng_state_all()],
    }


def restore_rng_state(payload: Mapping[str, Any]) -> None:
    if set(payload) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise RuntimeError("ECRMF branch RNG schema drift")
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch_cpu"])
    torch.cuda.set_rng_state_all(list(payload["torch_cuda"]))


def rng_state_sha256(payload: Mapping[str, Any]) -> str:
    return _torch_payload_sha256(payload)


def _matched_flow_validation_pairs(cell: trainer.ClassCell) -> list[tuple[int, int]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in cell.splits["val"]["rows"]:
        if row["pair_role"] in {"anomaly", "clean"}:
            grouped[str(row["pair_id"])].append(row)
    rows: list[tuple[str, tuple[int, int]]] = []
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise RuntimeError(f"{cell.class_name}: incomplete flow validation pair")
        anomaly = next(row for row in pair_rows if row["pair_role"] == "anomaly")
        clean = next(row for row in pair_rows if row["pair_role"] == "clean")
        rows.append((pair_id, (int(anomaly["index"]), int(clean["index"]))))
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{trainer.SEED}|matched_val|{cell.class_name}|{row[0]}".encode()
        ).hexdigest(),
    )
    if len(ranked) != 96:
        raise RuntimeError(f"{cell.class_name}: flow validation source count drift")
    return [pair for _, pair in ranked[: f15_cache.VALIDATION_PAIRS_PER_CLASS]]


class FlowBranchCell:
    def __init__(self, source: trainer.ClassCell) -> None:
        self.source = source
        self.class_name = source.class_name
        self.stage_a_units = source.stage_a_units
        self.stage_b_units = source.stage_b_units
        self.validation_pairs = _matched_flow_validation_pairs(source)

    def batch(
        self,
        split: str,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        return self.source.batch(split, indices, device)


def _load_f15_split(root: Path, split: str) -> dict[str, Any]:
    split_root = root / split
    manifest = json.loads((split_root / "manifest.json").read_text())
    expected_pairs = (
        f15_cache.TRAIN_PAIRS_PER_CLASS
        if split == "train"
        else f15_cache.VALIDATION_PAIRS_PER_CLASS
    )
    if (
        manifest.get("format") != f15_cache.FORMAT
        or int(manifest.get("pairs", -1)) != expected_pairs
        or int(manifest.get("records", -1)) != 2 * expected_pairs
        or manifest.get("graph_contract") != trainer.cache.GRAPH_CONTRACT
        or manifest.get("geometry_dtype") != "float32"
        or manifest.get("label_contract") != "exact_pair_change"
    ):
        raise RuntimeError(f"invalid matched F15 ECRMF split: {split_root}")
    return {
        "manifest": manifest,
        "rows": json.loads((split_root / "rows.json").read_text())["rows"],
        **{
            name: np.load(
                split_root / f"{name}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            for name in (
                "xyz",
                "labels",
                "local",
                "coarse",
                "coarse_local",
                "interpolation",
                "cross",
            )
        },
    }


def _pair_indices(rows: Sequence[Mapping[str, Any]]) -> list[tuple[int, int]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["pair_id"])].append(row)
    pairs: list[tuple[int, int]] = []
    for pair_id in sorted(grouped):
        pair_rows = grouped[pair_id]
        if len(pair_rows) != 2:
            raise RuntimeError(f"incomplete matched pair: {pair_id}")
        anomaly = next(row for row in pair_rows if row["pair_role"] == "anomaly")
        clean = next(row for row in pair_rows if row["pair_role"] == "clean")
        pairs.append((int(anomaly["index"]), int(clean["index"])))
    return pairs


class F15BranchCell:
    def __init__(
        self,
        root: Path,
        class_name: str,
        flow_cell: trainer.ClassCell,
    ) -> None:
        self.root = Path(root) / class_name
        self.class_name = class_name
        self.flow_cell = flow_cell
        class_manifest_path = self.root / "class_manifest.json"
        class_manifest = json.loads(class_manifest_path.read_text())
        if (
            class_manifest.get("format") != f15_cache.FORMAT
            or int(class_manifest.get("train_pairs", -1)) != f15_cache.TRAIN_PAIRS_PER_CLASS
            or int(class_manifest.get("validation_pairs", -1))
            != f15_cache.VALIDATION_PAIRS_PER_CLASS
            or class_manifest.get("float16_dense_cache_used") is not False
        ):
            raise RuntimeError(f"invalid F15 ECRMF class cache: {class_manifest_path}")
        self.class_manifest_path = class_manifest_path
        self.class_manifest_sha256 = trainer._sha256(class_manifest_path)
        self.splits = {split: _load_f15_split(self.root, split) for split in ("train", "val")}
        train_pairs = _pair_indices(self.splits["train"]["rows"])
        self.validation_pairs = _pair_indices(self.splits["val"]["rows"])
        scan_indices = [
            int(row["index"])
            for row in flow_cell.splits["train"]["rows"]
            if row["pair_role"] == "negative" and bool(row["active_for_training"])
        ]
        if len(train_pairs) != 64 or len(scan_indices) != 64 or len(self.validation_pairs) != 64:
            raise RuntimeError(f"{class_name}: F15 branch unit-count drift")
        self.virtual_scan_offset = 2 * f15_cache.TRAIN_PAIRS_PER_CLASS
        self.scan_indices = tuple(scan_indices)
        self.stage_a_units = flow_cell.stage_a_units
        self.stage_b_units = [trainer.Unit(-1, "pair", pair) for pair in train_pairs] + [
            trainer.Unit(-1, "scan", (self.virtual_scan_offset + offset,))
            for offset in range(len(scan_indices))
        ]

    @staticmethod
    def _tensor(
        value: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.from_numpy(np.array(value, copy=True)).to(
            device=device,
            dtype=dtype,
        )

    def _f15_batch(
        self,
        split: str,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        store = self.splits[split]
        index = np.asarray(indices, dtype=np.int64)
        references = self.flow_cell.references
        return {
            "query_roles": self._tensor(store["xyz"][index][None], device, torch.float32),
            "references": self._tensor(references["xyz"][None], device, torch.float32),
            "reference_valid": torch.ones(
                (1, len(index), 4),
                device=device,
                dtype=torch.bool,
            ),
            "query_local_index": self._tensor(store["local"][index][None], device, torch.long),
            "reference_local_index": self._tensor(references["local"][None], device, torch.long),
            "cross_reference_index": self._tensor(store["cross"][index][None], device, torch.long),
            "query_coarse_index": self._tensor(store["coarse"][index][None], device, torch.long),
            "query_coarse_local_index": self._tensor(
                store["coarse_local"][index][None], device, torch.long
            ),
            "query_interpolation_index": self._tensor(
                store["interpolation"][index][None], device, torch.long
            ),
            "reference_coarse_index": self._tensor(references["coarse"][None], device, torch.long),
            "reference_coarse_local_index": self._tensor(
                references["coarse_local"][None], device, torch.long
            ),
            "reference_interpolation_index": self._tensor(
                references["interpolation"][None], device, torch.long
            ),
            "labels": self._tensor(store["labels"][index][None], device, torch.bool),
        }

    def batch(
        self,
        split: str,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        values = tuple(int(value) for value in indices)
        if split == "val" or all(value < self.virtual_scan_offset for value in values):
            return self._f15_batch(split, values, device)
        if split != "train" or len(values) != 1 or values[0] < self.virtual_scan_offset:
            raise RuntimeError("F15 branch mixed pair/scan batch is invalid")
        offset = values[0] - self.virtual_scan_offset
        if offset < 0 or offset >= len(self.scan_indices):
            raise RuntimeError("F15 branch virtual scan index drift")
        return self.flow_cell.batch(
            "train",
            (self.scan_indices[offset],),
            device,
        )


class BranchStore:
    def __init__(
        self,
        *,
        cells: Sequence[Any],
        class_names: Sequence[str],
        baseline_sigma: float,
        cache_hashes: Mapping[str, str],
    ) -> None:
        self.cells = list(cells)
        self.class_names = tuple(str(value) for value in class_names)
        self.baseline_sigma = float(baseline_sigma)
        self.cache_hashes = dict(cache_hashes)

    def order(self, stage: str, epoch: int, seed: int) -> list[trainer.Unit]:
        return trainer.E3RMFStore.order(self, stage, epoch, seed)


def _flow_branch_store(flow_store: trainer.E3RMFStore) -> BranchStore:
    return BranchStore(
        cells=[FlowBranchCell(cell) for cell in flow_store.cells],
        class_names=flow_store.class_names,
        baseline_sigma=flow_store.baseline_sigma,
        cache_hashes=flow_store.cache_hashes,
    )


def _f15_branch_store(
    cfg: ComparisonConfig,
    flow_store: trainer.E3RMFStore,
) -> BranchStore:
    manifest_path = Path(cfg.f15_cache_manifest)
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("format") != f15_cache.FORMAT
        or manifest.get("status") != "COMPLETE / PASSED"
        or list(manifest.get("classes", [])) != list(cfg.classes)
        or int(manifest.get("train_pairs_per_class", -1)) != 64
        or int(manifest.get("validation_pairs_per_class", -1)) != 64
        or manifest.get("geometry_dtype") != "float32"
        or manifest.get("label_contract") != "exact_pair_change"
    ):
        raise RuntimeError("global matched F15 ECRMF cache drift")
    cells = [
        F15BranchCell(
            Path(cfg.f15_cache_root),
            class_name,
            flow_store.cells[index],
        )
        for index, class_name in enumerate(cfg.classes)
    ]
    hashes = {
        **flow_store.cache_hashes,
        str(manifest_path.resolve()): trainer._sha256(manifest_path),
        **{str(cell.class_manifest_path.resolve()): cell.class_manifest_sha256 for cell in cells},
    }
    return BranchStore(
        cells=cells,
        class_names=cfg.classes,
        baseline_sigma=flow_store.baseline_sigma,
        cache_hashes=hashes,
    )


def _schedule_signature(store: BranchStore) -> str:
    digest = hashlib.sha256()
    for epoch in range(1, trainer.STAGE_B_EPOCHS + 1):
        for unit in store.order("B", epoch, trainer.SEED):
            digest.update(f"{epoch}|{unit.class_id}|{unit.kind}\n".encode())
    return digest.hexdigest()


def _flow_train_config(cfg: ComparisonConfig) -> trainer.TrainConfig:
    return trainer.TrainConfig(
        cache_root=cfg.flow_cache_root,
        cache_manifest=cfg.flow_cache_manifest,
        selection=cfg.flow_selection,
        preregistration=cfg.preregistration,
        amendment=cfg.amendment,
        data_amendment=cfg.data_amendment,
        label_amendment=cfg.label_amendment,
        output_dir=cfg.output_dir,
        classes=cfg.classes,
        seed=cfg.seed,
        device=cfg.device,
        log_every=cfg.log_every,
        preflight_only=False,
    )


def _validate(cfg: ComparisonConfig) -> tuple[torch.device, trainer.E3RMFStore]:
    if tuple(cfg.classes) != tuple(trainer.CLASSES) or cfg.seed != trainer.SEED:
        raise ValueError("ECRMF comparison class/seed contract drift")
    comparison = Path(cfg.comparison_preregistration)
    if trainer._sha256(comparison) != COMPARISON_PREREGISTRATION_SHA256:
        raise RuntimeError("ECRMF comparison preregistration SHA drift")
    device, flow_store = trainer._validate(_flow_train_config(cfg))
    if int(cfg.log_every) < 0:
        raise ValueError("log-every must be non-negative")
    return device, flow_store


def _branch_state(
    model: E3ReferenceMixtureNormalityField,
    optimizer: trainer.CosineAdamW,
    feasibility: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    rng_state = capture_rng_state()
    return {
        "format": BRANCH_FORMAT,
        "stage_a_epochs": trainer.STAGE_A_EPOCHS,
        "stage_a_updates": len(optimizer.used_learning_rates),
        "model_state": model_state,
        "model_state_sha256": _model_state_sha256(model_state),
        "optimizer_state": optimizer_state,
        "optimizer_state_sha256": _torch_payload_sha256(optimizer_state),
        "rng_state": rng_state,
        "rng_state_sha256": rng_state_sha256(rng_state),
        "feasibility": trainer._sanitize(feasibility),
        "stage_a_history": trainer._sanitize(list(history)),
    }


def _restore_branch(
    branch: Mapping[str, Any],
    baseline_sigma: float,
    device: torch.device,
    *,
    expected_stage_a_updates: int = trainer.STAGE_A_UPDATES,
) -> tuple[
    E3ReferenceMixtureNormalityField,
    trainer.CosineAdamW,
    dict[str, Any],
]:
    if (
        branch.get("format") != BRANCH_FORMAT
        or int(branch.get("stage_a_epochs", -1)) != trainer.STAGE_A_EPOCHS
        or int(branch.get("stage_a_updates", -1)) != int(expected_stage_a_updates)
    ):
        raise RuntimeError("ECRMF shared Stage-A branch contract drift")
    model = E3ReferenceMixtureNormalityField(
        trainer.MODEL_CONFIG,
        baseline_sigma=baseline_sigma,
    ).to(device)
    model.load_state_dict(branch["model_state"], strict=True)
    optimizer = trainer.CosineAdamW(
        model.parameters(),
        lr=trainer.INITIAL_LR,
        weight_decay=trainer.WEIGHT_DECAY,
    )
    # torch.optim.Optimizer.load_state_dict may retain references to optimizer
    # state tensors from the supplied mapping.  Each comparison arm must own an
    # independent copy; otherwise stepping the first arm can mutate the frozen
    # shared Stage-A branch before the second arm restores from it.
    optimizer.load_state_dict(copy.deepcopy(branch["optimizer_state"]))
    restore_rng_state(branch["rng_state"])
    audit = {
        "model_state_sha256": _model_state_sha256(model.state_dict()),
        "optimizer_state_sha256": _torch_payload_sha256(optimizer.state_dict()),
        "rng_state_sha256": rng_state_sha256(capture_rng_state()),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "next_learning_rate": float(optimizer.optimizer.param_groups[0]["lr"]),
    }
    if (
        audit["model_state_sha256"] != branch["model_state_sha256"]
        or audit["optimizer_state_sha256"] != branch["optimizer_state_sha256"]
        or audit["rng_state_sha256"] != branch["rng_state_sha256"]
        or audit["optimizer_updates"] != int(expected_stage_a_updates)
    ):
        raise RuntimeError(f"ECRMF branch restore is not exact: {audit}")
    return model, optimizer, audit


def _branch_checkpoint(
    *,
    arm: str,
    model: E3ReferenceMixtureNormalityField,
    optimizer: trainer.CosineAdamW,
    store: BranchStore,
    cfg: ComparisonConfig,
    validation: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    branch_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format": trainer.CHECKPOINT_FORMAT,
        "arm": arm,
        "seed": trainer.SEED,
        "model_config": trainer.MODEL_CONFIG.as_dict(),
        "objective_config": trainer.OBJECTIVE_CONFIG.as_dict(),
        "model_state": model.state_dict(),
        "baseline_sigma": store.baseline_sigma,
        "training_config": asdict(cfg),
        "cache_hashes": dict(store.cache_hashes),
        "stage_a_epochs": trainer.STAGE_A_EPOCHS,
        "stage_b_epochs": trainer.STAGE_B_EPOCHS,
        "stage_a_updates": trainer.STAGE_A_UPDATES,
        "stage_b_updates": trainer.STAGE_B_UPDATES,
        "optimizer_updates_executed": len(optimizer.used_learning_rates),
        "score_contract": trainer.SCORE_CONTRACT,
        "training_contract": trainer.TRAINING_CONTRACT,
        "float_contract": trainer.FLOAT_CONTRACT,
        "checkpoint_rule": "fixed_stageB_epoch8_no_validation_selection",
        "validation": trainer._sanitize(validation),
        "feasibility": trainer._sanitize(feasibility),
        "shared_stage_a_branch_audit": trainer._sanitize(branch_audit),
        "comparison_preregistration_sha256": COMPARISON_PREREGISTRATION_SHA256,
        "class_id_input_used": False,
        "per_class_parameters_used": False,
        "official_path_argument_present": False,
        "official_split_opened": False,
        "official_labels_loaded": False,
        "official_used_for_training_or_selection": False,
    }


def _run_branch(
    *,
    arm: str,
    branch: Mapping[str, Any],
    store: BranchStore,
    cfg: ComparisonConfig,
    device: torch.device,
    output_root: Path,
) -> dict[str, Any]:
    manifest_path = output_root / "training_manifest.json"
    if manifest_path.is_file():
        completed = json.loads(manifest_path.read_text())
        if (
            completed.get("status") != "COMPLETE / FIXED CHECKPOINT"
            or completed.get("arm") != arm
            or int(completed.get("optimizer_updates", -1)) != trainer.TOTAL_UPDATES
            or not Path(completed.get("checkpoint", "")).is_file()
        ):
            raise RuntimeError(f"invalid completed ECRMF branch: {manifest_path}")
        return completed

    last_path = output_root / "last.pt"
    start_epoch = 1
    if output_root.exists() and last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        epoch = int(last.get("epoch", -1))
        if (
            last.get("format") != "real3d12_ecrmf_comparison_last_epoch_v2"
            or last.get("arm") != arm
            or not 1 <= epoch <= trainer.STAGE_B_EPOCHS
        ):
            raise RuntimeError(f"invalid ECRMF branch resume checkpoint: {last_path}")
        model = E3ReferenceMixtureNormalityField(
            trainer.MODEL_CONFIG,
            baseline_sigma=store.baseline_sigma,
        ).to(device)
        model.load_state_dict(last["model_state"], strict=True)
        optimizer = trainer.CosineAdamW(
            model.parameters(),
            lr=trainer.INITIAL_LR,
            weight_decay=trainer.WEIGHT_DECAY,
        )
        optimizer.load_state_dict(last["optimizer_state"])
        expected_updates = trainer.STAGE_A_UPDATES + epoch * trainer.STAGE_B_UPDATES_PER_EPOCH
        if len(optimizer.used_learning_rates) != expected_updates:
            raise RuntimeError(f"{arm}: resumed optimizer update drift")
        restore_rng_state(last["rng_state"])
        history = [dict(row) for row in last["history"]]
        gradient_rows = [dict(row) for row in last["gradient_rows"]]
        restore_audit = dict(last["branch_restore_audit"])
        start_epoch = epoch + 1
        print(f"[ecrmf-resume] arm={arm} next_epoch={start_epoch}", flush=True)
    else:
        if output_root.exists():
            failed = output_root.with_name(
                output_root.name + f".partial-before-epoch-{os.getpid()}"
            )
            os.replace(output_root, failed)
        model, optimizer, restore_audit = _restore_branch(
            branch,
            store.baseline_sigma,
            device,
        )
        output_root.mkdir(parents=True, exist_ok=False)
        history = []
        gradient_rows = []
    started = time.time()
    for epoch in range(start_epoch, trainer.STAGE_B_EPOCHS + 1):
        row = trainer._train_epoch(
            model,
            store,
            optimizer,
            stage="B",
            epoch=epoch,
            device=device,
            log_every=cfg.log_every,
            preflight_only=False,
        )
        gradient_rows.extend(row.pop("gradient_audits"))
        row["elapsed_seconds"] = time.time() - started
        history.append(row)
        _write_json(output_root / "history.json", {"epochs": history})
        torch.save(
            {
                "format": "real3d12_ecrmf_comparison_last_epoch_v2",
                "arm": arm,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": capture_rng_state(),
                "history": history,
                "gradient_rows": gradient_rows,
                "branch_restore_audit": restore_audit,
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != trainer.TOTAL_UPDATES:
        raise RuntimeError(f"{arm}: total optimizer update drift")
    validation = trainer.evaluate_validation(model, store, device=device)
    payload = _branch_checkpoint(
        arm=arm,
        model=model,
        optimizer=optimizer,
        store=store,
        cfg=cfg,
        validation=validation,
        feasibility=branch["feasibility"],
        branch_audit=restore_audit,
    )
    final = output_root / "final.pt"
    torch.save(payload, final)
    optimizer_audit = optimizer.audit()
    _write_json(output_root / "optimizer_audit.json", optimizer_audit)
    _write_json(
        output_root / "gradient_audit.json",
        {
            "attempts": len(gradient_rows),
            "all_required_groups_positive_finite": all(
                row["all_required_groups_positive_finite"] for row in gradient_rows
            ),
            "all_nonfinite_lists_empty": all(
                not row["nonfinite_gradient_names"] for row in gradient_rows
            ),
            "records": gradient_rows,
        },
    )
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / FIXED CHECKPOINT",
        "arm": arm,
        "checkpoint": str(final.resolve()),
        "checkpoint_sha256": trainer._sha256(final),
        "stage_a_updates": trainer.STAGE_A_UPDATES,
        "stage_b_updates": trainer.STAGE_B_UPDATES,
        "optimizer_updates": trainer.TOTAL_UPDATES,
        "validation": validation,
        "optimizer_audit": optimizer_audit,
        "branch_restore_audit": restore_audit,
        "schedule_signature": _schedule_signature(store),
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(output_root / "training_manifest.json", manifest)
    return manifest


def _preflight(
    cfg: ComparisonConfig,
    device: torch.device,
    flow_store: trainer.E3RMFStore,
    flow_branch: BranchStore,
    f15_branch: BranchStore,
    output_dir: Path,
) -> Path:
    trainer._seed_everything(cfg.seed)
    model = E3ReferenceMixtureNormalityField(
        trainer.MODEL_CONFIG,
        baseline_sigma=flow_store.baseline_sigma,
    ).to(device)
    optimizer = trainer.CosineAdamW(
        model.parameters(),
        lr=trainer.INITIAL_LR,
        weight_decay=trainer.WEIGHT_DECAY,
    )
    stage_a = trainer._train_epoch(
        model,
        flow_store,
        optimizer,
        stage="A",
        epoch=1,
        device=device,
        log_every=0,
        preflight_only=True,
    )
    branch = _branch_state(model, optimizer, {}, [stage_a])
    rows: dict[str, Any] = {"stage_a": stage_a}
    for arm, store in ((FLOW_ARM, flow_branch), (F15_ARM, f15_branch)):
        arm_model, arm_optimizer, audit = _restore_branch(
            branch,
            store.baseline_sigma,
            device,
            expected_stage_a_updates=1,
        )
        row = trainer._train_epoch(
            arm_model,
            store,
            arm_optimizer,
            stage="B",
            epoch=1,
            device=device,
            log_every=0,
            preflight_only=True,
        )
        rows[arm] = {"restore": audit, "stage_b": row}
    result = {
        "format": "real3d12_ecrmf_synthesis_comparison_backward_preflight_v1",
        "status": "COMPLETE / PASSED",
        "rows": rows,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "official_labels_loaded": False,
    }
    path = output_dir / "preflight.json"
    _write_json(path, result)
    return path


def run(cfg: ComparisonConfig) -> Path:
    device, flow_store = _validate(cfg)
    f15_store = _f15_branch_store(cfg, flow_store)
    flow_branch = _flow_branch_store(flow_store)
    if _schedule_signature(flow_branch) != _schedule_signature(f15_store):
        raise RuntimeError("Flow/F15 class-kind Stage-B schedules are not matched")
    output_dir = Path(cfg.output_dir).expanduser().resolve()
    if cfg.preflight_only:
        if (output_dir / "preflight.json").is_file():
            return output_dir / "preflight.json"
        if output_dir.exists():
            config_path = output_dir / "config.json"
            expected = trainer._sanitize(asdict(cfg))
            if not config_path.is_file() or json.loads(config_path.read_text()) != expected:
                raise RuntimeError("ECRMF preflight resume configuration drift")
            failed = output_dir.with_name(output_dir.name + f".engineering-invalid-{os.getpid()}")
            os.replace(output_dir, failed)
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(output_dir / "config.json", asdict(cfg))
        return _preflight(
            cfg,
            device,
            flow_store,
            flow_branch,
            f15_store,
            output_dir,
        )

    config_path = output_dir / "config.json"
    expected_config = trainer._sanitize(asdict(cfg))
    if output_dir.exists():
        if not config_path.is_file() or json.loads(config_path.read_text()) != expected_config:
            raise RuntimeError("ECRMF comparison resume configuration drift")
        if (output_dir / "comparison_training_manifest.json").is_file():
            return output_dir / "comparison_training_manifest.json"
        if (output_dir / "scientific_failure.json").is_file():
            return output_dir / "scientific_failure.json"
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(config_path, asdict(cfg))

    branch_path = output_dir / "shared_stage_a_branch.pt"
    if branch_path.is_file():
        branch = torch.load(branch_path, map_location="cpu", weights_only=False)
        if (
            branch.get("format") != BRANCH_FORMAT
            or int(branch.get("stage_a_updates", -1)) != trainer.STAGE_A_UPDATES
            or branch.get("model_state_sha256") != _model_state_sha256(branch["model_state"])
            or branch.get("optimizer_state_sha256")
            != _torch_payload_sha256(branch["optimizer_state"])
            or branch.get("rng_state_sha256") != rng_state_sha256(branch["rng_state"])
        ):
            raise RuntimeError("saved shared Stage-A branch is invalid")
        feasibility = dict(branch["feasibility"])
    else:
        stage_a_last = output_dir / "stage_a_last.pt"
        start_epoch = 1
        if stage_a_last.is_file():
            last = torch.load(stage_a_last, map_location="cpu", weights_only=False)
            epoch = int(last.get("epoch", -1))
            if (
                last.get("format") != "real3d12_ecrmf_shared_stage_a_last_epoch_v1"
                or not 1 <= epoch <= trainer.STAGE_A_EPOCHS
            ):
                raise RuntimeError("invalid shared Stage-A resume checkpoint")
            model = E3ReferenceMixtureNormalityField(
                trainer.MODEL_CONFIG,
                baseline_sigma=flow_store.baseline_sigma,
            ).to(device)
            model.load_state_dict(last["model_state"], strict=True)
            optimizer = trainer.CosineAdamW(
                model.parameters(),
                lr=trainer.INITIAL_LR,
                weight_decay=trainer.WEIGHT_DECAY,
            )
            optimizer.load_state_dict(last["optimizer_state"])
            expected_updates = epoch * trainer.STAGE_A_UPDATES_PER_EPOCH
            if len(optimizer.used_learning_rates) != expected_updates:
                raise RuntimeError("resumed shared Stage-A optimizer update drift")
            restore_rng_state(last["rng_state"])
            history = [dict(row) for row in last["history"]]
            stage_a_gradient_rows = [dict(row) for row in last["gradient_rows"]]
            start_epoch = epoch + 1
            print(
                f"[ecrmf-resume] shared-stageA next_epoch={start_epoch}",
                flush=True,
            )
        else:
            trainer._seed_everything(cfg.seed)
            model = E3ReferenceMixtureNormalityField(
                trainer.MODEL_CONFIG,
                baseline_sigma=flow_store.baseline_sigma,
            ).to(device)
            optimizer = trainer.CosineAdamW(
                model.parameters(),
                lr=trainer.INITIAL_LR,
                weight_decay=trainer.WEIGHT_DECAY,
            )
            history = []
            stage_a_gradient_rows = []
        started = time.time()
        for epoch in range(start_epoch, trainer.STAGE_A_EPOCHS + 1):
            row = trainer._train_epoch(
                model,
                flow_store,
                optimizer,
                stage="A",
                epoch=epoch,
                device=device,
                log_every=cfg.log_every,
                preflight_only=False,
            )
            stage_a_gradient_rows.extend(row.pop("gradient_audits"))
            row["elapsed_seconds"] = time.time() - started
            history.append(row)
            _write_json(output_dir / "stage_a_history.json", {"epochs": history})
            torch.save(
                {
                    "format": "real3d12_ecrmf_shared_stage_a_last_epoch_v1",
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": capture_rng_state(),
                    "history": history,
                    "gradient_rows": stage_a_gradient_rows,
                },
                stage_a_last,
            )
        if len(optimizer.used_learning_rates) != trainer.STAGE_A_UPDATES:
            raise RuntimeError("shared Stage-A optimizer update drift")
        feasibility = trainer.feasibility_audit(model, flow_store, device=device)
        _write_json(output_dir / "stage_a_feasibility.json", feasibility)
        _write_json(
            output_dir / "stage_a_gradient_audit.json",
            {
                "attempts": len(stage_a_gradient_rows),
                "all_required_groups_positive_finite": all(
                    row["all_required_groups_positive_finite"] for row in stage_a_gradient_rows
                ),
                "all_nonfinite_lists_empty": all(
                    not row["nonfinite_gradient_names"] for row in stage_a_gradient_rows
                ),
                "records": stage_a_gradient_rows,
                "official_labels_loaded": False,
            },
        )
        branch = _branch_state(model, optimizer, feasibility, history)
        torch.save(branch, branch_path)
        _write_json(
            output_dir / "shared_stage_a_branch.json",
            {
                key: value
                for key, value in branch.items()
                if key not in {"model_state", "optimizer_state", "rng_state"}
            }
            | {
                "path": str(branch_path.resolve()),
                "sha256": trainer._sha256(branch_path),
            },
        )

    if not bool(feasibility["all_gates_passed"]):
        failure = output_dir / "scientific_failure.json"
        _write_json(
            failure,
            {
                "status": "COMPLETE / SCIENTIFIC FEASIBILITY REJECTED",
                "stage": "shared Stage A",
                "feasibility": feasibility,
                "stage_b_started": False,
            },
        )
        return failure

    manifests = {
        FLOW_ARM: _run_branch(
            arm=FLOW_ARM,
            branch=branch,
            store=flow_branch,
            cfg=cfg,
            device=device,
            output_root=output_dir / "branches" / "flow",
        ),
        F15_ARM: _run_branch(
            arm=F15_ARM,
            branch=branch,
            store=f15_store,
            cfg=cfg,
            device=device,
            output_root=output_dir / "branches" / "f15",
        ),
    }
    flow_restore = manifests[FLOW_ARM]["branch_restore_audit"]
    f15_restore = manifests[F15_ARM]["branch_restore_audit"]
    equality = {
        key: flow_restore[key] == f15_restore[key]
        for key in (
            "model_state_sha256",
            "optimizer_state_sha256",
            "rng_state_sha256",
            "optimizer_updates",
            "next_learning_rate",
        )
    }
    equality["schedule_signature"] = (
        manifests[FLOW_ARM]["schedule_signature"] == manifests[F15_ARM]["schedule_signature"]
    )
    if not all(equality.values()):
        raise RuntimeError(f"Flow/F15 branch equivalence failed: {equality}")
    flow_validation = manifests[FLOW_ARM]["validation"]["macro"]
    f15_validation = manifests[F15_ARM]["validation"]["macro"]
    result = {
        "format": FORMAT,
        "status": "COMPLETE / TWO FIXED CHECKPOINTS",
        "shared_stage_a_branch": str(branch_path.resolve()),
        "shared_stage_a_branch_sha256": trainer._sha256(branch_path),
        "branch_initial_state_equality": equality,
        "arms": manifests,
        "synthetic_validation_f15_minus_flow": {
            key: float(f15_validation[key] - flow_validation[key]) for key in flow_validation
        },
        "checkpoint_selection_performed": False,
        "official_labels_loaded": False,
        "real3d12_required_for_both": True,
    }
    path = output_dir / "comparison_training_manifest.json"
    _write_json(path, result)
    print(path, flush=True)
    return path


if __name__ == "__main__":
    run(_parse_args())
