#!/usr/bin/env python3
"""Normal-only feasibility for target-safe equivariant residual covariance."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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

from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from entries import build_real3d12_flow_archive_ecrmf_cache as cache  # noqa: E402
from entries import run_real3d12_flow_archive_ecrmf as parent  # noqa: E402

FORMAT = "real3d12_ecrmf_lco_equivariant_covariance_feasibility_result_v1"
CHECKPOINT_FORMAT = "real3d12_ecrmf_lco_equivariant_covariance_checkpoint_v1"
LAST_EPOCH_FORMAT = "real3d12_ecrmf_lco_equivariant_covariance_last_epoch_v1"
PREFLIGHT_FORMAT = "real3d12_ecrmf_lco_equivariant_covariance_preflight_v1"
SEED = parent.SEED
EPOCHS = 4
UPDATES_PER_EPOCH = 192
TOTAL_UPDATES = EPOCHS * UPDATES_PER_EPOCH
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
EVALUATION_BATCH_SIZE = 4
INITIAL_LR = 3.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
PREREGISTRATION_SHA256 = "7e38949abae75caf8c80add617fb000af0994d91d18e372beb83a4b29bca3635"
GRAPH_AMENDMENT_SHA256 = "0a1e8e23b1b3fb5e9c6dd02329bd2c35a5ce3e431fea40c7000977712dbe52e1"
MODEL_CONFIG = LeaveCenterOutCovarianceConfig()
GATES = {
    "conditional_gain_nats_per_point": 0.05,
    "anisotropic_gain_nats_per_point": 0.02,
    "shuffled_query_context_degradation": 0.01,
    "removed_query_context_degradation": 0.01,
    "median_anisotropy_ratio": 1.10,
    "target_perturbation_covariance_max_abs": 1.0e-7,
}


@dataclass(frozen=True)
class Config:
    cache_root: str
    cache_manifest: str
    selection: str
    preregistration: str
    graph_amendment: str
    output_dir: str
    classes: tuple[str, ...]
    seed: int = SEED
    epochs: int = EPOCHS
    logical_batch_size: int = LOGICAL_BATCH_SIZE
    gradient_accumulation: int = GRADIENT_ACCUMULATION
    learning_rate: float = INITIAL_LR
    weight_decay: float = WEIGHT_DECAY
    gradient_clip: float = GRADIENT_CLIP
    device: str = "cuda:0"
    log_every: int = 24
    preflight_only: bool = False


def _parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--graph-amendment", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=parent.CLASSES, required=True)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--epochs", type=int, choices=(EPOCHS,), default=EPOCHS)
    parser.add_argument(
        "--logical-batch-size",
        type=int,
        choices=(LOGICAL_BATCH_SIZE,),
        default=LOGICAL_BATCH_SIZE,
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        choices=(GRADIENT_ACCUMULATION,),
        default=GRADIENT_ACCUMULATION,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        choices=(INITIAL_LR,),
        default=INITIAL_LR,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        choices=(WEIGHT_DECAY,),
        default=WEIGHT_DECAY,
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        choices=(GRADIENT_CLIP,),
        default=GRADIENT_CLIP,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    parser.add_argument("--preflight-only", action="store_true")
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return Config(**values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(parent._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _seed_everything(seed: int) -> None:
    parent._seed_everything(seed)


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


class CosineAdamW:
    def __init__(self, parameters: Any) -> None:
        self.optimizer = torch.optim.AdamW(parameters, lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
        self.used_learning_rates: list[float] = []

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    @staticmethod
    def _learning_rate(update: int) -> float:
        return INITIAL_LR * 0.5 * (1.0 + math.cos(math.pi * int(update) / TOTAL_UPDATES))

    def step(self) -> float:
        update = len(self.used_learning_rates)
        if update >= TOTAL_UPDATES:
            raise RuntimeError("covariance optimizer exceeds frozen schedule")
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
        if set(payload) != {"optimizer", "used_learning_rates"}:
            raise RuntimeError("covariance optimizer state schema drift")
        used = [float(value) for value in payload["used_learning_rates"]]
        expected = [self._learning_rate(update) for update in range(len(used))]
        if len(used) > TOTAL_UPDATES or any(
            abs(left - right) > 1.0e-15 for left, right in zip(used, expected)
        ):
            raise RuntimeError("covariance optimizer learning-rate history drift")
        self.optimizer.load_state_dict(copy.deepcopy(dict(payload["optimizer"])))
        self.used_learning_rates = used
        for group in self.optimizer.param_groups:
            group["lr"] = self._learning_rate(len(used))


class NormalOnlyClassCell:
    """Cache view that cannot request anomaly geometry or open point labels."""

    def __init__(self, root: Path, class_name: str) -> None:
        self.root = Path(root) / class_name
        self.class_name = str(class_name)
        class_manifest_path = self.root / "class_manifest.json"
        class_manifest = json.loads(class_manifest_path.read_text(encoding="utf-8"))
        if (
            class_manifest.get("format") != cache.FORMAT
            or class_manifest.get("class_name") != class_name
            or class_manifest.get("graph_contract") != cache.GRAPH_CONTRACT
            or class_manifest.get("staging_retained") is not True
        ):
            raise RuntimeError(f"invalid normal-only covariance class cache: {class_manifest_path}")
        self.class_manifest_path = class_manifest_path
        self.class_manifest_sha256 = _sha256(class_manifest_path)
        self.references = {
            key: np.load(
                self.root / "references" / f"{key}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            for key in ("xyz", "local")
        }
        self.splits: dict[str, dict[str, Any]] = {}
        for split in ("train", "val"):
            split_root = self.root / split
            manifest = json.loads((split_root / "manifest.json").read_text(encoding="utf-8"))
            rows = json.loads((split_root / "rows.json").read_text(encoding="utf-8"))["rows"]
            if (
                manifest.get("format") != cache.FORMAT
                or int(manifest.get("records", -1)) != 192
                or int(manifest.get("point_count", -1)) != parent.POINT_COUNT
                or manifest.get("graph_contract") != cache.GRAPH_CONTRACT
                or len(rows) != 192
            ):
                raise RuntimeError(f"invalid normal-only covariance split: {split_root}")
            # Deliberately omit labels.npy and all anomaly-specific tensors.
            self.splits[split] = {
                "rows": rows,
                "xyz": np.load(split_root / "xyz.npy", mmap_mode="r", allow_pickle=False),
                "local": np.load(split_root / "local.npy", mmap_mode="r", allow_pickle=False),
                "cross": np.load(split_root / "cross.npy", mmap_mode="r", allow_pickle=False),
            }
        self.train_normal_indices = tuple(
            int(row["index"])
            for row in self.splits["train"]["rows"]
            if bool(row["active_for_training"]) and str(row["pair_role"]) in {"clean", "negative"}
        )
        self.validation_clean_indices = tuple(
            int(row["index"])
            for row in self.splits["val"]["rows"]
            if str(row["pair_role"]) == "clean"
        )
        if (
            len(self.train_normal_indices) != 128
            or len(set(self.train_normal_indices)) != 128
            or len(self.validation_clean_indices) != 96
            or len(set(self.validation_clean_indices)) != 96
        ):
            raise RuntimeError(f"{class_name}: normal-only covariance count drift")
        self._allowed = {
            "train": frozenset(self.train_normal_indices),
            "val": frozenset(self.validation_clean_indices),
        }
        self.stage_a_units = tuple(
            parent.Unit(-1, "normal", (index,)) for index in self.train_normal_indices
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
        split: str,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if split not in self._allowed:
            raise ValueError(f"unsupported normal-only split: {split}")
        index = tuple(int(value) for value in indices)
        if not index or not set(index).issubset(self._allowed[split]):
            raise RuntimeError(f"{self.class_name}/{split}: anomaly or non-normal row requested")
        store = self.splits[split]
        array_index = np.asarray(index, dtype=np.int64)
        return {
            "query_roles": self._tensor(store["xyz"][array_index][None], device, torch.float32),
            "references": self._tensor(self.references["xyz"][None], device, torch.float32),
            "reference_valid": torch.ones((1, len(index), 4), device=device, dtype=torch.bool),
            "query_local_index": self._tensor(
                store["local"][array_index][None], device, torch.long
            ),
            "reference_local_index": self._tensor(
                self.references["local"][None], device, torch.long
            ),
            "cross_reference_index": self._tensor(
                store["cross"][array_index][None], device, torch.long
            ),
        }


class NormalOnlyStore:
    """All-12 normal-only store with the exact parent Stage-A order."""

    def __init__(
        self,
        cache_root: Path,
        cache_manifest: Path,
        selection: Path,
        classes: Sequence[str],
    ) -> None:
        manifest = json.loads(Path(cache_manifest).read_text(encoding="utf-8"))
        if (
            manifest.get("format") != cache.FORMAT
            or manifest.get("status") != "COMPLETE / PASSED"
            or int(manifest.get("point_count", -1)) != parent.POINT_COUNT
            or manifest.get("graph_contract") != cache.GRAPH_CONTRACT
            or list(manifest.get("classes", [])) != list(classes)
            or manifest.get("selection_sha256") != _sha256(Path(selection))
        ):
            raise RuntimeError("normal-only covariance global cache drift")
        self.manifest_path = Path(cache_manifest)
        self.manifest_sha256 = _sha256(self.manifest_path)
        self.selection_sha256 = _sha256(Path(selection))
        self.baseline_sigma = float(manifest["baseline_sigma"])
        self.class_names = tuple(str(value) for value in classes)
        self.cells = [NormalOnlyClassCell(Path(cache_root), name) for name in self.class_names]
        self.cache_hashes = {
            str(self.manifest_path.resolve()): self.manifest_sha256,
            str(Path(selection).resolve()): self.selection_sha256,
            **{
                str(cell.class_manifest_path.resolve()): cell.class_manifest_sha256
                for cell in self.cells
            },
        }
        self.labels_file_opened = False
        self.anomaly_members_loaded = False

    def order(self, stage: str, epoch: int, seed: int) -> list[parent.Unit]:
        if stage != "A":
            raise ValueError("normal-only covariance store supports Stage A only")
        per_class: list[list[parent.Unit]] = []
        for class_id, cell in enumerate(self.cells):
            rows = [parent.Unit(class_id, unit.kind, unit.indices) for unit in cell.stage_a_units]
            rng = np.random.default_rng(int(seed) + 1009 * int(epoch) + 7919 * class_id)
            rng.shuffle(rows)
            per_class.append(rows)
        class_order = list(range(len(per_class)))
        random.Random(int(seed) + 17 * int(epoch)).shuffle(class_order)
        return [per_class[class_id][offset] for offset in range(128) for class_id in class_order]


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


def _train_epoch(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: NormalOnlyStore,
    optimizer: CosineAdamW,
    *,
    epoch: int,
    device: torch.device,
    log_every: int,
    preflight_only: bool = False,
) -> dict[str, Any]:
    model.train()
    order = store.order("A", epoch, SEED)
    if len(order) != UPDATES_PER_EPOCH * LOGICAL_BATCH_SIZE:
        raise RuntimeError("covariance Stage-A normal order drift")
    sums: defaultdict[str, float] = defaultdict(float)
    audits: list[dict[str, Any]] = []
    updates = 0
    for start in range(0, len(order), LOGICAL_BATCH_SIZE):
        optimizer.zero_grad()
        logical = order[start : start + LOGICAL_BATCH_SIZE]
        for unit in logical:
            batch = store.cells[unit.class_id].batch("train", unit.indices, device)
            output = _forward(model, batch)
            loss = output["conditional_nll"].mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite covariance normal NLL")
            (loss / float(GRADIENT_ACCUMULATION)).backward()
            sums["conditional_nll"] += float(loss) / float(GRADIENT_ACCUMULATION)
            sums["baseline_nll"] += float(output["baseline_nll"].mean()) / float(
                GRADIENT_ACCUMULATION
            )
            sums["gain"] += float(output["mixture_gain"].mean()) / float(GRADIENT_ACCUMULATION)
            sums["anisotropic_gain"] += float(output["anisotropic_gain"].mean()) / float(
                GRADIENT_ACCUMULATION
            )
        audit = _gradient_audit(model)
        if not audit["all_required_groups_positive_finite"] or audit["nonfinite_gradient_names"]:
            raise RuntimeError(f"covariance gradient audit failed: {audit}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(gradient_norm)):
            raise RuntimeError("non-finite covariance gradient norm")
        learning_rate = optimizer.step()
        updates += 1
        audits.append(
            {
                "epoch": epoch,
                "update": len(optimizer.used_learning_rates),
                "gradient_norm_before_clip": float(gradient_norm),
                "learning_rate": learning_rate,
                **audit,
            }
        )
        if log_every > 0 and updates % log_every == 0:
            print(
                f"[lco-eccf] epoch={epoch} update={updates}/{UPDATES_PER_EPOCH} "
                f"nll={sums['conditional_nll'] / updates:.6f} "
                f"gain={sums['gain'] / updates:.6f}",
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


def _validation_clean_indices(cell: NormalOnlyClassCell) -> list[int]:
    rows = list(cell.validation_clean_indices)
    if len(rows) != 96 or len(set(rows)) != 96:
        raise RuntimeError(f"{cell.class_name}: held-out clean count drift")
    return sorted(rows)


def _variant_score(
    model: LeaveCenterOutEquivariantCovarianceField,
    output: Mapping[str, torch.Tensor],
    *,
    query_permutation: torch.Tensor | None = None,
    remove_query_context: bool = False,
) -> dict[str, torch.Tensor]:
    predicted = model.predict_covariance(
        output["query_context"],
        output["reference_context"],
        output["k1_index"],
        query_permutation=query_permutation,
        remove_query_context=remove_query_context,
    )
    return model.score_from_covariance(
        output["fixed_displacement"],
        predicted["covariance"],
        output["reference_valid"][:, :, :, 0],
    )


@torch.inference_mode()
def _target_leakage_probe(
    model: LeaveCenterOutEquivariantCovarianceField,
    cell: NormalOnlyClassCell,
    index: int,
    device: torch.device,
) -> float:
    batch = cell.batch("val", (index,), device)
    target = int(
        hashlib.sha256(f"{SEED}|target-leakage|{cell.class_name}|{index}".encode()).hexdigest()[:8],
        16,
    ) % int(batch["query_roles"].shape[2])
    original = _forward(model, batch)
    changed = dict(batch)
    changed["query_roles"] = batch["query_roles"].clone()
    changed["query_roles"][:, :, target] += torch.tensor([0.37, -0.23, 0.19], device=device)
    perturbed = _forward(model, changed)
    return float(
        (original["covariance"][:, :, :, target] - perturbed["covariance"][:, :, :, target])
        .abs()
        .max()
    )


@torch.inference_mode()
def evaluate_heldout(
    model: LeaveCenterOutEquivariantCovarianceField,
    store: NormalOnlyStore,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    per_class: dict[str, dict[str, Any]] = {}
    global_anisotropy: list[np.ndarray] = []
    global_leakage = 0.0
    all_finite = True
    for cell in store.cells:
        sums: defaultdict[str, float] = defaultdict(float)
        points_seen = 0
        class_anisotropy: list[np.ndarray] = []
        clean_indices = _validation_clean_indices(cell)
        for start in range(0, len(clean_indices), EVALUATION_BATCH_SIZE):
            indices = clean_indices[start : start + EVALUATION_BATCH_SIZE]
            batch = cell.batch("val", indices, device)
            output = _forward(model, batch)
            points = int(output["conditional_nll"].numel())
            permutation = torch.roll(
                torch.arange(output["conditional_nll"].shape[-1], device=device),
                shifts=output["conditional_nll"].shape[-1] // 3,
            )
            shuffled = _variant_score(model, output, query_permutation=permutation)
            removed = _variant_score(model, output, remove_query_context=True)
            rows = {
                "conditional_nll": output["conditional_nll"],
                "baseline_nll": output["baseline_nll"],
                "isotropic_nll": output["isotropic_conditional_nll"],
                "shuffled_nll": shuffled["conditional_nll"],
                "removed_nll": removed["conditional_nll"],
            }
            if not all(bool(torch.isfinite(value).all()) for value in rows.values()):
                all_finite = False
            for key, value in rows.items():
                sums[key] += float(value.sum())
            posterior_mahalanobis = (output["posterior"] * output["mahalanobis"]).sum(dim=2)
            sums["posterior_weighted_mahalanobis"] += float(posterior_mahalanobis.sum())
            covariance_trace = output["covariance"].diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            posterior_trace = (output["posterior"] * covariance_trace).sum(dim=2)
            sums["posterior_weighted_covariance_trace"] += float(posterior_trace.sum())
            sampled = output["anisotropy_ratio"][..., ::16].detach().cpu().numpy().reshape(-1)
            class_anisotropy.append(sampled)
            points_seen += points
        leakage = _target_leakage_probe(model, cell, clean_indices[0], device)
        global_leakage = max(global_leakage, leakage)
        anisotropy = np.concatenate(class_anisotropy)
        global_anisotropy.append(anisotropy)
        average = {key: value / points_seen for key, value in sums.items()}
        per_class[cell.class_name] = {
            **average,
            "conditional_gain_nats_per_point": average["baseline_nll"] - average["conditional_nll"],
            "anisotropic_gain_nats_per_point": average["isotropic_nll"]
            - average["conditional_nll"],
            "shuffled_query_context_degradation": average["shuffled_nll"]
            - average["conditional_nll"],
            "removed_query_context_degradation": average["removed_nll"]
            - average["conditional_nll"],
            "median_anisotropy_ratio": float(np.median(anisotropy)),
            "p90_anisotropy_ratio": float(np.quantile(anisotropy, 0.9)),
            "target_perturbation_covariance_max_abs": leakage,
            "heldout_clean_objects": len(clean_indices),
            "points": points_seen,
        }
    metric_keys = (
        "conditional_nll",
        "baseline_nll",
        "isotropic_nll",
        "shuffled_nll",
        "removed_nll",
        "posterior_weighted_mahalanobis",
        "posterior_weighted_covariance_trace",
        "conditional_gain_nats_per_point",
        "anisotropic_gain_nats_per_point",
        "shuffled_query_context_degradation",
        "removed_query_context_degradation",
    )
    macro = {
        key: float(np.mean([float(row[key]) for row in per_class.values()])) for key in metric_keys
    }
    all_anisotropy = np.concatenate(global_anisotropy)
    macro.update(
        {
            "median_anisotropy_ratio": float(np.median(all_anisotropy)),
            "p90_anisotropy_ratio": float(np.quantile(all_anisotropy, 0.9)),
            "target_perturbation_covariance_max_abs": global_leakage,
            "heldout_clean_objects": sum(
                int(row["heldout_clean_objects"]) for row in per_class.values()
            ),
        }
    )
    return {
        "macro": macro,
        "per_class": per_class,
        "all_values_finite": all_finite,
        "official_labels_loaded": False,
        "anomaly_labels_loaded": False,
        "anomaly_members_loaded": False,
        "labels_file_opened": False,
    }


def _gate_rows(
    evaluation: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
) -> dict[str, bool]:
    macro = evaluation["macro"]
    gradients = all(
        bool(audit["all_required_groups_positive_finite"]) and not audit["nonfinite_gradient_names"]
        for epoch in history
        for audit in epoch["gradient_audits"]
    )
    return {
        "conditional_gain_nats_per_point": float(macro["conditional_gain_nats_per_point"])
        > GATES["conditional_gain_nats_per_point"],
        "anisotropic_gain_nats_per_point": float(macro["anisotropic_gain_nats_per_point"])
        > GATES["anisotropic_gain_nats_per_point"],
        "shuffled_query_context_degradation": float(macro["shuffled_query_context_degradation"])
        > GATES["shuffled_query_context_degradation"],
        "removed_query_context_degradation": float(macro["removed_query_context_degradation"])
        > GATES["removed_query_context_degradation"],
        "median_anisotropy_ratio": float(macro["median_anisotropy_ratio"])
        > GATES["median_anisotropy_ratio"],
        "target_perturbation_covariance_max_abs": float(
            macro["target_perturbation_covariance_max_abs"]
        )
        <= GATES["target_perturbation_covariance_max_abs"],
        "all_required_gradient_groups": gradients,
        "all_values_finite": bool(evaluation["all_values_finite"]),
        "all_12_classes_present": len(evaluation["per_class"]) == 12,
    }


def _validate(cfg: Config) -> tuple[torch.device, NormalOnlyStore]:
    if cfg.classes != tuple(parent.CLASSES) or int(cfg.seed) != SEED:
        raise RuntimeError("covariance feasibility requires canonical all-12 order and seed")
    if (
        int(cfg.epochs) != EPOCHS
        or int(cfg.logical_batch_size) != LOGICAL_BATCH_SIZE
        or int(cfg.gradient_accumulation) != GRADIENT_ACCUMULATION
    ):
        raise RuntimeError("covariance schedule/batch contract drift")
    if (
        abs(float(cfg.learning_rate) - INITIAL_LR) > 1.0e-15
        or abs(float(cfg.weight_decay) - WEIGHT_DECAY) > 1.0e-15
        or abs(float(cfg.gradient_clip) - GRADIENT_CLIP) > 1.0e-15
    ):
        raise RuntimeError("covariance optimizer contract drift")
    if int(cfg.log_every) < 0:
        raise ValueError("log-every must be non-negative")
    if _sha256(Path(cfg.preregistration)) != PREREGISTRATION_SHA256:
        raise RuntimeError("covariance preregistration SHA drift")
    if _sha256(Path(cfg.graph_amendment)) != GRAPH_AMENDMENT_SHA256:
        raise RuntimeError("covariance K16 self-position amendment SHA drift")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("covariance production requires CUDA")
    store = NormalOnlyStore(
        Path(cfg.cache_root),
        Path(cfg.cache_manifest),
        Path(cfg.selection),
        cfg.classes,
    )
    if store.labels_file_opened or store.anomaly_members_loaded:
        raise RuntimeError("normal-only covariance store opened forbidden data")
    return device, store


def run(cfg: Config) -> Path:
    device, store = _validate(cfg)
    output_dir = Path(cfg.output_dir).expanduser().resolve()
    result_path = output_dir / ("preflight.json" if cfg.preflight_only else "result.json")
    if result_path.is_file():
        return result_path
    expected_config = parent._sanitize(asdict(cfg))
    config_path = output_dir / "config.json"
    if output_dir.exists():
        if not config_path.is_file() or json.loads(config_path.read_text()) != expected_config:
            raise RuntimeError("covariance resume configuration drift")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(config_path, asdict(cfg))

    _seed_everything(SEED)
    model = LeaveCenterOutEquivariantCovarianceField(
        MODEL_CONFIG,
        baseline_sigma=store.baseline_sigma,
    ).to(device)
    optimizer = CosineAdamW(model.parameters())

    if cfg.preflight_only:
        torch.cuda.reset_peak_memory_stats(device)
        row = _train_epoch(
            model,
            store,
            optimizer,
            epoch=1,
            device=device,
            log_every=0,
            preflight_only=True,
        )
        leakage = _target_leakage_probe(
            model,
            store.cells[0],
            _validation_clean_indices(store.cells[0])[0],
            device,
        )
        result = {
            "format": PREFLIGHT_FORMAT,
            "status": "COMPLETE / PASSED",
            "row": row,
            "target_perturbation_covariance_max_abs": leakage,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "official_labels_loaded": False,
            "anomaly_labels_loaded": False,
            "anomaly_members_loaded": False,
            "labels_file_opened": False,
        }
        _write_json(result_path, result)
        return result_path

    history: list[dict[str, Any]] = []
    start_epoch = 1
    last_path = output_dir / "last_epoch.pt"
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last.get("format") != LAST_EPOCH_FORMAT:
            raise RuntimeError("covariance last-epoch format drift")
        model.load_state_dict(last["model_state"], strict=True)
        optimizer.load_state_dict(last["optimizer_state"])
        _restore_rng_state(last["rng_state"])
        history = list(last["history"])
        start_epoch = int(last["epoch"]) + 1
        if len(optimizer.used_learning_rates) != (start_epoch - 1) * UPDATES_PER_EPOCH:
            raise RuntimeError("covariance resume update drift")

    started = time.monotonic()
    for epoch in range(start_epoch, EPOCHS + 1):
        row = _train_epoch(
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
                "format": LAST_EPOCH_FORMAT,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "rng_state": _capture_rng_state(),
                "history": history,
            },
            last_path,
        )
    if len(optimizer.used_learning_rates) != TOTAL_UPDATES:
        raise RuntimeError("covariance fixed update contract not completed")
    evaluation = evaluate_heldout(model, store, device=device)
    gates = _gate_rows(evaluation, history)
    checkpoint_path = output_dir / "final.pt"
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "status": "NORMAL-ONLY FEASIBILITY CHECKPOINT",
            "seed": SEED,
            "epochs": EPOCHS,
            "optimizer_updates": len(optimizer.used_learning_rates),
            "checkpoint_rule": "fixed_epoch4_no_selection",
            "model_config": MODEL_CONFIG.as_dict(),
            "model_state": model.state_dict(),
            "baseline_sigma": store.baseline_sigma,
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "heldout_evaluation": evaluation,
            "gates": gates,
            "stage_b_started": False,
            "real3d_opened": False,
            "official_labels_loaded": False,
            "anomaly_labels_loaded": False,
            "anomaly_members_loaded": False,
            "labels_file_opened": False,
        },
        checkpoint_path,
    )
    result = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED" if all(gates.values()) else "COMPLETE / REJECTED",
        "scientific_question": "can target-safe query-local geometry predict held-out anisotropic normal residual covariance",
        "model_config": MODEL_CONFIG.as_dict(),
        "history": history,
        "heldout_evaluation": evaluation,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "optimizer_updates": len(optimizer.used_learning_rates),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "cache_hashes": dict(store.cache_hashes),
        "preregistration": str(Path(cfg.preregistration).resolve()),
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "graph_amendment": str(Path(cfg.graph_amendment).resolve()),
        "graph_amendment_sha256": GRAPH_AMENDMENT_SHA256,
        "elapsed_seconds": time.monotonic() - started,
        "stage_b_started": False,
        "real3d_opened": False,
        "official_labels_loaded": False,
        "anomaly_labels_loaded": False,
        "anomaly_members_loaded": False,
        "labels_file_opened": False,
    }
    _write_json(result_path, result)
    return result_path


def main(argv: Sequence[str] | None = None) -> None:
    path = run(_parse_args(argv))
    print(path, flush=True)


if __name__ == "__main__":
    main()
