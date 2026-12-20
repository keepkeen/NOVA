#!/usr/bin/env python3
"""Two-stage fixed-checkpoint training for flow-archive E3-RMF."""

from __future__ import annotations

import argparse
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
from typing import Any, NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_reference_mixture_normality_field import (  # noqa: E402
    E3ReferenceMixtureFieldConfig,
    E3ReferenceMixtureNormalityField,
    ECRMFObjectiveConfig,
    ecrmf_clean_feasibility_loss,
    ecrmf_pair_loss,
    representation_diagnostics,
)
from core.phase5_ad.metrics import safe_ap, safe_auc  # noqa: E402
from entries import build_real3d12_flow_archive_ecrmf_cache as cache  # noqa: E402

FORMAT = "real3d12_flow_archive_ecrmf_training_manifest_v1"
CHECKPOINT_FORMAT = "real3d12_flow_archive_ecrmf_checkpoint_v1"
ARM = "flow-archive-ECRMF-v1"
SEED = 20260812
STAGE_A_EPOCHS = 4
STAGE_B_EPOCHS = 8
LOGICAL_BATCH_SIZE = 8
PHYSICAL_MICROBATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
INITIAL_LR = 3.0e-4
WEIGHT_DECAY = 1.0e-4
GRADIENT_CLIP = 1.0
POINT_COUNT = cache.POINT_COUNT
CLASSES = cache.CLASSES
MODEL_CONFIG = E3ReferenceMixtureFieldConfig()
OBJECTIVE_CONFIG = ECRMFObjectiveConfig()
SCORE_CONTRACT = "point=softplus_conditional_regret;object=top1pct_mean(point)"
TRAINING_CONTRACT = (
    "stageA4_all_active_train_normals_stageB8_active_pairs_and_scan_normals_"
    "micro1_accumulate8_seed20260812_v1"
)
FLOAT_CONTRACT = "all_model_geometry_field_and_score_float32_no_amp_v1"
PREREGISTRATION_SHA256 = "517a68b29159a8f1f9bae5be9ddfabcef21608f515c469979f19585ea7932fb9"
AMENDMENT_SHA256 = "d72ed0575938a270b06a3e7b3c319e03a8d80316d43ea2eabd7c0d4d1bcf523b"
DATA_AMENDMENT_SHA256 = "226beb4211673d5a3af4b8a0ccc099783396df06ecc3bb98c3ce8082a247de6f"
LABEL_AMENDMENT_SHA256 = "26561fd0239c2871408eef00473a150a761ee9ce77bdcc271ca1255400012c5c"

STAGE_A_NORMALS_PER_CLASS = 128
STAGE_B_UNITS_PER_CLASS = 128
STAGE_A_UPDATES_PER_EPOCH = len(CLASSES) * STAGE_A_NORMALS_PER_CLASS // 8
STAGE_B_UPDATES_PER_EPOCH = len(CLASSES) * STAGE_B_UNITS_PER_CLASS // 8
STAGE_A_UPDATES = STAGE_A_EPOCHS * STAGE_A_UPDATES_PER_EPOCH
STAGE_B_UPDATES = STAGE_B_EPOCHS * STAGE_B_UPDATES_PER_EPOCH
TOTAL_UPDATES = STAGE_A_UPDATES + STAGE_B_UPDATES

FEASIBILITY_THRESHOLDS = {
    "scalar_spatial_std": 1.0e-3,
    "vector_norm_spatial_std": 1.0e-3,
    "reference_token_relative_separation": 1.0e-3,
    "router_spatial_std": 1.0e-3,
    "mean_spatial_std": 1.0e-3,
    "sigma_spatial_std": 1.0e-4,
    "conditional_gain_ratio": 0.01,
    "subset_conditional_degradation": 0.0,
    "remove_best_conditional_increase": 0.0,
}


@dataclass(frozen=True)
class TrainConfig:
    cache_root: str
    cache_manifest: str
    selection: str
    preregistration: str
    amendment: str
    data_amendment: str
    label_amendment: str
    output_dir: str
    classes: tuple[str, ...]
    seed: int = SEED
    stage_a_epochs: int = STAGE_A_EPOCHS
    stage_b_epochs: int = STAGE_B_EPOCHS
    logical_batch_size: int = LOGICAL_BATCH_SIZE
    physical_microbatch_size: int = PHYSICAL_MICROBATCH_SIZE
    gradient_accumulation: int = GRADIENT_ACCUMULATION
    learning_rate: float = INITIAL_LR
    weight_decay: float = WEIGHT_DECAY
    gradient_clip: float = GRADIENT_CLIP
    device: str = "cuda:0"
    log_every: int = 24
    preflight_only: bool = False


class Unit(NamedTuple):
    class_id: int
    kind: str
    indices: tuple[int, ...]


def _parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--cache-manifest", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--amendment", required=True)
    parser.add_argument("--data-amendment", required=True)
    parser.add_argument("--label-amendment", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, required=True)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--stage-a-epochs", type=int, default=STAGE_A_EPOCHS)
    parser.add_argument("--stage-b-epochs", type=int, default=STAGE_B_EPOCHS)
    parser.add_argument("--logical-batch-size", type=int, default=LOGICAL_BATCH_SIZE)
    parser.add_argument(
        "--physical-microbatch-size",
        type=int,
        default=PHYSICAL_MICROBATCH_SIZE,
    )
    parser.add_argument("--gradient-accumulation", type=int, default=GRADIENT_ACCUMULATION)
    parser.add_argument("--learning-rate", type=float, default=INITIAL_LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--gradient-clip", type=float, default=GRADIENT_CLIP)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-every", type=int, default=24)
    parser.add_argument("--preflight-only", action="store_true")
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return TrainConfig(**values)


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
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list) or isinstance(value, tuple):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu())
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)


def _top_fraction_mean(values: torch.Tensor, fraction: float = 0.01) -> torch.Tensor:
    count = max(1, int(round(int(values.shape[-1]) * float(fraction))))
    return torch.topk(values, k=count, dim=-1, largest=True, sorted=False).values.mean(dim=-1)


def _metric(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    return {
        "auroc": safe_auc(labels.astype(np.uint8), scores.astype(np.float64)),
        "ap": safe_ap(labels.astype(np.uint8), scores.astype(np.float64)),
    }


class ClassCell:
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
            raise RuntimeError(f"invalid E3-RMF class cache: {class_manifest_path}")
        self.class_manifest_path = class_manifest_path
        self.class_manifest_sha256 = _sha256(class_manifest_path)
        self.references = {
            key: np.load(
                self.root / "references" / f"{key}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            for key in ("xyz", "local", "coarse", "coarse_local", "interpolation")
        }
        self.splits: dict[str, dict[str, Any]] = {}
        for split in ("train", "val"):
            split_root = self.root / split
            manifest = json.loads((split_root / "manifest.json").read_text(encoding="utf-8"))
            if (
                manifest.get("format") != cache.FORMAT
                or int(manifest.get("records", -1)) != 192
                or int(manifest.get("point_count", -1)) != POINT_COUNT
                or manifest.get("graph_contract") != cache.GRAPH_CONTRACT
            ):
                raise RuntimeError(f"invalid split cache: {split_root}")
            rows = json.loads((split_root / "rows.json").read_text(encoding="utf-8"))["rows"]
            self.splits[split] = {
                "manifest": manifest,
                "rows": rows,
                "xyz": np.load(split_root / "xyz.npy", mmap_mode="r", allow_pickle=False),
                "labels": np.load(split_root / "labels.npy", mmap_mode="r", allow_pickle=False),
                "local": np.load(split_root / "local.npy", mmap_mode="r", allow_pickle=False),
                "coarse": np.load(split_root / "coarse.npy", mmap_mode="r", allow_pickle=False),
                "coarse_local": np.load(
                    split_root / "coarse_local.npy", mmap_mode="r", allow_pickle=False
                ),
                "interpolation": np.load(
                    split_root / "interpolation.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                ),
                "cross": np.load(split_root / "cross.npy", mmap_mode="r", allow_pickle=False),
            }
        self.stage_a_units = self._normal_units()
        self.stage_b_units = self._stage_b_units()
        self.validation_pairs = self._pairs("val", active_only=False)
        if (
            len(self.stage_a_units) != STAGE_A_NORMALS_PER_CLASS
            or len(self.stage_b_units) != STAGE_B_UNITS_PER_CLASS
            or len(self.validation_pairs) != 96
        ):
            raise RuntimeError(f"{class_name}: E3-RMF unit-count drift")

    def _pairs(self, split: str, *, active_only: bool) -> list[tuple[int, int]]:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in self.splits[split]["rows"]:
            if row["pair_role"] in {"anomaly", "clean"}:
                if active_only and not bool(row["active_for_training"]):
                    continue
                grouped[str(row["pair_id"])].append(row)
        pairs: list[tuple[int, int]] = []
        for pair_id in sorted(grouped):
            rows = grouped[pair_id]
            if len(rows) != 2:
                raise RuntimeError(f"{self.class_name}/{split}: incomplete pair")
            anomaly = next(row for row in rows if row["pair_role"] == "anomaly")
            clean = next(row for row in rows if row["pair_role"] == "clean")
            pairs.append((int(anomaly["index"]), int(clean["index"])))
        return pairs

    def _normal_units(self) -> list[Unit]:
        units = []
        for row in self.splits["train"]["rows"]:
            if bool(row["active_for_training"]) and row["pair_role"] in {
                "clean",
                "negative",
            }:
                units.append(Unit(-1, "normal", (int(row["index"]),)))
        return units

    def _stage_b_units(self) -> list[Unit]:
        units = [Unit(-1, "pair", pair) for pair in self._pairs("train", active_only=True)]
        units.extend(
            Unit(-1, "scan", (int(row["index"]),))
            for row in self.splits["train"]["rows"]
            if bool(row["active_for_training"]) and row["pair_role"] == "negative"
        )
        return units

    @staticmethod
    def _tensor(value: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.from_numpy(np.array(value, copy=True)).to(device=device, dtype=dtype)

    def batch(
        self,
        split: str,
        indices: Sequence[int],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        store = self.splits[split]
        index = np.asarray(indices, dtype=np.int64)
        return {
            "query_roles": self._tensor(store["xyz"][index][None], device, torch.float32),
            "references": self._tensor(self.references["xyz"][None], device, torch.float32),
            "reference_valid": torch.ones((1, len(index), 4), device=device, dtype=torch.bool),
            "query_local_index": self._tensor(store["local"][index][None], device, torch.long),
            "reference_local_index": self._tensor(
                self.references["local"][None], device, torch.long
            ),
            "cross_reference_index": self._tensor(store["cross"][index][None], device, torch.long),
            "query_coarse_index": self._tensor(store["coarse"][index][None], device, torch.long),
            "query_coarse_local_index": self._tensor(
                store["coarse_local"][index][None], device, torch.long
            ),
            "query_interpolation_index": self._tensor(
                store["interpolation"][index][None], device, torch.long
            ),
            "reference_coarse_index": self._tensor(
                self.references["coarse"][None], device, torch.long
            ),
            "reference_coarse_local_index": self._tensor(
                self.references["coarse_local"][None], device, torch.long
            ),
            "reference_interpolation_index": self._tensor(
                self.references["interpolation"][None], device, torch.long
            ),
            "labels": self._tensor(store["labels"][index][None], device, torch.bool),
        }


class E3RMFStore:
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
            or int(manifest.get("point_count", -1)) != POINT_COUNT
            or manifest.get("graph_contract") != cache.GRAPH_CONTRACT
            or list(manifest.get("classes", [])) != list(classes)
        ):
            raise RuntimeError("global E3-RMF cache manifest drift")
        if manifest.get("selection_sha256") != _sha256(Path(selection)):
            raise RuntimeError("cache/selection SHA mismatch")
        self.manifest = manifest
        self.manifest_path = Path(cache_manifest)
        self.manifest_sha256 = _sha256(Path(cache_manifest))
        self.selection_sha256 = _sha256(Path(selection))
        self.baseline_sigma = float(manifest["baseline_sigma"])
        self.class_names = tuple(str(value) for value in classes)
        self.cells = [ClassCell(Path(cache_root), name) for name in self.class_names]
        self.cache_hashes = {
            str(self.manifest_path.resolve()): self.manifest_sha256,
            str(Path(selection).resolve()): self.selection_sha256,
            **{
                str(cell.class_manifest_path.resolve()): cell.class_manifest_sha256
                for cell in self.cells
            },
        }

    def order(self, stage: str, epoch: int, seed: int) -> list[Unit]:
        per_class: list[list[Unit]] = []
        for class_id, cell in enumerate(self.cells):
            source = cell.stage_a_units if stage == "A" else cell.stage_b_units
            rows = [Unit(class_id, unit.kind, unit.indices) for unit in source]
            rng = np.random.default_rng(
                int(seed) + 1009 * int(epoch) + 7919 * class_id + (0 if stage == "A" else 1_000_003)
            )
            rng.shuffle(rows)
            per_class.append(rows)
        lengths = {len(rows) for rows in per_class}
        if len(lengths) != 1:
            raise RuntimeError("class-uniform unit lengths drift")
        class_order = list(range(len(per_class)))
        random.Random(int(seed) + 17 * int(epoch) + (0 if stage == "A" else 37)).shuffle(
            class_order
        )
        return [
            per_class[class_id][offset]
            for offset in range(next(iter(lengths)))
            for class_id in class_order
        ]


class CosineAdamW:
    def __init__(self, parameters: Any, *, lr: float, weight_decay: float) -> None:
        self.initial_lr = float(lr)
        self.optimizer = torch.optim.AdamW(
            parameters, lr=self.initial_lr, weight_decay=float(weight_decay)
        )
        self.used_learning_rates: list[float] = []

    def zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def step(self) -> float:
        update = len(self.used_learning_rates)
        if update >= TOTAL_UPDATES:
            raise RuntimeError("optimizer update exceeds frozen schedule")
        lr = self.initial_lr * 0.5 * (1.0 + math.cos(math.pi * update / TOTAL_UPDATES))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.used_learning_rates.append(lr)
        next_lr = self.initial_lr * 0.5 * (1.0 + math.cos(math.pi * (update + 1) / TOTAL_UPDATES))
        for group in self.optimizer.param_groups:
            group["lr"] = next_lr
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "used_learning_rates": list(self.used_learning_rates),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if set(payload) != {"optimizer", "used_learning_rates"}:
            raise RuntimeError("ECRMF optimizer state schema drift")
        used = [float(value) for value in payload["used_learning_rates"]]
        if len(used) > TOTAL_UPDATES or any(
            not math.isfinite(value) or value < 0.0 for value in used
        ):
            raise RuntimeError("ECRMF optimizer learning-rate history is invalid")
        expected = [
            self.initial_lr * 0.5 * (1.0 + math.cos(math.pi * update / TOTAL_UPDATES))
            for update in range(len(used))
        ]
        if any(abs(left - right) > 1.0e-15 for left, right in zip(used, expected)):
            raise RuntimeError("ECRMF optimizer learning-rate history drift")
        self.optimizer.load_state_dict(dict(payload["optimizer"]))
        self.used_learning_rates = used
        next_lr = self.initial_lr * 0.5 * (1.0 + math.cos(math.pi * len(used) / TOTAL_UPDATES))
        for group in self.optimizer.param_groups:
            group["lr"] = next_lr

    def audit(self) -> dict[str, Any]:
        expected = [
            self.initial_lr * 0.5 * (1.0 + math.cos(math.pi * update / TOTAL_UPDATES))
            for update in range(len(self.used_learning_rates))
        ]
        error = max(
            [abs(left - right) for left, right in zip(self.used_learning_rates, expected)],
            default=0.0,
        )
        return {
            "updates_executed": len(self.used_learning_rates),
            "expected_total_updates": TOTAL_UPDATES,
            "formula_max_abs_error": error,
            "first_used_learning_rate": (
                self.used_learning_rates[0] if self.used_learning_rates else None
            ),
            "last_used_learning_rate": (
                self.used_learning_rates[-1] if self.used_learning_rates else None
            ),
            "stored_learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "strictly_nonincreasing": all(
                right <= left
                for left, right in zip(self.used_learning_rates, self.used_learning_rates[1:])
            ),
        }


def _forward(
    model: E3ReferenceMixtureNormalityField,
    batch: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    device_type = batch["query_roles"].device.type
    # The preregistered geometry, field and score path remains float32 even if
    # a caller has enabled autocast around the trainer/evaluator.
    with torch.autocast(device_type=device_type, enabled=False):
        return model(
            batch["query_roles"].float(),
            batch["references"].float(),
            reference_valid=batch["reference_valid"],
            query_local_index=batch["query_local_index"],
            reference_local_index=batch["reference_local_index"],
            cross_reference_index=batch["cross_reference_index"],
            query_coarse_index=batch["query_coarse_index"],
            query_coarse_local_index=batch["query_coarse_local_index"],
            query_interpolation_index=batch["query_interpolation_index"],
            reference_coarse_index=batch["reference_coarse_index"],
            reference_coarse_local_index=batch["reference_coarse_local_index"],
            reference_interpolation_index=batch["reference_interpolation_index"],
        )


def accumulated_mean_contribution(
    loss: torch.Tensor,
    parts: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    scale = 1.0 / float(GRADIENT_ACCUMULATION)
    return loss * scale, {key: value * scale for key, value in parts.items()}


def _unit_loss(
    model: E3ReferenceMixtureNormalityField,
    store: E3RMFStore,
    unit: Unit,
    stage: str,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    batch = store.cells[unit.class_id].batch("train", unit.indices, device)
    output = _forward(model, batch)
    if stage == "A" or unit.kind in {"normal", "scan"}:
        loss, parts = ecrmf_clean_feasibility_loss(
            model,
            output,
            clean_role=0,
            config=OBJECTIVE_CONFIG,
        )
    elif unit.kind == "pair":
        loss, parts = ecrmf_pair_loss(
            model,
            output,
            anomaly_mask=batch["labels"][:, 0],
            anomaly_role=0,
            clean_role=1,
            config=OBJECTIVE_CONFIG,
        )
    else:
        raise ValueError(unit.kind)
    return accumulated_mean_contribution(loss, parts)


def _gradient_audit(model: E3ReferenceMixtureNormalityField) -> dict[str, Any]:
    groups = {
        "encoder": False,
        "context": False,
        "router_head": False,
        "sigma_head": False,
        "mean_coefficient_head": False,
    }
    nonfinite: list[str] = []
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not bool(torch.isfinite(gradient).all()):
            nonfinite.append(name)
            continue
        for prefix in groups:
            if name.startswith(prefix + ".") and float(gradient.abs().sum()) > 0.0:
                groups[prefix] = True
    return {
        "positive_finite_groups": groups,
        "all_required_groups_positive_finite": all(groups.values()),
        "nonfinite_gradient_names": nonfinite,
    }


def _train_epoch(
    model: E3ReferenceMixtureNormalityField,
    store: E3RMFStore,
    optimizer: CosineAdamW,
    *,
    stage: str,
    epoch: int,
    device: torch.device,
    log_every: int,
    preflight_only: bool,
) -> dict[str, Any]:
    model.train()
    order = store.order(stage, epoch, SEED)
    expected = len(CLASSES) * (
        STAGE_A_NORMALS_PER_CLASS if stage == "A" else STAGE_B_UNITS_PER_CLASS
    )
    if len(order) != expected or len(order) % LOGICAL_BATCH_SIZE != 0:
        raise RuntimeError("E3-RMF epoch unit-count drift")
    sums: dict[str, float] = defaultdict(float)
    gradient_rows: list[dict[str, Any]] = []
    updates = 0
    for start in range(0, len(order), LOGICAL_BATCH_SIZE):
        logical = order[start : start + LOGICAL_BATCH_SIZE]
        optimizer.zero_grad()
        logical_loss = 0.0
        logical_parts: dict[str, float] = defaultdict(float)
        kinds: list[str] = []
        for unit in logical:
            loss, parts = _unit_loss(model, store, unit, stage, device)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite E3-RMF loss")
            loss.backward()
            logical_loss += float(loss.detach())
            kinds.append(unit.kind)
            for key, value in parts.items():
                logical_parts[key] += float(value)
        audit = _gradient_audit(model)
        if not audit["all_required_groups_positive_finite"] or audit["nonfinite_gradient_names"]:
            raise RuntimeError(f"E3-RMF gradient audit failed: {audit}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        if not bool(torch.isfinite(gradient_norm)):
            raise RuntimeError("non-finite E3-RMF gradient norm")
        learning_rate = optimizer.step()
        gradient_rows.append(
            {
                "update": len(optimizer.used_learning_rates),
                "stage": stage,
                "epoch": epoch,
                "unit_kinds": kinds,
                "gradient_norm_before_clip": float(gradient_norm),
                "learning_rate": learning_rate,
                **audit,
            }
        )
        updates += 1
        sums["optimizer_loss"] += logical_loss
        for key, value in logical_parts.items():
            sums[key] += value
        if log_every > 0 and updates % log_every == 0:
            print(
                f"[e3rmf] stage={stage} epoch={epoch} update={updates}/"
                f"{len(order) // LOGICAL_BATCH_SIZE} loss={sums['optimizer_loss'] / updates:.6f}",
                flush=True,
            )
        if preflight_only:
            break
    return {
        "stage": stage,
        "epoch": epoch,
        "updates": updates,
        "mean": {key: value / max(updates, 1) for key, value in sums.items()},
        "gradient_audits": gradient_rows,
    }


@torch.inference_mode()
def feasibility_audit(
    model: E3ReferenceMixtureNormalityField,
    store: E3RMFStore,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    modes: dict[str, list[dict[str, float]]] = {"fp32": [], "outer_amp": []}
    for class_id, cell in enumerate(store.cells):
        normal_units = sorted(
            cell.stage_a_units,
            key=lambda unit: hashlib.sha256(
                f"{SEED}|audit|{cell.class_name}|{unit.indices[0]}".encode()
            ).hexdigest(),
        )[:4]
        for unit in normal_units:
            batch = cell.batch("train", unit.indices, device)
            for mode, enabled in (("fp32", False), ("outer_amp", True)):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=enabled and device.type == "cuda",
                ):
                    output = _forward(model, batch)
                diagnostics = representation_diagnostics(output)
                vector_norm_spatial_std = (
                    torch.linalg.vector_norm(output["query_point_vector"], dim=-1)
                    .std(dim=2, unbiased=False)
                    .mean()
                )
                subset_increases: list[torch.Tensor] = []
                for drop in range(4):
                    valid = torch.ones((1, 1, 4), device=device, dtype=torch.bool)
                    valid[:, :, drop] = False
                    subset = model.field_from_encoded(output, valid)
                    subset_increases.append(
                        (subset["conditional_nll"] - output["conditional_nll"]).mean()
                    )
                best = output["posterior"].argmax(dim=2)
                valid = torch.ones_like(output["reference_valid"])
                valid.scatter_(2, best[:, :, None], False)
                removed = model.field_from_encoded(output, valid)
                gain_ratio = output["mixture_gain"].mean() / output[
                    "baseline_nll"
                ].abs().mean().clamp_min(1.0e-8)
                modes[mode].append(
                    {
                        **{key: float(value) for key, value in diagnostics.items()},
                        "vector_norm_spatial_std": float(vector_norm_spatial_std),
                        "conditional_gain_ratio": float(gain_ratio),
                        "subset_conditional_degradation": float(
                            torch.stack(subset_increases).mean()
                        ),
                        "remove_best_conditional_increase": float(
                            (removed["conditional_nll"] - output["conditional_nll"]).mean()
                        ),
                        "class_id_for_audit_only": class_id,
                    }
                )
    summary: dict[str, Any] = {}
    for mode, rows in modes.items():
        aggregate = {
            key: float(np.mean([row[key] for row in rows])) for key in FEASIBILITY_THRESHOLDS
        }
        gates = {
            key: aggregate[key] >= threshold
            if key != "remove_best_conditional_increase"
            else aggregate[key] > threshold
            for key, threshold in FEASIBILITY_THRESHOLDS.items()
        }
        summary[mode] = {
            "rows": len(rows),
            "aggregate": aggregate,
            "gates": gates,
            "all_gates_passed": all(gates.values()),
        }
    summary["fp32_outer_amp_max_abs"] = max(
        abs(summary["fp32"]["aggregate"][key] - summary["outer_amp"]["aggregate"][key])
        for key in FEASIBILITY_THRESHOLDS
    )
    summary["all_gates_passed"] = bool(
        summary["fp32"]["all_gates_passed"] and summary["outer_amp"]["all_gates_passed"]
    )
    return summary


@torch.inference_mode()
def evaluate_validation(
    model: E3ReferenceMixtureNormalityField,
    store: E3RMFStore,
    *,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    per_class: dict[str, Any] = {}
    for class_id, cell in enumerate(store.cells):
        point_labels: list[np.ndarray] = []
        point_scores: list[np.ndarray] = []
        object_labels: list[int] = []
        object_scores: list[float] = []
        pair_rows: list[float] = []
        normal_scores: list[float] = []
        for anomaly_index, clean_index in cell.validation_pairs:
            batch = cell.batch("val", (anomaly_index, clean_index), device)
            output = _forward(model, batch)
            score = output["point_score"][0].float().cpu().numpy()
            labels = batch["labels"][0, 0].cpu().numpy().astype(np.uint8)
            point_labels.append(np.concatenate([labels, np.zeros((POINT_COUNT,), dtype=np.uint8)]))
            point_scores.append(np.concatenate([score[0], score[1]]))
            objects = _top_fraction_mean(output["point_score"][0], 0.01).cpu().numpy()
            object_labels.extend([1, 0])
            object_scores.extend([float(objects[0]), float(objects[1])])
            pair_rows.append(float(objects[0] > objects[1]))
            normal_scores.append(float(objects[1]))
        labels_point = np.concatenate(point_labels)
        scores_point = np.concatenate(point_scores)
        labels_object = np.asarray(object_labels, dtype=np.uint8)
        scores_object = np.asarray(object_scores, dtype=np.float64)
        per_class[cell.class_name] = {
            "point": _metric(labels_point, scores_point),
            "object": _metric(labels_object, scores_object),
            "pair_ordering": float(np.mean(pair_rows)),
            "normal_top1_mean": float(np.mean(normal_scores)),
            "pairs": len(pair_rows),
            "class_id_used_as_model_input": False,
        }
        print(f"[e3rmf-val] class={cell.class_name} complete", flush=True)
    macro = {
        "point_auroc": float(
            np.mean([per_class[name]["point"]["auroc"] for name in store.class_names])
        ),
        "point_ap": float(np.mean([per_class[name]["point"]["ap"] for name in store.class_names])),
        "object_auroc": float(
            np.mean([per_class[name]["object"]["auroc"] for name in store.class_names])
        ),
        "object_ap": float(
            np.mean([per_class[name]["object"]["ap"] for name in store.class_names])
        ),
        "pair_ordering": float(
            np.mean([per_class[name]["pair_ordering"] for name in store.class_names])
        ),
        "normal_top1_mean": float(
            np.mean([per_class[name]["normal_top1_mean"] for name in store.class_names])
        ),
    }
    return {"macro": macro, "per_class": per_class}


def _validate(cfg: TrainConfig) -> tuple[torch.device, E3RMFStore]:
    if tuple(cfg.classes) != tuple(CLASSES) or cfg.seed != SEED:
        raise ValueError("E3-RMF class/seed contract drift")
    if (
        cfg.stage_a_epochs != STAGE_A_EPOCHS
        or cfg.stage_b_epochs != STAGE_B_EPOCHS
        or cfg.logical_batch_size != LOGICAL_BATCH_SIZE
        or cfg.physical_microbatch_size != PHYSICAL_MICROBATCH_SIZE
        or cfg.gradient_accumulation != GRADIENT_ACCUMULATION
    ):
        raise ValueError("E3-RMF stage/batch contract drift")
    if (
        abs(cfg.learning_rate - INITIAL_LR) > 1.0e-15
        or abs(cfg.weight_decay - WEIGHT_DECAY) > 1.0e-15
        or abs(cfg.gradient_clip - GRADIENT_CLIP) > 1.0e-15
    ):
        raise ValueError("E3-RMF optimizer contract drift")
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("E3-RMF production training requires CUDA")
    if (
        PREREGISTRATION_SHA256 == "TO_BE_FROZEN"
        or AMENDMENT_SHA256 == "TO_BE_FROZEN"
        or DATA_AMENDMENT_SHA256 == "TO_BE_FROZEN"
        or LABEL_AMENDMENT_SHA256 == "TO_BE_FROZEN"
    ):
        raise RuntimeError("E3-RMF preregistration SHA constants are not frozen")
    if _sha256(Path(cfg.preregistration)) != PREREGISTRATION_SHA256:
        raise RuntimeError("E3-RMF preregistration SHA drift")
    if _sha256(Path(cfg.amendment)) != AMENDMENT_SHA256:
        raise RuntimeError("E3-RMF amendment SHA drift")
    if _sha256(Path(cfg.data_amendment)) != DATA_AMENDMENT_SHA256:
        raise RuntimeError("E3-RMF data-contract amendment SHA drift")
    if _sha256(Path(cfg.label_amendment)) != LABEL_AMENDMENT_SHA256:
        raise RuntimeError("E3-RMF exact-change label amendment SHA drift")
    store = E3RMFStore(
        Path(cfg.cache_root),
        Path(cfg.cache_manifest),
        Path(cfg.selection),
        cfg.classes,
    )
    return device, store


def _checkpoint(
    model: E3ReferenceMixtureNormalityField,
    cfg: TrainConfig,
    store: E3RMFStore,
    optimizer: CosineAdamW,
    validation: Mapping[str, Any],
    feasibility: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "arm": ARM,
        "seed": SEED,
        "model_config": MODEL_CONFIG.as_dict(),
        "objective_config": OBJECTIVE_CONFIG.as_dict(),
        "model_state": model.state_dict(),
        "baseline_sigma": store.baseline_sigma,
        "training_config": asdict(cfg),
        "cache_hashes": dict(store.cache_hashes),
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_a_updates": STAGE_A_UPDATES,
        "stage_b_updates": STAGE_B_UPDATES,
        "optimizer_updates_executed": len(optimizer.used_learning_rates),
        "score_contract": SCORE_CONTRACT,
        "training_contract": TRAINING_CONTRACT,
        "float_contract": FLOAT_CONTRACT,
        "checkpoint_rule": "fixed_stageB_epoch8_no_validation_selection",
        "validation": _sanitize(validation),
        "feasibility": _sanitize(feasibility),
        "class_id_input_used": False,
        "per_class_parameters_used": False,
        "official_path_argument_present": False,
        "official_split_opened": False,
        "official_labels_loaded": False,
        "official_used_for_training_or_selection": False,
    }


def train(cfg: TrainConfig) -> Path:
    device, store = _validate(cfg)
    _seed_everything(cfg.seed)
    output_dir = Path(cfg.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing existing E3-RMF run root: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "train_config.json", asdict(cfg))
    model = E3ReferenceMixtureNormalityField(MODEL_CONFIG, baseline_sigma=store.baseline_sigma).to(
        device
    )
    optimizer = CosineAdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history: list[dict[str, Any]] = []
    all_gradient_audits: list[dict[str, Any]] = []
    started = time.time()

    stage_a_epochs = 1 if cfg.preflight_only else STAGE_A_EPOCHS
    for epoch in range(1, stage_a_epochs + 1):
        row = _train_epoch(
            model,
            store,
            optimizer,
            stage="A",
            epoch=epoch,
            device=device,
            log_every=cfg.log_every,
            preflight_only=cfg.preflight_only,
        )
        all_gradient_audits.extend(row.pop("gradient_audits"))
        row["elapsed_seconds"] = time.time() - started
        history.append(row)
        _write_json(output_dir / "history.json", {"epochs": history})
        if cfg.preflight_only:
            result = {
                "format": "real3d12_flow_archive_e3rmf_backward_preflight_v1",
                "status": "COMPLETE / PASSED",
                "logical_batch_size": LOGICAL_BATCH_SIZE,
                "gradient_accumulation": GRADIENT_ACCUMULATION,
                "training": row,
                "gradient_audit": all_gradient_audits[-1],
                "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "official_labels_loaded": False,
            }
            _write_json(output_dir / "preflight.json", result)
            return output_dir / "preflight.json"

    feasibility = feasibility_audit(model, store, device=device)
    _write_json(output_dir / "stage_a_feasibility.json", feasibility)
    torch.save(
        {
            "format": "real3d12_flow_archive_e3rmf_stage_a_checkpoint_v1",
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "baseline_sigma": store.baseline_sigma,
            "feasibility": feasibility,
            "updates": len(optimizer.used_learning_rates),
        },
        output_dir / "stage_a.pt",
    )
    if not bool(feasibility["all_gates_passed"]):
        _write_json(
            output_dir / "scientific_failure.json",
            {
                "status": "COMPLETE / SCIENTIFIC FEASIBILITY REJECTED",
                "stage": "A",
                "feasibility": feasibility,
                "next_allowed_action": "write result Handoff; do not start Stage B",
            },
        )
        raise RuntimeError("E3-RMF Stage-A anti-collapse feasibility gates failed")

    for epoch in range(1, STAGE_B_EPOCHS + 1):
        row = _train_epoch(
            model,
            store,
            optimizer,
            stage="B",
            epoch=epoch,
            device=device,
            log_every=cfg.log_every,
            preflight_only=False,
        )
        all_gradient_audits.extend(row.pop("gradient_audits"))
        row["elapsed_seconds"] = time.time() - started
        history.append(row)
        _write_json(output_dir / "history.json", {"epochs": history})
        torch.save(
            {
                "format": "real3d12_flow_archive_e3rmf_last_epoch_v1",
                "stage": "B",
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history,
            },
            output_dir / "last.pt",
        )

    if len(optimizer.used_learning_rates) != TOTAL_UPDATES:
        raise RuntimeError("E3-RMF total optimizer-update drift")
    validation = evaluate_validation(model, store, device=device)
    payload = _checkpoint(
        model,
        cfg,
        store,
        optimizer,
        validation,
        feasibility,
    )
    final = output_dir / "final.pt"
    torch.save(payload, final)
    _write_json(output_dir / "optimizer_audit.json", optimizer.audit())
    _write_json(
        output_dir / "gradient_audit.json",
        {
            "attempts": len(all_gradient_audits),
            "all_required_groups_positive_finite": all(
                row["all_required_groups_positive_finite"] for row in all_gradient_audits
            ),
            "all_nonfinite_lists_empty": all(
                not row["nonfinite_gradient_names"] for row in all_gradient_audits
            ),
            "records": all_gradient_audits,
            "official_labels_loaded": False,
        },
    )
    manifest = {
        "format": FORMAT,
        "status": "COMPLETE / FIXED CHECKPOINT",
        "arm": ARM,
        "seed": SEED,
        "classes": list(CLASSES),
        "checkpoint": str(final.resolve()),
        "checkpoint_sha256": _sha256(final),
        "baseline_sigma": store.baseline_sigma,
        "stage_a_epochs": STAGE_A_EPOCHS,
        "stage_b_epochs": STAGE_B_EPOCHS,
        "stage_a_updates": STAGE_A_UPDATES,
        "stage_b_updates": STAGE_B_UPDATES,
        "optimizer_updates": TOTAL_UPDATES,
        "model_config": MODEL_CONFIG.as_dict(),
        "objective_config": OBJECTIVE_CONFIG.as_dict(),
        "score_contract": SCORE_CONTRACT,
        "training_contract": TRAINING_CONTRACT,
        "float_contract": FLOAT_CONTRACT,
        "validation": validation,
        "feasibility": feasibility,
        "checkpoint_selection_performed": False,
        "class_id_input_used": False,
        "per_class_parameters_used": False,
        "official_labels_loaded": False,
        "elapsed_seconds": time.time() - started,
    }
    _write_json(output_dir / "training_manifest.json", manifest)
    print(final, flush=True)
    return final


if __name__ == "__main__":
    train(_parse_args())
