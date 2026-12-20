# ruff: noqa: E402, I001, UP035, UP038, UP045
#!/usr/bin/env python3
"""Train the preregistered raw-XYZ F-COR spatial offset model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.flow_canonical_offset_repair import (  # noqa: E402
    FCORLossConfig,
    FCORModelConfig,
    FlowCanonicalOffsetRepair,
    fcor_loss,
    top_fraction_mean,
)
from core.phase5_ad.metrics import safe_ap, safe_auc  # noqa: E402
from entries.cache_ncrf_flow_canonical_offset_repair import (  # noqa: E402
    DEFAULT_CLASSES,
    FORMAT as CACHE_FORMAT,
)

CHECKPOINT_FORMAT = "fcor_raw_spatial_offset_checkpoint_v1"
MANIFEST_FORMAT = "fcor_raw_spatial_offset_training_manifest_v1"
ARMS = ("N-only", "P-paper", "F-canonical", "F-main", "F-shuffled-pair")
SEEDS = (20260728, 20260729)
OPS = ("all", "bulge", "dent")


@dataclass(frozen=True)
class TrainConfig:
    cache_root: str
    output_dir: str
    arm: str
    classes: tuple[str, ...]
    seed: int
    train_op: str = "all"
    validation_op: str = "all"
    epochs: int = 8
    batch_size: int = 8
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-4
    gradient_clip: float = 1.0
    amp: bool = True
    device: str = "cuda"
    log_every: int = 50
    preflight_only: bool = False


def _parse_args(argv: Optional[Sequence[str]] = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--classes", nargs="+", choices=DEFAULT_CLASSES, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--train-op", choices=OPS, default="all")
    parser.add_argument("--validation-op", choices=OPS, default="all")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preflight-only", action="store_true")
    values = vars(parser.parse_args(argv))
    values["classes"] = tuple(str(value) for value in values["classes"])
    return TrainConfig(**values)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _sanitize(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _generator_for_arm(arm: str) -> str:
    return "P-paper" if str(arm) == "P-paper" else "F"


def _cache_paths(root: Path, class_name: str, split: str, generator: str) -> list[Path]:
    paths = sorted((Path(root) / class_name / split / generator).glob("worker_*_of_*.pt"))
    if not paths:
        single = Path(root) / class_name / split / generator / "cache.pt"
        if single.is_file():
            paths = [single]
    if not paths:
        raise FileNotFoundError(f"no F-COR cache shards for {class_name}/{split}/{generator}")
    return paths


class FCORStore:
    def __init__(
        self,
        root: Path,
        split: str,
        classes: Sequence[str],
        generator: str,
        op_filter: str = "all",
    ) -> None:
        self.root = Path(root)
        self.split = str(split)
        self.class_names = tuple(str(value) for value in classes)
        self.generator = str(generator)
        self.op_filter = str(op_filter)
        fields: dict[str, list[torch.Tensor]] = {
            name: []
            for name in (
                "query_roles",
                "references",
                "canonical_target",
                "residual_target",
                "point_weight",
                "core_mask",
                "reference_valid",
            )
        }
        metadata: list[dict[str, Any]] = []
        class_index: list[int] = []
        hashes: dict[str, str] = {}
        for class_id, class_name in enumerate(self.class_names):
            class_rows = 0
            for path in _cache_paths(self.root, class_name, self.split, self.generator):
                payload = torch.load(path, map_location="cpu", weights_only=False)
                if str(payload.get("format", "")) != CACHE_FORMAT:
                    raise ValueError(f"{path}: unexpected F-COR cache format")
                if str(payload.get("class_name", "")) != class_name:
                    raise ValueError(f"{path}: class mismatch")
                if str(payload.get("split", "")) != self.split:
                    raise ValueError(f"{path}: split mismatch")
                if str(payload.get("generator", "")) != self.generator:
                    raise ValueError(f"{path}: generator mismatch")
                audit = payload.get("audit", {})
                for key in (
                    "official_path_argument_present",
                    "official_split_opened",
                    "official_labels_loaded",
                    "official_used_for_cache_or_selection",
                    "real_anomalies_used_by_reference_checkpoint",
                ):
                    if bool(audit.get(key, True)):
                        raise ValueError(f"{path}: forbidden cache audit flag {key}")
                rows = [dict(value) for value in payload["metadata"]]
                keep = np.asarray(
                    [
                        self.op_filter == "all" or str(row.get("op_type", "")) == self.op_filter
                        for row in rows
                    ],
                    dtype=bool,
                )
                indices = torch.from_numpy(np.flatnonzero(keep).astype(np.int64))
                if indices.numel() == 0:
                    continue
                for name in fields:
                    tensor = payload[name]
                    if not torch.is_tensor(tensor) or int(tensor.shape[0]) != len(rows):
                        raise ValueError(f"{path}: invalid cache tensor {name}")
                    selected = tensor.index_select(0, indices)
                    if name not in {"core_mask", "reference_valid"} and not bool(
                        torch.isfinite(selected.float()).all()
                    ):
                        raise ValueError(f"{path}: non-finite tensor {name}")
                    fields[name].append(selected)
                selected_rows = [rows[int(index)] for index in indices.tolist()]
                metadata.extend(selected_rows)
                class_index.extend([class_id] * len(selected_rows))
                class_rows += len(selected_rows)
                hashes[str(path.resolve())] = _sha256(path)
            if class_rows <= 0:
                raise RuntimeError(
                    f"no rows retained for {class_name}/{self.split}/{self.generator}/{self.op_filter}"
                )
        self.fields = {
            name: torch.cat(values, dim=0).contiguous() for name, values in fields.items()
        }
        self.metadata = metadata
        self.class_index = torch.as_tensor(class_index, dtype=torch.long)
        self.cache_hashes = hashes
        self.size = int(self.class_index.numel())
        if self.size <= 0:
            raise RuntimeError("empty F-COR store")
        if any(int(value.shape[0]) != self.size for value in self.fields.values()):
            raise RuntimeError("F-COR store field count drift")
        self.indices_by_class: dict[int, list[int]] = defaultdict(list)
        for index, class_id in enumerate(self.class_index.tolist()):
            self.indices_by_class[int(class_id)].append(index)
        self.shuffle_target = self._build_shuffle_target()

    def _build_shuffle_target(self) -> torch.Tensor:
        output = torch.arange(self.size, dtype=torch.long)
        groups: dict[tuple[int, int, str], list[int]] = defaultdict(list)
        for index, (class_id, row) in enumerate(zip(self.class_index.tolist(), self.metadata)):
            key = (
                int(class_id),
                int(row.get("source_index", -1)),
                str(row.get("op_type", "")),
            )
            groups[key].append(index)
        for key, values in groups.items():
            if len(values) <= 2:
                class_values = self.indices_by_class[key[0]]
                values = class_values
            unique_pairs = {str(self.metadata[index].get("pair_id", "")) for index in values}
            if len(values) <= 1 or len(unique_pairs) <= 1:
                for index in values:
                    output[index] = index
                continue
            shift = max(1, len(values) // 3)
            for offset, index in enumerate(values):
                target = values[(offset + shift) % len(values)]
                source_pair = str(self.metadata[index].get("pair_id", ""))
                attempts = 0
                while str(self.metadata[target].get("pair_id", "")) == source_pair:
                    attempts += 1
                    target = values[(offset + shift + attempts) % len(values)]
                    if attempts >= len(values):
                        raise RuntimeError("unable to construct pair-disjoint shuffled control")
                output[index] = target
        return output

    def class_uniform_order(self, epoch: int, seed: int) -> list[int]:
        per_class: dict[int, list[int]] = {}
        for class_id, values in self.indices_by_class.items():
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed) + int(epoch) * 1_000_003 + class_id * 10_007)
            order = torch.randperm(len(values), generator=generator).tolist()
            per_class[class_id] = [values[index] for index in order]
        output: list[int] = []
        cursor = 0
        while True:
            progress = False
            for class_id in sorted(per_class):
                values = per_class[class_id]
                if cursor < len(values):
                    output.append(values[cursor])
                    progress = True
            if not progress:
                break
            cursor += 1
        if len(output) != self.size or len(set(output)) != self.size:
            raise RuntimeError("class-uniform schedule does not cover the store exactly once")
        return output

    def batch(
        self,
        indices: Sequence[int],
        *,
        device: torch.device,
        arm: str,
        training: bool = True,
    ) -> dict[str, Any]:
        source = torch.as_tensor(list(indices), dtype=torch.long)
        target = self.shuffle_target[source] if str(arm) == "F-shuffled-pair" else source
        if str(arm) == "F-shuffled-pair":
            for source_index, target_index in zip(source.tolist(), target.tolist()):
                if str(self.metadata[source_index].get("pair_id", "")) == str(
                    self.metadata[target_index].get("pair_id", "")
                ):
                    raise RuntimeError(
                        "F-shuffled-pair requires a pair-disjoint target for every row"
                    )
        query_roles = self.fields["query_roles"].index_select(0, source).float()
        references = self.fields["references"].index_select(0, source).float()
        reference_valid = self.fields["reference_valid"].index_select(0, source).bool()
        canonical_target = self.fields["canonical_target"].index_select(0, target).float()
        residual_target = self.fields["residual_target"].index_select(0, target).float()
        point_weight = self.fields["point_weight"].index_select(0, target).float()
        core_mask = self.fields["core_mask"].index_select(0, target).bool()
        if str(arm) == "F-shuffled-pair":
            target_roles = self.fields["query_roles"].index_select(0, target).float()
            query_roles[:, 1] = target_roles[:, 1]
        elif str(arm) == "N-only" and bool(training):
            query_roles[:, 0] = query_roles[:, 1]
            canonical_target.zero_()
            residual_target.zero_()
            point_weight.zero_()
            core_mask.zero_()
        elif str(arm) == "F-canonical":
            residual_target.zero_()
        return {
            "query_roles": query_roles.to(device, non_blocking=True),
            "references": references.to(device, non_blocking=True),
            "reference_valid": reference_valid.to(device, non_blocking=True),
            "canonical_target": canonical_target.to(device, non_blocking=True),
            "residual_target": residual_target.to(device, non_blocking=True),
            "point_weight": point_weight.to(device, non_blocking=True),
            "core_mask": core_mask.to(device, non_blocking=True),
            "class_index": self.class_index.index_select(0, source).to(device),
            "source_indices": source,
            "target_indices": target,
            "metadata": [self.metadata[int(index)] for index in source.tolist()],
        }


def _validate_config(cfg: TrainConfig) -> torch.device:
    if cfg.arm not in ARMS or cfg.train_op not in OPS or cfg.validation_op not in OPS:
        raise ValueError("invalid F-COR arm/operator")
    if cfg.seed not in SEEDS:
        raise ValueError("F-COR seeds are frozen")
    if cfg.epochs != 8 or cfg.batch_size != 8:
        raise ValueError("F-COR is frozen to eight epochs and batch size eight")
    if abs(cfg.learning_rate - 3.0e-4) > 1.0e-12:
        raise ValueError("F-COR learning rate is frozen to 3e-4")
    if abs(cfg.weight_decay - 1.0e-4) > 1.0e-12:
        raise ValueError("F-COR weight decay is frozen to 1e-4")
    if abs(cfg.gradient_clip - 1.0) > 1.0e-12:
        raise ValueError("F-COR gradient clipping is frozen to 1.0")
    if not Path(cfg.cache_root).is_dir():
        raise FileNotFoundError(cfg.cache_root)
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    matrix = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, -1] *= -1.0
    return q.astype(np.float32)


def augment_batch(batch: dict[str, Any], *, seed: int, epoch: int, step: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) + int(epoch) * 1_000_003 + int(step) * 1009)
    rotation = torch.from_numpy(_random_rotation(rng)).to(batch["query_roles"])
    scale = float(rng.uniform(0.90, 1.10))
    severity = float((0.75, 1.00, 1.25)[int(rng.integers(0, 3))])
    query = batch["query_roles"]
    clean = query[:, 1].clone()
    query[:, 0] = clean - severity * (clean - query[:, 0])
    batch["canonical_target"] = severity * batch["canonical_target"]
    batch["residual_target"] = severity * batch["residual_target"]
    query[:] = scale * (query @ rotation)
    batch["references"] = scale * (batch["references"] @ rotation)
    batch["canonical_target"] = scale * (batch["canonical_target"] @ rotation)
    batch["residual_target"] = scale * (batch["residual_target"] @ rotation)
    valid = batch["reference_valid"]
    for row in range(int(valid.shape[0])):
        for role in range(int(valid.shape[1])):
            candidates = torch.nonzero(valid[row, role], as_tuple=False).flatten().tolist()
            if len(candidates) > 2 and float(rng.random()) < 0.50:
                drop = int(candidates[int(rng.integers(0, len(candidates)))])
                valid[row, role, drop] = False
    return batch


def _apply_arm_output(output: Mapping[str, torch.Tensor], arm: str) -> dict[str, torch.Tensor]:
    result = dict(output)
    if str(arm) == "F-canonical":
        canonical = result["canonical_offset"]
        result["residual_offset"] = torch.zeros_like(canonical)
        result["total_offset"] = canonical
        result["point_score"] = torch.linalg.vector_norm(canonical, dim=-1)
    return result


def _metric(labels: np.ndarray, scores: np.ndarray) -> dict[str, Optional[float]]:
    return {
        "auroc": safe_auc(labels.astype(np.uint8), scores.astype(np.float64)),
        "ap": safe_ap(labels.astype(np.uint8), scores.astype(np.float64)),
    }


@torch.inference_mode()
def evaluate(
    model: FlowCanonicalOffsetRepair,
    store: FCORStore,
    *,
    device: torch.device,
    arm: str,
    batch_size: int = 8,
) -> dict[str, Any]:
    model.eval()
    rows: dict[str, dict[str, list[Any]]] = {
        class_name: defaultdict(list) for class_name in store.class_names
    }
    descriptors: list[np.ndarray] = []
    descriptor_meta: list[dict[str, Any]] = []
    for start in range(0, store.size, int(batch_size)):
        indices = list(range(start, min(start + int(batch_size), store.size)))
        batch = store.batch(indices, device=device, arm=arm, training=False)
        output = _apply_arm_output(
            model(
                batch["query_roles"],
                batch["references"],
                reference_valid=batch["reference_valid"],
            ),
            arm,
        )
        score = output["point_score"].float().cpu().numpy()
        offset = output["total_offset"].float().cpu()
        target = (batch["canonical_target"] + batch["residual_target"]).float().cpu()
        weight = batch["point_weight"].cpu().numpy()
        core = batch["core_mask"].cpu().numpy().astype(bool)
        query_features = output["query_features"][:, 0].float().cpu().numpy()
        for local, metadata in enumerate(batch["metadata"]):
            class_name = str(metadata["class_name"])
            target_rows = rows[class_name]
            weak = (weight[local] > 0.0) & ~core[local]
            anomaly_keep = ~weak
            point_label = np.zeros((3, score.shape[2]), dtype=np.uint8)
            point_label[0, core[local]] = 1
            keep = np.ones_like(point_label, dtype=bool)
            keep[0] = anomaly_keep
            target_rows["point_label"].append(point_label[keep])
            target_rows["point_score"].append(score[local][keep])
            object_score = top_fraction_mean(torch.from_numpy(score[local]), 0.01).numpy()
            target_rows["object_label"].append(np.asarray([1, 0, 0], dtype=np.uint8))
            target_rows["object_score"].append(object_score)
            target_rows["pair"].append(float(object_score[0] > np.max(object_score[1:])))
            target_rows["normal_top1"].append(float(np.mean(object_score[1:])))
            if bool(core[local].any()) and str(arm) != "N-only":
                cosine = F.cosine_similarity(
                    offset[local, 0, core[local]],
                    target[local, core[local]],
                    dim=-1,
                    eps=1.0e-6,
                )
                target_rows["cosine"].append(float(cosine.mean()))
            descriptor = np.concatenate(
                [query_features[local].mean(axis=0), query_features[local].max(axis=0)]
            ).astype(np.float32)
            descriptors.append(descriptor)
            descriptor_meta.append(dict(metadata))
    per_class: dict[str, Any] = {}
    for class_name, values in rows.items():
        labels_point = np.concatenate(values["point_label"])
        scores_point = np.concatenate(values["point_score"])
        labels_object = np.concatenate(values["object_label"])
        scores_object = np.concatenate(values["object_score"])
        per_class[class_name] = {
            "point": _metric(labels_point, scores_point),
            "object": _metric(labels_object, scores_object),
            "pair_ordering": float(np.mean(values["pair"])),
            "core_offset_cosine": (float(np.mean(values["cosine"])) if values["cosine"] else None),
            "normal_top1_mean": float(np.mean(values["normal_top1"])),
            "patches": int(len(values["pair"])),
        }
    macro = {
        "point_auroc": float(np.nanmean([row["point"]["auroc"] for row in per_class.values()])),
        "point_ap": float(np.nanmean([row["point"]["ap"] for row in per_class.values()])),
        "object_auroc": float(np.nanmean([row["object"]["auroc"] for row in per_class.values()])),
        "object_ap": float(np.nanmean([row["object"]["ap"] for row in per_class.values()])),
        "pair_ordering": float(np.mean([row["pair_ordering"] for row in per_class.values()])),
        "core_offset_cosine": float(
            np.nanmean(
                [
                    row["core_offset_cosine"]
                    for row in per_class.values()
                    if row["core_offset_cosine"] is not None
                ]
            )
        )
        if str(arm) != "N-only"
        else None,
        "normal_top1_mean": float(np.mean([row["normal_top1_mean"] for row in per_class.values()])),
        "worst_class_pair_ordering": float(min(row["pair_ordering"] for row in per_class.values())),
    }
    return {
        "macro": macro,
        "per_class": per_class,
        "descriptors": np.stack(descriptors).astype(np.float32),
        "descriptor_metadata": descriptor_meta,
    }


def _checkpoint(
    *,
    model: FlowCanonicalOffsetRepair,
    cfg: TrainConfig,
    epoch: int,
    validation: Mapping[str, Any],
    train_store: FCORStore,
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "arm": str(cfg.arm),
        "seed": int(cfg.seed),
        "epoch": int(epoch),
        "model_config": FCORModelConfig().as_dict(),
        "loss_config": FCORLossConfig().as_dict(),
        "model_state": model.state_dict(),
        "training_config": asdict(cfg),
        "validation": _sanitize(validation),
        "cache_hashes": dict(train_store.cache_hashes),
        "input_contract": "raw_xyz_query_plus_four_raw_xyz_normal_references_v1",
        "input_channels": 3,
        "handcrafted_geometry_input_channels": 0,
        "score_contract": "point=l2(predicted_inverse_offset);object=top1pct_mean(point)",
        "checkpoint_rule": "fixed_epoch_8_no_validation_selection",
        "official_path_argument_present": False,
        "official_split_opened": False,
        "official_labels_loaded": False,
        "official_used_for_training_or_selection": False,
    }


def train(cfg: TrainConfig) -> Path:
    device = _validate_config(cfg)
    _seed_everything(cfg.seed)
    output_dir = Path(cfg.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "train_config.json", asdict(cfg))
    generator = _generator_for_arm(cfg.arm)
    train_store = FCORStore(Path(cfg.cache_root), "train", cfg.classes, generator, cfg.train_op)
    val_store = FCORStore(Path(cfg.cache_root), "val", cfg.classes, generator, cfg.validation_op)
    model_config = FCORModelConfig()
    loss_config = FCORLossConfig()
    model = FlowCanonicalOffsetRepair(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=bool(cfg.amp and device.type == "cuda"),
    )
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = train_store.class_uniform_order(epoch, cfg.seed)
        sums: dict[str, float] = defaultdict(float)
        batches = 0
        for start in range(0, len(order), cfg.batch_size):
            indices = order[start : start + cfg.batch_size]
            batch = train_store.batch(indices, device=device, arm=cfg.arm)
            batch = augment_batch(batch, seed=cfg.seed, epoch=epoch, step=batches + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(cfg.amp and device.type == "cuda"),
            ):
                output = _apply_arm_output(
                    model(
                        batch["query_roles"],
                        batch["references"],
                        reference_valid=batch["reference_valid"],
                    ),
                    cfg.arm,
                )
                loss, parts = fcor_loss(
                    output,
                    canonical_target=batch["canonical_target"],
                    residual_target=batch["residual_target"],
                    point_weight=batch["point_weight"],
                    core_mask=batch["core_mask"],
                    config=loss_config,
                    use_positive_supervision=cfg.arm != "N-only",
                    use_residual_supervision=cfg.arm not in {"N-only", "F-canonical"},
                )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("non-finite F-COR training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            batches += 1
            for key, value in parts.items():
                sums[key] += float(value)
            if cfg.preflight_only:
                payload = {
                    "format": "fcor_one_batch_preflight_v1",
                    "finite": True,
                    "arm": cfg.arm,
                    "seed": cfg.seed,
                    "parts": {key: value / batches for key, value in sums.items()},
                    "official_labels_loaded": False,
                }
                _write_json(output_dir / "one_batch_preflight.json", payload)
                return output_dir / "one_batch_preflight.json"
            if cfg.log_every > 0 and batches % cfg.log_every == 0:
                print(
                    f"[fcor-train] seed={cfg.seed} arm={cfg.arm} "
                    f"epoch={epoch}/{cfg.epochs} batch={batches} "
                    f"loss={sums['total'] / batches:.6f}",
                    flush=True,
                )
        validation = evaluate(
            model,
            val_store,
            device=device,
            arm=cfg.arm,
            batch_size=cfg.batch_size,
        )
        row = {
            "epoch": epoch,
            "training": {key: value / max(batches, 1) for key, value in sums.items()},
            "validation": _sanitize(
                {
                    "macro": validation["macro"],
                    "per_class": validation["per_class"],
                }
            ),
            "elapsed_seconds": float(time.time() - started),
        }
        history.append(row)
        _write_json(output_dir / "history.json", {"epochs": history})
        checkpoint = _checkpoint(
            model=model,
            cfg=cfg,
            epoch=epoch,
            validation={
                "macro": validation["macro"],
                "per_class": validation["per_class"],
            },
            train_store=train_store,
        )
        torch.save(checkpoint, output_dir / "last.pt")
        descriptor_path = output_dir / f"validation_descriptors_epoch_{epoch:02d}.pt"
        torch.save(
            {
                "descriptors": torch.from_numpy(validation["descriptors"]),
                "metadata": validation["descriptor_metadata"],
                "arm": cfg.arm,
                "seed": cfg.seed,
                "epoch": epoch,
                "official_labels_loaded": False,
            },
            descriptor_path,
        )
        macro = validation["macro"]
        print(
            f"[fcor-train] seed={cfg.seed} arm={cfg.arm} epoch={epoch} "
            f"P={macro['point_auroc']:.6f}/{macro['point_ap']:.6f} "
            f"O={macro['object_auroc']:.6f}/{macro['object_ap']:.6f} "
            f"pair={macro['pair_ordering']:.6f} tail={macro['normal_top1_mean']:.6f}",
            flush=True,
        )
    final = output_dir / "final.pt"
    (output_dir / "last.pt").replace(final)
    final_hash = _sha256(final)
    manifest = {
        "format": MANIFEST_FORMAT,
        "arm": cfg.arm,
        "seed": cfg.seed,
        "train_op": cfg.train_op,
        "validation_op": cfg.validation_op,
        "classes": list(cfg.classes),
        "epochs": cfg.epochs,
        "fixed_checkpoint_epoch": 8,
        "checkpoint": str(final),
        "checkpoint_sha256": final_hash,
        "history": history,
        "train_rows": train_store.size,
        "validation_rows": val_store.size,
        "train_cache_hashes": dict(train_store.cache_hashes),
        "validation_cache_hashes": dict(val_store.cache_hashes),
        "raw_xyz_only_model_input": True,
        "official_path_argument_present": False,
        "official_split_opened": False,
        "official_labels_loaded": False,
        "official_used_for_training_or_selection": False,
        "elapsed_seconds": float(time.time() - started),
    }
    _write_json(output_dir / "training_manifest.json", manifest)
    print(final, flush=True)
    return final


if __name__ == "__main__":
    train(_parse_args())
