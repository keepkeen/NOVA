#!/usr/bin/env python3
"""Train evidence-head ablations by streaming disk-backed feature arrays."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.anomaly_evidence_branch import (  # noqa: E402
    AnomalyEvidenceConfig,
    FrozenFeatureEvidenceHead,
    paired_anomaly_evidence_loss,
)
from entries.train_core_all_normal_evidence_ablation import (  # noqa: E402
    Recipe,
    _select_recipes,
)


def _load_arm(root: Path, arm: str, feature_name: str) -> dict[str, object]:
    arm_root = root / "arms" / arm
    manifest = json.loads((arm_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE":
        raise RuntimeError(f"{arm}: feature cache is not complete")
    result: dict[str, object] = {"manifest": manifest, "root": arm_root}
    for name in ("class_index", "carrier_index", "sample_index", "target"):
        result[name] = np.load(arm_root / f"{name}.npy", mmap_mode="r")
    if feature_name not in manifest["feature_dims"]:
        raise RuntimeError(f"{arm}: missing feature family {feature_name}")
    result[f"feature_{feature_name}"] = np.load(
        arm_root / f"feature_{feature_name}.npy", mmap_mode="r"
    )
    result[f"sum_{feature_name}"] = np.load(
        arm_root / f"feature_sum_{feature_name}.npy", mmap_mode="r"
    )
    result[f"square_{feature_name}"] = np.load(
        arm_root / f"feature_square_{feature_name}.npy", mmap_mode="r"
    )
    return result


def _normalization(
    cache: dict[str, object], selected: np.ndarray, recipe: Recipe
) -> tuple[torch.Tensor, torch.Tensor]:
    roles = np.asarray([1, 2] if recipe.include_scan else [1], dtype=np.int64)
    sums = cache[f"sum_{recipe.feature}"]
    squares = cache[f"square_{recipe.feature}"]
    total = np.asarray(sums[selected][:, roles], dtype=np.float64).sum(axis=(0, 1))
    square = np.asarray(squares[selected][:, roles], dtype=np.float64).sum(axis=(0, 1))
    points = int(cache["manifest"]["points"])
    count = len(selected) * len(roles) * points
    mean = total / float(count)
    variance = square / float(count) - np.square(mean)
    return (
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(np.sqrt(np.maximum(variance, 0.0)).clip(1.0e-5).astype(np.float32)),
    )


def _train(
    cache: dict[str, object],
    recipe: Recipe,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
    seed: int,
    device: torch.device,
) -> tuple[FrozenFeatureEvidenceHead, torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    sample_index = cache["sample_index"]
    selected = np.flatnonzero(sample_index < int(recipe.anomaly_count))
    if not len(selected):
        raise RuntimeError(f"{recipe.name}: empty anomaly-count prefix")
    mean, std = _normalization(cache, selected, recipe)
    feature = cache[f"feature_{recipe.feature}"]
    target = cache["target"]
    head = FrozenFeatureEvidenceHead(int(feature.shape[-1]), AnomalyEvidenceConfig()).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    mean_device = mean.to(device)
    std_device = std.to(device)
    history = []
    for epoch in range(1, int(epochs) + 1):
        order = np.random.default_rng(int(seed) + epoch).permutation(selected)
        totals = defaultdict(float)
        clipped = 0
        head.train()
        for raw_index in order:
            index = int(raw_index)
            standardized = (
                torch.from_numpy(feature[index]).to(device, torch.float32) - mean_device
            ) / std_device
            if not recipe.include_scan:
                standardized = standardized.clone()
                standardized[2] = standardized[1]
            evidence = head(standardized)[None]
            magnitude = torch.from_numpy(target[index]).to(device)[None]
            loss, parts = paired_anomaly_evidence_loss(evidence, magnitude)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), float(gradient_clip))
            clipped += int(float(gradient.detach().cpu()) > float(gradient_clip))
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["pair"] += float(parts["pair"].detach().cpu())
            totals["null"] += float(parts["null"].detach().cpu())
            totals["margin"] += float(parts["weighted_margin"].detach().cpu())
        row = {
            "epoch": float(epoch),
            **{name: value / len(order) for name, value in totals.items()},
            "clipped_fraction": clipped / len(order),
        }
        history.append(row)
        print(json.dumps({"recipe": recipe.name, **row}), flush=True)
    return head, mean, std, history


@torch.inference_mode()
def _calibrate(
    head: FrozenFeatureEvidenceHead,
    cache_root: Path,
    classes: list[str],
    recipe: Recipe,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    result = {}
    head.eval()
    mean_device = mean.to(device)
    std_device = std.to(device)
    for class_name in classes:
        class_root = cache_root / "calibration" / class_name
        manifest = json.loads((class_root / "manifest.json").read_text(encoding="utf-8"))
        feature = np.load(class_root / f"feature_{recipe.feature}.npy", mmap_mode="r")
        normal_count = int(manifest["normal"])
        rows = len(feature) if recipe.include_scan else normal_count
        values = []
        for index in range(rows):
            standardized = (
                torch.from_numpy(feature[index]).to(device, torch.float32) - mean_device
            ) / std_device
            values.append(head(standardized).float().cpu())
        score = torch.cat(values).numpy()
        q95 = float(np.quantile(score, 0.95))
        q99 = float(np.quantile(score, 0.99))
        result[class_name] = {
            "q95": q95,
            "q99": q99,
            "tail_spread": max(q99 - q95, 1.0e-8),
            "points": int(score.size),
            "normal_objects": normal_count,
            "scan_objects": int(manifest["scan_hard"]) if recipe.include_scan else 0,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--recipe-names", nargs="+")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    collection = json.loads((args.cache_root / "manifest.json").read_text(encoding="utf-8"))
    classes = [str(value) for value in collection["classes"]]
    available = {str(value) for value in collection["arms"]}
    requested = set(args.arms) if args.arms else available
    unknown = requested - available
    if unknown:
        raise ValueError(f"arms absent from cache: {sorted(unknown)}")
    recipes = _select_recipes(requested, args.recipe_names)
    endpoints = {}
    loaded_key = None
    cache = None
    for recipe_index, recipe in enumerate(recipes):
        key = (recipe.arm, recipe.feature)
        if loaded_key != key:
            cache = _load_arm(args.cache_root, recipe.arm, recipe.feature)
            loaded_key = key
        head, mean, std, history = _train(
            cache,
            recipe,
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
            gradient_clip=float(args.gradient_clip),
            seed=int(args.seed) + 1000 * recipe_index,
            device=device,
        )
        endpoints[recipe.name] = {
            "recipe": asdict(recipe),
            "model_state": {name: value.cpu() for name, value in head.state_dict().items()},
            "feature_mean": mean,
            "feature_std": std,
            "history": history,
            "calibration": _calibrate(head, args.cache_root, classes, recipe, mean, std, device),
        }
        del head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "core_all_normal_evidence_ablation_checkpoint_memmap_v1",
            "status": "COMPLETE",
            "classes": classes,
            "recipes": [recipe.name for recipe in recipes],
            "head_config": AnomalyEvidenceConfig().as_dict(),
            "normal_base_frozen": True,
            "reference_contract": "all_current_train_normals",
            "scan_hard_rows": 64,
            "endpoints": endpoints,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
