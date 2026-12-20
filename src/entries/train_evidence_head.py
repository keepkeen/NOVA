#!/usr/bin/env python3
"""Train the requested evidence-head ablations from all-normal feature caches."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.detection.anomaly_evidence_branch import (  # noqa: E402
    AnomalyEvidenceConfig,
    FrozenFeatureEvidenceHead,
    paired_anomaly_evidence_loss,
)


@dataclass(frozen=True)
class Recipe:
    arm: str
    feature: str = "rich"
    anomaly_count: int = 32
    include_scan: bool = True

    @property
    def name(self) -> str:
        scan = "scan" if self.include_scan else "no_scan"
        return f"{self.arm}__{self.feature}__count{self.anomaly_count}__{scan}"


def _recipes(arms: set[str]) -> list[Recipe]:
    result = []
    for arm in ("single_broad", "soft_broad"):
        if arm not in arms:
            continue
        result.extend(
            [
                Recipe(arm, anomaly_count=count, include_scan=include_scan)
                for count in (8, 16, 32, 64)
                for include_scan in ((True, False) if count == 32 else (True,))
            ]
        )
        result.append(Recipe(arm, feature="raw", anomaly_count=32))
    for arm in (
        "manual_broad",
        "chart_broad",
        "single_medium",
        "soft_medium",
        "po3ad_paper",
        "po3ad_official",
    ):
        if arm in arms:
            result.append(Recipe(arm))
    for arm in ("single_full_broad", "soft_full_broad"):
        if arm in arms:
            result.append(Recipe(arm))
    for arm in sorted(arms):
        result.append(Recipe(arm, feature="reliability", anomaly_count=32))
    return result


def _select_recipes(arms: set[str], recipe_names: list[str] | None = None) -> list[Recipe]:
    available = _recipes(arms)
    if not recipe_names:
        return available
    by_name = {recipe.name: recipe for recipe in available}
    unknown = set(recipe_names) - set(by_name)
    if unknown:
        raise ValueError(f"unknown evidence recipes: {sorted(unknown)}")
    return [by_name[name] for name in recipe_names]


def _normalization(
    feature: torch.Tensor, indices: torch.Tensor, *, include_scan: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    total = torch.zeros(feature.shape[-1], dtype=torch.float64)
    square = torch.zeros_like(total)
    count = 0
    for index in indices.tolist():
        null_roles = feature[index, 1:] if include_scan else feature[index, 1:2]
        null = null_roles.to(torch.float64).reshape(-1, feature.shape[-1])
        total += null.sum(dim=0)
        square += null.square().sum(dim=0)
        count += len(null)
    mean = total / float(count)
    variance = square / float(count) - mean.square()
    return mean.float(), variance.clamp_min(0.0).sqrt().clamp_min(1.0e-5).float()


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
    feature = cache["feature"][recipe.feature]
    target = cache["target"]
    selected = torch.nonzero(
        cache["sample_index"] < int(recipe.anomaly_count), as_tuple=False
    ).flatten()
    if not len(selected):
        raise RuntimeError(f"{recipe.name}: empty anomaly-count prefix")
    mean, std = _normalization(feature, selected, include_scan=recipe.include_scan)
    config = AnomalyEvidenceConfig()
    head = FrozenFeatureEvidenceHead(int(feature.shape[-1]), config).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    history = []
    for epoch in range(1, int(epochs) + 1):
        order = np.random.default_rng(int(seed) + epoch).permutation(selected.numpy())
        totals = defaultdict(float)
        clipped = 0
        head.train()
        for raw_index in order:
            index = int(raw_index)
            standardized = (feature[index].to(device, torch.float32) - mean.to(device)) / std.to(
                device
            )
            if not recipe.include_scan:
                standardized = standardized.clone()
                standardized[2] = standardized[1]
            evidence = head(standardized)[None]
            magnitude = target[index].to(device)[None]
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
    calibration: dict[str, object],
    recipe: Recipe,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    result = {}
    head.eval()
    for class_name in calibration["classes"]:
        feature = calibration["feature"][class_name][recipe.feature]
        normal_count = int(calibration["counts"][class_name]["normal"])
        if not recipe.include_scan:
            feature = feature[:normal_count]
        values = []
        for row in feature:
            standardized = (row.to(device, torch.float32) - mean.to(device)) / std.to(device)
            values.append(head(standardized).float().cpu())
        score = torch.cat(values).numpy()
        q95 = float(np.quantile(score, 0.95))
        q99 = float(np.quantile(score, 0.99))
        result[str(class_name)] = {
            "q95": q95,
            "q99": q99,
            "tail_spread": max(q99 - q95, 1.0e-8),
            "points": int(score.size),
            "normal_objects": normal_count,
            "scan_objects": (
                int(calibration["counts"][class_name]["scan_hard"]) if recipe.include_scan else 0
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
    manifest = json.loads((args.cache_root / "manifest.json").read_text(encoding="utf-8"))
    arms = {str(value) for value in manifest["arms"]}
    recipes = _select_recipes(arms, args.recipe_names)
    calibration = torch.load(
        args.cache_root / "normal_scan_calibration.pt",
        map_location="cpu",
        weights_only=False,
    )
    endpoints = {}
    loaded_arm = None
    cache = None
    for recipe_index, recipe in enumerate(recipes):
        if loaded_arm != recipe.arm:
            del cache
            gc.collect()
            cache = torch.load(
                args.cache_root / f"{recipe.arm}.pt",
                map_location="cpu",
                weights_only=False,
            )
            loaded_arm = recipe.arm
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
            "calibration": _calibrate(head, calibration, recipe, mean, std, device),
        }
        del head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "core_all_normal_evidence_ablation_checkpoint_v1",
            "status": "COMPLETE",
            "classes": calibration["classes"],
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
