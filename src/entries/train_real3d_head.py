#!/usr/bin/env python3
"""Train multi-seed Single/Soft anomaly-count heads without distance shortcuts."""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from core.detection.anomaly_evidence_branch import (
    AnomalyEvidenceConfig,
    FrozenFeatureEvidenceHead,
    paired_anomaly_evidence_loss,
    remove_fixed_displacement_statistics,
)

ARMS = ("single_broad", "soft_broad")


def _torch_cache(root: Path, arm: str) -> dict[str, object]:
    payload = torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=False, mmap=True)
    if payload.get("status") != "COMPLETE" or arm != payload.get("arm"):
        raise RuntimeError(f"invalid torch feature cache for {arm}")
    if payload.get("format") == "residual_tail_anomaly_feature_cache_v1":
        null = torch.load(root / "null.pt", map_location="cpu", weights_only=False, mmap=True)
        if null.get("format") != "residual_tail_null_feature_cache_v1":
            raise RuntimeError("invalid explicit-LOO null feature cache")
        if not torch.equal(payload["class_index"], null["class_index"]):
            raise RuntimeError("explicit-LOO anomaly/null class schedule drift")
        if not torch.equal(payload["carrier_index"], null["carrier_index"]):
            raise RuntimeError("explicit-LOO anomaly/null carrier schedule drift")
        return {"kind": "explicit_loo_torch", "payload": payload, "null": null}
    return {"kind": "torch", "payload": payload}


def _memmap_cache(root: Path, arm: str) -> dict[str, object]:
    arm_root = root / "arms" / arm
    manifest = json.loads((arm_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or arm != manifest.get("arm"):
        raise RuntimeError(f"invalid memmap feature cache for {arm}")
    return {
        "kind": "memmap",
        "manifest": manifest,
        "feature": np.load(arm_root / "feature_rich.npy", mmap_mode="r"),
        "sum": np.load(arm_root / "feature_sum_rich.npy", mmap_mode="r"),
        "square": np.load(arm_root / "feature_square_rich.npy", mmap_mode="r"),
        "target": np.load(arm_root / "target.npy", mmap_mode="r"),
        "class_index": np.load(arm_root / "class_index.npy", mmap_mode="r"),
        "carrier_index": np.load(arm_root / "carrier_index.npy", mmap_mode="r"),
        "sample_index": np.load(arm_root / "sample_index.npy", mmap_mode="r"),
    }


def _loo_memmap_cache(root: Path, arm: str) -> dict[str, object]:
    arm_root = root / "loo_arms" / arm
    manifest = json.loads((arm_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETE" or arm != manifest.get("arm"):
        raise RuntimeError(f"invalid analytic-LOO feature cache for {arm}")
    return {
        "kind": "loo_memmap",
        "root": root,
        "manifest": manifest,
        "feature": np.load(arm_root / "feature.npy", mmap_mode="r"),
        "target": np.load(arm_root / "target.npy", mmap_mode="r"),
        "class_index": np.load(arm_root / "class_index.npy", mmap_mode="r"),
        "carrier_index": np.load(arm_root / "carrier_index.npy", mmap_mode="r"),
        "sample_index": np.load(arm_root / "sample_index.npy", mmap_mode="r"),
        "null": {},
    }


def _load_cache(root: Path, arm: str) -> dict[str, object]:
    if (root / "loo_arms" / arm / "manifest.json").is_file():
        return _loo_memmap_cache(root, arm)
    if (root / "arms" / arm / "manifest.json").is_file():
        return _memmap_cache(root, arm)
    return _torch_cache(root, arm)


def _remove_numpy(feature: np.ndarray) -> np.ndarray:
    if int(feature.shape[-1]) != 236:
        raise ValueError("expected a 236-dimensional full rich feature")
    return np.concatenate([feature[..., :-6], feature[..., -3:]], axis=-1)


def _sample_index(cache: dict[str, object]) -> np.ndarray:
    if cache["kind"] in {"torch", "explicit_loo_torch"}:
        return cache["payload"]["sample_index"].numpy()
    return np.asarray(cache["sample_index"])


def _class_index(cache: dict[str, object]) -> np.ndarray:
    if cache["kind"] in {"torch", "explicit_loo_torch"}:
        return cache["payload"]["class_index"].numpy()
    return np.asarray(cache["class_index"])


def _selected_from_manifest(
    cache: dict[str, object],
    *,
    selection: dict[str, object],
    arm: str,
    classes: list[str],
    count: int,
) -> np.ndarray:
    if selection.get("format") != "core_normal_blind_spot_selection_v1":
        raise RuntimeError("invalid normal-blind-spot selection manifest")
    if selection.get("status") != "COMPLETE":
        raise RuntimeError("normal-blind-spot selection is incomplete")
    if [str(value) for value in selection.get("classes", [])] != classes:
        raise RuntimeError("selection/cache class order mismatch")
    if int(selection.get("count", -1)) != int(count):
        raise RuntimeError("selection/count mismatch")
    arm_rows = selection.get("selections", {}).get(str(arm))
    if not isinstance(arm_rows, dict):
        raise RuntimeError(f"selection is missing arm {arm}")
    sample = _sample_index(cache)
    class_index = _class_index(cache)
    selected = []
    for index, class_name in enumerate(classes):
        values = [int(value) for value in arm_rows.get(class_name, [])]
        if len(values) != int(count) or len(set(values)) != int(count):
            raise RuntimeError(f"{arm}/{class_name}: invalid selected sample rows")
        mask = (class_index == index) & np.isin(sample, np.asarray(values))
        rows = np.flatnonzero(mask)
        if len(rows) != int(count):
            raise RuntimeError(f"{arm}/{class_name}: found {len(rows)} selected cache rows")
        selected.extend(rows.tolist())
    return np.asarray(selected, dtype=np.int64)


def _loo_null(cache: dict[str, object], class_index: int) -> dict[str, object]:
    rows = cache["null"]
    if int(class_index) not in rows:
        class_name = cache["manifest"]["classes"][int(class_index)]
        root = cache["root"] / "loo_null" / class_name
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        rows[int(class_index)] = {
            "manifest": manifest,
            "clean": np.load(root / "clean.npy", mmap_mode="r"),
            "scan": np.load(root / "scan.npy", mmap_mode="r"),
            "clean_sum": np.load(root / "clean_sum.npy", mmap_mode="r"),
            "clean_square": np.load(root / "clean_square.npy", mmap_mode="r"),
            "scan_sum": np.load(root / "scan_sum.npy", mmap_mode="r"),
            "scan_square": np.load(root / "scan_square.npy", mmap_mode="r"),
        }
    return rows[int(class_index)]


def _feature_row(
    cache: dict[str, object], index: int, feature_contract: str = "nodisp"
) -> torch.Tensor:
    if feature_contract not in {"nodisp", "full"}:
        raise ValueError(f"unknown evidence feature contract: {feature_contract}")
    if cache["kind"] == "explicit_loo_torch":
        if feature_contract != "nodisp":
            raise ValueError("explicit-LOO cache only contains nodisp features")
        payload = cache["payload"]
        class_index = int(payload["class_index"][int(index)])
        carrier = int(payload["carrier_index"][int(index)])
        return torch.stack(
            [
                payload["anomaly_feature"][int(index)],
                cache["null"]["clean_feature"][class_index, carrier],
                cache["null"]["scan_feature"][int(index)],
            ]
        ).to(torch.float32)
    if cache["kind"] == "torch":
        value = cache["payload"]["feature"]["rich"][int(index)]
        return (
            remove_fixed_displacement_statistics(value) if feature_contract == "nodisp" else value
        ).to(torch.float32)
    if cache["kind"] == "memmap":
        value = np.asarray(cache["feature"][int(index)])
        return torch.from_numpy(
            _remove_numpy(value) if feature_contract == "nodisp" else value.copy()
        ).to(torch.float32)
    if feature_contract != "nodisp":
        raise ValueError("analytic-LOO cache only contains nodisp features")
    class_index = int(cache["class_index"][int(index)])
    carrier = int(cache["carrier_index"][int(index)])
    sample = int(cache["sample_index"][int(index)])
    null = _loo_null(cache, class_index)
    scan_index = (sample + 1900) % int(null["manifest"]["scan_hard"])
    return torch.from_numpy(
        np.stack(
            [
                np.asarray(cache["feature"][int(index)]),
                np.asarray(null["clean"][carrier]),
                np.asarray(null["scan"][scan_index]),
            ]
        )
    ).to(torch.float32)


def _target_row(cache: dict[str, object], index: int) -> torch.Tensor:
    if cache["kind"] in {"torch", "explicit_loo_torch"}:
        return cache["payload"]["target"][int(index)].to(torch.float32)
    return torch.from_numpy(np.asarray(cache["target"][int(index)])).to(torch.float32)


def _normalization(
    cache: dict[str, object], selected: np.ndarray, feature_contract: str = "nodisp"
) -> tuple[torch.Tensor, torch.Tensor]:
    keep = np.r_[np.arange(230), np.arange(233, 236)]
    if feature_contract not in {"nodisp", "full"}:
        raise ValueError(f"unknown evidence feature contract: {feature_contract}")
    if cache["kind"] in {"loo_memmap", "explicit_loo_torch"} and feature_contract != "nodisp":
        raise ValueError("LOO feature caches only support nodisp features")
    if cache["kind"] == "loo_memmap":
        total = np.zeros(233, dtype=np.float64)
        square = np.zeros_like(total)
        points = int(cache["manifest"]["points"])
        for index in selected.tolist():
            class_index = int(cache["class_index"][int(index)])
            carrier = int(cache["carrier_index"][int(index)])
            sample = int(cache["sample_index"][int(index)])
            null = _loo_null(cache, class_index)
            scan_index = (sample + 1900) % int(null["manifest"]["scan_hard"])
            total += null["clean_sum"][carrier] + null["scan_sum"][scan_index]
            square += null["clean_square"][carrier] + null["scan_square"][scan_index]
        count = len(selected) * 2 * points
    elif cache["kind"] == "memmap":
        total = np.asarray(cache["sum"][selected][:, 1:3], dtype=np.float64).sum(axis=(0, 1))
        square = np.asarray(cache["square"][selected][:, 1:3], dtype=np.float64).sum(axis=(0, 1))
        if feature_contract == "nodisp":
            total = total[keep]
            square = square[keep]
        count = len(selected) * 2 * int(cache["manifest"]["points"])
    elif cache["kind"] == "torch":
        dimension = 233 if feature_contract == "nodisp" else 236
        total = torch.zeros(dimension, dtype=torch.float64)
        square = torch.zeros_like(total)
        count = 0
        feature = cache["payload"]["feature"]["rich"]
        for index in selected.tolist():
            value = feature[int(index), 1:3]
            if feature_contract == "nodisp":
                value = remove_fixed_displacement_statistics(value)
            value = value.to(torch.float64).reshape(-1, dimension)
            total += value.sum(dim=0)
            square += value.square().sum(dim=0)
            count += len(value)
        total = total.numpy()
        square = square.numpy()
    else:
        total = torch.zeros(233, dtype=torch.float64)
        square = torch.zeros_like(total)
        count = 0
        payload = cache["payload"]
        null = cache["null"]
        for index in selected.tolist():
            class_index = int(payload["class_index"][int(index)])
            carrier = int(payload["carrier_index"][int(index)])
            value = (
                torch.stack(
                    [
                        null["clean_feature"][class_index, carrier],
                        null["scan_feature"][int(index)],
                    ]
                )
                .to(torch.float64)
                .reshape(-1, 233)
            )
            total += value.sum(dim=0)
            square += value.square().sum(dim=0)
            count += len(value)
        total = total.numpy()
        square = square.numpy()
    mean = total / float(count)
    variance = square / float(count) - np.square(mean)
    return (
        torch.from_numpy(mean.astype(np.float32)),
        torch.from_numpy(np.sqrt(np.maximum(variance, 0.0)).clip(1.0e-5).astype(np.float32)),
    )


def _train(
    cache: dict[str, object],
    selected: np.ndarray,
    *,
    epochs: int,
    seed: int,
    learning_rate: float,
    weight_decay: float,
    gradient_clip: float,
    feature_contract: str,
    device: torch.device,
) -> dict[str, object]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mean, std = _normalization(cache, selected, feature_contract)
    head = FrozenFeatureEvidenceHead(int(mean.numel()), AnomalyEvidenceConfig()).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    mean_device, std_device = mean.to(device), std.to(device)
    history = []
    for epoch in range(1, int(epochs) + 1):
        order = np.random.default_rng(int(seed) + epoch).permutation(selected)
        totals = defaultdict(float)
        clipped = 0
        head.train()
        for raw_index in order:
            feature = _feature_row(cache, int(raw_index), feature_contract=feature_contract).to(
                device
            )
            evidence = head((feature - mean_device) / std_device)[None]
            magnitude = _target_row(cache, int(raw_index)).to(device)[None]
            loss, parts = paired_anomaly_evidence_loss(evidence, magnitude)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), float(gradient_clip))
            clipped += int(float(norm.detach().cpu()) > float(gradient_clip))
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["pair"] += float(parts["pair"].detach().cpu())
            totals["null"] += float(parts["null"].detach().cpu())
            totals["margin"] += float(parts["weighted_margin"].detach().cpu())
        row = {
            "epoch": epoch,
            **{name: value / len(order) for name, value in totals.items()},
            "clipped_fraction": clipped / len(order),
        }
        history.append(row)
        print(json.dumps({"seed": seed, "count": len(selected), **row}), flush=True)
    result = {
        "model_state": {name: value.cpu() for name, value in head.state_dict().items()},
        "feature_mean": mean,
        "feature_std": std,
        "history": history,
    }
    del head
    return result


def _calibration_classes(root: Path) -> list[str]:
    if (root / "loo_manifest.json").is_file():
        return [
            str(value)
            for value in json.loads((root / "loo_manifest.json").read_text(encoding="utf-8"))[
                "classes"
            ]
        ]
    if (root / "calibration" / "manifest.json").is_file():
        return [
            str(value)
            for value in json.loads(
                (root / "calibration" / "manifest.json").read_text(encoding="utf-8")
            )["classes"]
        ]
    payload = torch.load(
        root / "normal_scan_calibration.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    return [str(value) for value in payload["classes"]]


@torch.inference_mode()
def _calibrate(
    endpoint: dict[str, object],
    cache_root: Path,
    classes: list[str],
    feature_contract: str,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    dimension = int(endpoint["feature_mean"].numel())
    head = FrozenFeatureEvidenceHead(dimension, AnomalyEvidenceConfig()).to(device)
    head.load_state_dict(endpoint["model_state"], strict=True)
    head.eval()
    mean = endpoint["feature_mean"].to(device)
    std = endpoint["feature_std"].to(device)
    torch_payload = None
    loo_root = (cache_root / "loo_manifest.json").is_file()
    if not loo_root and not (cache_root / "calibration" / "manifest.json").is_file():
        torch_payload = torch.load(
            cache_root / "normal_scan_calibration.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    result = {}
    for class_index, class_name in enumerate(classes):
        if loo_root:
            class_root = cache_root / "loo_null" / class_name
            manifest = json.loads((class_root / "manifest.json").read_text(encoding="utf-8"))
            clean = np.load(class_root / "clean.npy", mmap_mode="r")
            scan = np.load(class_root / "scan.npy", mmap_mode="r")
            iterator = (
                torch.from_numpy(np.asarray(row).copy()).to(torch.float32)
                for row in (*clean, *scan)
            )
            normal_objects = int(manifest["normal"])
            scan_objects = int(manifest["scan_hard"])
        elif torch_payload is None:
            class_root = cache_root / "calibration" / class_name
            manifest = json.loads((class_root / "manifest.json").read_text(encoding="utf-8"))
            rows = np.load(class_root / "feature_rich.npy", mmap_mode="r")
            iterator = (
                torch.from_numpy(
                    _remove_numpy(np.asarray(rows[index]))
                    if feature_contract == "nodisp"
                    else np.asarray(rows[index]).copy()
                ).to(torch.float32)
                for index in range(len(rows))
            )
            normal_objects = int(manifest["normal"])
            scan_objects = int(manifest["scan_hard"])
        else:
            if (
                torch_payload.get("format")
                == "real3d12_rich_evidence_normal_scan_calibration_cache_v1"
            ):
                rows = torch_payload["feature"][class_index]
                normal_objects = int(torch_payload["normal_queries_per_class"])
                scan_objects = int(torch_payload["scan_queries_per_class"])
            else:
                rows = torch_payload["feature"][class_name]["rich"]
                normal_objects = int(torch_payload["counts"][class_name]["normal"])
                scan_objects = int(torch_payload["counts"][class_name]["scan_hard"])
            iterator = (
                (
                    remove_fixed_displacement_statistics(row)
                    if feature_contract == "nodisp"
                    else row
                ).to(torch.float32)
                for row in rows
            )
        values = [head((row.to(device) - mean) / std).cpu() for row in iterator]
        score = torch.cat(values).numpy()
        q95 = float(np.quantile(score, 0.95))
        q99 = float(np.quantile(score, 0.99))
        result[class_name] = {
            "q95": q95,
            "q99": q99,
            "tail_spread": max(q99 - q95, 1.0e-8),
            "points": int(score.size),
            "normal_objects": normal_objects,
            "scan_objects": scan_objects,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument(
        "--calibration-cache-root",
        type=Path,
        help="Optional existing normal/scan calibration cache independent of arm cache.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--counts", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[20260819, 20260820, 20260821])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--matched-exposures-per-class",
        type=int,
        help="If set, use count-specific epochs so count * epochs is fixed.",
    )
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-contract", choices=("nodisp", "full"), default="nodisp")
    parser.add_argument("--selection-json", type=Path)
    parser.add_argument("--selection-name", default="blind32")
    args = parser.parse_args()
    if any(value not in (8, 16, 32, 64) for value in args.counts):
        parser.error("counts must be drawn from 8/16/32/64")
    device = torch.device(args.device)
    calibration_root = args.calibration_cache_root or args.cache_root
    classes = _calibration_classes(calibration_root)
    selection = None
    if args.selection_json is not None:
        selection = json.loads(args.selection_json.read_text(encoding="utf-8"))
        if len(args.counts) != 1:
            parser.error("an explicit selection requires exactly one anomaly count")
    endpoints: dict[str, dict[str, object]] = {}
    used_loo = False
    for arm in args.arms:
        cache = _load_cache(args.cache_root, str(arm))
        used_loo = used_loo or cache["kind"] == "loo_memmap"
        sample_index = _sample_index(cache)
        for count in args.counts:
            training_epochs = int(args.epochs)
            if args.matched_exposures_per_class is not None:
                exposures = int(args.matched_exposures_per_class)
                if exposures <= 0 or exposures % int(count) != 0:
                    raise ValueError(
                        "matched exposures per class must be positive and divisible by count"
                    )
                training_epochs = exposures // int(count)
            selected = (
                np.flatnonzero(sample_index < int(count))
                if selection is None
                else _selected_from_manifest(
                    cache,
                    selection=selection,
                    arm=str(arm),
                    classes=classes,
                    count=int(count),
                )
            )
            expected = len(classes) * int(count)
            if len(selected) != expected:
                raise RuntimeError(
                    f"{arm}/count{count}: selected {len(selected)}, expected {expected}"
                )
            for seed in args.seeds:
                feature_name = {
                    "loo_memmap": "rich_loo_nodisp",
                    "explicit_loo_torch": "rich_explicit_loo_nodisp",
                }.get(
                    str(cache["kind"]),
                    "rich" if args.feature_contract == "full" else "rich_nodisp",
                )
                if cache["kind"] == "loo_memmap" and cache["manifest"].get("explicit_loo", False):
                    feature_name = "rich_explicit_loo_nodisp"
                selection_token = "" if selection is None else f"__{str(args.selection_name)}"
                name = f"{arm}__{feature_name}{selection_token}__count{count}__scan__seed{seed}"
                endpoint = _train(
                    cache,
                    selected,
                    epochs=training_epochs,
                    seed=int(seed),
                    learning_rate=float(args.learning_rate),
                    weight_decay=float(args.weight_decay),
                    gradient_clip=float(args.gradient_clip),
                    feature_contract=str(args.feature_contract),
                    device=device,
                )
                endpoint["recipe"] = {
                    "arm": str(arm),
                    "feature": feature_name,
                    "anomaly_count": int(count),
                    "include_scan": True,
                    "seed": int(seed),
                    "epochs": training_epochs,
                    "exposures_per_class": int(count) * training_epochs,
                    "selection": (
                        "nested_prefix" if selection is None else str(args.selection_name)
                    ),
                }
                endpoint["calibration"] = _calibrate(
                    endpoint,
                    calibration_root,
                    classes,
                    str(args.feature_contract),
                    device,
                )
                endpoints[name] = endpoint
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        del cache
        gc.collect()
    payload = {
        "format": "core_joint_residual_count_ablation_checkpoint_v1",
        "status": "COMPLETE",
        "classes": classes,
        "recipes": list(endpoints),
        "head_config": AnomalyEvidenceConfig().as_dict(),
        "normal_base_frozen": True,
        "reference_contract": "all_current_train_normals",
        "feature_contract": (
            "explicit_or_analytic_loo_without_fixed_displacement"
            if used_loo
            else (
                "full_rich_with_fixed_displacement_statistics"
                if args.feature_contract == "full"
                else "rich_without_fixed_displacement"
            )
        ),
        "scan_hard_rows": 64,
        "default_epochs": int(args.epochs),
        "matched_exposures_per_class": args.matched_exposures_per_class,
        "seeds": [int(value) for value in args.seeds],
        "selection": ("nested_prefix" if selection is None else str(args.selection_name)),
        "selection_json": (None if args.selection_json is None else str(args.selection_json)),
        "calibration_cache_root": str(calibration_root),
        "endpoints": endpoints,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"[joint-count] COMPLETE endpoints={len(endpoints)}", flush=True)


if __name__ == "__main__":
    main()
