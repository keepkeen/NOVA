#!/usr/bin/env python3
from __future__ import annotations

"""Train nested-count Stage 9F patch verifiers and evaluate frozen Real3D N0."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402


FORMAT = "stage9f_archive_count_scaling_v1"
DEFAULT_COUNTS = (12, 100, 500, 1000, 3000)
DEFAULT_SEEDS = (20260728, 20260729)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", default="car")
    parser.add_argument("--train-cache-root", type=Path, required=True)
    parser.add_argument("--val-cache-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, action="append", default=[])
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minimum-steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--normal-quantile", type=float, default=0.995)
    parser.add_argument("--official-centers", type=int, default=8)
    parser.add_argument("--patch-k", type=int, default=96)
    parser.add_argument("--nms-spacing", type=float, default=8.0)
    parser.add_argument("--bonus-scale", type=float, default=0.02)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, torch.Tensor):
        return _sanitize(value.detach().cpu().numpy())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _metric(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    if y.size == 0 or np.unique(y).size < 2:
        return {"auroc": None, "ap": None}
    return {
        "auroc": float(roc_auc_score(y, s)),
        "ap": float(average_precision_score(y, s)),
    }


def _cache_paths(root: Path) -> list[Path]:
    paths = sorted(Path(root).glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"no patch cache shards under {root}")
    return paths


def _load_cache(root: Path) -> dict[str, Any]:
    payloads = [
        torch.load(path, map_location="cpu", weights_only=False) for path in _cache_paths(root)
    ]
    formats = {str(payload.get("format")) for payload in payloads}
    if formats != {"stage9f_archive_patch_triplet_cache_v1"}:
        raise RuntimeError(f"unexpected cache formats: {formats}")
    class_names = {str(payload["class_name"]) for payload in payloads}
    splits = {str(payload["split"]) for payload in payloads}
    if len(class_names) != 1 or len(splits) != 1:
        raise RuntimeError(f"mixed cache roots classes={class_names} splits={splits}")
    reference_ids = {tuple(payload["reference_ids"]) for payload in payloads}
    if len(reference_ids) != 1:
        raise RuntimeError("reference IDs differ across cache shards")

    rows: list[dict[str, Any]] = []
    positive: list[torch.Tensor] = []
    exact: list[torch.Tensor] = []
    hard: list[torch.Tensor] = []
    for payload in payloads:
        if len(payload["rows"]) != int(payload["positive"].shape[0]):
            raise RuntimeError("cache row/tensor mismatch")
        rows.extend(dict(row) for row in payload["rows"])
        positive.append(payload["positive"].half())
        exact.append(payload["exact_clean"].half())
        hard.append(payload["hard_normal"].half())
    order = sorted(
        range(len(rows)),
        key=lambda index: (
            int(rows[index]["pair_rank"]),
            int(rows[index]["center_offset"]),
        ),
    )
    index = torch.tensor(order, dtype=torch.long)
    rows = [rows[value] for value in order]
    output = {
        "class_name": next(iter(class_names)),
        "split": next(iter(splits)),
        "reference_ids": next(iter(reference_ids)),
        "positive": torch.cat(positive, dim=0).index_select(0, index).contiguous(),
        "exact_clean": torch.cat(exact, dim=0).index_select(0, index).contiguous(),
        "hard_normal": torch.cat(hard, dim=0).index_select(0, index).contiguous(),
        "rows": rows,
        "pair_ranks": np.asarray([int(row["pair_rank"]) for row in rows], dtype=np.int32),
    }
    unique_ranks = np.unique(output["pair_ranks"])
    if not np.array_equal(unique_ranks, np.arange(unique_ranks.size, dtype=np.int32)):
        raise RuntimeError(
            f"cache pair ranks are incomplete: min/max/count="
            f"{unique_ranks.min(initial=-1)}/{unique_ranks.max(initial=-1)}/{unique_ranks.size}"
        )
    return output


@torch.inference_mode()
def _probabilities(
    model: stage9a.PatchVerifier,
    tensor: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    rows: list[np.ndarray] = []
    model.eval()
    for start in range(0, int(tensor.shape[0]), int(batch_size)):
        batch = tensor[start : start + int(batch_size)].to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        rows.append(torch.sigmoid(model(batch)).cpu().numpy().astype(np.float32))
    return np.concatenate(rows) if rows else np.empty((0,), dtype=np.float32)


def _fit(
    cache: Mapping[str, Any],
    indices: np.ndarray,
    args: argparse.Namespace,
    *,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    device = torch.device(args.device)
    model = stage9a.PatchVerifier(hidden_dim=int(args.hidden_dim)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    train_index = np.asarray(indices, dtype=np.int64)
    if train_index.size == 0:
        raise RuntimeError("empty Stage9F training subset")
    batch_size = min(int(args.batch_size), int(train_index.size))
    steps_per_epoch = int(math.ceil(train_index.size / max(batch_size, 1)))
    steps = max(int(args.minimum_steps), int(args.epochs) * steps_per_epoch)
    rng = np.random.default_rng(int(seed))
    schedule: list[int] = []
    while len(schedule) < steps * batch_size:
        schedule.extend(rng.permutation(train_index).tolist())
    positive_all = cache["positive"]
    exact_all = cache["exact_clean"]
    hard_all = cache["hard_normal"]
    logs: list[dict[str, float | int]] = []
    model.train()
    for step in range(steps):
        selected = torch.tensor(
            schedule[step * batch_size : (step + 1) * batch_size], dtype=torch.long
        )
        positive = positive_all.index_select(0, selected).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        exact = exact_all.index_select(0, selected).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        hard = hard_all.index_select(0, selected).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        positive_logit = model(positive)
        exact_logit = model(exact)
        hard_logit = model(hard)
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_logit, torch.ones_like(positive_logit)
        )
        exact_loss = F.binary_cross_entropy_with_logits(exact_logit, torch.zeros_like(exact_logit))
        hard_loss = F.binary_cross_entropy_with_logits(hard_logit, torch.zeros_like(hard_logit))
        ranking = F.softplus(0.5 - (positive_logit - torch.maximum(exact_logit, hard_logit))).mean()
        loss = positive_loss + exact_loss + hard_loss + 0.5 * ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 0 or step + 1 == steps or (step + 1) % 100 == 0:
            row = {
                "step": int(step + 1),
                "loss": float(loss.detach()),
                "positive": float(positive_loss.detach()),
                "exact": float(exact_loss.detach()),
                "hard": float(hard_loss.detach()),
                "ranking": float(ranking.detach()),
            }
            logs.append(row)
            print(
                f"[stage9f-fit] seed={seed} step={step + 1}/{steps} loss={row['loss']:.6f}",
                flush=True,
            )
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return state, {
        "triplets": int(train_index.size),
        "batch_size": int(batch_size),
        "steps_per_epoch": int(steps_per_epoch),
        "steps": int(steps),
        "effective_epochs": float(steps * batch_size / train_index.size),
        "logs": logs,
    }


def _validation(
    model: stage9a.PatchVerifier,
    cache: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    positive = _probabilities(model, cache["positive"], device)
    exact = _probabilities(model, cache["exact_clean"], device)
    hard = _probabilities(model, cache["hard_normal"], device)
    labels = np.concatenate(
        [
            np.ones(positive.size, dtype=np.uint8),
            np.zeros(exact.size + hard.size, dtype=np.uint8),
        ]
    )
    scores = np.concatenate([positive, exact, hard])
    return {
        "patch": _metric(labels, scores),
        "pair_ordering": float(np.mean(positive > np.maximum(exact, hard))),
        "positive_median": float(np.median(positive)),
        "exact_median": float(np.median(exact)),
        "hard_median": float(np.median(hard)),
    }


def _normal_threshold(
    model: stage9a.PatchVerifier,
    cache: Mapping[str, Any],
    indices: np.ndarray,
    args: argparse.Namespace,
) -> float:
    device = torch.device(args.device)
    selected = torch.tensor(np.asarray(indices, dtype=np.int64), dtype=torch.long)
    exact = cache["exact_clean"].index_select(0, selected)
    hard = cache["hard_normal"].index_select(0, selected)
    probabilities = np.concatenate(
        [_probabilities(model, exact, device), _probabilities(model, hard, device)]
    )
    value = float(np.quantile(probabilities, float(args.normal_quantile)))
    return min(max(value, 0.0), 1.0 - 1.0e-6)


def _official_item(args: argparse.Namespace) -> stage9a.ClassRecord:
    stage9a.DEV_CLASSES = {"real3d": (str(args.class_name),)}
    stage9a._extend_upstream_namespace(Path(args.upstream_code_root))
    helper = SimpleNamespace(
        official_root=Path(args.official_root),
        data_root=Path(args.official_root),
        fps_cache_root=Path(args.official_root),
        synthetic_panel_root=Path(args.synthetic_panel_root),
        upstream_code_root=Path(args.upstream_code_root),
    )
    item = stage9a._load_class(Path(args.stage9_feature_cache), helper)
    if item is None:
        raise RuntimeError(f"unable to load official class {args.class_name}")
    return item


def _official(
    item: stage9a.ClassRecord,
    model: stage9a.PatchVerifier,
    threshold: float,
    args: argparse.Namespace,
    *,
    seed: int,
) -> dict[str, Any]:
    contract = stage9a._normal_contract(item, None)
    helper = SimpleNamespace(
        device=str(args.device),
        official_centers=int(args.official_centers),
        nms_spacing=float(args.nms_spacing),
        patch_k=int(args.patch_k),
        bonus_scale=float(args.bonus_scale),
        top_fraction=float(args.top_fraction),
    )
    output = stage9a._evaluate_official(
        [item], {item.key: contract}, model, float(threshold), helper, seed=int(seed)
    )
    return output


def run(args: argparse.Namespace) -> Path:
    counts = tuple(sorted(set(int(value) for value in (args.count or DEFAULT_COUNTS))))
    seeds = tuple(int(value) for value in (args.seed or DEFAULT_SEEDS))
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError("Stage9F requires exactly two distinct seeds")
    train = _load_cache(Path(args.train_cache_root))
    validation = _load_cache(Path(args.val_cache_root))
    if train["class_name"] != str(args.class_name) or validation["class_name"] != str(
        args.class_name
    ):
        raise RuntimeError("cache class does not match --class-name")
    max_pairs = int(np.max(train["pair_ranks"])) + 1
    if any(value <= 0 or value > max_pairs for value in counts):
        raise ValueError(f"counts {counts} exceed available pairs {max_pairs}")
    item = _official_item(args)
    device = torch.device(args.device)

    results: dict[str, Any] = {}
    states: dict[str, dict[str, Mapping[str, torch.Tensor]]] = {str(seed): {} for seed in seeds}
    for count in counts:
        selected = np.flatnonzero(train["pair_ranks"] < int(count)).astype(np.int64)
        count_rows: dict[str, Any] = {}
        for seed in seeds:
            state, training = _fit(train, selected, args, seed=int(seed) + int(count) * 1009)
            model = stage9a._model_from_state(state, args, device)
            threshold = _normal_threshold(model, train, selected, args)
            val = _validation(model, validation, device)
            official = _official(
                item,
                model,
                threshold,
                args,
                seed=int(seed) + int(count) * 1009,
            )
            count_rows[str(seed)] = {
                "training": training,
                "normal_threshold": float(threshold),
                "validation": val,
                "official": official,
            }
            states[str(seed)][str(count)] = state
            print(
                f"[stage9f] count={count} seed={seed} "
                f"val_auroc={val['patch']['auroc']:.6f} "
                f"ordering={val['pair_ordering']:.6f}",
                flush=True,
            )
        results[str(count)] = count_rows

    q12 = results[str(counts[0])]
    qmax = results[str(counts[-1])]
    by_seed: dict[str, Any] = {}
    representation_all = True
    official_non_degrade_all = True
    for seed in seeds:
        small = q12[str(seed)]
        large = qmax[str(seed)]
        val_small = small["validation"]
        val_large = large["validation"]
        validation_delta = {
            "patch_auroc": float(val_large["patch"]["auroc"] - val_small["patch"]["auroc"]),
            "patch_ap": float(val_large["patch"]["ap"] - val_small["patch"]["ap"]),
            "pair_ordering": float(val_large["pair_ordering"] - val_small["pair_ordering"]),
        }
        representation = bool(
            validation_delta["patch_auroc"] >= 0.02
            or validation_delta["patch_ap"] >= 0.02
            or validation_delta["pair_ordering"] >= 0.05
        )
        n0 = large["official"]["N0"]["by_dataset"]["real3d"]
        small_official = small["official"]["promoted"]["by_dataset"]["real3d"]
        large_official = large["official"]["promoted"]["by_dataset"]["real3d"]
        official_delta_q12 = stage9a._delta(large_official, small_official)
        official_delta_n0 = stage9a._delta(large_official, n0)
        official_non_degrade = bool(all(value >= -1.0e-6 for value in official_delta_q12.values()))
        representation_all = representation_all and representation
        official_non_degrade_all = official_non_degrade_all and official_non_degrade
        by_seed[str(seed)] = {
            "validation_delta_Qmax_vs_Q12": validation_delta,
            "representation_improved": representation,
            "official_delta_Qmax_vs_Q12": official_delta_q12,
            "official_delta_Qmax_vs_N0": official_delta_n0,
            "official_non_degrade": official_non_degrade,
        }
    passed = bool(representation_all and official_non_degrade_all)
    decision = {
        "small_count": int(counts[0]),
        "large_count": int(counts[-1]),
        "by_seed": by_seed,
        "representation_improved_both_seeds": bool(representation_all),
        "official_non_degrade_both_seeds": bool(official_non_degrade_all),
        "passed": passed,
        "authorized_next_experiment": (
            "stage9g_real3d_all12_shared_vs_class_specific_Q1000_Q3000"
            if passed
            else "stage9g_revise_phase3_distribution_not_count"
        ),
    }
    payload = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "counts": list(counts),
        "seeds": list(seeds),
        "available_train_pairs": int(max_pairs),
        "validation_pairs": int(np.unique(validation["pair_ranks"]).size),
        "config": _sanitize(vars(args)),
        "official_labels_used_for_training_or_count_selection": False,
        "results": results,
        "decision": decision,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    torch.save(
        {
            "format": FORMAT,
            "class_name": str(args.class_name),
            "counts": list(counts),
            "seeds": list(seeds),
            "states": states,
            "config": _sanitize(vars(args)),
        },
        output.with_suffix(".pt"),
    )
    print(output, flush=True)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
