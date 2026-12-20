#!/usr/bin/env python3
from __future__ import annotations

"""Stage 9A: carrier-LOPO counterfactual local-patch verifier.

The verifier is trained only from existing Phase3 anomaly/exact-clean pairs and
normal candidates.  It never replaces the frozen normal-only point score.  A
small positive-only bonus is allowed only for spatially local candidate patches
whose verifier probability exceeds the retained-normal q99.5 threshold.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries import cache_stage8_existing_synthetic_features as stage8  # noqa: E402
from entries import cache_stage8i_support_frequency_rows as stage8i  # noqa: E402


FORMAT = "stage9a_counterfactual_patch_verifier_v1"
DEV_CLASSES = {
    "real3d": ("airplane", "diamond", "fish", "starfish"),
    "asn": ("bag0", "bottle3", "bowl3", "cap2"),
}
SEEDS = (20260728, 20260729)
INPUT_DIM = 27


@dataclass
class PairRecord:
    case_id: str
    source_index: int
    op_type: str
    zones: np.ndarray
    anomaly_features: torch.Tensor  # [R,N,12], float16 CPU
    clean_features: torch.Tensor  # [R,N,12], float16 CPU
    clean_points: np.ndarray  # [N,3]


@dataclass
class ClassRecord:
    key: str
    dataset: str
    class_name: str
    reference_ids: tuple[str, ...]
    pairs: list[PairRecord]
    official_features: torch.Tensor  # [O,R,N,12], float16 CPU
    official_points: list[np.ndarray]
    official_labels: np.ndarray  # [O,N]
    official_rows: list[Mapping[str, Any]]


@dataclass
class NormalContract:
    scale: torch.Tensor  # [12], float32 CPU
    sorted_clean_scores: np.ndarray  # [M], float32


@dataclass
class PatchTriplet:
    positive: torch.Tensor  # [K,27], float16 CPU
    exact_clean: torch.Tensor
    hard_normal: torch.Tensor
    class_key: str
    dataset: str
    pair_id: str
    source_index: int


class PatchVerifier(nn.Module):
    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        width = int(hidden_dim)
        self.point_mlp = nn.Sequential(
            nn.Linear(INPUT_DIM, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
            nn.LayerNorm(width),
        )
        self.patch_mlp = nn.Sequential(
            nn.Linear(width * 3, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, 1),
        )
        final = self.patch_mlp[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        if patch.ndim != 3 or int(patch.shape[-1]) != INPUT_DIM:
            raise ValueError(f"expected BxKx{INPUT_DIM} patch tensor, got {tuple(patch.shape)}")
        point = self.point_mlp(patch)
        pooled = torch.cat(
            [
                point.mean(dim=1),
                point.amax(dim=1),
                point.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        return self.patch_mlp(pooled).squeeze(-1)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real3d-cache-root", type=Path, required=True)
    parser.add_argument("--asn-cache-root", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fps-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--patch-k", type=int, default=96)
    parser.add_argument("--centers-per-pair", type=int, default=2)
    parser.add_argument("--official-centers", type=int, default=8)
    parser.add_argument("--nms-spacing", type=float, default=8.0)
    parser.add_argument("--normal-quantile", type=float, default=0.995)
    parser.add_argument("--bonus-scale", type=float, default=0.02)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _source_id(case_id: str) -> str:
    value = str(case_id)
    if "__seed" not in value:
        raise ValueError(f"cannot parse source carrier from {value!r}")
    return value.split("__seed", 1)[0]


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


def _top_mean(values: np.ndarray, fraction: float) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    count = min(array.size, max(1, int(math.ceil(array.size * float(fraction)))))
    return float(np.partition(array, array.size - count)[-count:].mean())


def _aggregate(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"classes": int(len(rows)), "per_class": dict(rows)}
    for level in ("patch", "point", "object"):
        for name in ("auroc", "ap"):
            values = [
                float(row[level][name])
                for row in rows.values()
                if level in row and row[level].get(name) is not None
            ]
            output[f"macro_{level}_{name}"] = float(np.mean(values)) if values else None
    pair_values = [
        float(row["pair_ordering"]) for row in rows.values() if row.get("pair_ordering") is not None
    ]
    output["macro_pair_ordering"] = float(np.mean(pair_values)) if pair_values else None
    datasets = sorted({str(row["dataset"]) for row in rows.values()})
    output["by_dataset"] = {}
    for dataset in datasets:
        subset = {key: row for key, row in rows.items() if str(row["dataset"]) == dataset}
        aggregate = _aggregate_no_dataset(subset)
        output["by_dataset"][dataset] = aggregate
    return output


def _aggregate_no_dataset(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"classes": int(len(rows)), "per_class": dict(rows)}
    for level in ("patch", "point", "object"):
        for name in ("auroc", "ap"):
            values = [
                float(row[level][name])
                for row in rows.values()
                if level in row and row[level].get(name) is not None
            ]
            output[f"macro_{level}_{name}"] = float(np.mean(values)) if values else None
    pair_values = [
        float(row["pair_ordering"]) for row in rows.values() if row.get("pair_ordering") is not None
    ]
    output["macro_pair_ordering"] = float(np.mean(pair_values)) if pair_values else None
    return output


def _extend_upstream_namespace(upstream_code_root: Path) -> None:
    code_root = Path(upstream_code_root).expanduser().resolve()
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    import entries

    upstream_entries = str(code_root / "entries")
    if upstream_entries not in entries.__path__:
        entries.__path__.insert(0, upstream_entries)


def _load_class(path: Path, args: argparse.Namespace) -> ClassRecord | None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    dataset = str(payload.get("dataset", ""))
    class_name = str(payload.get("class_name", ""))
    if class_name not in DEV_CLASSES.get(dataset, ()):
        return None
    synthetic = payload.get("synthetic", {})
    official = payload.get("official", {})
    if "feature_stacks" not in synthetic or "feature_stacks" not in official:
        raise RuntimeError(f"{path}: Stage9A requires full feature stacks")
    reference_ids = tuple(str(row["target"]) for row in payload["calibration_rows"])
    helper = SimpleNamespace(
        dataset=dataset,
        class_name=class_name,
        official_root=Path(args.official_root),
        data_root=Path(args.data_root),
        fps_cache_root=Path(args.fps_cache_root),
        synthetic_panel_root=Path(args.synthetic_panel_root),
    )
    synthetic_points, official_points = stage8i._coordinate_maps(payload, helper)
    by_case: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(synthetic["rows"]):
        by_case[str(row["case_id"])][str(row["role"])] = int(index)
    pairs: list[PairRecord] = []
    for case_id, roles in sorted(by_case.items()):
        if "anomaly" not in roles or "clean" not in roles:
            continue
        anomaly_index, clean_index = roles["anomaly"], roles["clean"]
        source = _source_id(case_id)
        if source not in reference_ids:
            raise RuntimeError(f"{dataset}::{class_name}/{case_id}: unknown source={source}")
        coordinates = synthetic_points[(case_id, "clean")]
        if coordinates.shape[0] != int(synthetic["feature_stacks"].shape[2]):
            raise RuntimeError(f"{dataset}::{class_name}/{case_id}: coordinate length mismatch")
        pairs.append(
            PairRecord(
                case_id=case_id,
                source_index=int(reference_ids.index(source)),
                op_type=str(synthetic["rows"][anomaly_index].get("op_type", "unknown")),
                zones=synthetic["zones"][anomaly_index].numpy().astype(np.uint8),
                anomaly_features=synthetic["feature_stacks"][anomaly_index].to(torch.float16),
                clean_features=synthetic["feature_stacks"][clean_index].to(torch.float16),
                clean_points=np.asarray(coordinates, dtype=np.float32),
            )
        )
    ordered_official_points = [
        np.asarray(official_points[str(row["stem"])], dtype=np.float32) for row in official["rows"]
    ]
    record = ClassRecord(
        key=f"{dataset}::{class_name}",
        dataset=dataset,
        class_name=class_name,
        reference_ids=reference_ids,
        pairs=pairs,
        official_features=official["feature_stacks"].to(torch.float16),
        official_points=ordered_official_points,
        official_labels=official["labels"].numpy().astype(np.uint8),
        official_rows=[dict(row) for row in official["rows"]],
    )
    if len(record.pairs) != 12 or len(record.reference_ids) != 4:
        raise RuntimeError(
            f"{record.key}: expected 12 pairs and four references, got "
            f"{len(record.pairs)}/{len(record.reference_ids)}"
        )
    return record


def _load_panel(args: argparse.Namespace) -> list[ClassRecord]:
    _extend_upstream_namespace(Path(args.upstream_code_root))
    output: list[ClassRecord] = []
    for root in (Path(args.real3d_cache_root), Path(args.asn_cache_root)):
        for path in sorted(root.glob("*.pt")):
            item = _load_class(path, args)
            if item is not None:
                output.append(item)
    expected = {
        f"{dataset}::{class_name}"
        for dataset, classes in DEV_CLASSES.items()
        for class_name in classes
    }
    got = {item.key for item in output}
    if got != expected:
        raise RuntimeError(
            f"Stage9A panel mismatch missing={sorted(expected - got)} extra={sorted(got - expected)}"
        )
    return sorted(output, key=lambda item: item.key)


def _allowed_references(source_index: int, heldout_index: int | None) -> list[int]:
    excluded = {int(source_index)}
    if heldout_index is not None:
        excluded.add(int(heldout_index))
    allowed = [index for index in range(4) if index not in excluded]
    if not allowed:
        raise RuntimeError("normal-reference exclusion removed every reference")
    return allowed


def _preliminary_select(features: torch.Tensor, allowed: Sequence[int]) -> torch.Tensor:
    values = features[list(allowed)].float()
    reference = torch.argmin(values.mean(dim=-1), dim=0)
    row = torch.arange(values.shape[1])
    return values[reference, row]


def _normal_contract(item: ClassRecord, heldout_index: int | None) -> NormalContract:
    q95_rows: list[torch.Tensor] = []
    retained = [
        pair
        for pair in item.pairs
        if heldout_index is None or pair.source_index != int(heldout_index)
    ]
    for pair in retained:
        allowed = _allowed_references(pair.source_index, heldout_index)
        selected = _preliminary_select(pair.clean_features, allowed)
        q95_rows.append(torch.quantile(selected, 0.95, dim=0))
    if not q95_rows:
        raise RuntimeError(f"{item.key}: no retained clean rows")
    scale = torch.stack(q95_rows).median(dim=0).values.clamp_min(1.0e-3)
    clean_scores: list[np.ndarray] = []
    for pair in retained:
        allowed = _allowed_references(pair.source_index, heldout_index)
        normalized = torch.clamp(
            pair.clean_features[list(allowed)].float() / scale[None, None, :],
            0.0,
            40.0,
        )
        raw = normalized.mean(dim=-1).min(dim=0).values.numpy()
        clean_scores.append(raw.astype(np.float32, copy=False))
    return NormalContract(
        scale=scale.float().contiguous(),
        sorted_clean_scores=np.sort(np.concatenate(clean_scores).astype(np.float32, copy=False)),
    )


def _percentile(raw: np.ndarray, contract: NormalContract) -> np.ndarray:
    reference = contract.sorted_clean_scores
    ranks = np.searchsorted(reference, np.asarray(raw, dtype=np.float64), side="right")
    return ((ranks + 1.0) / float(reference.size + 1)).astype(np.float32)


def _object_contract(
    features: torch.Tensor,
    contract: NormalContract,
    allowed: Sequence[int],
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor]:
    normalized = torch.clamp(
        features[list(allowed)].float() / contract.scale[None, None, :],
        0.0,
        40.0,
    )
    reference_score = normalized.mean(dim=-1)
    raw = reference_score.min(dim=0).values.numpy()
    base = _percentile(raw, contract)
    return normalized, base, reference_score


def _median_spacing(points: np.ndarray, tree: cKDTree | None = None) -> float:
    xyz = np.asarray(points, dtype=np.float32)
    search = tree if tree is not None else cKDTree(xyz)
    distance, _ = search.query(xyz, k=2, workers=1)
    value = float(np.median(np.asarray(distance)[:, 1]))
    return max(value, 1.0e-6)


def _spatial_centers(
    points: np.ndarray,
    scores: np.ndarray,
    candidates: np.ndarray,
    count: int,
    spacing_multiplier: float,
    *,
    seed: int,
    tree: cKDTree | None = None,
) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float32)
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    candidate = np.asarray(candidates, dtype=np.int64).reshape(-1)
    if candidate.size == 0:
        candidate = np.arange(xyz.shape[0], dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    jitter = rng.uniform(0.0, 1.0e-12, size=candidate.size)
    order = candidate[np.argsort(-(values[candidate] + jitter), kind="mergesort")]
    radius = float(spacing_multiplier) * _median_spacing(xyz, tree)
    selected: list[int] = []
    for index in order:
        if all(float(np.linalg.norm(xyz[int(index)] - xyz[prior])) >= radius for prior in selected):
            selected.append(int(index))
            if len(selected) >= int(count):
                break
    if len(selected) < int(count):
        for index in order:
            if int(index) not in selected:
                selected.append(int(index))
                if len(selected) >= int(count):
                    break
    return np.asarray(selected[: int(count)], dtype=np.int64)


def _patch_indices(
    points: np.ndarray,
    center_index: int,
    patch_k: int,
    tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.asarray(points, dtype=np.float32)
    k = min(max(int(patch_k), 4), xyz.shape[0])
    search = tree if tree is not None else cKDTree(xyz)
    distance, index = search.query(xyz[int(center_index)], k=k, workers=1)
    return np.asarray(index, dtype=np.int64).reshape(-1), np.asarray(
        distance, dtype=np.float32
    ).reshape(-1)


def _patch_tensor(
    normalized: torch.Tensor,
    base: np.ndarray,
    reference_score: torch.Tensor,
    points: np.ndarray,
    center_index: int,
    patch_k: int,
    tree: cKDTree | None = None,
) -> tuple[torch.Tensor, np.ndarray, float]:
    indices, distance = _patch_indices(points, int(center_index), int(patch_k), tree)
    patch_reference = torch.argmin(reference_score[:, indices].mean(dim=1)).item()
    selected = normalized[int(patch_reference), indices].float()
    centered = selected - selected.mean(dim=0, keepdim=True)
    radius = distance / max(float(distance.max(initial=0.0)), 1.0e-6)
    rank = np.linspace(0.0, 1.0, num=indices.size, dtype=np.float32)
    base_column = torch.from_numpy(np.asarray(base[indices], dtype=np.float32)).unsqueeze(1)
    patch = torch.cat(
        [
            selected,
            centered,
            base_column,
            torch.from_numpy(radius).unsqueeze(1),
            torch.from_numpy(rank).unsqueeze(1),
        ],
        dim=1,
    )
    if patch.shape != (indices.size, INPUT_DIM) or not bool(torch.isfinite(patch).all()):
        raise RuntimeError(f"invalid patch shape/values: {tuple(patch.shape)}")
    return patch.half().contiguous(), indices, float(base[int(center_index)])


def _pair_triplets(
    item: ClassRecord,
    pair: PairRecord,
    contract: NormalContract,
    heldout_index: int | None,
    args: argparse.Namespace,
    *,
    seed: int,
) -> list[PatchTriplet]:
    tree = cKDTree(pair.clean_points)
    allowed = _allowed_references(pair.source_index, heldout_index)
    anomaly_normalized, anomaly_base, anomaly_reference_score = _object_contract(
        pair.anomaly_features, contract, allowed
    )
    clean_normalized, clean_base, clean_reference_score = _object_contract(
        pair.clean_features, contract, allowed
    )
    core = pair.zones == 2
    far = pair.zones == 0
    response = anomaly_base - clean_base
    positive_centers = _spatial_centers(
        pair.clean_points,
        response,
        np.flatnonzero(core),
        int(args.centers_per_pair),
        float(args.nms_spacing),
        seed=int(seed) + 17,
        tree=tree,
    )
    hard_centers = _spatial_centers(
        pair.clean_points,
        clean_base,
        np.flatnonzero(far),
        int(args.centers_per_pair),
        float(args.nms_spacing),
        seed=int(seed) + 31,
        tree=tree,
    )
    output: list[PatchTriplet] = []
    for center_offset, positive_center in enumerate(positive_centers):
        hard_center = int(hard_centers[center_offset % max(hard_centers.size, 1)])
        positive_patch, _, _ = _patch_tensor(
            anomaly_normalized,
            anomaly_base,
            anomaly_reference_score,
            pair.clean_points,
            int(positive_center),
            int(args.patch_k),
            tree,
        )
        clean_patch, _, _ = _patch_tensor(
            clean_normalized,
            clean_base,
            clean_reference_score,
            pair.clean_points,
            int(positive_center),
            int(args.patch_k),
            tree,
        )
        hard_patch, _, _ = _patch_tensor(
            clean_normalized,
            clean_base,
            clean_reference_score,
            pair.clean_points,
            hard_center,
            int(args.patch_k),
            tree,
        )
        output.append(
            PatchTriplet(
                positive=positive_patch,
                exact_clean=clean_patch,
                hard_normal=hard_patch,
                class_key=item.key,
                dataset=item.dataset,
                pair_id=pair.case_id,
                source_index=pair.source_index,
            )
        )
    return output


def _build_triplets(
    panel: Sequence[ClassRecord],
    contracts: Mapping[str, NormalContract],
    heldout_index: int | None,
    args: argparse.Namespace,
    *,
    training: bool,
    seed: int,
) -> list[PatchTriplet]:
    output: list[PatchTriplet] = []
    for class_offset, item in enumerate(panel):
        for pair_offset, pair in enumerate(item.pairs):
            is_heldout = heldout_index is not None and pair.source_index == int(heldout_index)
            if bool(training) == bool(is_heldout):
                continue
            output.extend(
                _pair_triplets(
                    item,
                    pair,
                    contracts[item.key],
                    heldout_index,
                    args,
                    seed=int(seed) + (class_offset + 1) * 100003 + (pair_offset + 1) * 1009,
                )
            )
    return output


def _balanced_schedule(size: int, steps: int, rng: np.random.Generator) -> tuple[int, ...]:
    if int(size) <= 0:
        raise ValueError("schedule size must be positive")
    output: list[int] = []
    while len(output) < int(steps):
        output.extend(int(value) for value in rng.permutation(int(size)))
    return tuple(output[: int(steps)])


def _make_model(args: argparse.Namespace, seed: int, device: torch.device) -> PatchVerifier:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return PatchVerifier(hidden_dim=int(args.hidden_dim)).to(device)


def _fit(
    triplets: Sequence[PatchTriplet],
    args: argparse.Namespace,
    *,
    seed: int,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    device = torch.device(args.device)
    model = _make_model(args, seed, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    by_class: dict[str, list[PatchTriplet]] = defaultdict(list)
    for triplet in triplets:
        by_class[triplet.class_key].append(triplet)
    schedules = {
        key: _balanced_schedule(
            len(values),
            int(args.steps),
            np.random.default_rng(int(seed) + (index + 1) * 104729),
        )
        for index, (key, values) in enumerate(sorted(by_class.items()))
    }
    logs: list[dict[str, Any]] = []
    model.train()
    for step in range(int(args.steps)):
        selected = [by_class[key][schedules[key][step]] for key in sorted(by_class)]
        positive = torch.stack([row.positive for row in selected]).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        exact = torch.stack([row.exact_clean for row in selected]).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        hard = torch.stack([row.hard_normal for row in selected]).to(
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
        if step == 0 or step + 1 == int(args.steps) or (step + 1) % 100 == 0:
            row = {
                "step": int(step + 1),
                "loss": float(loss.detach()),
                "positive": float(positive_loss.detach()),
                "exact": float(exact_loss.detach()),
                "hard": float(hard_loss.detach()),
                "ranking": float(ranking.detach()),
            }
            logs.append(row)
            print(f"[stage9a-fit] seed={seed} step={step + 1} loss={row['loss']:.6f}", flush=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return state, logs


def _model_from_state(
    state: Mapping[str, torch.Tensor], args: argparse.Namespace, device: torch.device
) -> PatchVerifier:
    model = PatchVerifier(hidden_dim=int(args.hidden_dim))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def _patch_probabilities(
    model: PatchVerifier,
    patches: Sequence[torch.Tensor],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    if not patches:
        return np.zeros((0,), dtype=np.float32)
    output: list[np.ndarray] = []
    for start in range(0, len(patches), int(batch_size)):
        tensor = torch.stack(list(patches[start : start + int(batch_size)])).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        output.append(torch.sigmoid(model(tensor)).cpu().numpy().astype(np.float32))
    return np.concatenate(output)


def _normal_threshold(
    model: PatchVerifier,
    triplets: Sequence[PatchTriplet],
    args: argparse.Namespace,
) -> float:
    patches = [row.exact_clean for row in triplets] + [row.hard_normal for row in triplets]
    probabilities = _patch_probabilities(model, patches, torch.device(args.device))
    threshold = float(np.quantile(probabilities, float(args.normal_quantile)))
    return min(max(threshold, 0.0), 1.0 - 1.0e-6)


def _evaluate_patch_triplets(
    model: PatchVerifier,
    triplets: Sequence[PatchTriplet],
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = torch.device(args.device)
    by_class: dict[str, list[PatchTriplet]] = defaultdict(list)
    for triplet in triplets:
        by_class[triplet.class_key].append(triplet)
    rows: dict[str, Any] = {}
    for key, values in sorted(by_class.items()):
        positive = _patch_probabilities(model, [row.positive for row in values], device)
        exact = _patch_probabilities(model, [row.exact_clean for row in values], device)
        hard = _patch_probabilities(model, [row.hard_normal for row in values], device)
        labels = np.concatenate(
            [
                np.ones(positive.size, dtype=np.uint8),
                np.zeros(exact.size + hard.size, dtype=np.uint8),
            ]
        )
        scores = np.concatenate([positive, exact, hard])
        rows[key] = {
            "dataset": values[0].dataset,
            "class_name": key.split("::", 1)[1],
            "patch": _metric(labels, scores),
            "pair_ordering": float(np.mean(positive > np.maximum(exact, hard))),
            "positive_median": float(np.median(positive)),
            "exact_median": float(np.median(exact)),
            "hard_median": float(np.median(hard)),
        }
    return _aggregate(rows)


def _candidate_centers(
    points: np.ndarray,
    base: np.ndarray,
    count: int,
    spacing_multiplier: float,
    *,
    seed: int,
    tree: cKDTree | None = None,
) -> np.ndarray:
    size = int(base.size)
    pool_count = min(size, max(int(count) * 32, int(math.ceil(size * 0.02))))
    pool = np.argpartition(base, size - pool_count)[-pool_count:]
    return _spatial_centers(
        points,
        base,
        pool,
        int(count),
        float(spacing_multiplier),
        seed=int(seed),
        tree=tree,
    )


@torch.inference_mode()
def _score_object(
    model: PatchVerifier,
    features: torch.Tensor,
    points: np.ndarray,
    contract: NormalContract,
    allowed: Sequence[int],
    threshold: float,
    args: argparse.Namespace,
    *,
    seed: int,
    labels: np.ndarray | None,
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    tree = cKDTree(np.asarray(points, dtype=np.float32))
    normalized, base, reference_score = _object_contract(features, contract, allowed)
    centers = _candidate_centers(
        points,
        base,
        int(args.official_centers),
        float(args.nms_spacing),
        seed=int(seed),
        tree=tree,
    )
    patches: list[torch.Tensor] = []
    patch_indices: list[np.ndarray] = []
    base_centers: list[float] = []
    for center in centers:
        patch, indices, base_center = _patch_tensor(
            normalized,
            base,
            reference_score,
            points,
            int(center),
            int(args.patch_k),
            tree,
        )
        patches.append(patch)
        patch_indices.append(indices)
        base_centers.append(base_center)
    probabilities = _patch_probabilities(model, patches, torch.device(args.device))
    bonus = np.zeros_like(base, dtype=np.float32)
    patch_rows: list[dict[str, Any]] = []
    for patch_index, (center, probability, indices, base_center) in enumerate(
        zip(centers, probabilities, patch_indices, base_centers)
    ):
        semantic = max(
            0.0, (float(probability) - float(threshold)) / max(1.0 - float(threshold), 1.0e-6)
        )
        anchor = max(0.0, (float(base_center) - 0.95) / 0.05)
        evidence = min(semantic, 1.0) * min(anchor, 1.0)
        rank = np.linspace(0.0, 1.0, num=indices.size, dtype=np.float32)
        local_bonus = float(args.bonus_scale) * evidence * np.square(1.0 - rank)
        bonus[indices] = np.maximum(bonus[indices], local_bonus.astype(np.float32))
        row: dict[str, Any] = {
            "center_index": int(center),
            "probability": float(probability),
            "base_center": float(base_center),
            "evidence": float(evidence),
            "patch_index": int(patch_index),
        }
        if labels is not None:
            y = np.asarray(labels, dtype=np.uint8)
            row["patch_label"] = int(np.any(y[indices] > 0))
            row["patch_positive_fraction"] = float(np.mean(y[indices] > 0))
            row["center_label"] = int(y[int(center)] > 0)
        patch_rows.append(row)
    return (base + bonus).astype(np.float32), _top_mean(base, float(args.top_fraction)), patch_rows


def _evaluate_synthetic_integration(
    panel: Sequence[ClassRecord],
    contracts: Mapping[str, NormalContract],
    model: PatchVerifier,
    threshold: float,
    heldout_index: int,
    args: argparse.Namespace,
    *,
    seed: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for class_offset, item in enumerate(panel):
        point_labels: list[np.ndarray] = []
        base_points: list[np.ndarray] = []
        promoted_points: list[np.ndarray] = []
        object_labels: list[int] = []
        base_objects: list[float] = []
        promoted_objects: list[float] = []
        pair_ordering_base: list[float] = []
        pair_ordering_promoted: list[float] = []
        for pair_offset, pair in enumerate(item.pairs):
            if pair.source_index != int(heldout_index):
                continue
            allowed = _allowed_references(pair.source_index, heldout_index)
            object_seed = int(seed) + (class_offset + 1) * 100003 + (pair_offset + 1) * 1009
            anomaly_score, anomaly_base_object, _ = _score_object(
                model,
                pair.anomaly_features,
                pair.clean_points,
                contracts[item.key],
                allowed,
                threshold,
                args,
                seed=object_seed,
                labels=(pair.zones == 2).astype(np.uint8),
            )
            clean_score, clean_base_object, _ = _score_object(
                model,
                pair.clean_features,
                pair.clean_points,
                contracts[item.key],
                allowed,
                threshold,
                args,
                seed=object_seed,
                labels=np.zeros(pair.zones.size, dtype=np.uint8),
            )
            anomaly_base = _object_contract(pair.anomaly_features, contracts[item.key], allowed)[1]
            clean_base = _object_contract(pair.clean_features, contracts[item.key], allowed)[1]
            valid = pair.zones != 1
            point_labels.extend(
                [
                    (pair.zones[valid] == 2).astype(np.uint8),
                    np.zeros(clean_base.size, dtype=np.uint8),
                ]
            )
            base_points.extend([anomaly_base[valid], clean_base])
            promoted_points.extend([anomaly_score[valid], clean_score])
            anomaly_promoted_object = _top_mean(anomaly_score, float(args.top_fraction))
            clean_promoted_object = _top_mean(clean_score, float(args.top_fraction))
            object_labels.extend([1, 0])
            base_objects.extend([anomaly_base_object, clean_base_object])
            promoted_objects.extend([anomaly_promoted_object, clean_promoted_object])
            pair_ordering_base.append(float(anomaly_base_object > clean_base_object))
            pair_ordering_promoted.append(float(anomaly_promoted_object > clean_promoted_object))
        if not object_labels:
            continue
        y_point = np.concatenate(point_labels)
        rows[item.key] = {
            "dataset": item.dataset,
            "class_name": item.class_name,
            "N0": {
                "point": _metric(y_point, np.concatenate(base_points)),
                "object": _metric(np.asarray(object_labels), np.asarray(base_objects)),
                "pair_ordering": float(np.mean(pair_ordering_base)),
            },
            "promoted": {
                "point": _metric(y_point, np.concatenate(promoted_points)),
                "object": _metric(np.asarray(object_labels), np.asarray(promoted_objects)),
                "pair_ordering": float(np.mean(pair_ordering_promoted)),
            },
        }
    return _aggregate_arms(rows)


def _aggregate_arms(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"per_class": dict(rows)}
    for arm in ("N0", "promoted"):
        arm_rows = {
            key: {
                "dataset": row["dataset"],
                "class_name": row["class_name"],
                "point": row[arm]["point"],
                "object": row[arm]["object"],
                "pair_ordering": row[arm].get("pair_ordering"),
            }
            for key, row in rows.items()
        }
        output[arm] = _aggregate(arm_rows)
    return output


def _evaluate_official(
    panel: Sequence[ClassRecord],
    contracts: Mapping[str, NormalContract],
    model: PatchVerifier,
    threshold: float,
    args: argparse.Namespace,
    *,
    seed: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for class_offset, item in enumerate(panel):
        point_labels: list[np.ndarray] = []
        base_points: list[np.ndarray] = []
        promoted_points: list[np.ndarray] = []
        object_labels: list[int] = []
        base_objects: list[float] = []
        promoted_objects: list[float] = []
        patch_labels: list[int] = []
        patch_scores: list[float] = []
        allowed = list(range(len(item.reference_ids)))
        for object_index, (features, points, labels, metadata) in enumerate(
            zip(
                item.official_features,
                item.official_points,
                item.official_labels,
                item.official_rows,
            )
        ):
            object_seed = int(seed) + (class_offset + 1) * 100003 + (object_index + 1) * 1009
            promoted, base_object, patch_rows = _score_object(
                model,
                features,
                points,
                contracts[item.key],
                allowed,
                threshold,
                args,
                seed=object_seed,
                labels=labels,
            )
            base = _object_contract(features, contracts[item.key], allowed)[1]
            point_labels.append(labels.astype(np.uint8))
            base_points.append(base)
            promoted_points.append(promoted)
            object_labels.append(int(metadata.get("object_label", int(np.any(labels)))))
            base_objects.append(base_object)
            promoted_objects.append(_top_mean(promoted, float(args.top_fraction)))
            for patch_row in patch_rows:
                patch_labels.append(int(patch_row.get("patch_label", 0)))
                patch_scores.append(float(patch_row["probability"]))
        rows[item.key] = {
            "dataset": item.dataset,
            "class_name": item.class_name,
            "patch": _metric(np.asarray(patch_labels), np.asarray(patch_scores)),
            "N0": {
                "point": _metric(np.concatenate(point_labels), np.concatenate(base_points)),
                "object": _metric(np.asarray(object_labels), np.asarray(base_objects)),
            },
            "promoted": {
                "point": _metric(np.concatenate(point_labels), np.concatenate(promoted_points)),
                "object": _metric(np.asarray(object_labels), np.asarray(promoted_objects)),
            },
        }
    output: dict[str, Any] = {"per_class": rows}
    for arm in ("N0", "promoted"):
        output[arm] = _aggregate(
            {
                key: {
                    "dataset": row["dataset"],
                    "class_name": row["class_name"],
                    "point": row[arm]["point"],
                    "object": row[arm]["object"],
                    "patch": row["patch"],
                }
                for key, row in rows.items()
            }
        )
    return output


def _average_fold_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key in (
        "macro_patch_auroc",
        "macro_patch_ap",
        "macro_point_auroc",
        "macro_point_ap",
        "macro_object_auroc",
        "macro_object_ap",
        "macro_pair_ordering",
    ):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        output[key] = float(np.mean(values)) if values else None
    datasets = sorted({dataset for row in rows for dataset in row.get("by_dataset", {})})
    output["by_dataset"] = {}
    for dataset in datasets:
        output["by_dataset"][dataset] = {}
        for key in (
            "macro_patch_auroc",
            "macro_patch_ap",
            "macro_point_auroc",
            "macro_point_ap",
            "macro_object_auroc",
            "macro_object_ap",
            "macro_pair_ordering",
        ):
            values = [
                float(row["by_dataset"][dataset][key])
                for row in rows
                if dataset in row.get("by_dataset", {})
                and row["by_dataset"][dataset].get(key) is not None
            ]
            output["by_dataset"][dataset][key] = float(np.mean(values)) if values else None
    return output


def _delta(candidate: Mapping[str, Any], control: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: float(candidate[key] - control[key])
        for key in (
            "macro_point_auroc",
            "macro_point_ap",
            "macro_object_auroc",
            "macro_object_ap",
        )
    }


def _decision(seed_rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    by_seed: dict[str, Any] = {}
    representation_all = True
    integration_all = True
    official_all = True
    for seed, row in seed_rows.items():
        patch = row["lopo_patch"]
        synthetic = row["lopo_integration"]
        official = row["official"]
        representation = bool(
            patch["macro_patch_auroc"] >= 0.90
            and patch["macro_patch_ap"] >= 0.70
            and patch["macro_pair_ordering"] >= 0.85
        )
        synthetic_delta = _delta(synthetic["promoted"], synthetic["N0"])
        integration = bool(
            synthetic_delta["macro_point_auroc"] >= -0.001
            and synthetic_delta["macro_object_auroc"] >= -0.001
            and (
                synthetic_delta["macro_point_ap"] >= 0.005
                or synthetic_delta["macro_object_ap"] >= 0.005
            )
        )
        official_by_dataset: dict[str, Any] = {}
        official_seed_pass = True
        for dataset in ("real3d", "asn"):
            control = official["N0"]["by_dataset"][dataset]
            candidate = official["promoted"]["by_dataset"][dataset]
            delta = _delta(candidate, control)
            passed = bool(
                candidate["macro_point_auroc"] >= 0.90
                and candidate["macro_object_auroc"] >= 0.90
                and delta["macro_point_auroc"] >= -0.001
                and delta["macro_object_auroc"] >= -0.001
                and any(value > 0.0 for value in delta.values())
            )
            official_by_dataset[dataset] = {"delta": delta, "passed": passed}
            official_seed_pass = official_seed_pass and passed
        representation_all = representation_all and representation
        integration_all = integration_all and integration
        official_all = official_all and official_seed_pass
        by_seed[str(seed)] = {
            "representation_passed": representation,
            "integration_passed": integration,
            "synthetic_delta": synthetic_delta,
            "official": official_by_dataset,
            "official_passed": official_seed_pass,
        }
    passed = bool(representation_all and integration_all and official_all)
    return {
        "by_seed": by_seed,
        "representation_gate_passed": representation_all,
        "synthetic_integration_gate_passed": integration_all,
        "official_development_gate_passed": official_all,
        "passed": passed,
        "authorized_next_experiment": (
            "stage9b_class_heldout_patch_verifier"
            if passed
            else "immutable_semantic_control_synthesis"
        ),
    }


def run(args: argparse.Namespace) -> Path:
    seeds = tuple(int(value) for value in (args.seed or SEEDS))
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError("Stage9A requires exactly two distinct seeds")
    panel = _load_panel(args)
    result_by_seed: dict[str, Any] = {}
    checkpoint_payload: dict[str, Any] = {
        "format": FORMAT,
        "config": _sanitize(vars(args)),
        "states": {},
    }
    for seed in seeds:
        fold_patch_rows: list[Mapping[str, Any]] = []
        fold_n0_rows: list[Mapping[str, Any]] = []
        fold_promoted_rows: list[Mapping[str, Any]] = []
        folds: dict[str, Any] = {}
        for heldout_index in range(4):
            contracts = {item.key: _normal_contract(item, heldout_index) for item in panel}
            train_triplets = _build_triplets(
                panel,
                contracts,
                heldout_index,
                args,
                training=True,
                seed=int(seed) + heldout_index * 10000,
            )
            validation_triplets = _build_triplets(
                panel,
                contracts,
                heldout_index,
                args,
                training=False,
                seed=int(seed) + heldout_index * 10000,
            )
            state, logs = _fit(
                train_triplets,
                args,
                seed=int(seed) + heldout_index * 10000,
            )
            model = _model_from_state(state, args, torch.device(args.device))
            threshold = _normal_threshold(model, train_triplets, args)
            patch_validation = _evaluate_patch_triplets(model, validation_triplets, args)
            integration = _evaluate_synthetic_integration(
                panel,
                contracts,
                model,
                threshold,
                heldout_index,
                args,
                seed=int(seed) + heldout_index * 10000,
            )
            fold_patch_rows.append(patch_validation)
            fold_n0_rows.append(integration["N0"])
            fold_promoted_rows.append(integration["promoted"])
            folds[str(heldout_index)] = {
                "normal_threshold": threshold,
                "train_triplets": int(len(train_triplets)),
                "validation_triplets": int(len(validation_triplets)),
                "training_log": logs,
                "patch_validation": patch_validation,
                "integration": integration,
            }
            print(f"[stage9a-fold] seed={seed} heldout={heldout_index} completed", flush=True)

        final_contracts = {item.key: _normal_contract(item, None) for item in panel}
        final_triplets = _build_triplets(
            panel,
            final_contracts,
            None,
            args,
            training=True,
            seed=int(seed) + 100000,
        )
        final_state, final_logs = _fit(final_triplets, args, seed=int(seed) + 100000)
        final_model = _model_from_state(final_state, args, torch.device(args.device))
        final_threshold = _normal_threshold(final_model, final_triplets, args)
        official = _evaluate_official(
            panel,
            final_contracts,
            final_model,
            final_threshold,
            args,
            seed=int(seed) + 100000,
        )
        lopo_patch = _average_fold_rows(fold_patch_rows)
        lopo_integration = {
            "N0": _average_fold_rows(fold_n0_rows),
            "promoted": _average_fold_rows(fold_promoted_rows),
        }
        result_by_seed[str(seed)] = {
            "folds": folds,
            "lopo_patch": lopo_patch,
            "lopo_integration": lopo_integration,
            "final_normal_threshold": final_threshold,
            "final_training_log": final_logs,
            "official": official,
        }
        checkpoint_payload["states"][str(seed)] = {
            "model": final_state,
            "normal_threshold": float(final_threshold),
            "normal_contracts": {
                key: {
                    "scale": contract.scale,
                    "sorted_clean_scores": torch.from_numpy(contract.sorted_clean_scores),
                }
                for key, contract in final_contracts.items()
            },
        }
        print(f"[stage9a-seed] completed {seed}", flush=True)

    decision = _decision(result_by_seed)
    payload = {
        "format": FORMAT,
        "classes": [item.key for item in panel],
        "seeds": result_by_seed,
        "decision": decision,
        "official_labels_used_for_training_or_selection": False,
        "new_anomaly_generated": False,
        "normal_only_anchor_suppressed": False,
        "config": _sanitize(vars(args)),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    torch.save(checkpoint_payload, output.with_suffix(".pt"))
    return output


def main(argv: Sequence[str] | None = None) -> None:
    print(run(_parse_args(argv)))


if __name__ == "__main__":
    main()
