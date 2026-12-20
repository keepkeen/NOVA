"""Task-utility admission for native F exact anomaly-clean pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DIFFICULTY_BANDS = {
    "hard": (0.25, 0.75),
    "medium": (0.75, 1.50),
    "clear": (1.50, 3.50),
}
SUPPORT_BANDS = {
    "small": (0.003, 0.015),
    "medium": (0.015, 0.040),
    "large": (0.040, 0.080),
}
SPLIT_DIFFICULTY_QUOTAS = {
    "train": {"hard": 24, "medium": 24, "clear": 16},
    "validation": {"hard": 12, "medium": 12, "clear": 8},
}
SPLIT_SUPPORT_QUOTAS = {
    "train": {
        "hard": {"small": 8, "medium": 8, "large": 8},
        "medium": {"small": 8, "medium": 8, "large": 8},
        "clear": {"small": 6, "medium": 5, "large": 5},
    },
    "validation": {
        "hard": {"small": 4, "medium": 4, "large": 4},
        "medium": {"small": 4, "medium": 4, "large": 4},
        "clear": {"small": 3, "medium": 3, "large": 2},
    },
}


@dataclass(frozen=True)
class TaskUtilityPolicy:
    point_auroc_min: float = 0.65
    point_auroc_max: float = 0.995
    top1_support_precision_min: float = 0.20
    core_delta_q90_z_min: float = 0.25
    top_fraction: float = 0.01
    source_count: int = 4


@dataclass(frozen=True)
class TaskUtility:
    clean_object_score: float
    anomaly_object_score: float
    pair_gap: float
    gap_z: float
    difficulty_band: str | None
    support_fraction: float
    support_band: str | None
    point_auroc: float
    delta_point_auroc: float
    top1_support_precision: float
    top1_core_precision: float
    core_delta_q50_z: float
    core_delta_q90_z: float
    support_delta_q90_z: float
    all_finite: bool


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    label = np.asarray(labels, dtype=bool).reshape(-1)
    score = np.asarray(scores, dtype=np.float64).reshape(-1)
    if label.shape != score.shape or not np.any(label) or np.all(label):
        return float("nan")
    positive = score[label]
    negative = np.sort(score[~label])
    lower = np.searchsorted(negative, positive, side="left")
    upper = np.searchsorted(negative, positive, side="right")
    wins = lower.astype(np.float64) + 0.5 * (upper - lower)
    return float(np.mean(wins / float(negative.size)))


def _top_mask(values: np.ndarray, *, fraction: float) -> np.ndarray:
    score = np.asarray(values, dtype=np.float64).reshape(-1)
    if score.size == 0 or not 0.0 < float(fraction) <= 1.0:
        raise ValueError("top mask requires nonempty scores and 0 < fraction <= 1")
    count = max(1, int(np.ceil(score.size * float(fraction))))
    order = np.argsort(score, kind="mergesort")
    mask = np.zeros((score.size,), dtype=bool)
    mask[order[-count:]] = True
    return mask


def _top_fraction_mean(values: np.ndarray, *, fraction: float) -> float:
    score = np.asarray(values, dtype=np.float64).reshape(-1)
    return float(np.mean(score[_top_mask(score, fraction=fraction)]))


def difficulty_band(gap_z: float) -> str | None:
    value = float(gap_z)
    for name, (lower, upper) in DIFFICULTY_BANDS.items():
        if lower <= value < upper or (name == "clear" and value == upper):
            return name
    return None


def support_band(fraction: float) -> str | None:
    value = float(fraction)
    for name, (lower, upper) in SUPPORT_BANDS.items():
        if lower <= value < upper or (name == "large" and value == upper):
            return name
    return None


def evaluate_task_utility(
    clean_distance: np.ndarray,
    anomaly_distance: np.ndarray,
    core_mask: np.ndarray,
    support_mask: np.ndarray,
    *,
    normal_tail_scale: float,
    policy: TaskUtilityPolicy = TaskUtilityPolicy(),
) -> TaskUtility:
    clean = np.asarray(clean_distance, dtype=np.float64).reshape(-1)
    anomaly = np.asarray(anomaly_distance, dtype=np.float64).reshape(-1)
    core = np.asarray(core_mask, dtype=bool).reshape(-1)
    support = np.asarray(support_mask, dtype=bool).reshape(-1)
    if not (clean.shape == anomaly.shape == core.shape == support.shape):
        raise ValueError("task-utility arrays have different shapes")
    if clean.size == 0 or not np.any(core) or not np.any(support):
        raise ValueError("task utility requires nonempty points, core and support")
    if not np.all(core <= support):
        raise ValueError("strong core must be a subset of changed support")
    scale = max(float(normal_tail_scale), 1.0e-8)
    clean_object = _top_fraction_mean(clean, fraction=float(policy.top_fraction))
    anomaly_object = _top_fraction_mean(anomaly, fraction=float(policy.top_fraction))
    pair_gap = anomaly_object - clean_object
    gap_z = pair_gap / scale
    delta = anomaly - clean
    top = _top_mask(anomaly, fraction=float(policy.top_fraction))
    return TaskUtility(
        clean_object_score=clean_object,
        anomaly_object_score=anomaly_object,
        pair_gap=float(pair_gap),
        gap_z=float(gap_z),
        difficulty_band=difficulty_band(gap_z),
        support_fraction=float(np.mean(support)),
        support_band=support_band(float(np.mean(support))),
        point_auroc=_binary_auc(core, anomaly),
        delta_point_auroc=_binary_auc(core, delta),
        top1_support_precision=float(np.mean(support[top])),
        top1_core_precision=float(np.mean(core[top])),
        core_delta_q50_z=float(np.quantile(delta[core], 0.50) / scale),
        core_delta_q90_z=float(np.quantile(delta[core], 0.90) / scale),
        support_delta_q90_z=float(np.quantile(delta[support], 0.90) / scale),
        all_finite=bool(
            np.all(np.isfinite(clean)) and np.all(np.isfinite(anomaly)) and np.isfinite(gap_z)
        ),
    )


def utility_rejection_reasons(
    utility: TaskUtility,
    *,
    outside_support_bitwise_equal: bool,
    shape_dtype_equal: bool,
    policy: TaskUtilityPolicy = TaskUtilityPolicy(),
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not utility.all_finite:
        reasons.append("nonfinite")
    if not outside_support_bitwise_equal:
        reasons.append("outside_support_changed")
    if not shape_dtype_equal:
        reasons.append("shape_or_dtype_changed")
    if utility.pair_gap <= 0.0:
        reasons.append("nonpositive_pair_gap")
    if utility.difficulty_band is None:
        reasons.append("overlap_or_too_easy")
    if not float(policy.point_auroc_min) <= utility.point_auroc:
        reasons.append("point_auroc_low")
    if utility.point_auroc > float(policy.point_auroc_max):
        reasons.append("point_auroc_too_easy")
    if utility.top1_support_precision < float(policy.top1_support_precision_min):
        reasons.append("top1_support_precision_low")
    if utility.core_delta_q90_z < float(policy.core_delta_q90_z_min):
        reasons.append("core_delta_q90_low")
    if utility.support_band is None:
        reasons.append("support_fraction_outside")
    return tuple(reasons)


class QuotaLedger:
    """Deterministic marginal quota ledger for one class/subtype."""

    def __init__(self, *, source_count: int = 4) -> None:
        if int(source_count) <= 0:
            raise ValueError("source_count must be positive")
        self.source_count = int(source_count)
        self.source_counts: dict[tuple[str, str, int], int] = {}
        self.support_counts: dict[tuple[str, str, str], int] = {}
        self.total_counts: dict[tuple[str, str], int] = {}

    def _source_target(self, split: str, difficulty: str) -> int:
        total = int(SPLIT_DIFFICULTY_QUOTAS[split][difficulty])
        if total % self.source_count:
            raise ValueError("difficulty quota is not divisible by source count")
        return total // self.source_count

    def assign(
        self,
        *,
        difficulty: str,
        support: str,
        source_index: int,
    ) -> str | None:
        if difficulty not in DIFFICULTY_BANDS or support not in SUPPORT_BANDS:
            return None
        if not 0 <= int(source_index) < self.source_count:
            raise IndexError(source_index)
        for split in ("train", "validation"):
            total_key = (split, difficulty)
            source_key = (split, difficulty, int(source_index))
            support_key = (split, difficulty, support)
            if self.total_counts.get(total_key, 0) >= SPLIT_DIFFICULTY_QUOTAS[split][difficulty]:
                continue
            if self.source_counts.get(source_key, 0) >= self._source_target(split, difficulty):
                continue
            if (
                self.support_counts.get(support_key, 0)
                >= SPLIT_SUPPORT_QUOTAS[split][difficulty][support]
            ):
                continue
            self.total_counts[total_key] = self.total_counts.get(total_key, 0) + 1
            self.source_counts[source_key] = self.source_counts.get(source_key, 0) + 1
            self.support_counts[support_key] = self.support_counts.get(support_key, 0) + 1
            return split
        return None

    def complete(self) -> bool:
        for split, difficulty_rows in SPLIT_DIFFICULTY_QUOTAS.items():
            for difficulty, target in difficulty_rows.items():
                if self.total_counts.get((split, difficulty), 0) != int(target):
                    return False
                for source_index in range(self.source_count):
                    if self.source_counts.get(
                        (split, difficulty, source_index), 0
                    ) != self._source_target(split, difficulty):
                        return False
                for support, support_target in SPLIT_SUPPORT_QUOTAS[split][difficulty].items():
                    if self.support_counts.get((split, difficulty, support), 0) != int(
                        support_target
                    ):
                        return False
        return True

    def report(self) -> dict[str, Any]:
        return {
            "complete": self.complete(),
            "total_counts": {
                "/".join(key): value for key, value in sorted(self.total_counts.items())
            },
            "source_counts": {
                "/".join(map(str, key)): value for key, value in sorted(self.source_counts.items())
            },
            "support_counts": {
                "/".join(key): value for key, value in sorted(self.support_counts.items())
            },
        }


__all__ = [
    "DIFFICULTY_BANDS",
    "QuotaLedger",
    "SPLIT_DIFFICULTY_QUOTAS",
    "SPLIT_SUPPORT_QUOTAS",
    "SUPPORT_BANDS",
    "TaskUtility",
    "TaskUtilityPolicy",
    "difficulty_band",
    "evaluate_task_utility",
    "support_band",
    "utility_rejection_reasons",
]
