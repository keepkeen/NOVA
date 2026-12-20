from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score).astype(np.float64)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def summarize_scores(
    point_labels: np.ndarray,
    point_scores: np.ndarray,
    object_labels: np.ndarray,
    object_scores: np.ndarray,
) -> Dict[str, float]:
    return {
        "point_auroc": safe_auc(point_labels, point_scores),
        "point_ap": safe_ap(point_labels, point_scores),
        "object_auroc": safe_auc(object_labels, object_scores),
        "object_ap": safe_ap(object_labels, object_scores),
    }
