"""Ranking for synthesis."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def _rank_score(score: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    candidate_index = np.flatnonzero(np.asarray(candidate, dtype=bool))
    rank = rankdata(np.asarray(score)[candidate_index], method="average")
    rank = (rank - 1.0) / max(candidate_index.size - 1, 1)
    result = np.zeros_like(score, dtype=np.float64)
    result[candidate_index] = rank
    return result
