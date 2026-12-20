"""Load selection for Real3D-AD evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.real3d import selection_schema as selector


def _load_selection(path: Path) -> dict[str, Any]:
    row = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        row.get("format") != selector.FORMAT
        or row.get("status") != "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1"
        or row.get("point_candidate") != selector.EXPECTED_POINT_CANDIDATE
        or row.get("object_candidate") != selector.EXPECTED_OBJECT_CANDIDATE
        or row.get("object_pooling") != selector.EXPECTED_OBJECT_POOLING
        or row.get("point_selection_rule") != selector.POINT_SELECTION_RULE
        or row.get("object_selection_rule") != selector.OBJECT_SELECTION_RULE
        or row.get("selection_rule") != selector.SELECTION_RULE
        or row.get("cluster_result_sha256") != selector.EXPECTED_CLUSTER_RESULT_SHA256
        or row.get("score_amendment_sha256") != selector.EXPECTED_SCORE_AMENDMENT_SHA256
        or row.get("rank_fusion_considered") is not False
    ):
        raise RuntimeError("invalid spatial-v2 score selection")
    return row
