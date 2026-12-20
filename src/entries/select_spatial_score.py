#!/usr/bin/env python3
"""Freeze the deployable raw score selected by the Real3D cluster panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

FORMAT = "real3d12_ecrmf_lco_spatial_tail_v2_score_selection_v1"
CLUSTER_FORMAT = "real3d12_ecrmf_lco_spatial_conditional_tail_v2_cluster_upper_bound_v1"
EXPECTED_CLUSTER_RESULT_SHA256 = "faaf455e84a3e62f3aa45b1f328c35c58baffe842513176092b71b5e0ba3ba7f"
EXPECTED_CLUSTER_PROTOCOL_SHA256 = (
    "d991ca1e4144bc34be50fbfacf7f0163eb7e6cdbf9849045838bc14e721050de"
)
EXPECTED_TRAINING_PROTOCOL_SHA256 = (
    "a656f5af0d6aee5b88f5eebcbebdd8d5711950e106861a2a2844d77f857cfb9a"
)
EXPECTED_SCORE_AMENDMENT_SHA256 = "d60314d0ab59601a1972cb92ebf1f611fa76bf63f7884db8d6fc1d43741257f8"
EXPECTED_POINT_CANDIDATE = "k16_twohop_mean_z"
EXPECTED_OBJECT_CANDIDATE = "k8_q0p75_z"
EXPECTED_OBJECT_POOLING = "top0p1pct_median"
POINT_SELECTION_RULE = "raw_global_point_max_macro_auroc_then_ap_then_lexical_candidate"
OBJECT_SELECTION_RULE = "raw_global_object_max_macro_auroc_then_ap_then_lexical_candidate_pooling"
SELECTION_RULE = f"{POINT_SELECTION_RULE};{OBJECT_SELECTION_RULE}"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-result", type=Path, required=True)
    parser.add_argument("--cluster-protocol", type=Path, required=True)
    parser.add_argument("--training-protocol", type=Path, required=True)
    parser.add_argument("--score-amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def select(cluster: Mapping[str, Any]) -> dict[str, Any]:
    if cluster.get("format") != CLUSTER_FORMAT or not str(cluster.get("status", "")).startswith(
        "COMPLETE / TEST-DRIVEN"
    ):
        raise RuntimeError("spatial-tail cluster result is incomplete")
    macro = cluster.get("macro")
    if not isinstance(macro, Mapping):
        raise RuntimeError("spatial-tail cluster macro result is missing")
    point = macro.get("point")
    object_rows = macro.get("object")
    if not isinstance(point, Mapping) or not point:
        raise RuntimeError("raw global point panel is missing")
    if not isinstance(object_rows, Mapping) or not object_rows:
        raise RuntimeError("raw global object panel is missing")
    point_candidates: list[tuple[float, float, str]] = []
    for candidate, metrics in point.items():
        if not isinstance(metrics, Mapping):
            continue
        point_candidates.append((float(metrics["auroc"]), float(metrics["ap"]), str(candidate)))
    if not point_candidates:
        raise RuntimeError("no raw global point candidate is available")
    selected_point = sorted(
        point_candidates,
        key=lambda row: (-row[0], -row[1], row[2]),
    )[0]
    candidates: list[tuple[float, float, str, str]] = []
    for candidate, pools in object_rows.items():
        if not isinstance(pools, Mapping):
            continue
        for pooling, metrics in pools.items():
            if not isinstance(metrics, Mapping):
                continue
            auroc = float(metrics["auroc"])
            ap = float(metrics["ap"])
            candidates.append((auroc, ap, str(candidate), str(pooling)))
    if not candidates:
        raise RuntimeError("no raw global object candidate is available")
    selected = sorted(
        candidates,
        key=lambda row: (-row[0], -row[1], row[2], row[3]),
    )[0]
    return {
        "point_candidate": selected_point[2],
        "point_metrics": {
            "auroc": selected_point[0],
            "ap": selected_point[1],
        },
        "object_candidate": selected[2],
        "object_pooling": selected[3],
        "object_metrics": {"auroc": selected[0], "ap": selected[1]},
        "point_selection_rule": POINT_SELECTION_RULE,
        "object_selection_rule": OBJECT_SELECTION_RULE,
        "selection_rule": SELECTION_RULE,
        "rank_fusion_considered": False,
        "class_specific_rule_considered": False,
    }


def run(args: argparse.Namespace) -> Path:
    frozen = {
        Path(args.cluster_result): EXPECTED_CLUSTER_RESULT_SHA256,
        Path(args.cluster_protocol): EXPECTED_CLUSTER_PROTOCOL_SHA256,
        Path(args.training_protocol): EXPECTED_TRAINING_PROTOCOL_SHA256,
        Path(args.score_amendment): EXPECTED_SCORE_AMENDMENT_SHA256,
    }
    for path, expected in frozen.items():
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"spatial-v2 score-selection SHA drift: {path}")
    cluster = json.loads(args.cluster_result.read_text(encoding="utf-8"))
    selected = select(cluster)
    if (
        selected["point_candidate"] != EXPECTED_POINT_CANDIDATE
        or selected["object_candidate"] != EXPECTED_OBJECT_CANDIDATE
        or selected["object_pooling"] != EXPECTED_OBJECT_POOLING
    ):
        raise RuntimeError("spatial-v2 selected score disagrees with frozen amendment")
    payload = {
        "format": FORMAT,
        "status": "COMPLETE / FROZEN BEFORE SPATIAL-v2 UPDATE 1",
        "cluster_result": str(args.cluster_result.resolve()),
        "cluster_result_sha256": _sha256(args.cluster_result),
        "cluster_protocol": str(args.cluster_protocol.resolve()),
        "cluster_protocol_sha256": _sha256(args.cluster_protocol),
        "training_protocol": str(args.training_protocol.resolve()),
        "training_protocol_sha256": _sha256(args.training_protocol),
        "score_amendment": str(args.score_amendment.resolve()),
        "score_amendment_sha256": _sha256(args.score_amendment),
        **selected,
        "test_driven": True,
        "confirmatory_claim_allowed": False,
    }
    _write_json(args.output, payload)
    print(args.output, flush=True)
    return args.output


def main(argv: Sequence[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
