#!/usr/bin/env python3
from __future__ import annotations

"""Cache Stage 8I support/spatial-frequency descriptors for one class.

The detector, normal references, point order, labels, and exact Phase3 pairs
are all frozen by the Stage 8 feature cache. This script only reconstructs the
corresponding point coordinates, builds a 16-NN graph, and measures the spatial
distribution of the already-frozen normal-anchor response field.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries import analyze_stage8f_response_space_coverage as stage8f  # noqa: E402
from entries import cache_stage8_existing_synthetic_features as stage8  # noqa: E402


EPS = 1.0e-8


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--fps-cache-root", type=Path)
    parser.add_argument("--knn", type=int, default=16)
    parser.add_argument("--active-threshold", type=float, default=0.10)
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
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _source_id(case_id: str) -> str:
    token = str(case_id)
    if "__seed" not in token:
        raise ValueError(f"cannot parse source prototype from {token!r}")
    return token.split("__seed", 1)[0]


def _synthetic_family(op_type: str) -> str:
    value = str(op_type).strip().lower()
    if value in {"bulge", "outward", "protrusion"}:
        return "outward"
    if value in {"dent", "sink", "concavity", "inward"}:
        return "inward"
    return "other"


def _official_family(defect_type: str) -> str:
    value = str(defect_type).strip().lower()
    if value == "bulge":
        return "outward"
    if value in {"sink", "sinks", "concavity"}:
        return "inward"
    if value in {"good", "normal"}:
        return "normal"
    return "other"


def _extend_upstream_namespace(upstream_code_root: Path) -> None:
    code_root = Path(upstream_code_root).expanduser().resolve()
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    import entries

    upstream_entries = str(code_root / "entries")
    if upstream_entries not in entries.__path__:
        entries.__path__.insert(0, upstream_entries)


def _coordinate_maps(
    payload: Mapping[str, Any], args: argparse.Namespace
) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, np.ndarray]]:
    helper_args = SimpleNamespace(
        dataset=str(payload["dataset"]),
        class_name=str(payload["class_name"]),
        official_root=args.official_root,
        data_root=args.data_root,
        fps_cache_root=args.fps_cache_root,
        synthetic_panel_root=args.synthetic_panel_root,
    )
    config = SimpleNamespace(point_count=int(payload["feature_config"]["point_count"]))
    official_points = {
        str(item["stem"]): np.asarray(item["points"], dtype=np.float32)
        for item in stage8._official_objects(helper_args, config)
    }
    synthetic_points = {
        (str(item["case_id"]), str(item["role"])): np.asarray(item["points"], dtype=np.float32)
        for item in stage8._synthetic_objects(helper_args)
    }
    return synthetic_points, official_points


def _knn(points: np.ndarray, k: int) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected [N,3] points, got {xyz.shape}")
    k_eff = max(1, min(int(k), xyz.shape[0] - 1))
    # Class-level jobs are parallelized externally. Keep each tree query
    # single-threaded so eight simultaneous classes do not oversubscribe CPUs.
    _, indices = cKDTree(xyz).query(xyz, k=k_eff + 1, workers=1)
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim == 1:
        indices = indices[:, None]
    return indices[:, 1 : k_eff + 1]


def _rings(core: np.ndarray, neighbours: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.asarray(core, dtype=bool).reshape(-1)
    n, k = neighbours.shape
    u = np.repeat(np.arange(n, dtype=np.int64), k)
    v = neighbours.reshape(-1)
    ring1 = np.zeros(n, dtype=bool)
    ring1[v[mask[u] & ~mask[v]]] = True
    ring1[u[~mask[u] & mask[v]]] = True
    ring1 &= ~mask
    occupied = mask | ring1
    ring2 = np.zeros(n, dtype=bool)
    ring2[v[ring1[u] & ~occupied[v]]] = True
    ring2[u[~occupied[u] & ring1[v]]] = True
    ring2 &= ~occupied
    boundary = (mask & np.any(~mask[neighbours], axis=1)) | ring1
    return ring1, ring2, boundary


def _largest_active_component(active: np.ndarray, neighbours: np.ndarray) -> float:
    flag = np.asarray(active, dtype=bool).reshape(-1)
    count = int(flag.sum())
    if count <= 0:
        return 0.0
    parent = np.arange(flag.size, dtype=np.int64)
    size = np.ones(flag.size, dtype=np.int64)

    def find(value: int) -> int:
        root = value
        while parent[root] != root:
            root = int(parent[root])
        while parent[value] != value:
            nxt = int(parent[value])
            parent[value] = root
            value = nxt
        return root

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a == b:
            return
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    for left in np.flatnonzero(flag):
        for right in neighbours[left]:
            if flag[right]:
                union(int(left), int(right))
    roots = np.asarray([find(int(index)) for index in np.flatnonzero(flag)])
    largest = int(np.unique(roots, return_counts=True)[1].max())
    return float(largest / max(count, 1))


def _normalize_response(response: np.ndarray, core: np.ndarray) -> tuple[np.ndarray | None, float]:
    values = np.maximum(np.asarray(response, dtype=np.float32).reshape(-1), 0.0)
    mask = np.asarray(core, dtype=bool).reshape(-1)
    if not np.any(mask):
        return None, 0.0
    q90 = float(np.quantile(values[mask], 0.90))
    if not math.isfinite(q90) or q90 <= EPS:
        return None, q90
    return np.clip(values / q90, 0.0, 5.0).astype(np.float32), q90


def _descriptors(
    response: np.ndarray,
    core: np.ndarray,
    points: np.ndarray,
    *,
    k: int,
    active_threshold: float,
) -> dict[str, float]:
    values = np.asarray(response, dtype=np.float32).reshape(-1)
    mask = np.asarray(core, dtype=bool).reshape(-1)
    neighbours = _knn(points, k)
    ring1, ring2, boundary = _rings(mask, neighbours)
    active = values > float(active_threshold)
    core_count = max(int(mask.sum()), 1)
    total_mass = max(float(values.sum()), EPS)
    core_mean = max(float(values[mask].mean()), EPS)
    averaged = values[neighbours].mean(axis=1)
    averaged2 = averaged[neighbours].mean(axis=1)
    energy = max(float(np.square(values).sum()), EPS)
    return {
        "active_fraction": float(active.mean()),
        "outside_core_active_ratio": float(np.sum(active & ~mask) / core_count),
        "core_response_mass_fraction": float(values[mask].sum() / total_mass),
        "ring1_core_mean_ratio": float(values[ring1].mean() / core_mean) if np.any(ring1) else 0.0,
        "ring2_core_mean_ratio": float(values[ring2].mean() / core_mean) if np.any(ring2) else 0.0,
        "largest_active_component": _largest_active_component(active, neighbours),
        "one_step_lowpass_retention": float(np.square(averaged).sum() / energy),
        "two_step_lowpass_retention": float(np.square(averaged2).sum() / energy),
        "high_frequency_ratio": float(np.square(values - averaged).sum() / energy),
        "boundary_gradient": float(np.abs(values[boundary] - averaged[boundary]).mean())
        if np.any(boundary)
        else 0.0,
        "core_fraction": float(mask.mean()),
        "ring1_fraction": float(ring1.mean()),
        "ring2_fraction": float(ring2.mean()),
    }


def _scaled_base_scores(
    features: torch.Tensor, scale: torch.Tensor, allowed: Sequence[int]
) -> torch.Tensor:
    selected = features[list(allowed)].float()
    normalized = torch.clamp(selected / scale[None, None, :], 0.0, 40.0)
    return normalized.mean(dim=-1)


def _synthetic_rows(
    payload: Mapping[str, Any],
    coordinate_map: Mapping[tuple[str, str], np.ndarray],
    *,
    scale: torch.Tensor,
    k: int,
    active_threshold: float,
) -> tuple[list[dict[str, Any]], int]:
    cohort = payload["synthetic"]
    rows = cohort["rows"]
    features = cohort["feature_stacks"]
    labels = cohort["labels"].to(torch.uint8)
    displacement = cohort["displacement"].float()
    reference_ids = [str(row["target"]) for row in payload["calibration_rows"]]
    by_case: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(rows):
        by_case[str(row["case_id"])][str(row["role"])] = index
    output: list[dict[str, Any]] = []
    excluded = 0
    for case_id, roles in sorted(by_case.items()):
        if "anomaly" not in roles or "clean" not in roles:
            continue
        anomaly_index, clean_index = roles["anomaly"], roles["clean"]
        source_index = reference_ids.index(_source_id(case_id))
        allowed = [index for index in range(len(reference_ids)) if index != source_index]
        clean_score = _scaled_base_scores(features[clean_index], scale, allowed)
        anomaly_score = _scaled_base_scores(features[anomaly_index], scale, allowed)
        reference = torch.argmin(clean_score, dim=0)
        point = torch.arange(clean_score.shape[1])
        response = torch.relu(
            anomaly_score[reference, point] - clean_score[reference, point]
        ).numpy()
        core = labels[anomaly_index].numpy() > 0
        normalized, q90 = _normalize_response(response, core)
        geometry, geometry_q90 = _normalize_response(displacement[anomaly_index].numpy(), core)
        if normalized is None or geometry is None:
            excluded += 1
            continue
        metadata = rows[anomaly_index]
        points = coordinate_map[(case_id, "clean")]
        output.append(
            {
                "domain": "synthetic",
                "dataset": str(payload["dataset"]),
                "class_name": str(payload["class_name"]),
                "case_id": case_id,
                "family": _synthetic_family(str(metadata.get("op_type", ""))),
                "defect_type": str(metadata.get("defect_type", metadata.get("op_type", "unknown"))),
                "response_q90_core": q90,
                "geometry_q90_core": geometry_q90,
                "response": _descriptors(
                    normalized, core, points, k=k, active_threshold=active_threshold
                ),
                "geometry": _descriptors(
                    geometry, core, points, k=k, active_threshold=active_threshold
                ),
            }
        )
    return output, excluded


def _official_rows(
    payload: Mapping[str, Any],
    coordinate_map: Mapping[str, np.ndarray],
    *,
    scale: torch.Tensor,
    k: int,
    active_threshold: float,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    cohort = payload["official"]
    features = cohort["feature_stacks"]
    labels = cohort["labels"].to(torch.uint8)
    rows = cohort["rows"]
    allowed = list(range(features.shape[1]))
    output: list[dict[str, Any]] = []
    excluded = 0
    out_of_family: dict[str, int] = defaultdict(int)
    for index, metadata in enumerate(rows):
        if int(metadata.get("object_label", 0)) <= 0:
            continue
        family = _official_family(str(metadata.get("defect_type", "unknown")))
        if family not in {"outward", "inward"}:
            out_of_family[str(metadata.get("defect_type", "unknown"))] += 1
            continue
        core = labels[index].numpy() > 0
        if not np.any(core) or not np.any(~core):
            excluded += 1
            continue
        score = _scaled_base_scores(features[index], scale, allowed).min(dim=0).values.numpy()
        response = np.maximum(score - float(np.median(score[~core])), 0.0)
        normalized, q90 = _normalize_response(response, core)
        if normalized is None:
            excluded += 1
            continue
        stem = str(metadata["stem"])
        output.append(
            {
                "domain": "official",
                "dataset": str(payload["dataset"]),
                "class_name": str(payload["class_name"]),
                "stem": stem,
                "family": family,
                "defect_type": str(metadata.get("defect_type", "unknown")),
                "response_q90_core": q90,
                "response": _descriptors(
                    normalized,
                    core,
                    coordinate_map[stem],
                    k=k,
                    active_threshold=active_threshold,
                ),
            }
        )
    return output, excluded, dict(out_of_family)


def run(args: argparse.Namespace) -> Path:
    _extend_upstream_namespace(args.upstream_code_root)
    payload = torch.load(Path(args.cache_path), map_location="cpu", weights_only=False)
    if "feature_stacks" not in payload["synthetic"] or "feature_stacks" not in payload["official"]:
        raise RuntimeError("Stage 8I requires Stage 8 caches with --save-feature-stack")
    synthetic_points, official_points = _coordinate_maps(payload, args)
    cached_synthetic = {
        (str(row["case_id"]), str(row["role"])) for row in payload["synthetic"]["rows"]
    }
    cached_official = {str(row["stem"]) for row in payload["official"]["rows"]}
    if cached_synthetic != set(synthetic_points):
        raise RuntimeError("synthetic coordinate rows do not match Stage 8 cache")
    if cached_official != set(official_points):
        raise RuntimeError("official coordinate rows do not match Stage 8 cache")
    scale = stage8f._class_scale(payload)
    synthetic, synthetic_excluded = _synthetic_rows(
        payload,
        synthetic_points,
        scale=scale,
        k=int(args.knn),
        active_threshold=float(args.active_threshold),
    )
    official, official_excluded, out_of_family = _official_rows(
        payload,
        official_points,
        scale=scale,
        k=int(args.knn),
        active_threshold=float(args.active_threshold),
    )
    result = {
        "format": "stage8i_support_frequency_class_rows_v1",
        "dataset": str(payload["dataset"]),
        "class_name": str(payload["class_name"]),
        "cache_path": str(Path(args.cache_path).resolve()),
        "knn": int(args.knn),
        "active_threshold": float(args.active_threshold),
        "coordinate_contract": {
            "synthetic_objects": int(len(synthetic_points)),
            "official_objects": int(len(official_points)),
            "point_count": int(payload["feature_config"]["point_count"]),
            "exact_row_match": True,
        },
        "channel_scale": scale.numpy(),
        "synthetic": synthetic,
        "official": official,
        "excluded_zero_core_q90": {
            "synthetic": int(synthetic_excluded),
            "official": int(official_excluded),
        },
        "official_out_of_family_counts": out_of_family,
        "official_labels_used_for_training_or_selection": False,
        "detector_trained": False,
        "new_anomaly_generated": False,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_sanitize(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv: Sequence[str] | None = None) -> None:
    print(run(_parse_args(argv)))


if __name__ == "__main__":
    main()
