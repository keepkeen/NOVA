#!/usr/bin/env python3
"""Audit whether normal residuals identify repeatable irregular support masks."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart import build_surface_graph  # noqa: E402
from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    fixed_residual_shape_decomposition,
)
from entries.build_real3d12_normal_residual_bank import _load_carriers  # noqa: E402

PROFILE_NAMES = (
    "full_residual_raw",
    "residual_tail_raw",
    "full_residual_emitted",
    "residual_tail_emitted",
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty collection")
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p90": float(np.quantile(array, 0.90)),
    }


def _top_fraction_mask(score: np.ndarray, candidate: np.ndarray, fraction: float) -> np.ndarray:
    candidate_index = np.flatnonzero(np.asarray(candidate, dtype=bool))
    if candidate_index.size == 0:
        raise ValueError("candidate mask is empty")
    active = max(1, int(round(float(fraction) * candidate_index.size)))
    active = min(active, int(candidate_index.size))
    order = np.lexsort((candidate_index, -np.asarray(score)[candidate_index]))
    mask = np.zeros_like(candidate, dtype=bool)
    mask[candidate_index[order[:active]]] = True
    return mask


def _rank_score(score: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    candidate_index = np.flatnonzero(np.asarray(candidate, dtype=bool))
    rank = rankdata(np.asarray(score)[candidate_index], method="average")
    rank = (rank - 1.0) / max(candidate_index.size - 1, 1)
    result = np.zeros_like(score, dtype=np.float64)
    result[candidate_index] = rank
    return result


def _jaccard(left: np.ndarray, right: np.ndarray) -> float:
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(left & right) / union)


def _soft_iou(left: np.ndarray, right: np.ndarray, candidate: np.ndarray) -> float:
    selected = np.asarray(candidate, dtype=bool)
    numerator = float(np.minimum(left[selected], right[selected]).sum())
    denominator = float(np.maximum(left[selected], right[selected]).sum())
    return numerator / max(denominator, 1.0e-12)


def _correlation(left: np.ndarray, right: np.ndarray, candidate: np.ndarray) -> float:
    selected = np.asarray(candidate, dtype=bool)
    left_value = np.asarray(left, dtype=np.float64)[selected]
    right_value = np.asarray(right, dtype=np.float64)[selected]
    left_value -= np.mean(left_value)
    right_value -= np.mean(right_value)
    denominator = float(np.sqrt(np.square(left_value).sum() * np.square(right_value).sum()))
    return float(np.sum(left_value * right_value) / max(denominator, 1.0e-12))


def _dice(left: np.ndarray, right: np.ndarray) -> float:
    size = int(np.count_nonzero(left) + np.count_nonzero(right))
    if size == 0:
        return 1.0
    return float(2 * np.count_nonzero(left & right) / size)


def _knn_edges(relative: np.ndarray, candidate: np.ndarray, neighbours: int) -> np.ndarray:
    candidate_index = np.flatnonzero(np.asarray(candidate, dtype=bool))
    count = int(candidate_index.size)
    query_neighbours = min(int(neighbours) + 1, count)
    local_index = cKDTree(relative[candidate_index]).query(
        relative[candidate_index], k=query_neighbours
    )[1]
    if local_index.ndim == 1:
        local_index = local_index[:, None]
    source = np.repeat(np.arange(count), local_index.shape[1] - 1)
    target = local_index[:, 1:].reshape(-1)
    low = np.minimum(source, target)
    high = np.maximum(source, target)
    edges = np.unique(np.stack([low, high], axis=1), axis=0)
    keep = edges[:, 0] != edges[:, 1]
    return candidate_index[edges[keep]]


def _authoritative_edges(
    graph: object, support_indices: np.ndarray, candidate: np.ndarray
) -> np.ndarray:
    support = np.asarray(support_indices, dtype=np.int64)
    subgraph = graph[support][:, support].tocoo()
    edge_candidate = np.asarray(candidate, dtype=bool)
    keep = (
        (subgraph.row < subgraph.col) & edge_candidate[subgraph.row] & edge_candidate[subgraph.col]
    )
    edges = np.stack([subgraph.row[keep], subgraph.col[keep]], axis=1)
    return np.ascontiguousarray(edges, dtype=np.int64)


def _component_sizes(mask: np.ndarray, edges: np.ndarray) -> list[int]:
    active = np.flatnonzero(mask)
    if active.size == 0:
        return []
    parent = {int(index): int(index) for index in active.tolist()}

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = parent[root]
        while parent[index] != index:
            next_index = parent[index]
            parent[index] = root
            index = next_index
        return root

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parent[second_root] = first_root

    for first, second in np.asarray(edges, dtype=np.int64).tolist():
        if bool(mask[first]) and bool(mask[second]):
            union(int(first), int(second))
    sizes: dict[int, int] = {}
    for index in active.tolist():
        root = find(int(index))
        sizes[root] = sizes.get(root, 0) + 1
    return sorted(sizes.values(), reverse=True)


def _mask_morphology(mask: np.ndarray, relative: np.ndarray, edges: np.ndarray) -> dict[str, float]:
    active = np.flatnonzero(mask)
    sizes = _component_sizes(mask, edges)
    points = np.asarray(relative[active], dtype=np.float64)
    centered = points - np.mean(points, axis=0, keepdims=True)
    covariance = centered.T @ centered / max(int(points.shape[0]) - 1, 1)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1].clip(min=0.0)
    first_eigenvalue, second_eigenvalue, third_eigenvalue = eigenvalues.tolist()
    epsilon = 1.0e-12
    boundary = np.logical_xor(mask[edges[:, 0]], mask[edges[:, 1]])
    incident = mask[edges[:, 0]] | mask[edges[:, 1]]
    local_lookup = {int(index): row for row, index in enumerate(active.tolist())}
    adjacency = np.zeros((active.size, active.size), dtype=np.float64)
    for first_index, second_index in np.asarray(edges, dtype=np.int64).tolist():
        if bool(mask[first_index]) and bool(mask[second_index]):
            first_local = local_lookup[int(first_index)]
            second_local = local_lookup[int(second_index)]
            adjacency[first_local, second_local] = 1.0
            adjacency[second_local, first_local] = 1.0
    degree = np.sum(adjacency, axis=1)
    inverse_sqrt = np.zeros_like(degree)
    nonzero = degree > 0.0
    inverse_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    laplacian = np.diag(nonzero.astype(np.float64)) - (
        inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
    )
    spectrum = np.linalg.eigvalsh(laplacian).clip(min=0.0)
    spectral_mass = float(np.sum(spectrum))
    probability = spectrum / max(spectral_mass, epsilon)
    positive = probability > 0.0
    spectral_entropy = float(
        -np.sum(probability[positive] * np.log(probability[positive]))
        / max(np.log(max(int(active.size), 2)), epsilon)
    )
    return {
        "component_count": float(len(sizes)),
        "connected": float(len(sizes) == 1),
        "largest_component_fraction": float(sizes[0] / max(int(active.size), 1)),
        "elongation": float(np.sqrt(first_eigenvalue / max(second_eigenvalue, epsilon))),
        "linearity": float((first_eigenvalue - second_eigenvalue) / max(first_eigenvalue, epsilon)),
        "anisotropy": float((first_eigenvalue - third_eigenvalue) / max(first_eigenvalue, epsilon)),
        "graph_boundary_ratio": float(
            np.count_nonzero(boundary) / max(np.count_nonzero(incident), 1)
        ),
        "graph_spectral_entropy": spectral_entropy,
    }


def _signed_agreement(
    left_value: np.ndarray,
    right_value: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
) -> float:
    common = left_mask & right_mask
    if not np.any(common):
        return 0.0
    return float(np.mean(np.sign(left_value[common]) == np.sign(right_value[common])))


def _empty_rows() -> dict[str, list[float]]:
    return {
        "same_context_jaccard": [],
        "same_context_dice": [],
        "same_context_sign_agreement": [],
        "leave_one_target_jaccard": [],
        "leave_one_target_dice": [],
        "leave_one_target_soft_rank_correlation": [],
        "leave_one_target_soft_iou": [],
        "random_jaccard": [],
        "center_template_jaccard": [],
        "same_context_minus_random_jaccard": [],
        "leave_one_target_minus_random_jaccard": [],
        "leave_one_target_minus_center_template_jaccard": [],
        "component_count": [],
        "connected": [],
        "largest_component_fraction": [],
        "elongation": [],
        "linearity": [],
        "anisotropy": [],
        "graph_boundary_ratio": [],
        "graph_spectral_entropy": [],
        "component_count_pair_difference": [],
        "largest_component_pair_difference": [],
        "elongation_pair_log_ratio": [],
        "linearity_pair_difference": [],
        "anisotropy_pair_difference": [],
        "graph_spectral_entropy_pair_difference": [],
    }


def _context_metrics(
    fields: np.ndarray,
    relative: np.ndarray,
    candidate: np.ndarray,
    *,
    fraction: float,
    neighbours: int,
    random_repeats: int,
    rng: np.random.Generator,
    edges: np.ndarray | None = None,
) -> dict[str, list[float]]:
    if fields.shape[0] != 3:
        raise ValueError("same-context audit requires exactly three target fields")
    rows = _empty_rows()
    score = np.abs(fields)
    masks = [_top_fraction_mask(value, candidate, fraction) for value in score]
    rank_scores = [_rank_score(value, candidate) for value in score]
    if edges is None:
        edges = _knn_edges(relative, candidate, neighbours)
    morphology = [_mask_morphology(mask, relative, edges) for mask in masks]
    candidate_index = np.flatnonzero(candidate)
    active_count = int(np.count_nonzero(masks[0]))
    center_template = _top_fraction_mask(-np.linalg.norm(relative, axis=1), candidate, fraction)

    random_values = []
    for _ in range(int(random_repeats)):
        first = np.zeros_like(candidate, dtype=bool)
        second = np.zeros_like(candidate, dtype=bool)
        first[rng.choice(candidate_index, size=active_count, replace=False)] = True
        second[rng.choice(candidate_index, size=active_count, replace=False)] = True
        random_values.append(_jaccard(first, second))
    random_mean = float(np.mean(random_values))
    rows["random_jaccard"].extend(random_values)

    for first, second in combinations(range(3), 2):
        pair_jaccard = _jaccard(masks[first], masks[second])
        rows["same_context_jaccard"].append(pair_jaccard)
        rows["same_context_dice"].append(_dice(masks[first], masks[second]))
        rows["same_context_sign_agreement"].append(
            _signed_agreement(fields[first], fields[second], masks[first], masks[second])
        )
        rows["same_context_minus_random_jaccard"].append(pair_jaccard - random_mean)
        rows["component_count_pair_difference"].append(
            abs(morphology[first]["component_count"] - morphology[second]["component_count"])
        )
        rows["largest_component_pair_difference"].append(
            abs(
                morphology[first]["largest_component_fraction"]
                - morphology[second]["largest_component_fraction"]
            )
        )
        rows["elongation_pair_log_ratio"].append(
            abs(
                float(
                    np.log(
                        max(morphology[first]["elongation"], 1.0e-12)
                        / max(morphology[second]["elongation"], 1.0e-12)
                    )
                )
            )
        )
        rows["linearity_pair_difference"].append(
            abs(morphology[first]["linearity"] - morphology[second]["linearity"])
        )
        rows["anisotropy_pair_difference"].append(
            abs(morphology[first]["anisotropy"] - morphology[second]["anisotropy"])
        )
        rows["graph_spectral_entropy_pair_difference"].append(
            abs(
                morphology[first]["graph_spectral_entropy"]
                - morphology[second]["graph_spectral_entropy"]
            )
        )

    for target in range(3):
        other = [index for index in range(3) if index != target]
        predicted_score = 0.5 * (rank_scores[other[0]] + rank_scores[other[1]])
        predicted = _top_fraction_mask(predicted_score, candidate, fraction)
        prediction_jaccard = _jaccard(predicted, masks[target])
        rows["leave_one_target_jaccard"].append(prediction_jaccard)
        rows["leave_one_target_dice"].append(_dice(predicted, masks[target]))
        rows["leave_one_target_soft_rank_correlation"].append(
            _correlation(predicted_score, rank_scores[target], candidate)
        )
        rows["leave_one_target_soft_iou"].append(
            _soft_iou(predicted_score, rank_scores[target], candidate)
        )
        rows["leave_one_target_minus_random_jaccard"].append(prediction_jaccard - random_mean)
        template_jaccard = _jaccard(center_template, masks[target])
        rows["center_template_jaccard"].append(template_jaccard)
        rows["leave_one_target_minus_center_template_jaccard"].append(
            prediction_jaccard - template_jaccard
        )
        for name, value in morphology[target].items():
            rows[name].append(value)
    return rows


def _merge_rows(destination: dict[str, list[float]], source: dict[str, list[float]]) -> None:
    for name, values in source.items():
        destination[name].extend(values)


@torch.inference_mode()
def _class_audit(
    bank_root: Path,
    pool_root: Path,
    class_name: str,
    *,
    fractions: tuple[float, ...],
    interior_window_minimum: float,
    fixed_dimension: int,
    ridge: float,
    graph_neighbours: int,
    random_repeats: int,
    minimum_common_points: int,
    seed: int,
) -> tuple[dict[str, object], dict[str, dict[str, list[float]]]]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    relative_tensor = torch.from_numpy(events["relative_xyz_event"]).to(torch.float32)
    window_tensor = torch.from_numpy(events["window"]).to(torch.float32)
    target_tensor = torch.from_numpy(events["signed_normal_residual"]).to(torch.float32)
    valid_tensor = torch.from_numpy(events["valid_correspondence"]).to(torch.bool)
    decomposition = fixed_residual_shape_decomposition(
        relative_tensor,
        window_tensor * valid_tensor.to(window_tensor.dtype),
        target_tensor,
        ridge=float(ridge),
        dimension=int(fixed_dimension),
    )
    full_residual = target_tensor.cpu().numpy()
    residual_tail = decomposition["residual"].cpu().numpy()
    emitted_window = events["window"]
    fields = {
        "full_residual_raw": full_residual,
        "residual_tail_raw": residual_tail,
        "full_residual_emitted": emitted_window * full_residual,
        "residual_tail_emitted": emitted_window * residual_tail,
    }
    _, carriers = _load_carriers(pool_root, class_name)
    surface_graphs = [
        build_surface_graph(points, neighbours=int(graph_neighbours))[0] for points in carriers
    ]
    raw_rows = {
        profile: {f"{fraction:.4f}": _empty_rows() for fraction in fractions} for profile in fields
    }
    contexts = np.unique(events["context_id"])
    rng = np.random.default_rng(int(seed))
    candidate_counts = []
    analyzed_contexts = 0
    excluded_contexts = 0
    for context_id in contexts.tolist():
        index = np.flatnonzero(events["context_id"] == int(context_id))
        if len(index) != 3 or len(np.unique(events["target_index"][index])) != 3:
            raise RuntimeError(f"{class_name} context {context_id}: expected 3 targets")
        if not np.all(events["support_indices"][index] == events["support_indices"][index[0]]):
            raise RuntimeError(f"{class_name} context {context_id}: support indices differ")
        if not np.allclose(
            events["relative_xyz_event"][index],
            events["relative_xyz_event"][index[0]],
            atol=1.0e-7,
            rtol=0.0,
        ):
            raise RuntimeError(f"{class_name} context {context_id}: geometry differs")
        if not np.allclose(
            events["window"][index], events["window"][index[0]], atol=1.0e-7, rtol=0.0
        ):
            raise RuntimeError(f"{class_name} context {context_id}: windows differ")
        candidate = np.all(events["valid_correspondence"][index], axis=0) & (
            events["window"][index[0]] >= float(interior_window_minimum)
        )
        candidate_counts.append(float(np.count_nonzero(candidate)))
        if np.count_nonzero(candidate) < int(minimum_common_points):
            excluded_contexts += 1
            continue
        analyzed_contexts += 1
        relative = events["relative_xyz_event"][index[0]]
        source_index = int(events["source_index"][index[0]])
        edges = _authoritative_edges(
            surface_graphs[source_index],
            events["support_indices"][index[0]],
            candidate,
        )
        if len(edges) == 0:
            raise RuntimeError(f"{class_name} context {context_id}: empty surface graph")
        for profile, profile_fields in fields.items():
            for fraction in fractions:
                rows = _context_metrics(
                    profile_fields[index],
                    relative,
                    candidate,
                    fraction=float(fraction),
                    neighbours=int(graph_neighbours),
                    random_repeats=int(random_repeats),
                    rng=rng,
                    edges=edges,
                )
                _merge_rows(raw_rows[profile][f"{fraction:.4f}"], rows)
    result = {
        "class_name": class_name,
        "contexts": int(len(contexts)),
        "analyzed_contexts": int(analyzed_contexts),
        "excluded_contexts": int(excluded_contexts),
        "events": int(len(events["context_id"])),
        "common_candidate_points": _summary(candidate_counts),
        "profiles": {
            profile: {
                fraction: {name: _summary(values) for name, values in rows.items()}
                for fraction, rows in fraction_rows.items()
            }
            for profile, fraction_rows in raw_rows.items()
        },
    }
    return result, raw_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--fractions", nargs="+", type=float, default=(0.10, 0.20, 0.30))
    parser.add_argument("--interior-window-minimum", type=float, default=0.25)
    parser.add_argument("--fixed-dimension", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--random-repeats", type=int, default=32)
    parser.add_argument("--minimum-common-points", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260819)
    args = parser.parse_args()
    fractions = tuple(float(value) for value in args.fractions)
    if any(not 0.0 < value < 1.0 for value in fractions):
        parser.error("fractions must lie strictly between zero and one")
    manifest = json.loads((args.bank_root / "manifest.json").read_text(encoding="utf-8"))
    available_classes = [str(value) for value in manifest["classes"]]
    classes = available_classes if args.classes is None else [str(value) for value in args.classes]
    unknown = sorted(set(classes) - set(available_classes))
    if unknown:
        parser.error(f"classes not present in bank: {unknown}")
    pooled = {
        profile: {f"{fraction:.4f}": _empty_rows() for fraction in fractions}
        for profile in PROFILE_NAMES
    }
    per_class = []
    for class_index, class_name in enumerate(classes):
        result, raw_rows = _class_audit(
            args.bank_root,
            args.pool_root,
            class_name,
            fractions=fractions,
            interior_window_minimum=float(args.interior_window_minimum),
            fixed_dimension=int(args.fixed_dimension),
            ridge=float(args.ridge),
            graph_neighbours=int(args.graph_neighbours),
            random_repeats=int(args.random_repeats),
            minimum_common_points=int(args.minimum_common_points),
            seed=int(args.seed) + 1009 * class_index,
        )
        per_class.append(result)
        for profile, fraction_rows in raw_rows.items():
            for fraction, rows in fraction_rows.items():
                _merge_rows(pooled[profile][fraction], rows)
        diagnostic_fraction = min(
            result["profiles"]["residual_tail_emitted"],
            key=lambda value: abs(float(value) - 0.20),
        )
        tail = result["profiles"]["residual_tail_emitted"][diagnostic_fraction]
        print(
            f"[support-identifiability] class={class_name} "
            f"jaccard={tail['same_context_jaccard']['median']:.6f} "
            f"loo={tail['leave_one_target_jaccard']['median']:.6f} "
            f"random={tail['random_jaccard']['median']:.6f}",
            flush=True,
        )
    aggregate = {
        profile: {
            fraction: {name: _summary(values) for name, values in rows.items()}
            for fraction, rows in fraction_rows.items()
        }
        for profile, fraction_rows in pooled.items()
    }
    class_macro = {
        profile: {
            fraction: {
                name: float(
                    np.mean(
                        [
                            class_row["profiles"][profile][fraction][name]["median"]
                            for class_row in per_class
                        ]
                    )
                )
                for name in rows
            }
            for fraction, rows in fraction_rows.items()
        }
        for profile, fraction_rows in pooled.items()
    }
    payload = {
        "format": "real3d12_residual_support_identifiability_v1",
        "status": "COMPLETE",
        "normal_only": True,
        "official_labels_loaded": False,
        "old_synthetic_anomalies_loaded": False,
        "classes": classes,
        "profiles": list(PROFILE_NAMES),
        "fractions": list(fractions),
        "interior_window_minimum": float(args.interior_window_minimum),
        "fixed_dimension": int(args.fixed_dimension),
        "ridge": float(args.ridge),
        "graph_neighbours": int(args.graph_neighbours),
        "graph_contract": "authoritative_carrier_surface_graph_induced_subgraph",
        "random_repeats": int(args.random_repeats),
        "minimum_common_points": int(args.minimum_common_points),
        "aggregate": aggregate,
        "class_macro": class_macro,
        "per_class": per_class,
    }
    _write_json(args.output, payload)
    diagnostic_fraction = min(
        aggregate["residual_tail_emitted"],
        key=lambda value: abs(float(value) - 0.20),
    )
    print(
        json.dumps(aggregate["residual_tail_emitted"][diagnostic_fraction], indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
