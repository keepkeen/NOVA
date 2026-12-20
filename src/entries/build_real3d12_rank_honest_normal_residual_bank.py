#!/usr/bin/env python3
"""Build same-center, point-to-plane normal residual events for chart v2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart import (  # noqa: E402
    build_surface_graph,
    estimate_oriented_normals,
    graph_event_support_from_distance,
)
from core.phase1.normal_residual_chart_v2 import (  # noqa: E402
    align_normals_to_reference,
    build_point_to_plane_event_from_support,
    signed_mutual_nearest_correspondence,
)
from entries.build_real3d12_normal_residual_bank import CLASSES, _load_carriers  # noqa: E402


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _targets(source: int, reference_count: int, targets_per_source: int) -> list[int]:
    """Cycle through the full bank so every normal is a balanced target."""

    count = min(int(targets_per_source), int(reference_count) - 1)
    return [(int(source) + offset) % int(reference_count) for offset in range(1, count + 1)]


def _class_bank(
    args: argparse.Namespace, class_name: str, class_index: int | None = None
) -> dict[str, object]:
    reference_ids, carriers = _load_carriers(args.pool_root, class_name)
    reference_count = len(reference_ids)
    raw_normals, spacings, graphs = [], [], []
    for carrier in carriers:
        normal, spacing, _ = estimate_oriented_normals(
            carrier, neighbours=int(args.normal_neighbours)
        )
        graph, _ = build_surface_graph(carrier, neighbours=int(args.graph_neighbours))
        raw_normals.append(normal)
        spacings.append(spacing)
        graphs.append(graph)
    normals = [raw_normals[0]] + [
        align_normals_to_reference(carriers[index], raw_normals[index], carriers[0], raw_normals[0])
        for index in range(1, reference_count)
    ]
    arrays: dict[str, list[np.ndarray | int]] = {
        "relative_xyz_event": [],
        "normal_event": [],
        "window": [],
        "signed_normal_residual": [],
        "local_spacing": [],
        "valid_correspondence": [],
        "support_indices": [],
        "center_index": [],
        "center_rank": [],
        "context_id": [],
        "source_index": [],
        "target_index": [],
        "split": [],
    }
    heldout = int(args.heldout_carrier_index)
    if heldout >= reference_count:
        raise RuntimeError(
            f"{class_name}: heldout carrier {heldout} exceeds {reference_count} normals"
        )
    context_rows = []
    pair_rows = []
    for source in range(reference_count):
        target_indices = _targets(source, reference_count, int(args.targets_per_source))
        correspondence = {}
        valid = {}
        cosine = {}
        for target in target_indices:
            correspondence[target], valid[target], cosine[target] = (
                signed_mutual_nearest_correspondence(
                    carriers[source],
                    carriers[target],
                    normals[source],
                    normals[target],
                    minimum_normal_cosine=float(args.minimum_normal_cosine),
                )
            )
            pair_rows.append(
                {
                    "source_index": source,
                    "target_index": target,
                    "source_id": reference_ids[source],
                    "target_id": reference_ids[target],
                    "split": (
                        "mixed_by_center"
                        if args.split_mode == "center"
                        else ("validation" if source == heldout else "train")
                    ),
                    "signed_mutual_valid_fraction": float(np.mean(valid[target])),
                    "signed_normal_cosine_median": float(np.median(cosine[target][valid[target]])),
                }
            )
        resolved_class_index = (
            CLASSES.index(class_name) if class_index is None else int(class_index)
        )
        rng = np.random.default_rng(int(args.seed) + 1009 * resolved_class_index + 97 * source)
        candidates = rng.permutation(carriers.shape[1])
        accepted = 0
        chunk_size = max(4 * int(args.centers_per_source), 32)
        for start in range(0, len(candidates), chunk_size):
            candidate_chunk = candidates[start : start + chunk_size]
            distance_rows = np.asarray(
                dijkstra(graphs[source], directed=False, indices=candidate_chunk),
                dtype=np.float64,
            )
            for center, distance in zip(candidate_chunk, distance_rows, strict=True):
                support, _, window = graph_event_support_from_distance(
                    distance, support_points=int(args.support_points)
                )
                events = []
                valid_fractions = []
                for target in target_indices:
                    event = build_point_to_plane_event_from_support(
                        carriers[source],
                        carriers[target],
                        normals[source],
                        normals[target],
                        spacings[source],
                        correspondence[target],
                        valid[target],
                        support,
                        window,
                        center_index=int(center),
                    )
                    valid_fraction = float(
                        np.sum(event.window * event.valid_correspondence)
                        / max(float(np.sum(event.window)), 1.0e-8)
                    )
                    events.append((target, event))
                    valid_fractions.append(valid_fraction)
                if min(valid_fractions) < float(args.minimum_valid_weight_fraction):
                    continue
                context_id = source * int(args.centers_per_source) + accepted
                for target, event in events:
                    for name in (
                        "relative_xyz_event",
                        "normal_event",
                        "window",
                        "signed_normal_residual",
                        "local_spacing",
                        "valid_correspondence",
                        "support_indices",
                    ):
                        arrays[name].append(getattr(event, name))
                    arrays["center_index"].append(event.center_index)
                    arrays["center_rank"].append(accepted)
                    arrays["context_id"].append(context_id)
                    arrays["source_index"].append(source)
                    arrays["target_index"].append(target)
                    if args.split_mode == "source":
                        split = int(source == heldout)
                    else:
                        split = int(
                            accepted
                            >= int(args.centers_per_source)
                            - int(args.validation_centers_per_source)
                        )
                    arrays["split"].append(split)
                context_rows.append(
                    {
                        "context_id": context_id,
                        "source_index": source,
                        "center_rank": accepted,
                        "center_index": int(center),
                        "target_indices": target_indices,
                        "split": (
                            "validation"
                            if (
                                (args.split_mode == "source" and source == heldout)
                                or (
                                    args.split_mode == "center"
                                    and accepted
                                    >= int(args.centers_per_source)
                                    - int(args.validation_centers_per_source)
                                )
                            )
                            else "train"
                        ),
                        "minimum_valid_weight_fraction": min(valid_fractions),
                    }
                )
                accepted += 1
                if accepted == int(args.centers_per_source):
                    break
            if accepted == int(args.centers_per_source):
                break
        if accepted != int(args.centers_per_source):
            raise RuntimeError(
                f"{class_name} source {source}: accepted {accepted}/"
                f"{args.centers_per_source} shared centers"
            )
    output = args.output_root / class_name
    output.mkdir(parents=True, exist_ok=True)
    packed = {name: np.asarray(values) for name, values in arrays.items()}
    np.savez_compressed(output / "events.npz", **packed)
    manifest = {
        "format": "real3d12_rank_honest_normal_residual_bank_v2",
        "class_name": class_name,
        "reference_ids": reference_ids,
        "normal_only": True,
        "anomaly_labels_loaded": False,
        "target_contract": "signed_aligned_point_to_plane_height_over_source_spacing",
        "center_contract": "same_source_center_for_all_eligible_targets",
        "events": int(len(packed["split"])),
        "reference_count": reference_count,
        "reference_contract": "all_current_train_normals",
        "targets_per_source": min(int(args.targets_per_source), reference_count - 1),
        "target_schedule": "cyclic_balanced_full_normal_bank",
        "train_events": int(np.sum(packed["split"] == 0)),
        "validation_events": int(np.sum(packed["split"] == 1)),
        "contexts": len(context_rows),
        "heldout_carrier_index": heldout,
        "split_mode": args.split_mode,
        "validation_centers_per_source": int(args.validation_centers_per_source),
        "centers_per_source": int(args.centers_per_source),
        "support_points": int(args.support_points),
        "graph_neighbours": int(args.graph_neighbours),
        "normal_neighbours": int(args.normal_neighbours),
        "minimum_normal_cosine": float(args.minimum_normal_cosine),
        "minimum_valid_weight_fraction": float(args.minimum_valid_weight_fraction),
        "contexts_rows": context_rows,
        "pairs": pair_rows,
    }
    _write_json(output / "manifest.json", manifest)
    print(
        f"[rank-honest-bank] class={class_name} events={manifest['events']} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=list(CLASSES))
    parser.add_argument("--support-points", type=int, default=512)
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--centers-per-source", type=int, default=32)
    parser.add_argument("--targets-per-source", type=int, default=3)
    parser.add_argument("--heldout-carrier-index", type=int, default=3)
    parser.add_argument("--split-mode", choices=("source", "center"), default="center")
    parser.add_argument("--validation-centers-per-source", type=int, default=8)
    parser.add_argument("--minimum-normal-cosine", type=float, default=0.5)
    parser.add_argument("--minimum-valid-weight-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260818)
    args = parser.parse_args()
    if int(args.targets_per_source) <= 0:
        parser.error("--targets-per-source must be positive")
    if not 0 < int(args.validation_centers_per_source) < int(args.centers_per_source):
        parser.error("validation centers must be between zero and centers per source")
    rows = [
        _class_bank(args, class_name, class_index)
        for class_index, class_name in enumerate(args.classes)
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_rank_honest_normal_residual_bank_collection_v2",
            "classes": list(args.classes),
            "events": int(sum(int(row["events"]) for row in rows)),
            "normal_only": True,
            "anomaly_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
