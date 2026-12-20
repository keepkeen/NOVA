#!/usr/bin/env python3
"""Build normal-only signed-residual events from a normal reference bank."""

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

from core.geometry.normal_residual_chart import (  # noqa: E402
    build_normal_residual_event_from_support,
    build_surface_graph,
    estimate_oriented_normals,
    graph_event_support_from_distance,
    mutual_nearest_correspondence,
)

CLASSES = (
    "airplane",
    "candybar",
    "car",
    "chicken",
    "diamond",
    "duck",
    "fish",
    "gemstone",
    "seahorse",
    "shell",
    "starfish",
    "toffees",
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_carriers(pool_root: Path, class_name: str) -> tuple[list[str], np.ndarray]:
    root = pool_root / class_name / "references"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reference_ids = [str(value) for value in manifest["reference_ids"]]
    points = np.load(root / "xyz.npy", allow_pickle=False).astype(np.float32, copy=False)
    if (
        len(reference_ids) < 2
        or points.ndim != 3
        or points.shape[0] != len(reference_ids)
        or points.shape[1:] != (16384, 3)
    ):
        raise RuntimeError(f"{class_name}: invalid all-normal 16K reference bank")
    return reference_ids, points


def _class_bank(args: argparse.Namespace, class_name: str) -> dict[str, object]:
    reference_ids, carriers = _load_carriers(args.pool_root, class_name)
    normals = []
    spacings = []
    graphs = []
    for carrier in carriers:
        normal, spacing, _ = estimate_oriented_normals(
            carrier, neighbours=int(args.normal_neighbours)
        )
        graph, _ = build_surface_graph(carrier, neighbours=int(args.graph_neighbours))
        normals.append(normal)
        spacings.append(spacing)
        graphs.append(graph)

    arrays: dict[str, list[np.ndarray | int]] = {
        "relative_xyz_event": [],
        "normal_event": [],
        "window": [],
        "signed_normal_residual": [],
        "local_spacing": [],
        "valid_correspondence": [],
        "support_indices": [],
        "center_index": [],
        "source_index": [],
        "target_index": [],
        "split": [],
    }
    pair_rows = []
    heldout = int(args.heldout_carrier_index)
    pairs = [
        (source, target, 0)
        for source in range(4)
        for target in range(4)
        if source != target and source != heldout and target != heldout
    ] + [(heldout, target, 1) for target in range(4) if target != heldout]
    for source, target, split in pairs:
        correspondence, valid = mutual_nearest_correspondence(
            carriers[source],
            carriers[target],
            normals[source],
            normals[target],
            minimum_normal_cosine=float(args.minimum_normal_cosine),
        )
        rng = np.random.default_rng(
            int(args.seed) + 1009 * CLASSES.index(class_name) + 97 * source + 193 * target
        )
        candidates = rng.permutation(carriers.shape[1])
        accepted = 0
        chunk_size = max(4 * int(args.events_per_pair), 32)
        for candidate_start in range(0, len(candidates), chunk_size):
            candidate_chunk = candidates[candidate_start : candidate_start + chunk_size]
            distance_rows = np.asarray(
                dijkstra(
                    graphs[source],
                    directed=False,
                    indices=candidate_chunk,
                ),
                dtype=np.float64,
            )
            for center, distance in zip(candidate_chunk, distance_rows, strict=True):
                support, _, window = graph_event_support_from_distance(
                    distance, support_points=int(args.support_points)
                )
                event = build_normal_residual_event_from_support(
                    carriers[source],
                    carriers[target],
                    normals[source],
                    spacings[source],
                    correspondence,
                    valid,
                    support,
                    window,
                    center_index=int(center),
                )
                valid_fraction = float(
                    np.sum(event.window * event.valid_correspondence)
                    / max(float(np.sum(event.window)), 1.0e-8)
                )
                if valid_fraction < float(args.minimum_valid_weight_fraction):
                    continue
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
                arrays["source_index"].append(source)
                arrays["target_index"].append(target)
                arrays["split"].append(split)
                accepted += 1
                if accepted == int(args.events_per_pair):
                    break
            if accepted == int(args.events_per_pair):
                break
        if accepted != int(args.events_per_pair):
            raise RuntimeError(
                f"{class_name} {source}->{target}: accepted {accepted}/"
                f"{args.events_per_pair} normal events"
            )
        pair_rows.append(
            {
                "source_index": source,
                "target_index": target,
                "source_id": reference_ids[source],
                "target_id": reference_ids[target],
                "split": "train" if split == 0 else "validation",
                "events": accepted,
                "mutual_valid_fraction": float(np.mean(valid)),
            }
        )

    output = args.output_root / class_name
    output.mkdir(parents=True, exist_ok=True)
    packed = {name: np.asarray(values) for name, values in arrays.items()}
    np.savez_compressed(output / "events.npz", **packed)
    manifest = {
        "format": "real3d12_normal_residual_bank_v1",
        "class_name": class_name,
        "reference_ids": reference_ids,
        "normal_only": True,
        "anomaly_labels_loaded": False,
        "events": int(len(packed["split"])),
        "train_events": int(np.sum(packed["split"] == 0)),
        "validation_events": int(np.sum(packed["split"] == 1)),
        "heldout_carrier_index": heldout,
        "support_points": int(args.support_points),
        "graph_neighbours": int(args.graph_neighbours),
        "normal_neighbours": int(args.normal_neighbours),
        "minimum_normal_cosine": float(args.minimum_normal_cosine),
        "minimum_valid_weight_fraction": float(args.minimum_valid_weight_fraction),
        "pairs": pair_rows,
    }
    _write_json(output / "manifest.json", manifest)
    print(
        f"[normal-residual-bank] class={class_name} events={manifest['events']} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--support-points", type=int, default=512)
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--events-per-pair", type=int, default=32)
    parser.add_argument("--heldout-carrier-index", type=int, default=3)
    parser.add_argument("--minimum-normal-cosine", type=float, default=0.5)
    parser.add_argument("--minimum-valid-weight-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260818)
    args = parser.parse_args()
    if not 0 <= int(args.heldout_carrier_index) < 4:
        parser.error("heldout carrier index must be in [0, 3]")
    manifests = [_class_bank(args, class_name) for class_name in args.classes]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_normal_residual_bank_collection_v1",
            "classes": list(args.classes),
            "normal_only": True,
            "anomaly_labels_loaded": False,
            "events": int(sum(int(row["events"]) for row in manifests)),
        },
    )


if __name__ == "__main__":
    main()
