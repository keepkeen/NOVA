#!/usr/bin/env python3
"""Build an all-normal reference bank and fresh scan-hard pool."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from nova.protocol import class_streams
from scipy.spatial import cKDTree

from core.detection.dataset import deterministic_fps_indices
from core.detection.frozen_fps_contract import (
    asn_aligned_v2_train_sidecar,
    load_frozen_fps_indices,
    mulsen_allnormal_train_sidecar,
)
from core.detection.io import load_point_cloud
from core.synthesis.scan_negatives import (
    _jitter_points,
    _local_metric_bank,
    _make_sidecar_indices,
)
from core.training.memmap import (
    _open,
)

POINTS = 16384
DEFAULT_SCANS = 64
SCAN_VARIANTS = (
    "global_density",
    "local_sparse",
    "strip_sparse",
    "side_crop",
    "boundary_emphasis",
    "high_curvature_focus",
    "curvature_edge_focus",
    "normal_instability_focus",
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _natural_key(path: Path) -> tuple[object, ...]:
    return tuple(
        int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path.name)
    )


def _normal_paths(aligned_root: Path, class_name: str) -> list[Path]:
    root = aligned_root / class_name / "train"
    candidates = {
        path.resolve()
        for pattern in ("*_aligned_norm.ply", "*_aligned.ply", "*.ply")
        for path in root.glob(pattern)
        if path.is_file()
    }
    # Prefer the normalized representation of the same object; never count
    # intermediate aligned and normalized exports as independent normals.
    chosen = {}
    for path in sorted(candidates):
        stem = path.stem
        if stem.endswith("_aligned_norm"):
            key, rank = stem[:-13], 2
        elif stem.endswith("_aligned"):
            key, rank = stem[:-8], 1
        else:
            key, rank = stem, 0
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = (rank, path)
    candidates = {item[1] for item in chosen.values()}
    rows = sorted(candidates, key=_natural_key)
    if len(rows) < 2:
        raise RuntimeError(f"{class_name}: expected at least two current train normals")
    return rows


def _resolve_reference_paths(paths: list[Path], reference_ids: list[str]) -> list[Path]:
    result = []
    for reference_id in reference_ids:
        matches = [path for path in paths if path.stem == reference_id]
        if len(matches) != 1:
            raise RuntimeError(
                f"cannot resolve current full-resolution normal {reference_id}: {matches}"
            )
        result.append(matches[0])
    return result


def _sample_reference(
    path: Path,
    *,
    fps_contract: str,
    fps_root: Path | None,
) -> tuple[np.ndarray, str]:
    points = load_point_cloud(path).astype(np.float32, copy=False)
    if len(points) < POINTS:
        raise RuntimeError(f"reference has only {len(points)} points: {path}")
    if fps_contract == "computed_diagnostic":
        index = deterministic_fps_indices(points, num_points=POINTS)
        sidecar = "computed_in_process_diagnostic_only"
    elif fps_contract == "asn_aligned_v2_frozen":
        if fps_root is None:
            raise RuntimeError("ASN frozen FPS contract requires --fps-root")
        sidecar_path = asn_aligned_v2_train_sidecar(path, aligned_root=fps_root, num_points=POINTS)
        index = load_frozen_fps_indices(
            sidecar_path, source_point_count=len(points), num_points=POINTS
        )
        sidecar = str(sidecar_path)
    elif fps_contract == "mulsen_allnormal_fps_v1_20260801":
        if fps_root is None:
            raise RuntimeError("MulSen frozen FPS contract requires --fps-root")
        sidecar_path = mulsen_allnormal_train_sidecar(path, cache_root=fps_root, num_points=POINTS)
        index = load_frozen_fps_indices(
            sidecar_path, source_point_count=len(points), num_points=POINTS
        )
        sidecar = str(sidecar_path)
    else:
        raise ValueError(f"unsupported FPS contract: {fps_contract}")
    return np.ascontiguousarray(points[index], dtype=np.float32), sidecar


def _load_references(
    paths: list[Path],
    class_name: str,
    reference_pool_root: Path | None,
    *,
    fps_contract: str,
    fps_root: Path | None,
) -> tuple[list[str], list[Path], np.ndarray, list[str]]:
    if reference_pool_root is None:
        reference_ids = [path.stem for path in paths]
        sampled = [
            _sample_reference(path, fps_contract=fps_contract, fps_root=fps_root) for path in paths
        ]
        references = np.stack([row[0] for row in sampled])
        return reference_ids, paths, references, [row[1] for row in sampled]

    root = reference_pool_root / class_name / "references"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reference_ids = [str(value) for value in manifest["reference_ids"]]
    if len(reference_ids) != len(paths):
        raise RuntimeError(
            f"{class_name}: reusable reference pool has {len(reference_ids)} rows "
            f"but current train-normal set has {len(paths)}"
        )
    selected_paths = _resolve_reference_paths(paths, reference_ids)
    references = np.load(root / "xyz.npy", allow_pickle=False).astype(np.float32, copy=False)
    if references.shape != (len(paths), POINTS, 3):
        raise RuntimeError(f"{class_name}: current reference array shape drift")
    fps_sidecars = [str(value) for value in manifest.get("fps_sidecars", [])]
    if fps_sidecars and len(fps_sidecars) != len(reference_ids):
        raise RuntimeError(f"{class_name}: reusable FPS provenance length drift")
    return reference_ids, selected_paths, references, fps_sidecars


def _fresh_scans(
    source_paths: list[Path],
    *,
    class_index: int,
    seed: int,
    scan_count: int,
    query_workers: int,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    raw_cache: dict[int, np.ndarray] = {}
    metric_cache: dict[int, dict[str, np.ndarray]] = {}
    scans = []
    rows = []
    reference_count = len(source_paths)
    for scan_rank in range(int(scan_count)):
        # The permutation makes the 64-row subset span the complete normal bank
        # instead of silently preferring the first 64 filesystem rows.
        source_index = (
            int(np.floor(scan_rank * reference_count / max(int(scan_count), 1))) % reference_count
        )
        variant = SCAN_VARIANTS[scan_rank % len(SCAN_VARIANTS)]
        rng = np.random.default_rng(int(seed) + 100003 * int(class_index) + 1009 * int(scan_rank))
        if source_index not in raw_cache:
            raw_cache[source_index] = load_point_cloud(source_paths[source_index]).astype(
                np.float32, copy=False
            )
            metric_cache[source_index] = _local_metric_bank(
                raw_cache[source_index], k=12, workers=int(query_workers)
            )
        raw = raw_cache[source_index]
        index, metadata = _make_sidecar_indices(
            raw,
            rng=rng,
            variant=variant,
            num_points=POINTS,
            max_candidate_points=max(2 * POINTS, POINTS),
            metrics=metric_cache[source_index],
        )
        jitter_std = float(rng.uniform(0.0, 0.0015))
        sampled = _jitter_points(raw, rng=rng, jitter_std=jitter_std)[index]
        scans.append(np.ascontiguousarray(sampled, dtype=np.float32))
        rows.append(
            {
                "scan_rank": scan_rank,
                "source_reference_index": source_index,
                "source_path": str(source_paths[source_index]),
                "variant": variant,
                "jitter_std": jitter_std,
                "candidate_count": int(metadata["candidate_count"]),
                "candidate_ratio": float(metadata["candidate_ratio"]),
            }
        )
    return np.stack(scans), rows


def _local_index(points: np.ndarray, *, workers: int) -> np.ndarray:
    return np.asarray(
        cKDTree(points).query(points, k=16, workers=int(workers))[1],
        dtype=np.uint16,
    )


def _reference_cross(references: np.ndarray, workers: int) -> np.ndarray:
    """Include the diagonal. Training masks the query's own reference later."""
    if references.shape[1] > 65536 or references.shape[1] < 4:
        raise ValueError("expected 4 to 65536 points per reference")
    trees = [cKDTree(ref) for ref in references]
    return np.stack(
        [
            np.stack(
                [tree.query(query, k=4, workers=workers)[1].astype(np.uint16) for tree in trees]
            )
            for query in references
        ]
    )


def _write_class(
    *,
    aligned_root: Path,
    reference_pool_root: Path | None,
    output_root: Path,
    class_name: str,
    class_index: int,
    seed: int,
    scan_count: int,
    fps_contract: str,
    fps_root: Path | None,
    query_workers: int,
) -> dict[str, object]:
    paths = _normal_paths(aligned_root, class_name)
    reference_ids, reference_paths, references, fps_sidecars = _load_references(
        paths,
        class_name,
        reference_pool_root,
        fps_contract=fps_contract,
        fps_root=fps_root,
    )
    scans, scan_rows = _fresh_scans(
        reference_paths,
        class_index=class_index,
        seed=seed,
        scan_count=scan_count,
        query_workers=query_workers,
    )
    reference_count = len(reference_ids)
    target = output_root / class_name
    reference_trees = [cKDTree(reference) for reference in references]
    stores = {
        "xyz": _open(target / "xyz.npy", "<f4", (scan_count, POINTS, 3)),
        "labels": _open(target / "labels.npy", "u1", (scan_count, POINTS)),
        "ignore": _open(target / "ignore.npy", "u1", (scan_count, POINTS)),
        "local": _open(target / "local.npy", "<u2", (scan_count, POINTS, 16)),
        "cross": _open(
            target / "cross.npy",
            "<u2",
            (scan_count, reference_count, POINTS, 4),
        ),
    }
    rows = []
    for scan_rank, scan in enumerate(scans):
        stores["xyz"][scan_rank] = scan
        stores["labels"][scan_rank] = 0
        stores["ignore"][scan_rank] = 0
        stores["local"][scan_rank] = _local_index(scan, workers=int(query_workers))
        stores["cross"][scan_rank] = np.stack(
            [
                np.asarray(
                    tree.query(scan, k=4, workers=int(query_workers))[1],
                    dtype=np.uint16,
                )
                for tree in reference_trees
            ]
        )
        rows.append(
            {
                "index": scan_rank,
                "pair_role": "negative",
                "active_for_training": True,
                **scan_rows[scan_rank],
            }
        )
    for store in stores.values():
        store.flush()

    reference_root = target / "references"
    reference_root.mkdir(parents=True, exist_ok=True)
    np.save(reference_root / "cross.npy", _reference_cross(references, query_workers))
    np.save(reference_root / "xyz.npy", references.astype(np.float32, copy=False))
    np.save(
        reference_root / "local.npy",
        np.stack([_local_index(points, workers=int(query_workers)) for points in references]),
    )
    _write_json(
        reference_root / "manifest.json",
        {
            "format": "current_all_normal_reference_pool_v2",
            "class_name": class_name,
            "reference_ids": reference_ids,
            "source_paths": [str(path) for path in reference_paths],
            "fps_contract": fps_contract,
            "fps_sidecars": fps_sidecars,
            "selection": "all_current_train_normals_natural_order",
            "reference_count": reference_count,
            "official_anomaly_labels_loaded": False,
        },
    )
    _write_json(target / "rows.json", {"rows": rows})
    manifest = {
        "format": "current_all_normal_residual_pool_v2",
        "class_name": class_name,
        "reference_count": reference_count,
        "scan_hard_count": int(scan_count),
        "normal_constraint_count": reference_count,
        "reference_fps_contract": fps_contract,
        "scan_class_index": class_index,
        "scan_seed": seed,
        "scan_source": "fresh_current_full_resolution_normals",
        "scan_variants": list(SCAN_VARIANTS),
        "old_synthetic_anomaly_loaded": False,
        "old_paired_clean_loaded": False,
        "old_scan_archive_loaded": False,
        "official_anomaly_labels_loaded": False,
    }
    _write_json(target / "manifest.json", manifest)
    print(f"[current-normal-pool] class={class_name} COMPLETE", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--reference-pool-root", type=Path)
    parser.add_argument(
        "--fps-contract",
        choices=(
            "computed_diagnostic",
            "asn_aligned_v2_frozen",
            "mulsen_allnormal_fps_v1_20260801",
        ),
        default="asn_aligned_v2_frozen",
    )
    parser.add_argument(
        "--fps-root",
        type=Path,
        help="Aligned ASN root or allnormal FPS cache root required by the contract.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--scan-count", type=int, default=DEFAULT_SCANS)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--query-workers", type=int, default=-1)
    parser.add_argument("--class-index-offset", type=int, default=0)
    parser.add_argument("--skip-collection-manifest", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if int(args.scan_count) <= 0:
        parser.error("--scan-count must be positive")
    if int(args.query_workers) == 0 or int(args.query_workers) < -1:
        parser.error("--query-workers must be -1 or positive")
    if int(args.class_index_offset) < 0:
        parser.error("--class-index-offset must be non-negative")
    if args.fps_contract != "computed_diagnostic" and args.fps_root is None:
        parser.error(f"--fps-root is required for {args.fps_contract}")
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else sorted(
            path.name
            for path in args.aligned_root.iterdir()
            if path.is_dir() and (path / "train").is_dir()
        )
    )
    scan_ids = class_streams(classes, args.class_index_offset, args.fps_contract)
    if args.finalize_only:
        manifests = [
            json.loads(
                (args.output_root / class_name / "manifest.json").read_text(encoding="utf-8")
            )
            for class_name in classes
        ]
    else:
        manifests = [
            _write_class(
                aligned_root=args.aligned_root,
                reference_pool_root=args.reference_pool_root,
                output_root=args.output_root,
                class_name=class_name,
                class_index=scan_ids[class_index],
                seed=int(args.seed),
                scan_count=int(args.scan_count),
                fps_contract=str(args.fps_contract),
                fps_root=args.fps_root,
                query_workers=int(args.query_workers),
            )
            for class_index, class_name in enumerate(classes)
        ]
    if args.skip_collection_manifest:
        return
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "current_all_normal_residual_pool_collection_v2",
            "classes": classes,
            "scan_hard_count_per_class": int(args.scan_count),
            "reference_contract": "all_current_train_normals",
            "reference_fps_contract": str(args.fps_contract),
            "reference_fps_root": str(args.fps_root) if args.fps_root else None,
            "old_derived_training_assets_loaded": False,
            "class_manifests": manifests,
        },
    )


if __name__ == "__main__":
    main()
