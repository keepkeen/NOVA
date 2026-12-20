#!/usr/bin/env python3
"""Selectively rehydrate and pack the frozen flow archive for ECRMF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.repro_archive_v1 import array_sha256  # noqa: E402
from entries import cache_ncrf_flow_canonical_offset_repair as reference_cache  # noqa: E402
from entries import prepare_real3d12_flow_archive_e3rmf as planner  # noqa: E402

FORMAT = "real3d12_flow_archive_ecrmf_cache_v1"
GRAPH_CONTRACT = "raw_xyz_fps16384_k16_fps512_coarsek16_interp3_crossk4_v1"
POINT_COUNT = planner.POINT_COUNT
FULL_NEIGHBOURS = planner.FULL_NEIGHBOURS
COARSE_POINTS = planner.COARSE_POINTS
COARSE_NEIGHBOURS = planner.COARSE_NEIGHBOURS
INTERPOLATION_NEIGHBOURS = planner.INTERPOLATION_NEIGHBOURS
REFERENCE_NEIGHBOURS = planner.REFERENCE_NEIGHBOURS
CLASSES = planner.CLASSES


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-class")
    build.add_argument("--archive-root", type=Path, required=True)
    build.add_argument("--selection", type=Path, required=True)
    build.add_argument("--cache-root", type=Path, required=True)
    build.add_argument("--staging-root", type=Path, required=True)
    build.add_argument("--class-name", choices=CLASSES, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--aligned-root", type=Path, required=True)
    build.add_argument("--upstream-code-root", type=Path, required=True)
    build.add_argument("--reference-contract-document", type=Path, required=True)

    finalize_class = subparsers.add_parser("finalize-class")
    finalize_class.add_argument("--archive-root", type=Path, required=True)
    finalize_class.add_argument("--selection", type=Path, required=True)
    finalize_class.add_argument("--cache-root", type=Path, required=True)
    finalize_class.add_argument("--staging-root", type=Path, required=True)
    finalize_class.add_argument("--class-name", choices=CLASSES, required=True)
    finalize_class.add_argument("--checkpoint", type=Path, required=True)
    finalize_class.add_argument("--aligned-root", type=Path, required=True)
    finalize_class.add_argument("--upstream-code-root", type=Path, required=True)
    finalize_class.add_argument("--reference-contract-document", type=Path, required=True)

    rebuild_class = subparsers.add_parser("rebuild-class-from-staging")
    rebuild_class.add_argument("--archive-root", type=Path, required=True)
    rebuild_class.add_argument("--selection", type=Path, required=True)
    rebuild_class.add_argument("--cache-root", type=Path, required=True)
    rebuild_class.add_argument("--staging-root", type=Path, required=True)
    rebuild_class.add_argument("--class-name", choices=CLASSES, required=True)
    rebuild_class.add_argument("--checkpoint", type=Path, required=True)
    rebuild_class.add_argument("--aligned-root", type=Path, required=True)
    rebuild_class.add_argument("--upstream-code-root", type=Path, required=True)
    rebuild_class.add_argument("--reference-contract-document", type=Path, required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--selection", type=Path, required=True)
    finalize.add_argument("--cache-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))

    audit = subparsers.add_parser("audit")
    audit.add_argument("--selection", type=Path, required=True)
    audit.add_argument("--cache-root", type=Path, required=True)
    audit.add_argument("--staging-root", type=Path, required=True)
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    return parser.parse_args(argv)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_selection(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        payload.get("format") != planner.SELECTION_FORMAT
        or int(payload.get("seed", -1)) != planner.SEED
        or int(payload.get("train_records_per_class", -1)) != 192
        or int(payload.get("validation_records_per_class", -1)) != 192
    ):
        raise RuntimeError("E3-RMF selection manifest drift")
    return payload


def _point_array(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    value = arrays.get("points", arrays.get("P_anom"))
    if value is None:
        raise KeyError("archive row has neither points nor P_anom")
    points = np.asarray(value, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"invalid archive point array: {points.shape}")
    xyz = np.ascontiguousarray(points[:, :3])
    if not np.all(np.isfinite(xyz)):
        raise ValueError("archive point array contains non-finite XYZ")
    return xyz


def _label_array(arrays: Mapping[str, np.ndarray], size: int) -> np.ndarray:
    for key in ("train_anomaly_mask", "train_labels", "labels"):
        if key in arrays:
            labels = np.asarray(arrays[key]).reshape(-1)
            if labels.size != int(size):
                raise ValueError(f"{key} length {labels.size} != {size}")
            return (labels > 0).astype(np.uint8)
    raise KeyError("archive row has no binary anomaly labels")


def _sample_record(
    arrays: Mapping[str, np.ndarray],
    fps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = _point_array(arrays)
    labels = _label_array(arrays, len(xyz))
    index = np.asarray(fps, dtype=np.int64).reshape(-1)
    if index.shape != (POINT_COUNT,):
        raise ValueError(f"FPS must contain {POINT_COUNT} indices")
    if int(index.min()) < 0 or int(index.max()) >= len(xyz):
        raise ValueError("FPS index is outside source carrier")
    return xyz[index], labels[index]


def _tree_index(query: np.ndarray, support: np.ndarray, count: int) -> np.ndarray:
    _, index = cKDTree(np.asarray(support, dtype=np.float32)).query(
        np.asarray(query, dtype=np.float32),
        k=int(count),
        workers=1,
    )
    value = np.asarray(index, dtype=np.int64).reshape(len(query), int(count))
    if int(value.min()) < 0 or int(value.max()) >= len(support):
        raise RuntimeError("KNN index is outside support")
    return value.astype(np.uint16)


def deterministic_centroid_fps_indices_numpy(
    points: np.ndarray,
    count: int,
) -> np.ndarray:
    """Deterministic centroid-seeded FPS on serialized float32 raw XYZ."""

    xyz = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"FPS points must be Nx3, got {xyz.shape}")
    wanted = int(count)
    size = int(xyz.shape[0])
    if wanted <= 0 or wanted > size:
        raise ValueError(f"FPS count must be in [1,{size}], got {wanted}")
    if not np.all(np.isfinite(xyz)):
        raise ValueError("FPS points contain non-finite values")
    work = xyz.astype(np.float64, copy=False)
    centroid = work.mean(axis=0, keepdims=True)
    farthest = int(np.argmax(np.sum((work - centroid) ** 2, axis=1)))
    selected = np.zeros((size,), dtype=bool)
    minimum = np.full((size,), np.inf, dtype=np.float64)
    output = np.empty((wanted,), dtype=np.uint16)
    for offset in range(wanted):
        if selected[farthest]:
            raise RuntimeError("deterministic FPS selected a duplicate row")
        output[offset] = np.uint16(farthest)
        selected[farthest] = True
        distance = np.sum((work - work[farthest]) ** 2, axis=1)
        minimum = np.minimum(minimum, distance)
        if offset + 1 < wanted:
            candidate = np.where(selected, -1.0, minimum)
            farthest = int(np.argmax(candidate))
            if float(candidate[farthest]) < 0.0:
                raise RuntimeError("deterministic FPS exhausted the carrier")
    return output


def hierarchy_indices_numpy(
    points: np.ndarray,
    *,
    coarse_points: int = COARSE_POINTS,
    coarse_neighbours: int = COARSE_NEIGHBOURS,
    interpolation_neighbours: int = INTERPOLATION_NEIGHBOURS,
) -> dict[str, np.ndarray]:
    xyz = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
    coarse_index = deterministic_centroid_fps_indices_numpy(xyz, coarse_points)
    coarse = xyz[np.asarray(coarse_index, dtype=np.int64)]
    return {
        "coarse_index": coarse_index,
        "coarse_local_index": _tree_index(coarse, coarse, coarse_neighbours).astype(
            np.uint16, copy=False
        ),
        "interpolation_index": _tree_index(xyz, coarse, interpolation_neighbours).astype(
            np.uint16, copy=False
        ),
    }


def _array_manifest(path: Path) -> dict[str, Any]:
    value = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "relative_path": path.name,
        "shape": list(value.shape),
        "dtype": value.dtype.str,
        "sha256": _sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _open_memmap(path: Path, dtype: str, shape: tuple[int, ...]) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.dtype(dtype), shape=shape)


def _stage_descriptor(
    archive_root: Path,
    descriptor: Mapping[str, Any],
    stage_split: Path,
    index: int,
) -> dict[str, Any]:
    arrays, fps = planner.decode_descriptor(archive_root, descriptor)
    npz_path = stage_split / f"{index:04d}.npz"
    fps_path = stage_split / f"{index:04d}.fps_{POINT_COUNT}.npy"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    with npz_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    np.save(fps_path, np.asarray(fps, dtype=np.int64), allow_pickle=False)
    with np.load(npz_path, allow_pickle=False) as restored:
        if restored.files != list(arrays):
            raise RuntimeError(f"staging key-order mismatch: {npz_path}")
        for key in restored.files:
            if array_sha256(restored[key]) != array_sha256(arrays[key]):
                raise RuntimeError(f"staging round-trip mismatch: {npz_path}:{key}")
    restored_fps = np.load(fps_path, allow_pickle=False)
    if array_sha256(restored_fps) != array_sha256(np.asarray(fps, dtype=np.int64)):
        raise RuntimeError(f"staging FPS round-trip mismatch: {fps_path}")
    metadata = dict(descriptor["metadata"])
    return {
        "selection_index": int(index),
        "record_key": str(descriptor["record_key"]),
        "pair_id": str(metadata.get("pair_id", "")),
        "pair_role": str(metadata.get("pair_role", "")),
        "op_type": str(metadata.get("op_type", "")),
        "selection_stratum": str(descriptor["selection_stratum"]),
        "reserved_reference_pair": bool(descriptor["reserved_reference_pair"]),
        "npz_path": str(npz_path.resolve()),
        "fps_path": str(fps_path.resolve()),
        "npz_sha256": _sha256_file(npz_path),
        "fps_sha256": _sha256_file(fps_path),
        "source_case_name": str(metadata.get("source_case_name", "")),
        "source_export_path": str(metadata.get("source_export_path", "")),
    }


def _stage_class(
    archive_root: Path,
    class_payload: Mapping[str, Any],
    stage_class: Path,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val"):
        rows: list[dict[str, Any]] = []
        for index, descriptor in enumerate(class_payload[split]["rows"]):
            rows.append(
                _stage_descriptor(
                    archive_root,
                    descriptor,
                    stage_class / split,
                    index,
                )
            )
            print(
                f"[e3rmf-stage] class={descriptor['class_name']} split={split} "
                f"row={index + 1}/{len(class_payload[split]['rows'])}",
                flush=True,
            )
        if len(rows) != 192:
            raise RuntimeError(f"staging {split} row count {len(rows)} != 192")
        output[split] = rows
    return output


def _load_staged_arrays(row: Mapping[str, Any]) -> dict[str, np.ndarray]:
    with np.load(Path(row["npz_path"]), allow_pickle=False) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def _build_reference_cache(
    args: argparse.Namespace,
    output_root: Path,
) -> tuple[dict[str, np.ndarray], Any]:
    helper = argparse.Namespace(
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.reference_contract_document),
    )
    (
        checkpoint,
        _,
        reference_ids,
        reference_points,
        _,
        _,
        _,
        frame,
    ) = reference_cache._reference_context(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("normal reference checkpoint reports real-anomaly use")
    references = np.stack(
        [frame.transform_points(np.asarray(row, dtype=np.float32)) for row in reference_points]
    ).astype(np.float32)
    if references.shape != (4, POINT_COUNT, 3):
        raise RuntimeError(f"unexpected authoritative reference shape: {references.shape}")
    local_rows: list[np.ndarray] = []
    coarse_rows: list[np.ndarray] = []
    coarse_local_rows: list[np.ndarray] = []
    interpolation_rows: list[np.ndarray] = []
    for xyz in references:
        hierarchy = hierarchy_indices_numpy(
            xyz,
            coarse_points=COARSE_POINTS,
            coarse_neighbours=COARSE_NEIGHBOURS,
            interpolation_neighbours=INTERPOLATION_NEIGHBOURS,
        )
        local_rows.append(_tree_index(xyz, xyz, FULL_NEIGHBOURS))
        coarse_rows.append(hierarchy["coarse_index"])
        coarse_local_rows.append(hierarchy["coarse_local_index"])
        interpolation_rows.append(hierarchy["interpolation_index"])
    output_root.mkdir(parents=True, exist_ok=False)
    values = {
        "xyz": references,
        "local": np.stack(local_rows).astype(np.uint16),
        "coarse": np.stack(coarse_rows).astype(np.uint16),
        "coarse_local": np.stack(coarse_local_rows).astype(np.uint16),
        "interpolation": np.stack(interpolation_rows).astype(np.uint16),
    }
    for name, value in values.items():
        np.save(output_root / f"{name}.npy", value, allow_pickle=False)
    _write_json(
        output_root / "manifest.json",
        {
            "format": FORMAT,
            "source": "authoritative_aligned_normal_references",
            "class_name": str(args.class_name),
            "records": 4,
            "point_count": POINT_COUNT,
            "reference_ids": [str(value) for value in reference_ids],
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": _sha256_file(Path(args.checkpoint)),
            "reference_contract_document": str(Path(args.reference_contract_document).resolve()),
            "reference_contract_sha256": _sha256_file(Path(args.reference_contract_document)),
            "files": {name: _array_manifest(output_root / f"{name}.npy") for name in values},
            "official_anomaly_labels_loaded": False,
        },
    )
    return values, frame


def _split_stores(output_root: Path, rows: int) -> dict[str, np.memmap]:
    return {
        "xyz": _open_memmap(output_root / "xyz.npy", "<f4", (rows, POINT_COUNT, 3)),
        "labels": _open_memmap(output_root / "labels.npy", "u1", (rows, POINT_COUNT)),
        "local": _open_memmap(
            output_root / "local.npy", "<u2", (rows, POINT_COUNT, FULL_NEIGHBOURS)
        ),
        "coarse": _open_memmap(output_root / "coarse.npy", "<u2", (rows, COARSE_POINTS)),
        "coarse_local": _open_memmap(
            output_root / "coarse_local.npy",
            "<u2",
            (rows, COARSE_POINTS, COARSE_NEIGHBOURS),
        ),
        "interpolation": _open_memmap(
            output_root / "interpolation.npy",
            "<u2",
            (rows, POINT_COUNT, INTERPOLATION_NEIGHBOURS),
        ),
        "cross": _open_memmap(
            output_root / "cross.npy",
            "<u2",
            (rows, 4, POINT_COUNT, REFERENCE_NEIGHBOURS),
        ),
    }


def _anomaly_fps(staged_rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        str(row["pair_id"]): np.load(Path(row["fps_path"]), allow_pickle=False)
        for row in staged_rows
        if str(row["pair_role"]) == "anomaly"
    }


def _fixed_k1_magnitudes(
    xyz: np.ndarray,
    references: np.ndarray,
    cross: np.ndarray,
) -> np.ndarray:
    rows = []
    for reference_index, reference in enumerate(references):
        nearest = np.asarray(cross[reference_index, :, 0], dtype=np.int64)
        rows.append(np.linalg.norm(reference[nearest] - xyz, axis=1))
    return np.min(np.stack(rows, axis=0), axis=0).astype(np.float32)


def frozen_baseline_sigma(values: np.ndarray) -> float:
    row = np.asarray(values, dtype=np.float64).reshape(-1)
    row = row[np.isfinite(row)]
    if row.size == 0:
        raise ValueError("baseline sample is empty")
    return max(float(np.quantile(row, 0.75)), 1.0e-4)


def exact_pair_change_labels(
    anomaly_xyz: np.ndarray,
    clean_xyz: np.ndarray,
) -> np.ndarray:
    anomaly = np.asarray(anomaly_xyz, dtype=np.float32)
    clean = np.asarray(clean_xyz, dtype=np.float32)
    if anomaly.shape != clean.shape or anomaly.ndim != 2 or anomaly.shape[1] != 3:
        raise ValueError("exact pair-change geometry must be matching Nx3 arrays")
    exact = np.any(anomaly != clean, axis=1)
    if not bool(exact.any()):
        raise RuntimeError("selected anomaly pair has no exact geometric change")
    return exact.astype(np.uint8)


def historical_core_overlap_audit(
    historical_core: np.ndarray,
    exact_change: np.ndarray,
) -> dict[str, int | bool]:
    core = np.asarray(historical_core, dtype=np.uint8).reshape(-1) > 0
    exact = np.asarray(exact_change, dtype=np.uint8).reshape(-1) > 0
    if core.shape != exact.shape:
        raise ValueError("historical core length does not match exact-change labels")
    intersection = core & exact
    excess = core & ~exact
    missing = exact & ~core
    return {
        "historical_core_positive_points": int(core.sum()),
        "exact_change_positive_points": int(exact.sum()),
        "historical_core_intersection_points": int(intersection.sum()),
        "historical_core_excess_points": int(excess.sum()),
        "exact_change_not_in_historical_core_points": int(missing.sum()),
        "historical_core_subset_of_exact_change": not bool(excess.any()),
    }


def _build_split_cache(
    split: str,
    staged_rows: Sequence[Mapping[str, Any]],
    references: Mapping[str, np.ndarray],
    frame: Any,
    output_root: Path,
) -> None:
    output_root.mkdir(parents=True, exist_ok=False)
    stores = _split_stores(output_root, len(staged_rows))
    anomaly_fps = _anomaly_fps(staged_rows)
    reference_xyz = np.asarray(references["xyz"], dtype=np.float32)
    metadata_rows: list[dict[str, Any]] = []
    residual_samples: list[np.ndarray] = []
    sampled_pair_xyz: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    historical_pair_core: dict[str, np.ndarray] = {}
    for index, row in enumerate(staged_rows):
        arrays = _load_staged_arrays(row)
        role = str(row["pair_role"])
        pair_id = str(row["pair_id"])
        own_fps = np.load(Path(row["fps_path"]), allow_pickle=False)
        fps = anomaly_fps[pair_id] if role in {"anomaly", "clean"} else own_fps
        xyz, labels = _sample_record(arrays, fps)
        if role == "anomaly" and not bool(labels.any()):
            raise RuntimeError(f"selected anomaly has no FPS positives: {pair_id}")
        if role != "anomaly" and bool(labels.any()):
            raise RuntimeError(f"normal row has positive labels: {pair_id}/{role}")
        if role in {"anomaly", "clean"}:
            sampled_pair_xyz[pair_id][role] = np.asarray(xyz, dtype=np.float32).copy()
            if role == "anomaly":
                historical_pair_core[pair_id] = labels.copy()
        xyz = frame.transform_points(xyz).astype(np.float32)
        hierarchy = hierarchy_indices_numpy(
            xyz,
            coarse_points=COARSE_POINTS,
            coarse_neighbours=COARSE_NEIGHBOURS,
            interpolation_neighbours=INTERPOLATION_NEIGHBOURS,
        )
        local = _tree_index(xyz, xyz, FULL_NEIGHBOURS)
        cross = np.stack(
            [_tree_index(xyz, reference, REFERENCE_NEIGHBOURS) for reference in reference_xyz]
        ).astype(np.uint16)
        stores["xyz"][index] = xyz
        stores["labels"][index] = labels
        stores["local"][index] = local
        stores["coarse"][index] = hierarchy["coarse_index"]
        stores["coarse_local"][index] = hierarchy["coarse_local_index"]
        stores["interpolation"][index] = hierarchy["interpolation_index"]
        stores["cross"][index] = cross
        active = True
        metadata_rows.append(
            {
                "index": index,
                "record_key": row["record_key"],
                "pair_id": pair_id,
                "pair_role": role,
                "op_type": row["op_type"],
                "selection_stratum": row["selection_stratum"],
                "legacy_reserved_reference_flag": bool(row["reserved_reference_pair"]),
                "active_for_training": active,
                "positive_points": int(labels.sum()),
                "source_case_name": row["source_case_name"],
                "source_export_path": row["source_export_path"],
            }
        )
        if split == "train" and active and role in {"clean", "negative"}:
            residual_samples.append(_fixed_k1_magnitudes(xyz, reference_xyz, cross)[::16])
        print(
            f"[e3rmf-cache] split={split} row={index + 1}/{len(staged_rows)}",
            flush=True,
        )
    metadata_by_pair_role = {
        (str(row["pair_id"]), str(row["pair_role"])): row
        for row in metadata_rows
        if str(row["pair_role"]) in {"anomaly", "clean"}
    }
    for pair_id, pair_xyz in sampled_pair_xyz.items():
        if set(pair_xyz) != {"anomaly", "clean"}:
            raise RuntimeError(f"incomplete sampled pair geometry: {pair_id}")
        historical = historical_pair_core[pair_id]
        exact = exact_pair_change_labels(pair_xyz["anomaly"], pair_xyz["clean"])
        historical_audit = historical_core_overlap_audit(historical, exact)
        anomaly_row = metadata_by_pair_role[(pair_id, "anomaly")]
        clean_row = metadata_by_pair_role[(pair_id, "clean")]
        anomaly_index = int(anomaly_row["index"])
        clean_index = int(clean_row["index"])
        stores["labels"][anomaly_index] = exact
        stores["labels"][clean_index] = 0
        if not np.array_equal(
            stores["xyz"][anomaly_index][exact == 0],
            stores["xyz"][clean_index][exact == 0],
        ):
            raise RuntimeError(f"outside exact-change geometry drift: {pair_id}")
        anomaly_row.update(
            {
                **historical_audit,
                "positive_points": int(exact.sum()),
            }
        )
        clean_row.update(
            {
                "historical_core_positive_points": 0,
                "exact_change_positive_points": 0,
                "historical_core_intersection_points": 0,
                "historical_core_excess_points": 0,
                "exact_change_not_in_historical_core_points": 0,
                "historical_core_subset_of_exact_change": True,
                "positive_points": 0,
            }
        )
    for store in stores.values():
        store.flush()
    if split == "train":
        np.save(
            output_root / "baseline_samples.npy",
            np.concatenate(residual_samples).astype(np.float32),
            allow_pickle=False,
        )
    _write_json(output_root / "rows.json", {"rows": metadata_rows})
    file_names = list(stores)
    if split == "train":
        file_names.append("baseline_samples")
    _write_json(
        output_root / "manifest.json",
        {
            "format": FORMAT,
            "split": split,
            "records": len(staged_rows),
            "point_count": POINT_COUNT,
            "graph_contract": GRAPH_CONTRACT,
            "active_records": sum(row["active_for_training"] for row in metadata_rows),
            "reserved_reference_records": 0,
            "pair_sampling": "anomaly_fps_applied_to_anomaly_and_clean",
            "point_label_rule": "exact_pair_shared_fps_xyz_inequality_v1",
            "historical_core_audit_contract": (
                "provenance_only_overlap_counts_no_subset_requirement_v1"
            ),
            "historical_core_used_for_point_labels": False,
            "historical_core_subset_required": False,
            "positive_records": sum(row["pair_role"] == "anomaly" for row in metadata_rows),
            "normal_records": sum(row["pair_role"] != "anomaly" for row in metadata_rows),
            "files": {name: _array_manifest(output_root / f"{name}.npy") for name in file_names},
            "rows_sha256": _sha256_file(output_root / "rows.json"),
            "official_labels_loaded": False,
        },
    )


def _verify_staged_class(
    archive_root: Path,
    class_payload: Mapping[str, Any],
    stage_class: Path,
) -> list[dict[str, Any]]:
    """Reverify every selected staged array/FPS against the immutable archive."""

    audit_rows: list[dict[str, Any]] = []
    for split in ("train", "val"):
        selected = [dict(row) for row in class_payload[split]["rows"]]
        for index, descriptor in enumerate(selected):
            npz_path = stage_class / split / f"{index:04d}.npz"
            fps_path = stage_class / split / f"{index:04d}.fps_{POINT_COUNT}.npy"
            if not npz_path.is_file() or not fps_path.is_file():
                raise FileNotFoundError(f"missing staged record: {npz_path} / {fps_path}")
            expected_arrays, expected_fps = planner.decode_descriptor(archive_root, descriptor)
            with np.load(npz_path, allow_pickle=False) as restored:
                if restored.files != list(expected_arrays):
                    raise RuntimeError(f"staged key-order drift: {npz_path}")
                for key in restored.files:
                    if array_sha256(restored[key]) != array_sha256(expected_arrays[key]):
                        raise RuntimeError(f"staged archive digest drift: {npz_path}:{key}")
            restored_fps = np.load(fps_path, allow_pickle=False)
            if array_sha256(restored_fps) != array_sha256(np.asarray(expected_fps, dtype=np.int64)):
                raise RuntimeError(f"staged FPS digest drift: {fps_path}")
            metadata = dict(descriptor["metadata"])
            audit_rows.append(
                {
                    "split": split,
                    "selection_index": index,
                    "record_key": str(descriptor["record_key"]),
                    "pair_id": str(metadata.get("pair_id", "")),
                    "pair_role": str(metadata.get("pair_role", "")),
                    "op_type": str(metadata.get("op_type", "")),
                    "selection_stratum": str(descriptor["selection_stratum"]),
                    "reserved_reference_pair": bool(descriptor["reserved_reference_pair"]),
                    "npz_sha256": _sha256_file(npz_path),
                    "fps_sha256": _sha256_file(fps_path),
                    "archive_arrays_verified": True,
                    "archive_fps_verified": True,
                }
            )
    _verify_stage_record_identities(audit_rows)
    return audit_rows


def _verify_stage_record_identities(rows: Sequence[Mapping[str, Any]]) -> None:
    """Validate identities in the namespace used by the immutable archives.

    Train and validation are separate archives and may legitimately reuse the
    same shard basename plus record-entry text. The frozen planner already
    rejects train/validation pair overlap, so staging identity is qualified by
    split instead of incorrectly treating ``record_key`` as globally unique.
    """

    if len(rows) != 384:
        raise RuntimeError("class staging must contain 384 verified records")
    identities = {(str(row["split"]), str(row["record_key"])) for row in rows}
    if len(identities) != 384:
        raise RuntimeError("class staging contains a duplicate split-qualified archive record")


def _verify_completed_class_cache(cache_class: Path) -> None:
    for relative in (
        Path("references/manifest.json"),
        Path("train/manifest.json"),
        Path("val/manifest.json"),
    ):
        path = cache_class / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != FORMAT:
            raise RuntimeError(f"class cache format drift: {path}")
        _verify_file_manifest(path.parent, payload["files"])
    train_manifest = json.loads(
        (cache_class / "train" / "manifest.json").read_text(encoding="utf-8")
    )
    validation_manifest = json.loads(
        (cache_class / "val" / "manifest.json").read_text(encoding="utf-8")
    )
    reference_manifest = json.loads(
        (cache_class / "references" / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        int(train_manifest.get("records", -1)) != 192
        or int(train_manifest.get("active_records", -1)) != 192
        or int(train_manifest.get("reserved_reference_records", -1)) != 0
        or int(validation_manifest.get("records", -1)) != 192
        or int(reference_manifest.get("records", -1)) != 4
        or reference_manifest.get("source") != "authoritative_aligned_normal_references"
    ):
        raise RuntimeError(f"class cache contract drift: {cache_class}")
    for split in ("train", "val"):
        split_root = cache_class / split
        rows = json.loads((split_root / "rows.json").read_text(encoding="utf-8"))["rows"]
        xyz = np.load(split_root / "xyz.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(split_root / "labels.npy", mmap_mode="r", allow_pickle=False)
        _audit_pair_alignment(xyz, labels, rows)


def _existing_staged_rows(
    class_payload: Mapping[str, Any],
    stage_class: Path,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val"):
        rows: list[dict[str, Any]] = []
        for index, descriptor in enumerate(class_payload[split]["rows"]):
            metadata = dict(descriptor["metadata"])
            npz_path = stage_class / split / f"{index:04d}.npz"
            fps_path = stage_class / split / f"{index:04d}.fps_{POINT_COUNT}.npy"
            if not npz_path.is_file() or not fps_path.is_file():
                raise FileNotFoundError(f"missing staged record: {npz_path} / {fps_path}")
            rows.append(
                {
                    "selection_index": int(index),
                    "record_key": str(descriptor["record_key"]),
                    "pair_id": str(metadata.get("pair_id", "")),
                    "pair_role": str(metadata.get("pair_role", "")),
                    "op_type": str(metadata.get("op_type", "")),
                    "selection_stratum": str(descriptor["selection_stratum"]),
                    "reserved_reference_pair": bool(descriptor["reserved_reference_pair"]),
                    "npz_path": str(npz_path.resolve()),
                    "fps_path": str(fps_path.resolve()),
                    "npz_sha256": _sha256_file(npz_path),
                    "fps_sha256": _sha256_file(fps_path),
                    "source_case_name": str(metadata.get("source_case_name", "")),
                    "source_export_path": str(metadata.get("source_export_path", "")),
                }
            )
        if len(rows) != 192:
            raise RuntimeError(f"existing staging {split} row count {len(rows)} != 192")
        output[split] = rows
    return output


def rebuild_class_cache_from_staging(args: argparse.Namespace) -> Path:
    """Repack a partial class cache from already verified immutable staging."""

    selection = _load_selection(Path(args.selection))
    archive_root = Path(args.archive_root).resolve()
    if str(archive_root) != str(selection["archive_root"]):
        raise RuntimeError("archive root differs from frozen selection")
    class_name = str(args.class_name)
    class_payload = selection["class_payload"][class_name]
    cache_class = Path(args.cache_root).resolve() / class_name
    stage_class = Path(args.staging_root).resolve() / class_name
    if not cache_class.is_dir() or not stage_class.is_dir():
        raise FileNotFoundError(f"missing partial cache/staging: {cache_class} / {stage_class}")
    if (cache_class / "class_manifest.json").exists():
        raise FileExistsError(f"class cache is already finalized: {cache_class}")

    audit_rows = _verify_staged_class(archive_root, class_payload, stage_class)
    staged = _existing_staged_rows(class_payload, stage_class)
    invalid_cache = cache_class.with_name(
        cache_class.name + f".engineering-invalid-before-repack-{os.getpid()}"
    )
    if invalid_cache.exists():
        raise FileExistsError(invalid_cache)
    os.replace(cache_class, invalid_cache)
    cache_class.mkdir(parents=True, exist_ok=False)
    references, frame = _build_reference_cache(args, cache_class / "references")
    _build_split_cache("train", staged["train"], references, frame, cache_class / "train")
    _build_split_cache("val", staged["val"], references, frame, cache_class / "val")
    _verify_completed_class_cache(cache_class)
    _write_json(
        cache_class / "rehydration_audit.json",
        {
            "format": FORMAT,
            "class_name": class_name,
            "verified_records": len(audit_rows),
            "archive_array_digests_verified": True,
            "archive_fps_digests_verified": True,
            "staging_npz_roundtrip_verified": True,
            "packed_cache_verified": True,
            "recovered_from_verified_staging": True,
            "engineering_invalid_partial_cache": str(invalid_cache.resolve()),
            "rows": audit_rows,
        },
    )
    class_manifest = {
        "format": FORMAT,
        "class_name": class_name,
        "selection_sha256": _sha256_file(Path(args.selection)),
        "graph_contract": GRAPH_CONTRACT,
        "reference_manifest_sha256": _sha256_file(cache_class / "references" / "manifest.json"),
        "train_manifest_sha256": _sha256_file(cache_class / "train" / "manifest.json"),
        "validation_manifest_sha256": _sha256_file(cache_class / "val" / "manifest.json"),
        "rehydration_audit_sha256": _sha256_file(cache_class / "rehydration_audit.json"),
        "staging_root": str(stage_class.resolve()),
        "staging_retained": True,
        "reference_source": "authoritative_aligned_normal_references",
        "pair_sampling": "anomaly_fps_applied_to_anomaly_and_clean",
        "recovered_from_completed_cache_stage": False,
        "recovered_from_verified_staging": True,
        "engineering_invalid_partial_cache": str(invalid_cache.resolve()),
        "official_labels_loaded": False,
    }
    _write_json(cache_class / "class_manifest.json", class_manifest)
    print(cache_class / "class_manifest.json", flush=True)
    return cache_class / "class_manifest.json"


def finalize_class_cache(args: argparse.Namespace) -> Path:
    """Resume only the terminal audit/manifest/release stage for one class."""

    selection = _load_selection(Path(args.selection))
    archive_root = Path(args.archive_root).resolve()
    if str(archive_root) != str(selection["archive_root"]):
        raise RuntimeError("archive root differs from frozen selection")
    class_name = str(args.class_name)
    cache_class = Path(args.cache_root).resolve() / class_name
    stage_class = Path(args.staging_root).resolve() / class_name
    class_manifest_path = cache_class / "class_manifest.json"
    if class_manifest_path.exists():
        raise FileExistsError(f"class cache is already finalized: {class_manifest_path}")
    if not cache_class.is_dir() or not stage_class.is_dir():
        raise FileNotFoundError(f"missing partial cache/staging: {cache_class} / {stage_class}")
    _verify_completed_class_cache(cache_class)
    audit_rows = _verify_staged_class(
        archive_root,
        selection["class_payload"][class_name],
        stage_class,
    )
    audit_payload = {
        "format": FORMAT,
        "class_name": class_name,
        "verified_records": len(audit_rows),
        "archive_array_digests_verified": True,
        "archive_fps_digests_verified": True,
        "staging_npz_roundtrip_verified": True,
        "packed_cache_verified": True,
        "rows": audit_rows,
    }
    _write_json(cache_class / "rehydration_audit.json", audit_payload)
    class_manifest = {
        "format": FORMAT,
        "class_name": class_name,
        "selection_sha256": _sha256_file(Path(args.selection)),
        "graph_contract": GRAPH_CONTRACT,
        "reference_manifest_sha256": _sha256_file(cache_class / "references" / "manifest.json"),
        "train_manifest_sha256": _sha256_file(cache_class / "train" / "manifest.json"),
        "validation_manifest_sha256": _sha256_file(cache_class / "val" / "manifest.json"),
        "rehydration_audit_sha256": _sha256_file(cache_class / "rehydration_audit.json"),
        "staging_root": str(stage_class.resolve()),
        "staging_retained": True,
        "reference_source": "authoritative_aligned_normal_references",
        "pair_sampling": "anomaly_fps_applied_to_anomaly_and_clean",
        "recovered_from_completed_cache_stage": True,
        "official_labels_loaded": False,
    }
    _write_json(class_manifest_path, class_manifest)
    print(class_manifest_path, flush=True)
    return class_manifest_path


def build_class_cache(args: argparse.Namespace) -> Path:
    selection = _load_selection(Path(args.selection))
    archive_root = Path(args.archive_root).resolve()
    if str(archive_root) != str(selection["archive_root"]):
        raise RuntimeError("archive root differs from frozen selection")
    class_name = str(args.class_name)
    class_payload = selection["class_payload"][class_name]
    cache_class = Path(args.cache_root).resolve() / class_name
    stage_class = Path(args.staging_root).resolve() / class_name
    if cache_class.exists() or stage_class.exists():
        raise FileExistsError(f"refusing existing class cache/staging: {class_name}")
    stage_class.mkdir(parents=True, exist_ok=False)
    cache_class.mkdir(parents=True, exist_ok=False)
    try:
        staged = _stage_class(archive_root, class_payload, stage_class)
        references, frame = _build_reference_cache(args, cache_class / "references")
        _build_split_cache("train", staged["train"], references, frame, cache_class / "train")
        _build_split_cache("val", staged["val"], references, frame, cache_class / "val")
        _verify_completed_class_cache(cache_class)
        audit_rows = _verify_staged_class(archive_root, class_payload, stage_class)
        _write_json(
            cache_class / "rehydration_audit.json",
            {
                "format": FORMAT,
                "class_name": class_name,
                "verified_records": len(audit_rows),
                "archive_array_digests_verified": True,
                "archive_fps_digests_verified": True,
                "staging_npz_roundtrip_verified": True,
                "packed_cache_verified": True,
                "rows": audit_rows,
            },
        )
        _write_json(
            cache_class / "class_manifest.json",
            {
                "format": FORMAT,
                "class_name": class_name,
                "selection_sha256": _sha256_file(Path(args.selection)),
                "graph_contract": GRAPH_CONTRACT,
                "reference_manifest_sha256": _sha256_file(
                    cache_class / "references" / "manifest.json"
                ),
                "train_manifest_sha256": _sha256_file(cache_class / "train" / "manifest.json"),
                "validation_manifest_sha256": _sha256_file(cache_class / "val" / "manifest.json"),
                "rehydration_audit_sha256": _sha256_file(cache_class / "rehydration_audit.json"),
                "staging_root": str(stage_class.resolve()),
                "staging_retained": True,
                "reference_source": "authoritative_aligned_normal_references",
                "pair_sampling": "anomaly_fps_applied_to_anomaly_and_clean",
                "recovered_from_completed_cache_stage": False,
                "official_labels_loaded": False,
            },
        )
    except Exception:
        # Failed staging is intentionally retained for forensic inspection.
        raise
    result = cache_class / "class_manifest.json"
    print(result, flush=True)
    return result


def finalize_cache(args: argparse.Namespace) -> Path:
    selection = _load_selection(Path(args.selection))
    cache_root = Path(args.cache_root).resolve()
    class_manifests: dict[str, Any] = {}
    baseline_rows: list[np.ndarray] = []
    for class_name in args.classes:
        path = cache_root / class_name / "class_manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != FORMAT or payload.get("class_name") != class_name:
            raise RuntimeError(f"invalid class manifest: {path}")
        class_manifests[class_name] = {
            "path": str(path.resolve()),
            "sha256": _sha256_file(path),
        }
        baseline_rows.append(np.load(cache_root / class_name / "train" / "baseline_samples.npy"))
    baseline_samples = np.concatenate(baseline_rows)
    baseline_sigma = frozen_baseline_sigma(baseline_samples)
    output = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED",
        "selection": str(Path(args.selection).resolve()),
        "selection_sha256": _sha256_file(Path(args.selection)),
        "classes": list(args.classes),
        "class_count": len(args.classes),
        "train_records": len(args.classes) * 192,
        "validation_records": len(args.classes) * 192,
        "active_train_records": len(args.classes) * 192,
        "active_train_pairs_per_class": 64,
        "scan_hard_normals_per_class": 64,
        "reference_pairs_per_class": 0,
        "stage_a_normal_units": len(args.classes) * 128,
        "stage_b_units": len(args.classes) * 128,
        "reference_source": "authoritative_aligned_normal_references",
        "pair_sampling": "anomaly_fps_applied_to_anomaly_and_clean",
        "staging_retained": True,
        "point_count": POINT_COUNT,
        "graph_contract": GRAPH_CONTRACT,
        "baseline_sigma": baseline_sigma,
        "baseline_sigma_rule": "all_class_active_train_normal_minimum_over_four_k1_magnitude_q75_floor1e4_v1",
        "baseline_sample_count": int(baseline_samples.size),
        "class_manifests": class_manifests,
        "archive_summary_sha256": selection["archive_summary_sha256"],
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), output)
    print(args.output, flush=True)
    return Path(args.output)


def _verify_file_manifest(root: Path, rows: Mapping[str, Any]) -> None:
    for row in rows.values():
        path = root / str(row["relative_path"])
        if _sha256_file(path) != str(row["sha256"]):
            raise RuntimeError(f"cache file SHA drift: {path}")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        if list(value.shape) != list(row["shape"]) or value.dtype.str != str(row["dtype"]):
            raise RuntimeError(f"cache file schema drift: {path}")


def _audit_pair_alignment(
    xyz: np.ndarray,
    labels: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row["pair_role"]) in {"anomaly", "clean"}:
            grouped[str(row["pair_id"])].append(row)
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2 or {row["pair_role"] for row in pair_rows} != {
            "anomaly",
            "clean",
        }:
            raise RuntimeError(f"incomplete packed pair: {pair_id}")
        anomaly = next(row for row in pair_rows if row["pair_role"] == "anomaly")
        clean = next(row for row in pair_rows if row["pair_role"] == "clean")
        anomaly_index = int(anomaly["index"])
        clean_index = int(clean["index"])
        mask = labels[anomaly_index].astype(bool)
        if not bool(mask.any()) or bool(labels[clean_index].any()):
            raise RuntimeError(f"packed pair label drift: {pair_id}")
        if not np.array_equal(xyz[anomaly_index][~mask], xyz[clean_index][~mask]):
            raise RuntimeError(f"pair-shared FPS/far geometry drift: {pair_id}")


def _audit_graph_samples(class_root: Path, split: str) -> int:
    root = class_root / split
    xyz = np.load(root / "xyz.npy", mmap_mode="r", allow_pickle=False)
    local = np.load(root / "local.npy", mmap_mode="r", allow_pickle=False)
    coarse = np.load(root / "coarse.npy", mmap_mode="r", allow_pickle=False)
    coarse_local = np.load(root / "coarse_local.npy", mmap_mode="r", allow_pickle=False)
    interpolation = np.load(root / "interpolation.npy", mmap_mode="r", allow_pickle=False)
    cross = np.load(root / "cross.npy", mmap_mode="r", allow_pickle=False)
    references = np.load(class_root / "references" / "xyz.npy", mmap_mode="r", allow_pickle=False)
    sampled = sorted({0, len(xyz) // 2, len(xyz) - 1})
    for index in sampled:
        current = np.asarray(xyz[index])
        if not np.array_equal(local[index], _tree_index(current, current, FULL_NEIGHBOURS)):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: local KNN drift")
        hierarchy = hierarchy_indices_numpy(
            current,
            coarse_points=COARSE_POINTS,
            coarse_neighbours=COARSE_NEIGHBOURS,
            interpolation_neighbours=INTERPOLATION_NEIGHBOURS,
        )
        if not np.array_equal(coarse[index], hierarchy["coarse_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: FPS drift")
        if not np.array_equal(coarse_local[index], hierarchy["coarse_local_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: coarse KNN drift")
        if not np.array_equal(interpolation[index], hierarchy["interpolation_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: interpolation drift")
        expected_cross = np.stack(
            [_tree_index(current, reference, REFERENCE_NEIGHBOURS) for reference in references]
        )
        if not np.array_equal(cross[index], expected_cross):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: cross KNN drift")
    return len(sampled)


def audit_cache(args: argparse.Namespace) -> Path:
    _load_selection(Path(args.selection))
    cache_root = Path(args.cache_root).resolve()
    staging_root = Path(args.staging_root).resolve()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("status") != "COMPLETE / PASSED":
        raise RuntimeError("global E3-RMF cache manifest is incomplete")
    per_class: dict[str, Any] = {}
    for class_name in args.classes:
        class_root = cache_root / class_name
        class_manifest = json.loads(
            (class_root / "class_manifest.json").read_text(encoding="utf-8")
        )
        if class_manifest.get("staging_retained") is not True:
            raise RuntimeError(f"{class_name}: staging retention contract drift")
        if not (staging_root / class_name).is_dir():
            raise FileNotFoundError(staging_root / class_name)
        references_manifest = json.loads(
            (class_root / "references" / "manifest.json").read_text(encoding="utf-8")
        )
        if references_manifest.get("source") != "authoritative_aligned_normal_references":
            raise RuntimeError(f"{class_name}: authoritative reference drift")
        _verify_file_manifest(class_root / "references", references_manifest["files"])
        class_summary: dict[str, Any] = {}
        for split in ("train", "val"):
            split_root = class_root / split
            split_manifest = json.loads((split_root / "manifest.json").read_text(encoding="utf-8"))
            _verify_file_manifest(split_root, split_manifest["files"])
            rows = json.loads((split_root / "rows.json").read_text(encoding="utf-8"))["rows"]
            xyz = np.load(split_root / "xyz.npy", mmap_mode="r", allow_pickle=False)
            labels = np.load(split_root / "labels.npy", mmap_mode="r", allow_pickle=False)
            if len(rows) != 192 or xyz.shape != (192, POINT_COUNT, 3):
                raise RuntimeError(f"{class_name}/{split}: packed row/XYZ drift")
            _audit_pair_alignment(xyz, labels, rows)
            pair_count = len(
                {row["pair_id"] for row in rows if row["pair_role"] in {"anomaly", "clean"}}
            )
            expected_pairs = 64 if split == "train" else 96
            if pair_count != expected_pairs:
                raise RuntimeError(f"{class_name}/{split}: pair-count drift")
            class_summary[split] = {
                "records": len(rows),
                "pairs": pair_count,
                "scan_hard": sum(row["pair_role"] == "negative" for row in rows),
                "positive_points": int(labels.sum()),
                "graph_replay_rows": _audit_graph_samples(class_root, split),
            }
        per_class[class_name] = class_summary
    output = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED",
        "selection_sha256": _sha256_file(Path(args.selection)),
        "manifest_sha256": _sha256_file(Path(args.manifest)),
        "classes": list(args.classes),
        "train_records": len(args.classes) * 192,
        "validation_records": len(args.classes) * 192,
        "pair_shared_anomaly_fps": True,
        "authoritative_reference_contract_shared_across_train_and_real3d": True,
        "archive_array_digests_verified": True,
        "staging_retained": True,
        "raw_xyz_only": True,
        "graph_contract": GRAPH_CONTRACT,
        "per_class": per_class,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), output)
    print(args.output, flush=True)
    return Path(args.output)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.command == "build-class":
        build_class_cache(args)
    elif args.command == "finalize-class":
        finalize_class_cache(args)
    elif args.command == "rebuild-class-from-staging":
        rebuild_class_cache_from_staging(args)
    elif args.command == "finalize":
        finalize_cache(args)
    elif args.command == "audit":
        audit_cache(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
