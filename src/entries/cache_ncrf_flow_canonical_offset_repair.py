# ruff: noqa: UP035, UP038, UP045
#!/usr/bin/env python3
"""Cache raw-XYZ F-COR patch pairs without opening official Real3D data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.flow_canonical_offset_repair import (  # noqa: E402
    REFERENCE_COUNT,
    build_reference_patch_frame,
    canonical_inverse_offset,
    deterministic_active_anchors,
)
from core.phase5_ad.po3ad_norm_as import paper_norm_as  # noqa: E402
from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    ArchiveRecordRef,
)
from entries import cache_ncrf_paired_counterfactual_data_description_q500 as pcdd  # noqa: E402
from entries import cache_ncrf_physical_patches as physical_cache  # noqa: E402
from entries import cache_ncrf_po3ad_paper_patches as paper_cache  # noqa: E402

FORMAT = "fcor_raw_xyz_patch_cache_v1"
GENERATORS = ("F", "P-paper")
PATCH_POINTS = 256
ANCHORS_PER_RECORD = 2
SELECTION_SEED = 20260729
DEFAULT_CLASSES = pcdd.DEFAULT_CLASSES


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", choices=DEFAULT_CLASSES, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--feature-contract-document", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--patch-points", type=int, default=PATCH_POINTS)
    parser.add_argument("--anchors-per-record", type=int, default=ANCHORS_PER_RECORD)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _sanitize(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _save_torch(path: Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(output)
    return output


def _validate_args(args: argparse.Namespace) -> None:
    if int(args.selection_seed) != SELECTION_SEED:
        raise ValueError("F-COR Q500 order is frozen to selection seed 20260729")
    if int(args.patch_points) != PATCH_POINTS:
        raise ValueError("F-COR patch size is frozen to 256")
    if int(args.anchors_per_record) != ANCHORS_PER_RECORD:
        raise ValueError("F-COR is frozen to two active anchors per record")
    worker_index, worker_count = int(args.worker_index), int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")
    for path in (
        args.archive_root,
        args.checkpoint,
        args.aligned_root,
        args.upstream_code_root,
        args.feature_contract_document,
    ):
        if not Path(path).exists():
            raise FileNotFoundError(path)


def _reference_context(args: argparse.Namespace):
    helper = argparse.Namespace(
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.feature_contract_document),
    )
    checkpoint, config, reference_ids, references, _ = pcdd._feature_builder(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("reference checkpoint reports real-anomaly use")
    if len(references) != REFERENCE_COUNT:
        raise RuntimeError("F-COR requires exactly four aligned normal references")
    points = [np.ascontiguousarray(np.asarray(row.points, dtype=np.float32)) for row in references]
    normals = [
        np.ascontiguousarray(np.asarray(row.normals, dtype=np.float32)) for row in references
    ]
    for index, (xyz, normal) in enumerate(zip(points, normals)):
        if xyz.ndim != 2 or xyz.shape[1] != 3 or normal.shape != xyz.shape:
            raise RuntimeError(f"invalid normal reference {index}: {xyz.shape}/{normal.shape}")
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(normal)):
            raise RuntimeError(f"normal reference {index} is non-finite")
    trees = [cKDTree(row) for row in points]
    center = np.mean(np.stack([row.mean(axis=0) for row in points]), axis=0).astype(np.float32)
    shared_frame = build_reference_patch_frame(
        center,
        np.stack(points).astype(np.float32),
        reference_object_center=center,
    )
    return (
        checkpoint,
        config,
        tuple(reference_ids),
        points,
        normals,
        trees,
        center,
        shared_frame,
    )


def _assigned_records(
    args: argparse.Namespace,
) -> tuple[list[ArchiveRecordRef], dict[tuple[str, int], int]]:
    selected, rank_by_identity = pcdd._selected_refs(
        Path(args.archive_root),
        class_name=str(args.class_name),
        split=str(args.split),
        selection_seed=int(args.selection_seed),
    )
    assigned = [
        row
        for row in selected
        if rank_by_identity[(str(row.shard_path.resolve()), int(row.local_index))]
        % int(args.worker_count)
        == int(args.worker_index)
    ]
    return assigned, rank_by_identity


def _paper_seed(class_name: str, split: str, rank: int, pair_id: str) -> int:
    return paper_cache._record_seed(
        SELECTION_SEED,
        str(class_name),
        str(split),
        int(rank),
        str(pair_id),
    )


def _query_geometry(
    generator: str,
    *,
    class_name: str,
    split: str,
    rank: int,
    pair_id: str,
    flow_points: np.ndarray,
    clean_points: np.ndarray,
    clean_normals: np.ndarray,
    flow_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if generator == "F":
        query = np.asarray(flow_points, dtype=np.float32)
        active = np.asarray(flow_labels, dtype=np.uint8).reshape(-1) > 0
        core = active.copy()
        if not np.any(active):
            active = np.linalg.norm(query - clean_points, axis=1) > 1.0e-8
        return query, active, core
    paper = paper_norm_as(
        clean_points,
        clean_normals,
        seed=_paper_seed(class_name, split, rank, pair_id),
        patch_count=64,
        beta_min=0.06,
        beta_max=0.12,
    )
    query = np.asarray(paper.points, dtype=np.float32)
    active = np.asarray(paper.active_mask, dtype=bool).reshape(-1)
    return query, active, active.copy()


def _point_weights(
    generator: str,
    query_points: np.ndarray,
    clean_points: np.ndarray,
    core_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    displacement = np.linalg.norm(clean_points - query_points, axis=1)
    changed = displacement > 1.0e-8
    if not np.any(changed):
        raise RuntimeError("synthetic record has no moved points")
    q95 = max(float(np.quantile(displacement[changed], 0.95)), 1.0e-8)
    if generator == "P-paper":
        weight = changed.astype(np.float32)
    else:
        weight = np.zeros_like(displacement, dtype=np.float32)
        support = changed & ~np.asarray(core_mask, dtype=bool)
        weight[support] = 0.15 + 0.55 * np.clip(displacement[support] / q95, 0.0, 1.0)
        weight[np.asarray(core_mask, dtype=bool)] = 1.0
    return weight, q95


def _nearest_patch(tree: cKDTree, anchor: np.ndarray, count: int) -> np.ndarray:
    _, index = tree.query(np.asarray(anchor, dtype=np.float32), k=int(count), workers=1)
    output = np.asarray(index, dtype=np.int64).reshape(-1)
    if output.size != int(count) or np.unique(output).size != output.size:
        raise RuntimeError("raw XYZ patch extraction did not return unique fixed-size indices")
    return output


def _build_patch(
    *,
    generator: str,
    query_points: np.ndarray,
    clean_points: np.ndarray,
    clean_normals: np.ndarray,
    reference_points: Sequence[np.ndarray],
    reference_trees: Sequence[cKDTree],
    reference_center: np.ndarray,
    source_index: int,
    shared_frame: Any = None,
    anchor_index: int,
    object_weight: np.ndarray,
    object_core: np.ndarray,
) -> dict[str, Any]:
    anchor = np.asarray(clean_points[int(anchor_index)], dtype=np.float32)
    clean_tree = cKDTree(clean_points)
    patch_index = _nearest_patch(clean_tree, anchor, PATCH_POINTS)
    reference_index = [_nearest_patch(tree, anchor, PATCH_POINTS) for tree in reference_trees]
    reference_global = np.stack(
        [reference_points[row][reference_index[row]] for row in range(REFERENCE_COUNT)]
    ).astype(np.float32)
    frame = (
        shared_frame
        if shared_frame is not None
        else build_reference_patch_frame(
            anchor,
            reference_global,
            reference_object_center=reference_center,
        )
    )
    query_global = np.asarray(query_points[patch_index], dtype=np.float32)
    clean_global = np.asarray(clean_points[patch_index], dtype=np.float32)
    canonical_global, residual_global = canonical_inverse_offset(
        query_global,
        clean_global,
        np.asarray(clean_normals[patch_index], dtype=np.float32),
    )
    references_local = np.stack(
        [frame.transform_points(reference_global[row]) for row in range(REFERENCE_COUNT)]
    ).astype(np.float32)
    query_local = frame.transform_points(query_global)
    clean_local = frame.transform_points(clean_global)
    canonical_local = frame.transform_vectors(canonical_global)
    residual_local = frame.transform_vectors(residual_global)
    normal_query = references_local[int(source_index)]
    valid = np.ones((3, REFERENCE_COUNT), dtype=bool)
    valid[0, int(source_index)] = False
    valid[1, int(source_index)] = False
    valid[2, int(source_index)] = False
    row = {
        "query_roles": np.stack([query_local, clean_local, normal_query]).astype(np.float32),
        "references": references_local,
        "canonical_target": canonical_local,
        "residual_target": residual_local,
        "point_weight": np.asarray(object_weight[patch_index], dtype=np.float32),
        "core_mask": np.asarray(object_core[patch_index], dtype=bool),
        "reference_valid": valid,
        "patch_indices": patch_index,
        "anchor_index": int(anchor_index),
        "frame_scale": float(frame.scale),
        "frame_origin": np.asarray(frame.origin, dtype=np.float32),
        "frame_axes": np.asarray(frame.axes, dtype=np.float32),
    }
    for key in (
        "query_roles",
        "references",
        "canonical_target",
        "residual_target",
        "point_weight",
    ):
        if not np.all(np.isfinite(row[key])):
            raise RuntimeError(f"non-finite F-COR patch field {key}")
    if not np.any(row["core_mask"]):
        raise RuntimeError("F-COR active-anchor patch contains no core point")
    if np.all(~row["reference_valid"], axis=1).any():
        raise RuntimeError("F-COR patch excludes every normal reference")
    return row


def _stack(rows: Sequence[Mapping[str, Any]], key: str, dtype: torch.dtype) -> torch.Tensor:
    values = np.stack([np.asarray(row[key]) for row in rows])
    return torch.from_numpy(values).to(dtype=dtype).contiguous()


def run(args: argparse.Namespace) -> Path:
    _validate_args(args)
    started = time.time()
    (
        checkpoint,
        config,
        reference_ids,
        reference_points,
        _,
        reference_trees,
        reference_center,
        shared_frame,
    ) = _reference_context(args)
    selected, rank_by_identity = _assigned_records(args)
    rows: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    reader = ArchiveClassReader()
    op_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    by_shard: dict[str, list[ArchiveRecordRef]] = defaultdict(list)
    for ref in selected:
        by_shard[str(ref.shard_path.resolve())].append(ref)
    processed = 0
    from core.minimal.reference import estimate_normals

    for shard_name in sorted(by_shard):
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in sorted(by_shard[shard_name], key=lambda row: row.local_index):
                rank = int(rank_by_identity[(shard_name, int(ref.local_index))])
                try:
                    restored = reader.restore_open(handle, ref)
                except ValueError as error:
                    if physical_cache._is_unverified_positive_array_bundle(error):
                        skipped.append(
                            {
                                "record_rank": rank,
                                "pair_id": ref.pair_id,
                                "reason": "unpaired_array_bundle_exact_clean_unavailable",
                                "reader_error": str(error),
                            }
                        )
                        continue
                    raise
                fps = np.asarray(restored.fps_indices, dtype=np.int64)
                flow_points, clean_points = restored.points_at(fps)
                labels = np.asarray(restored.labels[fps], dtype=np.uint8)
                if flow_points.shape != clean_points.shape or flow_points.shape[1] != 3:
                    raise RuntimeError("archive exact pair has invalid point shapes")
                source, method = physical_cache._resolve_reference_source(ref, reference_ids)
                source_index = int(reference_ids.index(source))
                source_counts[method] += 1
                clean_normals = estimate_normals(clean_points, k=int(config.normal_k))
                query_points, active_mask, core_mask = _query_geometry(
                    str(args.generator),
                    class_name=str(args.class_name),
                    split=str(args.split),
                    rank=rank,
                    pair_id=str(ref.pair_id),
                    flow_points=flow_points,
                    clean_points=clean_points,
                    clean_normals=clean_normals,
                    flow_labels=labels,
                )
                weights, q95 = _point_weights(
                    str(args.generator), query_points, clean_points, core_mask
                )
                anchors = deterministic_active_anchors(
                    clean_points,
                    active_mask,
                    ANCHORS_PER_RECORD,
                )
                for anchor_offset, anchor_index in enumerate(anchors):
                    patch = _build_patch(
                        generator=str(args.generator),
                        query_points=query_points,
                        clean_points=clean_points,
                        clean_normals=clean_normals,
                        reference_points=reference_points,
                        reference_trees=reference_trees,
                        reference_center=reference_center,
                        source_index=source_index,
                        shared_frame=shared_frame,
                        anchor_index=int(anchor_index),
                        object_weight=weights,
                        object_core=core_mask,
                    )
                    rows.append(patch)
                    metadata.append(
                        {
                            "class_name": str(args.class_name),
                            "split": str(args.split),
                            "generator": str(args.generator),
                            "record_rank": rank,
                            "anchor_offset": int(anchor_offset),
                            "anchor_index": int(anchor_index),
                            "pair_id": str(ref.pair_id),
                            "op_type": str(ref.op_type),
                            "official_like_type": str(ref.official_like_type),
                            "source_index": source_index,
                            "source_reference": source,
                            "source_resolution": method,
                            "object_active_count": int(np.sum(active_mask)),
                            "object_core_count": int(np.sum(core_mask)),
                            "object_displacement_q95": q95,
                            "patch_core_count": int(np.sum(patch["core_mask"])),
                            "patch_positive_weight_count": int(np.sum(patch["point_weight"] > 0.0)),
                            "frame_scale": float(patch["frame_scale"]),
                            "archive_shard": shard_name,
                            "archive_local_index": int(ref.local_index),
                        }
                    )
                op_counts[str(ref.op_type)] += 1
                processed += 1
                if int(args.progress_every) > 0 and processed % int(args.progress_every) == 0:
                    print(
                        f"[fcor-cache] class={args.class_name} split={args.split} "
                        f"generator={args.generator} worker={args.worker_index}/{args.worker_count} "
                        f"records={processed} patches={len(rows)}",
                        flush=True,
                    )
    if not rows:
        raise RuntimeError("F-COR cache worker produced no valid patch")
    payload = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "split": str(args.split),
        "generator": str(args.generator),
        "worker_index": int(args.worker_index),
        "worker_count": int(args.worker_count),
        "selection_seed": int(args.selection_seed),
        "patch_points": PATCH_POINTS,
        "anchors_per_record": ANCHORS_PER_RECORD,
        "reference_ids": list(reference_ids),
        "query_roles": _stack(rows, "query_roles", torch.float16),
        "references": _stack(rows, "references", torch.float16),
        "canonical_target": _stack(rows, "canonical_target", torch.float16),
        "residual_target": _stack(rows, "residual_target", torch.float16),
        "point_weight": _stack(rows, "point_weight", torch.float16),
        "core_mask": _stack(rows, "core_mask", torch.bool),
        "reference_valid": _stack(rows, "reference_valid", torch.bool),
        "metadata": metadata,
        "skipped_records": skipped,
        "lineage": {
            "archive_root": str(Path(args.archive_root).resolve()),
            "aligned_root": str(Path(args.aligned_root).resolve()),
            "feature_checkpoint": str(Path(args.checkpoint).resolve()),
            "feature_checkpoint_sha256": _sha256(Path(args.checkpoint)),
            "preregistration": str(Path(args.feature_contract_document).resolve()),
            "preregistration_sha256": _sha256(Path(args.feature_contract_document)),
            "reference_feature_channels_used_as_model_input": False,
            "normal_channels_used_as_model_input": False,
        },
        "audit": {
            "records_processed": processed,
            "patches": len(rows),
            "skipped_records": len(skipped),
            "operator_counts": dict(op_counts),
            "source_resolution_counts": dict(source_counts),
            "all_tensors_finite": True,
            "raw_xyz_only_model_input": True,
            "official_path_argument_present": False,
            "official_split_opened": False,
            "official_labels_loaded": False,
            "official_used_for_cache_or_selection": False,
            "real_anomalies_used_by_reference_checkpoint": bool(
                checkpoint.get("real_anomalies_used", False)
            ),
            "normal_k_target_only": int(config.normal_k),
            "elapsed_seconds": float(time.time() - started),
        },
    }
    output = _save_torch(Path(args.output), payload)
    _write_json(
        output.with_suffix(".json"),
        {
            "format": FORMAT,
            "output": output,
            "sha256": _sha256(output),
            "class_name": str(args.class_name),
            "split": str(args.split),
            "generator": str(args.generator),
            "worker_index": int(args.worker_index),
            "worker_count": int(args.worker_count),
            "audit": payload["audit"],
            "skipped_records": skipped,
        },
    )
    print(output, flush=True)
    return output


if __name__ == "__main__":
    run(_parse_args())
