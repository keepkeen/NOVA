#!/usr/bin/env python3
from __future__ import annotations

"""Cache physical local-surface NCRF patches from the verified archive."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
from scipy.spatial import cKDTree
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.physical_patch_repair import (  # noqa: E402
    physical_patch_tensor,
    physical_repair_target,
)
from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    ArchiveRecordRef,
    scan_class_archive,
)
from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402
from entries import cache_stage9f_archive_patch_triplets as stage9f  # noqa: E402
from entries import cache_stage9g_archive_hard_negative_patches as stage9g  # noqa: E402


POSITIVE_FORMAT = "ncrf_physical_positive_patch_cache_v1"
HARD_FORMAT = "ncrf_physical_hard_patch_cache_v1"
UNVERIFIED_POSITIVE_ARRAY_BUNDLE = (
    "array_bundle restoration is restricted to verified normal negatives"
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("positive", "hard"), required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, required=True)
    parser.add_argument("--selection-seed", type=int, default=20260729)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--patch-k", type=int, default=96)
    parser.add_argument("--centers-per-record", type=int, required=True)
    parser.add_argument("--nms-spacing", type=float, default=8.0)
    parser.add_argument("--progress-every", type=int, default=20)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _ordered_records(
    rows: Sequence[ArchiveRecordRef], args: argparse.Namespace
) -> list[ArchiveRecordRef]:
    if str(args.mode) == "positive":
        ordered = stage9f._nested_order(rows, seed=int(args.selection_seed))
    else:
        ordered = stage9g._negative_order(rows, seed=int(args.selection_seed))
    return ordered[: min(int(args.max_records), len(ordered))]


def _frame_audit(metadata: Mapping[str, Any]) -> dict[str, float]:
    return {
        "radius": float(metadata["radius"]),
        "determinant": float(metadata["determinant"]),
        "orthonormal_error": float(metadata["orthonormal_error"]),
        "center_normal_alignment": float(metadata["center_normal_alignment"]),
    }


def _is_unverified_positive_array_bundle(error: BaseException) -> bool:
    return UNVERIFIED_POSITIVE_ARRAY_BUNDLE in str(error)


def _resolve_reference_source(
    ref: ArchiveRecordRef,
    reference_ids: Sequence[str],
) -> tuple[str, str]:
    """Resolve the clean carrier without guessing from synthetic case prefixes."""

    direct = str(ref.prototype_stem)
    metadata_stem = str(ref.metadata.get("stem", "")).strip()
    valid = tuple(str(value) for value in reference_ids)
    candidates: list[tuple[str, str]] = []
    if direct in valid:
        candidates.append((direct, "prototype_stem"))
    if metadata_stem in valid:
        candidates.append((metadata_stem, "metadata_stem"))
    distinct = {value for value, _ in candidates}
    if len(distinct) != 1:
        raise RuntimeError(
            f"unable to resolve a unique normal reference for {ref.pair_id}: "
            f"prototype_stem={direct!r} metadata_stem={metadata_stem!r} "
            f"reference_ids={valid}"
        )
    source = next(iter(distinct))
    method = "prototype_stem" if direct == source else "metadata_stem"
    return source, method


def run(args: argparse.Namespace) -> Path:
    started = time.time()
    worker_index = int(args.worker_index)
    worker_count = int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")
    if int(args.patch_k) != 96:
        raise ValueError("physical NCRF cache is frozen to 96-point patches")
    expected_centers = 2 if str(args.mode) == "positive" else 8
    if int(args.centers_per_record) != expected_centers:
        raise ValueError(f"{args.mode} mode is frozen to {expected_centers} centres")

    contract, reference_ids, fixed_metadata = stage9f._fixed_contract(
        Path(args.stage9_feature_cache)
    )
    config, references, calibration_rows, make_stack = stage9f._make_feature_stack(
        args, fixed_metadata
    )
    if tuple(str(row["target"]) for row in calibration_rows) != reference_ids:
        raise RuntimeError("reference order drift")
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("reference object order drift")

    from core.minimal.reference import estimate_normals

    class_root = Path(args.archive_root) / str(args.split) / "root" / str(args.class_name)
    scanned = scan_class_archive(class_root, class_name=str(args.class_name), split=str(args.split))
    ordered = _ordered_records(scanned, args)
    rank_by_identity = {
        (str(row.shard_path.resolve()), int(row.local_index)): rank
        for rank, row in enumerate(ordered)
    }
    shards = sorted({str(row.shard_path.resolve()) for row in ordered})
    assigned = {shard for index, shard in enumerate(shards) if index % worker_count == worker_index}
    refs_by_shard: dict[str, list[ArchiveRecordRef]] = defaultdict(list)
    for row in ordered:
        shard = str(row.shard_path.resolve())
        if shard in assigned:
            refs_by_shard[shard].append(row)

    positive_rows: list[torch.Tensor] = []
    exact_rows: list[torch.Tensor] = []
    repair_rows: list[torch.Tensor] = []
    hard_rows: list[torch.Tensor] = []
    metadata_rows: list[dict[str, Any]] = []
    reader = ArchiveClassReader()
    operator_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    source_resolution_counts: Counter[str] = Counter()
    skipped_rows: list[dict[str, Any]] = []
    attempted = 0
    processed = 0

    for shard_name in sorted(refs_by_shard):
        refs = sorted(refs_by_shard[shard_name], key=lambda row: row.local_index)
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in refs:
                record_started = time.time()
                attempted += 1
                try:
                    restored = reader.restore_open(handle, ref)
                except ValueError as error:
                    if str(args.mode) == "positive" and _is_unverified_positive_array_bundle(error):
                        skipped_rows.append(
                            {
                                "record_rank": int(rank_by_identity[(shard_name, ref.local_index)]),
                                "pair_id": ref.pair_id,
                                "prototype_stem": ref.prototype_stem,
                                "op_type": ref.op_type,
                                "official_like_type": ref.official_like_type,
                                "archive_shard": shard_name,
                                "archive_local_index": int(ref.local_index),
                                "reason": "unpaired_array_bundle_exact_clean_unavailable",
                                "reader_error": str(error),
                            }
                        )
                        print(
                            f"[ncrf-physical-cache] skip_unverified_exact_pair "
                            f"class={args.class_name} split={args.split} "
                            f"rank={rank_by_identity[(shard_name, ref.local_index)]} "
                            f"pair={ref.pair_id}",
                            flush=True,
                        )
                        continue
                    raise
                query, clean = restored.points_at(restored.fps_indices)
                labels = np.asarray(restored.labels[restored.fps_indices], dtype=np.uint8)
                if query.shape != (int(config.point_count), 3):
                    raise RuntimeError(f"unexpected sampled shape: {query.shape}")
                source, source_resolution = _resolve_reference_source(ref, reference_ids)
                source_resolution_counts[source_resolution] += 1
                source_index = int(reference_ids.index(source))
                allowed = [index for index in range(len(reference_ids)) if index != source_index]
                query_normals = estimate_normals(query, k=int(config.normal_k))
                query_features = torch.from_numpy(make_stack(query, query_normals))
                query_normalized, query_base, query_reference = stage9a._object_contract(
                    query_features, contract, allowed
                )
                tree = cKDTree(clean if str(args.mode) == "positive" else query)
                rank = int(rank_by_identity[(shard_name, ref.local_index)])

                if str(args.mode) == "positive":
                    if not np.any(labels > 0):
                        raise RuntimeError(f"positive record has no labels: {ref.pair_id}")
                    clean_normals = estimate_normals(clean, k=int(config.normal_k))
                    clean_features = torch.from_numpy(make_stack(clean, clean_normals))
                    clean_normalized, clean_base, clean_reference = stage9a._object_contract(
                        clean_features, contract, allowed
                    )
                    response = query_base - clean_base
                    centers = stage9a._spatial_centers(
                        clean,
                        response,
                        np.flatnonzero(labels > 0),
                        int(args.centers_per_record),
                        float(args.nms_spacing),
                        seed=int(args.selection_seed) + rank * 31 + 17,
                        tree=tree,
                    )
                    if int(centers.size) != int(args.centers_per_record):
                        raise RuntimeError(f"incomplete positive centres: {ref.pair_id}")
                    for center_offset, center in enumerate(centers):
                        query_stage9, indices, base_center = stage9a._patch_tensor(
                            query_normalized,
                            query_base,
                            query_reference,
                            clean,
                            int(center),
                            int(args.patch_k),
                            tree,
                        )
                        exact_stage9, exact_indices, _ = stage9a._patch_tensor(
                            clean_normalized,
                            clean_base,
                            clean_reference,
                            clean,
                            int(center),
                            int(args.patch_k),
                            tree,
                        )
                        if not np.array_equal(indices, exact_indices):
                            raise RuntimeError("positive/exact patch indices drift")
                        positive, physical_meta = physical_patch_tensor(
                            query_stage9,
                            query,
                            query_normals,
                            center_index=int(center),
                            patch_indices=indices,
                        )
                        exact, exact_meta = physical_patch_tensor(
                            exact_stage9,
                            clean,
                            clean_normals,
                            center_index=int(center),
                            patch_indices=indices,
                        )
                        repair = physical_repair_target(query, clean, physical_meta)
                        positive_rows.append(positive)
                        exact_rows.append(exact)
                        repair_rows.append(repair)
                        metadata_rows.append(
                            {
                                "record_rank": rank,
                                "center_offset": int(center_offset),
                                "pair_id": ref.pair_id,
                                "prototype_stem": source,
                                "archive_prototype_stem": str(ref.prototype_stem),
                                "source_resolution": source_resolution,
                                "source_index": source_index,
                                "op_type": ref.op_type,
                                "official_like_type": ref.official_like_type,
                                "core_count": int(np.sum(labels > 0)),
                                "target_nonzero": int(
                                    torch.sum(
                                        torch.linalg.vector_norm(repair.float(), dim=-1) > 1.0e-6
                                    )
                                ),
                                "target_p95": float(
                                    torch.quantile(
                                        torch.linalg.vector_norm(repair.float(), dim=-1),
                                        0.95,
                                    )
                                ),
                                "base_center": float(base_center),
                                "query_frame": _frame_audit(physical_meta),
                                "exact_frame": _frame_audit(exact_meta),
                                "archive_shard": shard_name,
                                "archive_local_index": int(ref.local_index),
                            }
                        )
                    operator_counts[ref.op_type] += 1
                else:
                    if np.any(labels > 0):
                        raise RuntimeError(f"hard normal has positive labels: {ref.pair_id}")
                    centers = stage9a._candidate_centers(
                        query,
                        query_base,
                        int(args.centers_per_record),
                        float(args.nms_spacing),
                        seed=int(args.selection_seed) + rank * 31 + 43,
                        tree=tree,
                    )
                    if int(centers.size) != int(args.centers_per_record):
                        raise RuntimeError(f"incomplete hard centres: {ref.pair_id}")
                    variant = (
                        str(
                            ref.metadata.get("scan_variant")
                            or ref.metadata.get("context_variant")
                            or ref.metadata.get("context_family")
                            or "unknown"
                        )
                        .strip()
                        .lower()
                    )
                    for center_offset, center in enumerate(centers):
                        stage9_patch, indices, base_center = stage9a._patch_tensor(
                            query_normalized,
                            query_base,
                            query_reference,
                            query,
                            int(center),
                            int(args.patch_k),
                            tree,
                        )
                        physical, physical_meta = physical_patch_tensor(
                            stage9_patch,
                            query,
                            query_normals,
                            center_index=int(center),
                            patch_indices=indices,
                        )
                        hard_rows.append(physical)
                        metadata_rows.append(
                            {
                                "record_rank": rank,
                                "center_offset": int(center_offset),
                                "pair_id": ref.pair_id,
                                "prototype_stem": source,
                                "archive_prototype_stem": str(ref.prototype_stem),
                                "source_resolution": source_resolution,
                                "source_index": source_index,
                                "scan_variant": variant,
                                "base_center": float(base_center),
                                "query_frame": _frame_audit(physical_meta),
                                "archive_shard": shard_name,
                                "archive_local_index": int(ref.local_index),
                            }
                        )
                    variant_counts[variant] += 1

                processed += 1
                if int(args.progress_every) > 0 and processed % int(args.progress_every) == 0:
                    print(
                        f"[ncrf-physical-cache] mode={args.mode} split={args.split} "
                        f"worker={worker_index}/{worker_count} records={processed} "
                        f"rank={rank} sec={time.time() - record_started:.2f}",
                        flush=True,
                    )

    patch_shape = (0, int(args.patch_k), 33)
    repair_shape = (0, int(args.patch_k), 3)
    if str(args.mode) == "positive":
        payload = {
            "format": POSITIVE_FORMAT,
            "class_name": str(args.class_name),
            "split": str(args.split),
            "selection_seed": int(args.selection_seed),
            "worker_index": worker_index,
            "worker_count": worker_count,
            "reference_ids": list(reference_ids),
            "positive": (
                torch.stack(positive_rows).half().contiguous()
                if positive_rows
                else torch.empty(patch_shape, dtype=torch.float16)
            ),
            "exact_clean": (
                torch.stack(exact_rows).half().contiguous()
                if exact_rows
                else torch.empty(patch_shape, dtype=torch.float16)
            ),
            "repair_target": (
                torch.stack(repair_rows).half().contiguous()
                if repair_rows
                else torch.empty(repair_shape, dtype=torch.float16)
            ),
            "rows": metadata_rows,
            "skipped_rows": skipped_rows,
            "audit": {
                "attempted_records": int(attempted),
                "processed_records": int(processed),
                "skipped_records": int(len(skipped_rows)),
                "skip_reason_counts": dict(Counter(str(row["reason"]) for row in skipped_rows)),
                "source_resolution_counts": dict(source_resolution_counts),
                "patches": int(len(metadata_rows)),
                "operator_counts": dict(operator_counts),
                "seconds": float(time.time() - started),
                "official_test_used": False,
            },
        }
    else:
        payload = {
            "format": HARD_FORMAT,
            "class_name": str(args.class_name),
            "split": str(args.split),
            "selection_seed": int(args.selection_seed),
            "worker_index": worker_index,
            "worker_count": worker_count,
            "reference_ids": list(reference_ids),
            "hard_normal": (
                torch.stack(hard_rows).half().contiguous()
                if hard_rows
                else torch.empty(patch_shape, dtype=torch.float16)
            ),
            "rows": metadata_rows,
            "skipped_rows": skipped_rows,
            "audit": {
                "attempted_records": int(attempted),
                "processed_records": int(processed),
                "skipped_records": int(len(skipped_rows)),
                "source_resolution_counts": dict(source_resolution_counts),
                "patches": int(len(metadata_rows)),
                "variant_counts": dict(variant_counts),
                "seconds": float(time.time() - started),
                "official_test_used": False,
            },
        }

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    output.with_suffix(".json").write_text(
        json.dumps(
            _sanitize(
                {
                    "format": payload["format"],
                    "class_name": payload["class_name"],
                    "split": payload["split"],
                    "output": output,
                    "audit": payload["audit"],
                }
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(output, flush=True)
    return output


if __name__ == "__main__":
    run(_parse_args())
