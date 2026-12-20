#!/usr/bin/env python3
from __future__ import annotations

"""Cache paper-faithful PO3AD Norm-AS positives for the shared NCRF detector."""

import argparse
from collections import Counter, defaultdict
import hashlib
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
from core.phase5_ad.po3ad_norm_as import paper_norm_as  # noqa: E402
from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    ArchiveRecordRef,
    scan_class_archive,
)
from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402
from entries import cache_ncrf_physical_patches as flow_cache  # noqa: E402
from entries import cache_stage9f_archive_patch_triplets as stage9f  # noqa: E402


FORMAT = "ncrf_physical_positive_patch_cache_v1"
GENERATOR_ARM = "P-paper"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--centers-per-record", type=int, default=2)
    parser.add_argument("--nms-spacing", type=float, default=8.0)
    parser.add_argument("--partition-count", type=int, default=64)
    parser.add_argument("--beta-min", type=float, default=0.06)
    parser.add_argument("--beta-max", type=float, default=0.12)
    parser.add_argument("--progress-every", type=int, default=25)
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


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"records": 0}
    keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    output: dict[str, Any] = {"records": int(len(rows))}
    for key in keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        output[key] = {
            "mean": float(values.mean()),
            "p05": float(np.quantile(values, 0.05)),
            "p50": float(np.quantile(values, 0.50)),
            "p95": float(np.quantile(values, 0.95)),
        }
    return output


def _record_seed(
    selection_seed: int,
    class_name: str,
    split: str,
    rank: int,
    pair_id: str,
) -> int:
    text = f"{selection_seed}::{class_name}::{split}::{rank}::{pair_id}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def run(args: argparse.Namespace) -> Path:
    started = time.time()
    worker_index = int(args.worker_index)
    worker_count = int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")
    if int(args.patch_k) != 96 or int(args.centers_per_record) != 2:
        raise ValueError("P-paper cache is frozen to two K=96 positive patches")
    if int(args.partition_count) != 64:
        raise ValueError("P-paper is frozen to J=64")
    if abs(float(args.beta_min) - 0.06) > 1.0e-12 or abs(float(args.beta_max) - 0.12) > 1.0e-12:
        raise ValueError("P-paper is frozen to beta Uniform(0.06, 0.12)")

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
    ordered = stage9f._nested_order(scanned, seed=int(args.selection_seed))
    ordered = ordered[: min(int(args.max_records), len(ordered))]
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
    metadata_rows: list[dict[str, Any]] = []
    realization_rows: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    operator_counts: Counter[str] = Counter()
    source_resolution_counts: Counter[str] = Counter()
    reader = ArchiveClassReader()
    attempted = 0
    processed = 0

    for shard_name in sorted(refs_by_shard):
        refs = sorted(refs_by_shard[shard_name], key=lambda row: row.local_index)
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in refs:
                record_started = time.time()
                attempted += 1
                rank = int(rank_by_identity[(shard_name, ref.local_index)])
                try:
                    restored = reader.restore_open(handle, ref)
                except ValueError as error:
                    if flow_cache._is_unverified_positive_array_bundle(error):
                        skipped_rows.append(
                            {
                                "record_rank": rank,
                                "pair_id": ref.pair_id,
                                "reason": "unpaired_array_bundle_exact_clean_unavailable",
                                "archive_shard": shard_name,
                                "archive_local_index": int(ref.local_index),
                            }
                        )
                        continue
                    raise

                _, clean = restored.points_at(restored.fps_indices)
                if clean.shape != (int(config.point_count), 3):
                    raise RuntimeError(f"unexpected sampled shape: {clean.shape}")
                source, source_resolution = flow_cache._resolve_reference_source(ref, reference_ids)
                source_resolution_counts[source_resolution] += 1
                source_index = int(reference_ids.index(source))
                allowed = [index for index in range(len(reference_ids)) if index != source_index]

                clean_normals = estimate_normals(clean, k=int(config.normal_k))
                realization = paper_norm_as(
                    clean,
                    clean_normals,
                    seed=_record_seed(
                        int(args.selection_seed),
                        str(args.class_name),
                        str(args.split),
                        rank,
                        ref.pair_id,
                    ),
                    patch_count=int(args.partition_count),
                    beta_min=float(args.beta_min),
                    beta_max=float(args.beta_max),
                )
                pseudo = np.asarray(realization.points, dtype=np.float32)
                pseudo_normals = estimate_normals(pseudo, k=int(config.normal_k))
                clean_features = torch.from_numpy(make_stack(clean, clean_normals))
                pseudo_features = torch.from_numpy(make_stack(pseudo, pseudo_normals))
                clean_normalized, clean_base, clean_reference = stage9a._object_contract(
                    clean_features, contract, allowed
                )
                pseudo_normalized, pseudo_base, pseudo_reference = stage9a._object_contract(
                    pseudo_features, contract, allowed
                )
                response = pseudo_base - clean_base
                tree = cKDTree(clean)
                centers = stage9a._spatial_centers(
                    clean,
                    response,
                    np.flatnonzero(realization.support_mask),
                    int(args.centers_per_record),
                    float(args.nms_spacing),
                    seed=int(args.selection_seed) + rank * 31 + 17,
                    tree=tree,
                )
                if int(centers.size) != 2:
                    raise RuntimeError(f"incomplete P-paper centres: {ref.pair_id}")

                realization_rows.append(
                    {
                        "record_rank": rank,
                        "pair_id": ref.pair_id,
                        "prototype_stem": source,
                        "source_flow_op_type": ref.op_type,
                        **dict(realization.audit),
                    }
                )
                for center_offset, center in enumerate(centers):
                    pseudo_stage9, indices, base_center = stage9a._patch_tensor(
                        pseudo_normalized,
                        pseudo_base,
                        pseudo_reference,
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
                        raise RuntimeError("P-paper/exact patch indices drift")
                    positive, pseudo_meta = physical_patch_tensor(
                        pseudo_stage9,
                        pseudo,
                        pseudo_normals,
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
                    repair = physical_repair_target(pseudo, clean, pseudo_meta)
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
                            "op_type": realization.op_type,
                            "source_flow_op_type": ref.op_type,
                            "official_like_type": "po3ad_norm_as",
                            "generator_arm": GENERATOR_ARM,
                            "support_count": int(realization.support_mask.sum()),
                            "active_count": int(realization.active_mask.sum()),
                            "target_nonzero": int(
                                torch.sum(torch.linalg.vector_norm(repair.float(), dim=-1) > 1.0e-6)
                            ),
                            "target_p95": float(
                                torch.quantile(
                                    torch.linalg.vector_norm(repair.float(), dim=-1),
                                    0.95,
                                )
                            ),
                            "alpha": float(realization.alpha),
                            "beta_normalized": float(realization.beta),
                            "norm_as_center_index": int(realization.center_index),
                            "base_center": float(base_center),
                            "query_frame": flow_cache._frame_audit(pseudo_meta),
                            "exact_frame": flow_cache._frame_audit(exact_meta),
                            "archive_shard": shard_name,
                            "archive_local_index": int(ref.local_index),
                        }
                    )
                operator_counts[realization.op_type] += 1
                processed += 1
                if int(args.progress_every) > 0 and processed % int(args.progress_every) == 0:
                    print(
                        f"[po3ad-paper-cache] class={args.class_name} split={args.split} "
                        f"worker={worker_index}/{worker_count} records={processed} "
                        f"rank={rank} sec={time.time() - record_started:.2f}",
                        flush=True,
                    )

    patch_shape = (0, int(args.patch_k), 33)
    repair_shape = (0, int(args.patch_k), 3)
    payload = {
        "format": FORMAT,
        "generator_arm": GENERATOR_ARM,
        "class_name": str(args.class_name),
        "split": str(args.split),
        "selection_seed": int(args.selection_seed),
        "worker_index": worker_index,
        "worker_count": worker_count,
        "reference_ids": list(reference_ids),
        "positive": torch.stack(positive_rows).half().contiguous()
        if positive_rows
        else torch.empty(patch_shape, dtype=torch.float16),
        "exact_clean": torch.stack(exact_rows).half().contiguous()
        if exact_rows
        else torch.empty(patch_shape, dtype=torch.float16),
        "repair_target": torch.stack(repair_rows).half().contiguous()
        if repair_rows
        else torch.empty(repair_shape, dtype=torch.float16),
        "rows": metadata_rows,
        "realization_rows": realization_rows,
        "skipped_rows": skipped_rows,
        "audit": {
            "attempted_records": int(attempted),
            "processed_records": int(processed),
            "skipped_records": int(len(skipped_rows)),
            "patches": int(len(metadata_rows)),
            "operator_counts": dict(operator_counts),
            "source_resolution_counts": dict(source_resolution_counts),
            "realization_summary": _summary(realization_rows),
            "paper_contract": {
                "patch_count": 64,
                "beta_min": 0.06,
                "beta_max": 0.12,
                "signed_normals": True,
                "unit_sphere_before_realization": True,
                "one_patch_per_record": True,
            },
            "official_test_used": False,
            "seconds": float(time.time() - started),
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
                    "format": FORMAT,
                    "generator_arm": GENERATOR_ARM,
                    "class_name": str(args.class_name),
                    "split": str(args.split),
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
