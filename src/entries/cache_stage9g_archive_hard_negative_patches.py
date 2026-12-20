#!/usr/bin/env python3
from __future__ import annotations

"""Cache local patches from archived Real3D scan/context hard negatives."""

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
import torch
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    ArchiveRecordRef,
    scan_class_archive,
)
from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402
from entries import cache_stage9f_archive_patch_triplets as stage9f_cache  # noqa: E402


FORMAT = "stage9g_archive_hard_negative_patch_cache_v1"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--selection-seed", type=int, default=20260729)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--patch-k", type=int, default=96)
    parser.add_argument("--centers-per-record", type=int, default=2)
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


def _stable(seed: int, *parts: Any) -> str:
    text = "::".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _negative_order(records: Sequence[ArchiveRecordRef], *, seed: int) -> list[ArchiveRecordRef]:
    negatives = [
        row
        for row in records
        if str(row.metadata.get("pair_role", "")).strip().lower() == "negative"
        or row.op_type == "scan_hard_negative"
    ]
    unique: dict[str, ArchiveRecordRef] = {}
    for row in negatives:
        key = row.pair_id or f"{row.shard_path}:{row.local_index}"
        unique.setdefault(key, row)
    cells: dict[tuple[str, str], list[ArchiveRecordRef]] = defaultdict(list)
    for row in unique.values():
        variant = (
            str(
                row.metadata.get("scan_variant")
                or row.metadata.get("context_variant")
                or row.metadata.get("context_family")
                or "unknown"
            )
            .strip()
            .lower()
        )
        cells[(row.prototype_stem, variant)].append(row)
    for key, values in cells.items():
        values.sort(
            key=lambda row: _stable(seed, key, row.pair_id, row.shard_path, row.local_index)
        )
    output: list[ArchiveRecordRef] = []
    keys = sorted(cells, key=lambda key: _stable(seed, "cell", key))
    cursor = 0
    while len(output) < len(unique):
        progressed = False
        for key in keys:
            values = cells[key]
            if cursor < len(values):
                output.append(values[cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1
    if len(output) != len(unique):
        raise RuntimeError(f"failed to order every hard negative: {len(output)} != {len(unique)}")
    return output


def run(args: argparse.Namespace) -> Path:
    started = time.time()
    worker_index = int(args.worker_index)
    worker_count = int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")

    contract, reference_ids, fixed_metadata = stage9f_cache._fixed_contract(
        Path(args.stage9_feature_cache)
    )
    config, references, calibration_rows, make_stack = stage9f_cache._make_feature_stack(
        args, fixed_metadata
    )
    built_reference_ids = tuple(str(row["target"]) for row in calibration_rows)
    if built_reference_ids != reference_ids:
        raise RuntimeError("reference order drift")
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("reference object order drift")

    from core.minimal.reference import estimate_normals

    class_root = Path(args.archive_root) / str(args.split) / "root" / str(args.class_name)
    scanned = scan_class_archive(class_root, class_name=str(args.class_name), split=str(args.split))
    ordered = _negative_order(scanned, seed=int(args.selection_seed))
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

    hard_rows: list[torch.Tensor] = []
    metadata_rows: list[dict[str, Any]] = []
    reader = ArchiveClassReader()
    variant_counts: Counter[str] = Counter()
    prototype_counts: Counter[str] = Counter()
    processed = 0
    for shard_name in sorted(refs_by_shard):
        refs = sorted(refs_by_shard[shard_name], key=lambda row: row.local_index)
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in refs:
                record_started = time.time()
                pair = reader.restore_open(handle, ref)
                observed, _ = pair.points_at(pair.fps_indices)
                labels = np.asarray(pair.labels[pair.fps_indices], dtype=np.uint8)
                if observed.shape != (int(config.point_count), 3):
                    raise RuntimeError(
                        f"unexpected sampled shape for {ref.pair_id}: {observed.shape}"
                    )
                if np.any(labels > 0):
                    raise RuntimeError(f"hard negative has positive labels: {ref.pair_id}")
                source = ref.prototype_stem
                if source not in reference_ids:
                    raise RuntimeError(f"unknown prototype {source!r} for {ref.pair_id}")
                source_index = int(reference_ids.index(source))
                allowed = [index for index in range(len(reference_ids)) if index != source_index]
                normals = estimate_normals(observed, k=int(config.normal_k))
                features = torch.from_numpy(make_stack(observed, normals))
                normalized, base, reference_score = stage9a._object_contract(
                    features, contract, allowed
                )
                tree = cKDTree(observed)
                rank = int(rank_by_identity[(shard_name, ref.local_index)])
                centers = stage9a._candidate_centers(
                    observed,
                    base,
                    int(args.centers_per_record),
                    float(args.nms_spacing),
                    seed=int(args.selection_seed) + rank * 31 + 43,
                    tree=tree,
                )
                if centers.size == 0:
                    raise RuntimeError(f"no hard-negative centre for {ref.pair_id}")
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
                    patch, _, base_center = stage9a._patch_tensor(
                        normalized,
                        base,
                        reference_score,
                        observed,
                        int(center),
                        int(args.patch_k),
                        tree,
                    )
                    hard_rows.append(patch)
                    metadata_rows.append(
                        {
                            "record_rank": rank,
                            "center_offset": int(center_offset),
                            "pair_id": ref.pair_id,
                            "prototype_stem": source,
                            "source_index": source_index,
                            "scan_variant": variant,
                            "base_center": float(base_center),
                            "archive_shard": shard_name,
                            "archive_local_index": int(ref.local_index),
                        }
                    )
                processed += 1
                variant_counts[variant] += 1
                prototype_counts[source] += 1
                if int(args.progress_every) > 0 and processed % int(args.progress_every) == 0:
                    print(
                        f"[stage9g-hard-cache] class={args.class_name} split={args.split} "
                        f"worker={worker_index}/{worker_count} records={processed} "
                        f"rank={rank} sec={time.time() - record_started:.2f}",
                        flush=True,
                    )

    shape = (0, int(args.patch_k), stage9a.INPUT_DIM)
    hard_tensor = (
        torch.stack(hard_rows).half().contiguous()
        if hard_rows
        else torch.empty(shape, dtype=torch.float16)
    )
    payload = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "split": str(args.split),
        "selection_seed": int(args.selection_seed),
        "max_records": int(min(int(args.max_records), len(ordered))),
        "worker_index": worker_index,
        "worker_count": worker_count,
        "assigned_archive_shards": sorted(assigned),
        "reference_ids": list(reference_ids),
        "fixed_contract": {
            "scale": contract.scale,
            "sorted_clean_scores": torch.from_numpy(contract.sorted_clean_scores),
            **fixed_metadata,
        },
        "hard_normal": hard_tensor,
        "rows": metadata_rows,
        "audit": {
            "processed_records": int(processed),
            "patches": int(len(metadata_rows)),
            "variant_counts": dict(variant_counts),
            "prototype_counts": dict(prototype_counts),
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
                    "format": FORMAT,
                    "class_name": args.class_name,
                    "split": args.split,
                    "output": output,
                    "audit": payload["audit"],
                    "assigned_archive_shards": payload["assigned_archive_shards"],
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


def main(argv: Sequence[str] | None = None) -> None:
    run(_parse_args(argv))


if __name__ == "__main__":
    main()
