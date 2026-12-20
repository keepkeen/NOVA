#!/usr/bin/env python3
from __future__ import annotations

"""Cache Stage 9 patch triplets directly from the verified Phase3 archive.

The full normal-relative feature stack is computed transiently for each exact
anomaly/clean pair, but only the two 96-point local triplets are serialized.
Archive records are processed with one open ZIP handle per shard.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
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
    RestoredReferencePair,
    scan_class_archive,
)
from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402
from entries import cache_stage8_existing_synthetic_features as stage8  # noqa: E402


FORMAT = "stage9f_archive_patch_triplet_cache_v1"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=3000)
    parser.add_argument("--selection-seed", type=int, default=20260729)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--patch-k", type=int, default=96)
    parser.add_argument("--centers-per-pair", type=int, default=2)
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


def _size_bin(row: ArchiveRecordRef) -> str:
    try:
        count = int(float(row.metadata.get("fps_positive_count", 0) or 0))
    except Exception:
        count = 0
    if count < 64:
        return "tiny"
    if count < 192:
        return "small"
    if count < 512:
        return "medium"
    return "large"


def _fair_operator_order(
    rows: Sequence[ArchiveRecordRef], *, seed: int, op_type: str
) -> list[ArchiveRecordRef]:
    selected_rows = [row for row in rows if row.op_type == str(op_type)]
    cells: dict[tuple[str, str, str], list[ArchiveRecordRef]] = defaultdict(list)
    for row in selected_rows:
        cells[(row.official_like_type, row.prototype_stem, _size_bin(row))].append(row)
    for key, values in cells.items():
        values.sort(
            key=lambda row: _stable(
                seed,
                op_type,
                key,
                row.pair_id,
                row.shard_path,
                row.local_index,
            )
        )

    subtype_total = Counter(key[0] for key, values in cells.items() for _ in values)
    prototype_total = Counter(key[1] for key, values in cells.items() for _ in values)
    size_total = Counter(key[2] for key, values in cells.items() for _ in values)
    cell_total = {key: len(values) for key, values in cells.items()}
    subtype_used: Counter[str] = Counter()
    prototype_used: Counter[str] = Counter()
    size_used: Counter[str] = Counter()
    cell_used: Counter[tuple[str, str, str]] = Counter()

    output: list[ArchiveRecordRef] = []
    while len(output) < len(selected_rows):
        available = [key for key, values in cells.items() if values]
        if not available:
            break

        def priority(key: tuple[str, str, str]) -> tuple[float, float, float, float, str]:
            subtype, prototype, size = key
            return (
                subtype_used[subtype] / max(subtype_total[subtype], 1),
                prototype_used[prototype] / max(prototype_total[prototype], 1),
                size_used[size] / max(size_total[size], 1),
                cell_used[key] / max(cell_total[key], 1),
                _stable(seed, op_type, "cell", key, len(output)),
            )

        key = min(available, key=priority)
        row = cells[key].pop(0)
        subtype, prototype, size = key
        subtype_used[subtype] += 1
        prototype_used[prototype] += 1
        size_used[size] += 1
        cell_used[key] += 1
        output.append(row)
    if len(output) != len(selected_rows):
        raise RuntimeError(f"failed to order all {op_type} rows")
    return output


def _nested_order(records: Sequence[ArchiveRecordRef], *, seed: int) -> list[ArchiveRecordRef]:
    anomaly = [
        row
        for row in records
        if str(row.metadata.get("pair_role", "")).lower() == "anomaly"
        and row.op_type in {"bulge", "dent"}
    ]
    unique: dict[str, ArchiveRecordRef] = {}
    for row in anomaly:
        key = row.pair_id or f"{row.shard_path}:{row.local_index}"
        unique.setdefault(key, row)
    bulge = _fair_operator_order(list(unique.values()), seed=seed, op_type="bulge")
    dent = _fair_operator_order(list(unique.values()), seed=seed, op_type="dent")
    output: list[ArchiveRecordRef] = []
    for index in range(max(len(bulge), len(dent))):
        if index < len(bulge):
            output.append(bulge[index])
        if index < len(dent):
            output.append(dent[index])
    return output


def _fixed_contract(
    cache_path: Path,
) -> tuple[stage9a.NormalContract, tuple[str, ...], dict[str, Any]]:
    payload = torch.load(Path(cache_path), map_location="cpu", weights_only=False)
    reference_ids = tuple(str(row["target"]) for row in payload["calibration_rows"])
    synthetic = payload["synthetic"]
    stacks = synthetic["feature_stacks"]
    rows = synthetic["rows"]
    q95_rows: list[torch.Tensor] = []
    clean_rows: list[tuple[torch.Tensor, list[int]]] = []
    for index, row in enumerate(rows):
        if str(row.get("role", "")) != "clean":
            continue
        source = stage9a._source_id(str(row["case_id"]))
        if source not in reference_ids:
            raise RuntimeError(f"unknown source reference in fixed cache: {source}")
        allowed = [
            value for value in range(len(reference_ids)) if value != reference_ids.index(source)
        ]
        feature = stacks[index]
        selected = stage9a._preliminary_select(feature, allowed)
        q95_rows.append(torch.quantile(selected, 0.95, dim=0))
        clean_rows.append((feature, allowed))
    if not q95_rows:
        raise RuntimeError("fixed cache has no clean feature rows")
    scale = torch.stack(q95_rows).median(dim=0).values.clamp_min(1.0e-3)
    clean_scores: list[np.ndarray] = []
    for feature, allowed in clean_rows:
        normalized = torch.clamp(feature[allowed].float() / scale[None, None, :], 0.0, 40.0)
        raw = normalized.mean(dim=-1).min(dim=0).values.numpy()
        clean_scores.append(raw.astype(np.float32, copy=False))
    contract = stage9a.NormalContract(
        scale=scale.float().contiguous(),
        sorted_clean_scores=np.sort(np.concatenate(clean_scores).astype(np.float32, copy=False)),
    )
    metadata = {
        "checkpoint": str(payload["checkpoint"]),
        "feature_config": _sanitize(payload["feature_config"]),
        "fixed_clean_rows": int(len(clean_rows)),
    }
    return contract, reference_ids, metadata


def _restore_open(
    handle: zipfile.ZipFile,
    reader: ArchiveClassReader,
    ref: ArchiveRecordRef,
) -> RestoredReferencePair:
    return reader.restore_open(handle, ref)


def _make_feature_stack(args: argparse.Namespace, metadata: Mapping[str, Any]):
    import entries

    upstream_entries = str(Path(args.upstream_code_root).expanduser().resolve() / "entries")
    if upstream_entries not in entries.__path__:
        entries.__path__.insert(0, upstream_entries)
    helper = SimpleNamespace(
        dataset="real3d",
        class_name=str(args.class_name),
        checkpoint=Path(str(metadata["checkpoint"])),
        upstream_code_root=Path(args.upstream_code_root),
        device="cpu",
        aligned_root=Path(args.aligned_root),
        data_root=None,
        feature_mode_override="relative_plus_excess",
    )
    _, config, _, _ = stage8._load_model(helper)
    references, calibration_rows, make_stack = stage8._references_and_features(helper, config)
    return config, references, calibration_rows, make_stack


def run(args: argparse.Namespace) -> Path:
    started = time.time()
    worker_index = int(args.worker_index)
    worker_count = int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")

    contract, reference_ids, fixed_metadata = _fixed_contract(Path(args.stage9_feature_cache))
    config, references, calibration_rows, make_stack = _make_feature_stack(args, fixed_metadata)
    built_reference_ids = tuple(str(row["target"]) for row in calibration_rows)
    if built_reference_ids != reference_ids:
        raise RuntimeError(
            f"reference order drift fixed={reference_ids} rebuilt={built_reference_ids}"
        )
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("reference object order does not match fixed cache")

    from core.minimal.reference import estimate_normals

    class_root = Path(args.archive_root) / str(args.split) / "root" / str(args.class_name)
    scanned = scan_class_archive(class_root, class_name=str(args.class_name), split=str(args.split))
    ordered = _nested_order(scanned, seed=int(args.selection_seed))
    max_pairs = min(int(args.max_pairs), len(ordered))
    ordered = ordered[:max_pairs]
    rank_by_identity = {
        (str(row.shard_path.resolve()), int(row.local_index)): rank
        for rank, row in enumerate(ordered)
    }
    shards = sorted({str(row.shard_path.resolve()) for row in ordered})
    assigned = {value for index, value in enumerate(shards) if index % worker_count == worker_index}
    refs_by_shard: dict[str, list[ArchiveRecordRef]] = defaultdict(list)
    for row in ordered:
        shard = str(row.shard_path.resolve())
        if shard in assigned:
            refs_by_shard[shard].append(row)

    positive_rows: list[torch.Tensor] = []
    exact_rows: list[torch.Tensor] = []
    hard_rows: list[torch.Tensor] = []
    metadata_rows: list[dict[str, Any]] = []
    reader = ArchiveClassReader()
    processed_pairs = 0
    op_counts: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()

    for shard_name in sorted(refs_by_shard):
        shard_refs = sorted(refs_by_shard[shard_name], key=lambda row: row.local_index)
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in shard_refs:
                pair_start = time.time()
                pair = _restore_open(handle, reader, ref)
                anomaly, clean = pair.points_at(pair.fps_indices)
                labels = np.asarray(pair.labels[pair.fps_indices], dtype=np.uint8)
                if anomaly.shape != (int(config.point_count), 3) or clean.shape != anomaly.shape:
                    raise RuntimeError(
                        f"unexpected sampled shape for {ref.pair_id}: {anomaly.shape}/{clean.shape}"
                    )
                source = ref.prototype_stem
                if source not in reference_ids:
                    raise RuntimeError(f"unknown prototype {source!r} for {ref.pair_id}")
                source_index = int(reference_ids.index(source))
                allowed = [index for index in range(len(reference_ids)) if index != source_index]

                anomaly_normals = estimate_normals(anomaly, k=int(config.normal_k))
                clean_normals = estimate_normals(clean, k=int(config.normal_k))
                anomaly_features = torch.from_numpy(make_stack(anomaly, anomaly_normals))
                clean_features = torch.from_numpy(make_stack(clean, clean_normals))
                anomaly_normalized, anomaly_base, anomaly_reference_score = (
                    stage9a._object_contract(anomaly_features, contract, allowed)
                )
                clean_normalized, clean_base, clean_reference_score = stage9a._object_contract(
                    clean_features, contract, allowed
                )
                tree = cKDTree(clean)
                core = labels > 0
                moved = np.linalg.norm(anomaly - clean, axis=1) > 1.0e-8
                far = ~core & ~moved
                response = anomaly_base - clean_base
                positive_centers = stage9a._spatial_centers(
                    clean,
                    response,
                    np.flatnonzero(core),
                    int(args.centers_per_pair),
                    float(args.nms_spacing),
                    seed=int(args.selection_seed)
                    + int(rank_by_identity[(shard_name, ref.local_index)]) * 31
                    + 17,
                    tree=tree,
                )
                hard_centers = stage9a._spatial_centers(
                    clean,
                    clean_base,
                    np.flatnonzero(far),
                    int(args.centers_per_pair),
                    float(args.nms_spacing),
                    seed=int(args.selection_seed)
                    + int(rank_by_identity[(shard_name, ref.local_index)]) * 31
                    + 29,
                    tree=tree,
                )
                if positive_centers.size == 0 or hard_centers.size == 0:
                    raise RuntimeError(f"unable to select patch centres for {ref.pair_id}")
                pair_rank = int(rank_by_identity[(shard_name, ref.local_index)])
                for center_offset, positive_center in enumerate(positive_centers):
                    hard_center = int(hard_centers[center_offset % hard_centers.size])
                    positive, _, _ = stage9a._patch_tensor(
                        anomaly_normalized,
                        anomaly_base,
                        anomaly_reference_score,
                        clean,
                        int(positive_center),
                        int(args.patch_k),
                        tree,
                    )
                    exact, _, _ = stage9a._patch_tensor(
                        clean_normalized,
                        clean_base,
                        clean_reference_score,
                        clean,
                        int(positive_center),
                        int(args.patch_k),
                        tree,
                    )
                    hard, _, _ = stage9a._patch_tensor(
                        clean_normalized,
                        clean_base,
                        clean_reference_score,
                        clean,
                        hard_center,
                        int(args.patch_k),
                        tree,
                    )
                    positive_rows.append(positive)
                    exact_rows.append(exact)
                    hard_rows.append(hard)
                    metadata_rows.append(
                        {
                            "pair_rank": pair_rank,
                            "center_offset": int(center_offset),
                            "pair_id": ref.pair_id,
                            "prototype_stem": source,
                            "source_index": source_index,
                            "op_type": ref.op_type,
                            "official_like_type": ref.official_like_type,
                            "size_bin": _size_bin(ref),
                            "core_count": int(core.sum()),
                            "moved_count": int(moved.sum()),
                            "archive_shard": shard_name,
                            "archive_local_index": int(ref.local_index),
                        }
                    )
                processed_pairs += 1
                op_counts[ref.op_type] += 1
                subtype_counts[ref.official_like_type] += 1
                if int(args.progress_every) > 0 and (
                    processed_pairs % int(args.progress_every) == 0
                ):
                    print(
                        f"[stage9f-cache] class={args.class_name} split={args.split} "
                        f"worker={worker_index}/{worker_count} pairs={processed_pairs} "
                        f"last_rank={pair_rank} sec={time.time() - pair_start:.2f}",
                        flush=True,
                    )

    if positive_rows:
        positive_tensor = torch.stack(positive_rows).half().contiguous()
        exact_tensor = torch.stack(exact_rows).half().contiguous()
        hard_tensor = torch.stack(hard_rows).half().contiguous()
    else:
        shape = (0, int(args.patch_k), stage9a.INPUT_DIM)
        positive_tensor = torch.empty(shape, dtype=torch.float16)
        exact_tensor = torch.empty(shape, dtype=torch.float16)
        hard_tensor = torch.empty(shape, dtype=torch.float16)

    payload = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "split": str(args.split),
        "selection_seed": int(args.selection_seed),
        "max_pairs": int(max_pairs),
        "worker_index": worker_index,
        "worker_count": worker_count,
        "assigned_archive_shards": sorted(assigned),
        "reference_ids": list(reference_ids),
        "fixed_contract": {
            "scale": contract.scale,
            "sorted_clean_scores": torch.from_numpy(contract.sorted_clean_scores),
            **fixed_metadata,
        },
        "positive": positive_tensor,
        "exact_clean": exact_tensor,
        "hard_normal": hard_tensor,
        "rows": metadata_rows,
        "audit": {
            "processed_pairs": int(processed_pairs),
            "triplets": int(len(metadata_rows)),
            "operator_counts": dict(op_counts),
            "subtype_counts": dict(subtype_counts),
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
