#!/usr/bin/env python3
"""Build frozen formal Q500 dense PCDD caches without opening official data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.paired_counterfactual_data_description import (  # noqa: E402
    FEATURE_CONTRACT,
    INPUT_DIM,
    NormalFeatureContract,
    build_dense_neighbourhood_cover,
    build_dense_stage9_feature_batch,
    build_dense_stage9_features,
    changed_point_mask,
    fit_training_normal_contract,
)
from core.phase5_ad.po3ad_norm_as import paper_norm_as  # noqa: E402
from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    ArchiveRecordRef,
    scan_class_archive,
)
from entries import analyze_stage9a_counterfactual_patch_verifier as stage9a  # noqa: E402
from entries import cache_ncrf_physical_patches as flow_cache  # noqa: E402
from entries import cache_ncrf_po3ad_paper_patches as paper_cache  # noqa: E402
from entries import cache_stage8_existing_synthetic_features as stage8  # noqa: E402
from entries import cache_stage9f_archive_patch_triplets as stage9f  # noqa: E402

NORMAL_FORMAT = "pcdd_q500_normal_cache_v1"
SHARD_FORMAT = "pcdd_q500_dense_sample_shard_v2"
SELECTION_ORDER_CONTRACT = "stage9f_nested_legacy_4090_archive_path_v1"
CANONICAL_ARCHIVE_ROOT = Path("artifacts/real3d_reference_archive")
GENERATOR_ARMS = ("F", "P-paper")
FORMAL_COUNTS = {"train": 500, "val": 115}
DEFAULT_CLASSES = (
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


def _normal_compatible_neighbourhood(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    k: int,
    normal_cos_min: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact upstream local-mean neighbourhood once per object."""

    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    axes = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    if xyz.shape != axes.shape or xyz.shape[0] <= 0:
        raise ValueError("local feature points and normals must align")
    length = np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1.0e-12)
    axes = axes / length
    count = min(max(int(k), 1), xyz.shape[0])
    _, neighbour = cKDTree(xyz).query(xyz, k=count, workers=1)
    neighbour = np.asarray(neighbour, dtype=np.int64).reshape(xyz.shape[0], count)
    alignment = np.abs(np.einsum("ni,nki->nk", axes, axes[neighbour]))
    valid = alignment >= float(normal_cos_min)
    return np.ascontiguousarray(neighbour), np.ascontiguousarray(valid)


def _local_mean_from_neighbourhood(
    values: np.ndarray,
    neighbour: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Apply the upstream scalar local mean to one cached neighbourhood."""

    score = np.asarray(values, dtype=np.float64).reshape(-1)
    index = np.asarray(neighbour, dtype=np.int64)
    mask = np.asarray(valid, dtype=bool)
    if index.shape != mask.shape or index.shape[0] != score.size:
        raise ValueError("local mean values and neighbourhood must align")
    numerator = np.sum(score[index] * mask, axis=1)
    denominator = np.sum(mask, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=score.copy(),
        where=denominator > 0,
    ).astype(np.float32)


def _fast_relative_plus_excess_stack(
    points: np.ndarray,
    normals: np.ndarray,
    references: Sequence[Any],
    calibration: Any,
    config: Any,
    *,
    score_forward_observables,
) -> np.ndarray:
    """Exact relative-plus-excess stack with one local KNN query per object."""

    if str(config.feature_mode).strip().lower() != "relative_plus_excess":
        raise ValueError("formal PCDD fast feature path is frozen to relative_plus_excess")
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    axes = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    if xyz.shape != axes.shape:
        raise ValueError("formal feature points and normals must align")
    neighbour, valid = _normal_compatible_neighbourhood(
        xyz,
        axes,
        k=int(config.local_k),
        normal_cos_min=0.50,
    )
    names = ("point_to_plane", "normal_angle", "distance")
    rows: list[np.ndarray] = []
    for reference in references:
        raw = score_forward_observables(xyz, axes, reference)
        excess = {
            name: np.clip(
                calibration.zscore(name, raw[name]),
                0.0,
                float(config.feature_clip),
            ).astype(np.float32)
            for name in names
        }
        excess_local = {
            name: _local_mean_from_neighbourhood(excess[name], neighbour, valid) for name in names
        }
        relative: dict[str, np.ndarray] = {}
        for name in names:
            q95 = max(float(calibration.quantiles[name]["q95"]), 1.0e-6)
            relative[name] = np.clip(
                np.log1p(np.asarray(raw[name], dtype=np.float32) / q95),
                0.0,
                float(config.feature_clip),
            ).astype(np.float32)
        relative_local = {
            name: _local_mean_from_neighbourhood(relative[name], neighbour, valid) for name in names
        }
        rows.append(
            np.stack(
                [excess[name] for name in names]
                + [excess_local[name] for name in names]
                + [relative[name] for name in names]
                + [relative_local[name] for name in names],
                axis=1,
            ).astype(np.float32)
        )
    output = np.stack(rows, axis=0).astype(np.float32)
    if output.shape != (4, xyz.shape[0], 12) or not np.all(np.isfinite(output)):
        raise RuntimeError(f"invalid fast normal-relative stack: {output.shape}")
    return np.ascontiguousarray(output)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", choices=DEFAULT_CLASSES, required=True)
    parser.add_argument("--split", choices=("normal", "train", "val"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--feature-contract-document", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--normal-cache", type=Path)
    parser.add_argument("--selection-seed", type=int, default=20260729)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--neighbours", type=int, default=96)
    parser.add_argument("--changed-cap", type=int, default=2048)
    parser.add_argument("--unchanged-cap", type=int, default=2048)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--clean-cache-size", type=int, default=16)
    parser.add_argument("--progress-every", type=int, default=5)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _sanitize(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating | float):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.view(np.uint8).tobytes())
    return digest.hexdigest()


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("::".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _stable_indices(mask: np.ndarray, cap: int, *, seed: int) -> np.ndarray:
    candidates = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    if candidates.size <= 0:
        return np.empty((0,), dtype=np.int64)
    count = min(max(int(cap), 1), int(candidates.size))
    if count == candidates.size:
        return candidates.astype(np.int64, copy=False)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(candidates, size=count, replace=False)).astype(np.int64)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _feature_builder(args: argparse.Namespace):
    stage9a._extend_upstream_namespace(Path(args.upstream_code_root))
    from core.minimal.observables import score_forward_observables
    from entries.train_eval_real3d_synthesis_quality import (
        _build_references,
        _fit_calibration,
    )

    helper = SimpleNamespace(
        dataset="real3d",
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        upstream_code_root=Path(args.upstream_code_root),
        device="cpu",
        aligned_root=Path(args.aligned_root),
        data_root=None,
        feature_mode_override="relative_plus_excess",
    )
    checkpoint, config, _, _ = stage8._load_model(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("feature checkpoint reports real anomaly use")
    references, _ = _build_references(Path(args.aligned_root), str(args.class_name), config)
    calibration, calibration_rows = _fit_calibration(references, config)

    def make_stack(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return _fast_relative_plus_excess_stack(
            points,
            normals,
            references,
            calibration,
            config,
            score_forward_observables=score_forward_observables,
        )

    reference_ids = tuple(str(row["target"]) for row in calibration_rows)
    if len(reference_ids) != 4:
        raise RuntimeError(f"expected four Real3D references, got {reference_ids}")
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("feature reference order drift")
    return checkpoint, config, reference_ids, references, make_stack


def _training_normal_sources(
    references: Sequence[Any], make_stack
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(references) != 4:
        raise RuntimeError("formal normal cache requires four aligned references")
    stacks: list[np.ndarray] = []
    points: list[np.ndarray] = []
    for source_index, reference in enumerate(references):
        xyz = np.asarray(reference.points, dtype=np.float32)
        normals = np.asarray(reference.normals, dtype=np.float32)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or normals.shape != xyz.shape:
            raise RuntimeError(
                f"invalid training-normal reference {source_index}: {xyz.shape}/{normals.shape}"
            )
        stack = np.asarray(make_stack(xyz, normals), dtype=np.float32)
        if stack.shape != (4, xyz.shape[0], 12):
            raise RuntimeError(
                f"invalid training-normal feature stack {source_index}: {stack.shape}"
            )
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(stack)):
            raise RuntimeError(f"non-finite training-normal source {source_index}")
        points.append(np.ascontiguousarray(xyz))
        stacks.append(np.ascontiguousarray(stack))
    return stacks, points


def _frozen_args(args: argparse.Namespace) -> None:
    if int(args.neighbours) != 96:
        raise ValueError("formal PCDD dense feature contract is frozen to K=96")
    if int(args.changed_cap) != 2048 or int(args.unchanged_cap) != 2048:
        raise ValueError("formal PCDD point caps are frozen to 2048/2048")
    if int(args.selection_seed) != 20260729:
        raise ValueError("formal Q500 ordering is frozen to selection seed 20260729")
    if int(args.clean_cache_size) <= 0:
        raise ValueError("formal clean-geometry cache size must be positive")
    document = Path(args.feature_contract_document).expanduser().resolve()
    if not document.is_file():
        raise FileNotFoundError(document)
    worker_index, worker_count = int(args.worker_index), int(args.worker_count)
    if worker_count <= 0 or not 0 <= worker_index < worker_count:
        raise ValueError("invalid worker index/count")
    if str(args.split) == "normal" and (worker_index != 0 or worker_count != 1):
        raise ValueError("normal cache is a single-worker artifact")


def _save_torch(path: Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(output)
    return output


def _build_normal(args: argparse.Namespace) -> Path:
    checkpoint, config, reference_ids, references, make_stack = _feature_builder(args)
    stacks, points = _training_normal_sources(references, make_stack)
    contract = fit_training_normal_contract(stacks, list(range(4)))
    dense = torch.stack(
        [
            torch.from_numpy(
                build_dense_stage9_features(
                    stacks[source],
                    points[source],
                    contract,
                    source_index=source,
                    neighbours=96,
                    chunk_size=int(args.chunk_size),
                )
            ).half()
            for source in range(4)
        ]
    ).contiguous()
    if dense.ndim != 3 or dense.shape[0] != 4 or dense.shape[-1] != INPUT_DIM:
        raise RuntimeError(f"invalid formal normal dense tensor: {tuple(dense.shape)}")
    if not bool(torch.isfinite(dense.float()).all()):
        raise RuntimeError("formal normal dense tensor is non-finite")

    document = Path(args.feature_contract_document).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    payload = {
        "format": NORMAL_FORMAT,
        "class_name": str(args.class_name),
        "feature_contract": FEATURE_CONTRACT,
        "feature_contract_document": str(document),
        "feature_contract_document_sha256": _sha256(document),
        "feature_checkpoint": str(checkpoint_path),
        "feature_checkpoint_sha256": _sha256(checkpoint_path),
        "feature_config": _sanitize(checkpoint["feature_config"]),
        "reference_ids": list(reference_ids),
        "normal_contract": {
            "scale": torch.from_numpy(contract.scale.copy()),
            "sorted_clean_scores": torch.from_numpy(contract.sorted_clean_scores.copy()),
        },
        "normal_dense": dense,
        "normal_source_indices": torch.arange(4, dtype=torch.int64),
        "audit": {
            "normal_sources": 4,
            "normal_points_per_source": int(dense.shape[1]),
            "all_features_finite": True,
            "official_path_argument_present": False,
            "official_split_opened": False,
            "official_labels_loaded": False,
            "real_anomalies_used_by_feature_checkpoint": bool(
                checkpoint.get("real_anomalies_used", False)
            ),
            "normal_k": int(config.normal_k),
            "neighbours": int(args.neighbours),
            "dense_chunk_size": int(args.chunk_size),
        },
    }
    output = _save_torch(Path(args.output), payload)
    _write_json(
        output.with_suffix(".json"),
        {
            "format": NORMAL_FORMAT,
            "class_name": str(args.class_name),
            "output": output,
            "sha256": _sha256(output),
            "audit": payload["audit"],
        },
    )
    print(output, flush=True)
    return output


def _load_normal_cache(
    path: Path,
    *,
    class_name: str,
    document_sha256: str,
    checkpoint_sha256: str,
) -> tuple[dict[str, Any], NormalFeatureContract]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if str(payload.get("format", "")) != NORMAL_FORMAT:
        raise ValueError(f"{path}: unexpected normal cache format")
    if str(payload.get("class_name", "")) != str(class_name):
        raise ValueError(f"{path}: normal cache class mismatch")
    if str(payload.get("feature_contract", "")) != FEATURE_CONTRACT:
        raise ValueError(f"{path}: dense feature contract mismatch")
    if str(payload.get("feature_contract_document_sha256", "")) != document_sha256:
        raise ValueError(f"{path}: feature-contract document hash mismatch")
    if str(payload.get("feature_checkpoint_sha256", "")) != checkpoint_sha256:
        raise ValueError(f"{path}: feature-checkpoint hash mismatch")
    audit = payload.get("audit", {})
    for key in (
        "official_path_argument_present",
        "official_split_opened",
        "official_labels_loaded",
        "real_anomalies_used_by_feature_checkpoint",
    ):
        if bool(audit.get(key, True)):
            raise ValueError(f"{path}: forbidden normal-cache audit flag {key}")
    normal = payload.get("normal_dense")
    if (
        not torch.is_tensor(normal)
        or normal.ndim != 3
        or normal.shape[0] != 4
        or normal.shape[-1] != INPUT_DIM
        or not bool(torch.isfinite(normal.float()).all())
    ):
        raise ValueError(f"{path}: invalid normal dense tensor")
    contract_row = payload.get("normal_contract", {})
    contract = NormalFeatureContract(
        scale=np.asarray(contract_row["scale"], dtype=np.float32),
        sorted_clean_scores=np.asarray(contract_row["sorted_clean_scores"], dtype=np.float32),
    )
    return payload, contract


def _selected_refs(
    archive_root: Path,
    *,
    class_name: str,
    split: str,
    selection_seed: int,
) -> tuple[list[ArchiveRecordRef], dict[tuple[str, int], int]]:
    target = FORMAL_COUNTS[str(split)]
    class_root = Path(archive_root) / str(split) / "root" / str(class_name)
    scanned = scan_class_archive(class_root, class_name=class_name, split=split)
    ordered = _canonical_nested_order(
        scanned,
        class_name=str(class_name),
        split=str(split),
        seed=int(selection_seed),
    )
    if len(ordered) < target:
        raise RuntimeError(
            f"{class_name}/{split}: only {len(ordered)} positive pairs for target {target}"
        )
    selected = ordered[:target]
    rank_by_identity = {
        (str(row.shard_path.resolve()), int(row.local_index)): rank
        for rank, row in enumerate(selected)
    }
    return selected, rank_by_identity


def _order_identity(row: ArchiveRecordRef) -> str:
    return row.pair_id or f"{row.shard_path.name}:{int(row.local_index)}"


def _canonical_nested_order(
    records: Sequence[ArchiveRecordRef],
    *,
    class_name: str,
    split: str,
    seed: int,
) -> list[ArchiveRecordRef]:
    """Reproduce the preregistered 4090 Q500 order on every host.

    The inherited Stage-9F ordering hashes ``row.shard_path``.  Its original
    audited Real3D-12 runs used the fixed 4090 archive root below, so copying
    the same archive to a different machine otherwise changes the Q500 prefix.
    Canonical shadow references preserve that frozen legacy hash while the
    returned rows retain their actual readable host paths.
    """

    originals: dict[str, ArchiveRecordRef] = {}
    canonical: list[ArchiveRecordRef] = []
    for row in records:
        identity = _order_identity(row)
        originals.setdefault(identity, row)
        canonical.append(
            ArchiveRecordRef(
                class_name=str(row.class_name),
                split=str(row.split),
                shard_path=(
                    CANONICAL_ARCHIVE_ROOT
                    / str(split)
                    / "root"
                    / str(class_name)
                    / "shards"
                    / row.shard_path.name
                ),
                local_index=int(row.local_index),
                metadata=dict(row.metadata),
            )
        )
    ordered = stage9f._nested_order(canonical, seed=int(seed))
    output: list[ArchiveRecordRef] = []
    for row in ordered:
        identity = _order_identity(row)
        if identity not in originals:
            raise RuntimeError(f"canonical Q500 identity drift: {identity}")
        output.append(originals[identity])
    return output


def _sample_record(
    anomaly_dense: np.ndarray,
    clean_dense: np.ndarray,
    changed: np.ndarray,
    *,
    args: argparse.Namespace,
    split: str,
    rank: int,
    pair_id: str,
    arm: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    changed_indices = _stable_indices(
        changed,
        int(args.changed_cap),
        seed=_stable_seed(
            args.selection_seed,
            args.class_name,
            split,
            rank,
            pair_id,
            arm,
            "changed",
        ),
    )
    unchanged_indices = _stable_indices(
        ~np.asarray(changed, dtype=bool),
        int(args.unchanged_cap),
        seed=_stable_seed(
            args.selection_seed,
            args.class_name,
            split,
            rank,
            pair_id,
            arm,
            "unchanged",
        ),
    )
    if changed_indices.size <= 0 or unchanged_indices.size <= 0:
        raise RuntimeError(f"{args.class_name}/{split}/{rank}/{arm}: empty partition")
    anomaly = np.asarray(anomaly_dense, dtype=np.float32)
    clean = np.asarray(clean_dense, dtype=np.float32)
    return {
        "anomaly_changed": np.ascontiguousarray(anomaly[changed_indices]),
        "clean_changed": np.ascontiguousarray(clean[changed_indices]),
        "anomaly_unchanged": np.ascontiguousarray(anomaly[unchanged_indices]),
        "clean_unchanged": np.ascontiguousarray(clean[unchanged_indices]),
        "changed_indices": changed_indices,
        "unchanged_indices": unchanged_indices,
        "metadata": dict(metadata),
    }


def _pack_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot pack an empty formal Q500 shard")
    changed_width = max(int(np.asarray(row["changed_indices"]).size) for row in records)
    unchanged_width = max(int(np.asarray(row["unchanged_indices"]).size) for row in records)
    count = len(records)
    anomaly_changed = torch.zeros(count, changed_width, INPUT_DIM, dtype=torch.float16)
    clean_changed = torch.zeros_like(anomaly_changed)
    anomaly_unchanged = torch.zeros(count, unchanged_width, INPUT_DIM, dtype=torch.float16)
    clean_unchanged = torch.zeros_like(anomaly_unchanged)
    changed_valid = torch.zeros(count, changed_width, dtype=torch.bool)
    unchanged_valid = torch.zeros(count, unchanged_width, dtype=torch.bool)
    changed_indices = torch.full((count, changed_width), -1, dtype=torch.int32)
    unchanged_indices = torch.full((count, unchanged_width), -1, dtype=torch.int32)
    rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(records):
        changed = np.asarray(row["changed_indices"], dtype=np.int64).reshape(-1)
        unchanged = np.asarray(row["unchanged_indices"], dtype=np.int64).reshape(-1)
        c_count, u_count = int(changed.size), int(unchanged.size)
        anomaly_changed[row_index, :c_count] = torch.from_numpy(
            np.asarray(row["anomaly_changed"], dtype=np.float32)
        ).half()
        clean_changed[row_index, :c_count] = torch.from_numpy(
            np.asarray(row["clean_changed"], dtype=np.float32)
        ).half()
        anomaly_unchanged[row_index, :u_count] = torch.from_numpy(
            np.asarray(row["anomaly_unchanged"], dtype=np.float32)
        ).half()
        clean_unchanged[row_index, :u_count] = torch.from_numpy(
            np.asarray(row["clean_unchanged"], dtype=np.float32)
        ).half()
        changed_valid[row_index, :c_count] = True
        unchanged_valid[row_index, :u_count] = True
        changed_indices[row_index, :c_count] = torch.from_numpy(changed.astype(np.int32))
        unchanged_indices[row_index, :u_count] = torch.from_numpy(unchanged.astype(np.int32))
        rows.append(dict(row["metadata"]))
    tensors = (
        anomaly_changed,
        clean_changed,
        anomaly_unchanged,
        clean_unchanged,
    )
    if not all(bool(torch.isfinite(value.float()).all()) for value in tensors):
        raise RuntimeError("packed formal cache contains non-finite features")
    return {
        "rows": rows,
        "anomaly_changed": anomaly_changed.contiguous(),
        "clean_changed": clean_changed.contiguous(),
        "anomaly_unchanged": anomaly_unchanged.contiguous(),
        "clean_unchanged": clean_unchanged.contiguous(),
        "changed_valid": changed_valid.contiguous(),
        "unchanged_valid": unchanged_valid.contiguous(),
        "changed_indices": changed_indices.contiguous(),
        "unchanged_indices": unchanged_indices.contiguous(),
    }


def _build_shard(args: argparse.Namespace) -> Path:
    if args.archive_root is None or args.normal_cache is None:
        raise ValueError("train/val cache construction requires archive and normal caches")
    split = str(args.split)
    if split not in FORMAL_COUNTS:
        raise ValueError(split)
    document = Path(args.feature_contract_document).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    normal_payload, normal_contract = _load_normal_cache(
        Path(args.normal_cache),
        class_name=str(args.class_name),
        document_sha256=_sha256(document),
        checkpoint_sha256=_sha256(checkpoint_path),
    )
    checkpoint, config, reference_ids, references, make_stack = _feature_builder(args)
    if tuple(normal_payload["reference_ids"]) != reference_ids:
        raise RuntimeError("formal shard reference order differs from normal cache")
    if tuple(reference.prototype_id for reference in references) != reference_ids:
        raise RuntimeError("formal shard aligned-reference order drift")

    selected, rank_by_identity = _selected_refs(
        Path(args.archive_root),
        class_name=str(args.class_name),
        split=split,
        selection_seed=int(args.selection_seed),
    )
    worker_index, worker_count = int(args.worker_index), int(args.worker_count)
    assigned = [
        row
        for row in selected
        if rank_by_identity[(str(row.shard_path.resolve()), int(row.local_index))] % worker_count
        == worker_index
    ]
    refs_by_shard: dict[str, list[ArchiveRecordRef]] = defaultdict(list)
    for row in assigned:
        refs_by_shard[str(row.shard_path.resolve())].append(row)

    from core.minimal.reference import estimate_normals

    records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in GENERATOR_ARMS}
    skipped: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    source_resolution_counts: Counter[str] = Counter()
    operator_counts: dict[str, Counter[str]] = {arm: Counter() for arm in GENERATOR_ARMS}
    clean_geometry_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
    clean_geometry_counts: Counter[str] = Counter()
    clean_geometry_sources: dict[str, str] = {}
    clean_geometry_hits = 0
    clean_geometry_misses = 0
    clean_geometry_evictions = 0
    reader = ArchiveClassReader()
    attempted = 0

    for shard_name in sorted(refs_by_shard):
        shard_refs = sorted(refs_by_shard[shard_name], key=lambda row: row.local_index)
        with zipfile.ZipFile(shard_name, "r") as handle:
            for ref in shard_refs:
                attempted += 1
                rank = int(rank_by_identity[(shard_name, int(ref.local_index))])
                try:
                    restored = reader.restore_open(handle, ref)
                except ValueError as error:
                    if flow_cache._is_unverified_positive_array_bundle(error):
                        skipped.append(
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
                flow_points, clean_points = restored.points_at(restored.fps_indices)
                expected = int(config.point_count)
                if flow_points.shape != (expected, 3) or clean_points.shape != flow_points.shape:
                    raise RuntimeError(
                        f"{args.class_name}/{split}/{rank}: invalid FPS pair shape "
                        f"{flow_points.shape}/{clean_points.shape}"
                    )
                source, source_resolution = flow_cache._resolve_reference_source(ref, reference_ids)
                source_index = int(reference_ids.index(source))
                source_counts[source] += 1
                source_resolution_counts[source_resolution] += 1

                clean_points = np.ascontiguousarray(clean_points, dtype=np.float32)
                clean_geometry_sha256 = _array_sha256(clean_points)
                clean_cache_key = f"{source_index}:{clean_geometry_sha256}"
                clean_geometry_counts[clean_geometry_sha256] += 1
                clean_geometry_sources[clean_geometry_sha256] = source
                cached_clean = clean_geometry_cache.get(clean_cache_key)
                clean_cache_miss = cached_clean is None
                if clean_cache_miss:
                    clean_geometry_misses += 1
                    clean_normals = estimate_normals(clean_points, k=int(config.normal_k))
                    clean_stack = np.asarray(
                        make_stack(clean_points, clean_normals), dtype=np.float32
                    )
                    cover = build_dense_neighbourhood_cover(clean_points, neighbours=96)
                else:
                    clean_geometry_hits += 1
                    clean_geometry_cache.move_to_end(clean_cache_key)
                    if not np.array_equal(cached_clean["points"], clean_points):
                        raise RuntimeError(
                            "exact-clean geometry hash collision or cache drift: "
                            f"{args.class_name}/{split}/{rank}"
                        )
                    clean_normals = cached_clean["normals"]
                    cover = cached_clean["cover"]
                    clean_dense = cached_clean["dense"]

                flow_normals = estimate_normals(flow_points, k=int(config.normal_k))
                flow_stack = np.asarray(make_stack(flow_points, flow_normals), dtype=np.float32)

                realization = paper_norm_as(
                    clean_points,
                    clean_normals,
                    seed=paper_cache._record_seed(
                        int(args.selection_seed),
                        str(args.class_name),
                        split,
                        rank,
                        ref.pair_id,
                    ),
                    patch_count=64,
                    beta_min=0.06,
                    beta_max=0.12,
                )
                paper_points = np.asarray(realization.points, dtype=np.float32)
                paper_normals = estimate_normals(paper_points, k=int(config.normal_k))
                paper_stack = np.asarray(make_stack(paper_points, paper_normals), dtype=np.float32)
                if clean_cache_miss:
                    dense_rows = build_dense_stage9_feature_batch(
                        [clean_stack, flow_stack, paper_stack],
                        clean_points,
                        normal_contract,
                        source_index=source_index,
                        cover=cover,
                        chunk_size=int(args.chunk_size),
                    )
                    clean_dense, flow_dense, paper_dense = dense_rows
                    cached_clean = {
                        "points": clean_points.copy(),
                        "normals": np.ascontiguousarray(clean_normals),
                        "cover": cover,
                        "dense": np.ascontiguousarray(clean_dense),
                    }
                    clean_geometry_cache[clean_cache_key] = cached_clean
                    while len(clean_geometry_cache) > int(args.clean_cache_size):
                        clean_geometry_cache.popitem(last=False)
                        clean_geometry_evictions += 1
                else:
                    flow_dense, paper_dense = build_dense_stage9_feature_batch(
                        [flow_stack, paper_stack],
                        clean_points,
                        normal_contract,
                        source_index=source_index,
                        cover=cover,
                        chunk_size=int(args.chunk_size),
                    )

                arm_rows = {
                    "F": (
                        flow_points,
                        flow_dense,
                        str(ref.op_type),
                        {"source_flow_op_type": str(ref.op_type)},
                    ),
                    "P-paper": (
                        paper_points,
                        paper_dense,
                        str(realization.op_type),
                        {
                            "source_flow_op_type": str(ref.op_type),
                            "paper_audit": dict(realization.audit),
                        },
                    ),
                }
                for arm, (anomaly_points, anomaly_dense, op_type, arm_audit) in arm_rows.items():
                    changed = changed_point_mask(anomaly_points, clean_points)
                    metadata = {
                        "class_name": str(args.class_name),
                        "split": split,
                        "record_rank": rank,
                        "pair_id": str(ref.pair_id),
                        "source_index": source_index,
                        "source_id": source,
                        "source_resolution": source_resolution,
                        "op_type": op_type,
                        "generator_arm": arm,
                        "archive_shard": shard_name,
                        "archive_local_index": int(ref.local_index),
                        "clean_geometry_sha256": clean_geometry_sha256,
                        "changed_points_full": int(changed.sum()),
                        "unchanged_points_full": int((~changed).sum()),
                        **arm_audit,
                    }
                    record = _sample_record(
                        anomaly_dense,
                        clean_dense,
                        changed,
                        args=args,
                        split=split,
                        rank=rank,
                        pair_id=str(ref.pair_id),
                        arm=arm,
                        metadata=metadata,
                    )
                    record["metadata"]["changed_points_sampled"] = int(
                        record["changed_indices"].size
                    )
                    record["metadata"]["unchanged_points_sampled"] = int(
                        record["unchanged_indices"].size
                    )
                    records[arm].append(record)
                    operator_counts[arm][op_type] += 1

                if int(args.progress_every) > 0 and attempted % int(args.progress_every) == 0:
                    print(
                        f"[pcdd-q500-cache] class={args.class_name} split={split} "
                        f"worker={worker_index}/{worker_count} attempted={attempted}/"
                        f"{len(assigned)} retained={len(records['F'])}",
                        flush=True,
                    )

    if len(records["F"]) != len(records["P-paper"]):
        raise RuntimeError("formal F/P-paper retained row counts differ")
    if [row["metadata"]["record_rank"] for row in records["F"]] != [
        row["metadata"]["record_rank"] for row in records["P-paper"]
    ]:
        raise RuntimeError("formal F/P-paper record ordering differs")
    packed = {arm: _pack_records(records[arm]) for arm in GENERATOR_ARMS}
    payload = {
        "format": SHARD_FORMAT,
        "class_name": str(args.class_name),
        "split": split,
        "worker_index": worker_index,
        "worker_count": worker_count,
        "formal_prefix_count": FORMAL_COUNTS[split],
        "selection_seed": int(args.selection_seed),
        "selection_order_contract": SELECTION_ORDER_CONTRACT,
        "selection_order_canonical_archive_root": str(CANONICAL_ARCHIVE_ROOT),
        "feature_contract": FEATURE_CONTRACT,
        "feature_contract_document": str(document),
        "feature_contract_document_sha256": _sha256(document),
        "feature_checkpoint": str(checkpoint_path),
        "feature_checkpoint_sha256": _sha256(checkpoint_path),
        "normal_cache": str(Path(args.normal_cache).expanduser().resolve()),
        "normal_cache_sha256": _sha256(Path(args.normal_cache).expanduser().resolve()),
        "reference_ids": list(reference_ids),
        "arms": packed,
        "audit": {
            "assigned_records": int(len(assigned)),
            "attempted_records": int(attempted),
            "retained_records": int(len(records["F"])),
            "skipped_records": skipped,
            "source_counts": dict(source_counts),
            "source_resolution_counts": dict(source_resolution_counts),
            "operator_counts": {arm: dict(operator_counts[arm]) for arm in GENERATOR_ARMS},
            "selection_order_contract": SELECTION_ORDER_CONTRACT,
            "selection_order_canonical_archive_root": str(CANONICAL_ARCHIVE_ROOT),
            "unique_clean_geometries": int(len(clean_geometry_counts)),
            "clean_geometry_cache_capacity": int(args.clean_cache_size),
            "clean_geometry_hits": int(clean_geometry_hits),
            "clean_geometry_misses": int(clean_geometry_misses),
            "clean_geometry_evictions": int(clean_geometry_evictions),
            "clean_geometry_counts": dict(clean_geometry_counts),
            "clean_geometry_sources": clean_geometry_sources,
            "neighbours": int(args.neighbours),
            "changed_cap": int(args.changed_cap),
            "unchanged_cap": int(args.unchanged_cap),
            "dense_chunk_size": int(args.chunk_size),
            "paper_partition_count": 64,
            "paper_beta_min": 0.06,
            "paper_beta_max": 0.12,
            "all_features_finite": True,
            "official_path_argument_present": False,
            "official_split_opened": False,
            "official_labels_loaded": False,
            "real_anomalies_used_by_feature_checkpoint": bool(
                checkpoint.get("real_anomalies_used", False)
            ),
        },
    }
    output = _save_torch(Path(args.output), payload)
    _write_json(
        output.with_suffix(".json"),
        {
            "format": SHARD_FORMAT,
            "class_name": str(args.class_name),
            "split": split,
            "worker_index": worker_index,
            "worker_count": worker_count,
            "output": output,
            "sha256": _sha256(output),
            "audit": payload["audit"],
        },
    )
    print(output, flush=True)
    return output


def run(args: argparse.Namespace) -> Path:
    _frozen_args(args)
    if str(args.split) == "normal":
        return _build_normal(args)
    return _build_shard(args)


if __name__ == "__main__":
    run(_parse_args())
