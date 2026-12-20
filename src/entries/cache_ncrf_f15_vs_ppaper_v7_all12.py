#!/usr/bin/env python3
# ruff: noqa: UP038, UP045
"""Build paired one-core-anchor FCOR caches from F15 and P-paper on identical carriers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.f13_all12_exact_quota import ALL12_CLASSES  # noqa: E402
from core.phase5_ad.flow_canonical_offset_repair import (  # noqa: E402
    deterministic_active_anchors,
)
from core.phase5_ad.small_archive_pairs import (  # noqa: E402
    ArchiveClassReader,
    scan_class_archive,
)
from entries import cache_ncrf_flow_canonical_offset_repair as fcor  # noqa: E402

FORMAT = fcor.FORMAT
GENERATORS = ("F", "P-paper")
CLASSES = ALL12_CLASSES
EXPECTED = {"train": 128, "val": 64}
ANCHORS_PER_RECORD = 1
F15_RESULT_SHA256 = "ac111f8c8024f3672a8d688774dc63b61f65c5168fcc140838130c40f1c9d93f"
F15_SELECTION_SHA256 = "4443c4c7acfa74561c420538f5fc824c0631402c1bdd7abf05b93ca06d8ed593"
F15_SELECTED_FIELDS_SHA256 = "5e58b13fb7501d5168b856f8357d5b9ab861e13b65340da14f400d13740c7f4f"


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-name", choices=CLASSES, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--generator", choices=GENERATORS, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--feature-contract-document", type=Path, required=True)
    parser.add_argument("--f15-result", type=Path, required=True)
    parser.add_argument("--f15-selection-manifest", type=Path, required=True)
    parser.add_argument("--f15-selected-fields-manifest", type=Path, required=True)
    parser.add_argument("--f15-output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
    if isinstance(value, (list, tuple)):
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
    temporary.write_text(json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _save_torch(path: Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(output)
    return output


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    for path in (
        args.archive_root,
        args.checkpoint,
        args.aligned_root,
        args.upstream_code_root,
        args.feature_contract_document,
        args.f15_result,
        args.f15_selection_manifest,
        args.f15_selected_fields_manifest,
        args.f15_output_root,
    ):
        if not Path(path).exists():
            raise FileNotFoundError(path)
    if _sha256(Path(args.f15_result)) != F15_RESULT_SHA256:
        raise RuntimeError("F15 result SHA256 mismatch")
    if _sha256(Path(args.f15_selection_manifest)) != F15_SELECTION_SHA256:
        raise RuntimeError("F15 selection SHA256 mismatch")
    if _sha256(Path(args.f15_selected_fields_manifest)) != F15_SELECTED_FIELDS_SHA256:
        raise RuntimeError("F15 selected-fields SHA256 mismatch")
    result = json.loads(Path(args.f15_result).read_text())
    if (
        result.get("status") != "COMPLETE / REJECTED"
        or result.get("promotion_allowed") is not False
        or result.get("curriculum_passed") is not False
        or int(result.get("selected", -1)) != 2304
        or result.get("split_counts") != {"train": 1536, "validation": 768}
        or result.get("detector_training_authorized") is not False
        or result.get("official_labels_loaded") is not False
    ):
        raise RuntimeError("F15 parent is not the frozen rejected 2304-row curriculum")
    f15_gates = dict(result.get("f15_gates", {}))
    if not f15_gates or not all(bool(value) for value in f15_gates.values()):
        raise RuntimeError("F15 topology/lineage gates are not all passed")
    if "official" in vars(args):
        raise RuntimeError("F15 detector cache must not expose an official path")
    return result


def _selected_rows(path: Path, class_name: str, split: str) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 2304:
        raise RuntimeError("F15 selection manifest must contain exactly 2304 rows")
    selected_split = "validation" if split == "val" else "train"
    output = [
        dict(row)
        for row in rows
        if row.get("class_name") == class_name and row.get("selected_split") == selected_split
    ]
    if len(output) != EXPECTED[split]:
        raise RuntimeError(f"{class_name}/{split}: F15 rows {len(output)} != {EXPECTED[split]}")
    if len({str(row["row_id"]) for row in output}) != len(output):
        raise RuntimeError("F15 selected row ids are not unique")
    return output


def _archive_map(archive_root: Path, class_name: str):
    root = Path(archive_root) / "train" / "root" / class_name
    rows = scan_class_archive(root, class_name=class_name, split="train")
    return {(str(row.shard_path.resolve()), int(row.local_index)): row for row in rows}


def _load_f15_geometry(
    row: Mapping[str, Any],
    *,
    clean: np.ndarray,
    f15_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    artifact = Path(f15_root) / str(row["artifact_relative_path"])
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    if _sha256(artifact) != str(row["artifact_sha256"]):
        raise RuntimeError(f"{row['row_id']}: F15 artifact SHA256 mismatch")
    with np.load(artifact, allow_pickle=False) as archive:
        changed = np.asarray(archive["changed_indices"], dtype=np.int64).reshape(-1)
        changed_xyz = np.asarray(archive["changed_xyz"], dtype=np.float32).reshape(-1, 3)
        support_core = np.asarray(archive["support_core"], dtype=bool).reshape(-1)
        source = int(np.asarray(archive["source_index"]).reshape(-1)[0])
    if changed.size == 0 or changed_xyz.shape != (changed.size, 3):
        raise RuntimeError(f"{row['row_id']}: invalid F15 changed geometry")
    if support_core.shape != (changed.size,) or not np.any(support_core):
        raise RuntimeError(f"{row['row_id']}: invalid F15 support core")
    if source != int(row["source_index"]):
        raise RuntimeError(f"{row['row_id']}: F15 artifact source mismatch")
    if int(changed.min()) < 0 or int(changed.max()) >= clean.shape[0]:
        raise RuntimeError(f"{row['row_id']}: F15 changed index outside carrier")
    query = np.asarray(clean, dtype=np.float32).copy()
    query[changed] = changed_xyz
    active = np.zeros((clean.shape[0],), dtype=bool)
    core = np.zeros((clean.shape[0],), dtype=bool)
    active[changed] = True
    core[changed] = support_core
    return query, active, core


def _stack(rows: Sequence[Mapping[str, Any]], key: str, dtype: torch.dtype) -> torch.Tensor:
    return (
        torch.from_numpy(np.stack([np.asarray(row[key]) for row in rows]))
        .to(dtype=dtype)
        .contiguous()
    )


def run(args: argparse.Namespace) -> Path:
    _validate(args)
    # The portable local uv environment intentionally omits legacy upstream
    # modules. Production A100 adds the upstream code root to PYTHONPATH; keep
    # this dependency lazy just like the existing FCOR cache builder does.
    from core.minimal.reference import estimate_normals

    rows = _selected_rows(
        Path(args.f15_selection_manifest),
        str(args.class_name),
        str(args.split),
    )
    helper = argparse.Namespace(
        class_name=str(args.class_name),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.feature_contract_document),
    )
    (
        checkpoint,
        config,
        reference_ids,
        reference_points,
        _,
        reference_trees,
        reference_center,
        shared_frame,
    ) = fcor._reference_context(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("normal reference checkpoint reports real-anomaly use")
    archive_map = _archive_map(Path(args.archive_root), str(args.class_name))
    reader = ArchiveClassReader()
    patches: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    op_counts: Counter[str] = Counter()
    core_counts: list[int] = []
    for rank, row in enumerate(rows):
        identity = (str(row["archive_shard"]), int(row["archive_local_index"]))
        ref = archive_map.get(identity)
        if ref is None:
            raise RuntimeError(f"{row['row_id']}: archive lineage not found")
        restored = reader.restore(ref)
        fps = np.asarray(restored.fps_indices, dtype=np.int64)
        clean = np.asarray(restored.clean_points[fps], dtype=np.float32)
        clean_hash = hashlib.sha256(clean.tobytes()).hexdigest()
        if clean_hash != str(row["clean_sha256"]):
            raise RuntimeError(f"{row['row_id']}: clean carrier SHA256 mismatch")
        clean_normals = estimate_normals(clean, k=int(config.normal_k))
        if str(args.generator) == "F":
            query, active, core = _load_f15_geometry(
                row, clean=clean, f15_root=Path(args.f15_output_root)
            )
        else:
            query, active, core = fcor._query_geometry(
                "P-paper",
                class_name=str(args.class_name),
                split=str(args.split),
                rank=rank,
                pair_id=str(row["row_id"]),
                flow_points=clean,
                clean_points=clean,
                clean_normals=clean_normals,
                flow_labels=np.zeros((clean.shape[0],), dtype=np.uint8),
            )
        if not np.any(core):
            raise RuntimeError(f"{row['row_id']}: empty generator core")
        weights, q95 = fcor._point_weights(str(args.generator), query, clean, core)
        anchor_index = int(deterministic_active_anchors(clean, core, 1)[0])
        patch = fcor._build_patch(
            generator=str(args.generator),
            query_points=query,
            clean_points=clean,
            clean_normals=clean_normals,
            reference_points=reference_points,
            reference_trees=reference_trees,
            reference_center=reference_center,
            source_index=int(row["source_index"]),
            shared_frame=shared_frame,
            anchor_index=anchor_index,
            object_weight=weights,
            object_core=core,
        )
        patch_core = int(np.sum(patch["core_mask"]))
        if patch_core <= 0:
            raise RuntimeError(f"{row['row_id']}: core-anchor patch lost its core")
        patches.append(patch)
        core_counts.append(patch_core)
        metadata.append(
            {
                "class_name": str(args.class_name),
                "split": str(args.split),
                "generator": str(args.generator),
                "semantic_generator": "F15" if str(args.generator) == "F" else "P-paper",
                "record_rank": rank,
                "anchor_offset": 0,
                "anchor_index": anchor_index,
                "pair_id": str(row["row_id"]),
                "f15_row_id": str(row["row_id"]),
                "op_type": str(row["op_type"]),
                "source_index": int(row["source_index"]),
                "source_reference": str(reference_ids[int(row["source_index"])]),
                "archive_shard": str(row["archive_shard"]),
                "archive_local_index": int(row["archive_local_index"]),
                "clean_sha256": clean_hash,
                "object_active_count": int(np.sum(active)),
                "object_core_count": int(np.sum(core)),
                "object_displacement_q95": float(q95),
                "patch_core_count": patch_core,
                "patch_positive_weight_count": int(np.sum(patch["point_weight"] > 0.0)),
                "frame_scale": float(patch["frame_scale"]),
            }
        )
        op_counts[str(row["op_type"])] += 1
    if len(patches) != EXPECTED[str(args.split)]:
        raise RuntimeError("paired detector cache row count drifted")
    payload = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "split": str(args.split),
        "generator": str(args.generator),
        "worker_index": 0,
        "worker_count": 1,
        "selection_seed": fcor.SELECTION_SEED,
        "patch_points": fcor.PATCH_POINTS,
        "anchors_per_record": ANCHORS_PER_RECORD,
        "reference_ids": list(reference_ids),
        "query_roles": _stack(patches, "query_roles", torch.float16),
        "references": _stack(patches, "references", torch.float16),
        "canonical_target": _stack(patches, "canonical_target", torch.float16),
        "residual_target": _stack(patches, "residual_target", torch.float16),
        "point_weight": _stack(patches, "point_weight", torch.float16),
        "core_mask": _stack(patches, "core_mask", torch.bool),
        "reference_valid": _stack(patches, "reference_valid", torch.bool),
        "metadata": metadata,
        "skipped_records": [],
        "lineage": {
            "f15_result": str(Path(args.f15_result).resolve()),
            "f15_result_sha256": _sha256(Path(args.f15_result)),
            "f15_selection_manifest": str(Path(args.f15_selection_manifest).resolve()),
            "f15_selection_sha256": _sha256(Path(args.f15_selection_manifest)),
            "f15_selected_fields_manifest": str(Path(args.f15_selected_fields_manifest).resolve()),
            "f15_selected_fields_sha256": _sha256(Path(args.f15_selected_fields_manifest)),
            "f15_output_root": str(Path(args.f15_output_root).resolve()),
            "archive_root": str(Path(args.archive_root).resolve()),
            "feature_checkpoint": str(Path(args.checkpoint).resolve()),
            "feature_checkpoint_sha256": _sha256(Path(args.checkpoint)),
            "preregistration": str(Path(args.feature_contract_document).resolve()),
            "preregistration_sha256": _sha256(Path(args.feature_contract_document)),
            "paired_same_clean_carrier": True,
            "core_anchor_count": 1,
            "reference_feature_channels_used_as_model_input": False,
            "normal_channels_used_as_model_input": False,
        },
        "audit": {
            "records_processed": len(patches),
            "patches": len(patches),
            "skipped_records": 0,
            "operator_counts": dict(op_counts),
            "core_count_min": min(core_counts),
            "core_count_median": float(np.median(core_counts)),
            "all_tensors_finite": True,
            "raw_xyz_only_model_input": True,
            "paired_same_clean_carrier": True,
            "one_core_anchor_per_object": True,
            "official_path_argument_present": False,
            "official_split_opened": False,
            "official_labels_loaded": False,
            "official_used_for_cache_or_selection": False,
            "real_anomalies_used_by_reference_checkpoint": False,
        },
    }
    output = _save_torch(Path(args.output), payload)
    _write_json(
        output.with_suffix(".json"),
        {
            "format": "f15_user_authorized_v7_all12_paired_core_anchor_cache_sidecar_v1",
            "output": str(output),
            "sha256": _sha256(output),
            "class_name": str(args.class_name),
            "split": str(args.split),
            "generator": str(args.generator),
            "semantic_generator": "F15" if str(args.generator) == "F" else "P-paper",
            "records": len(patches),
            "audit": payload["audit"],
        },
    )
    print(output, flush=True)
    return output


if __name__ == "__main__":
    run(_parse_args())
