#!/usr/bin/env python3
"""Build matched float32 F15 anomaly/clean caches for the ECRMF comparison."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries import build_real3d12_flow_archive_ecrmf_cache as flow_cache  # noqa: E402
from entries import cache_ncrf_f15_vs_ppaper_v7_all12 as f15_parent  # noqa: E402
from entries import cache_ncrf_flow_canonical_offset_repair as reference_cache  # noqa: E402

FORMAT = "real3d12_f15_ecrmf_pair_cache_v1"
SEED = 20260812
TRAIN_PAIRS_PER_OPERATION = 32
TRAIN_PAIRS_PER_CLASS = 64
VALIDATION_PAIRS_PER_CLASS = 64
CLASSES = flow_cache.CLASSES


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-class")
    build.add_argument("--class-name", choices=CLASSES, required=True)
    build.add_argument("--archive-root", type=Path, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--aligned-root", type=Path, required=True)
    build.add_argument("--upstream-code-root", type=Path, required=True)
    build.add_argument("--reference-contract-document", type=Path, required=True)
    build.add_argument("--f15-result", type=Path, required=True)
    build.add_argument("--f15-selection-manifest", type=Path, required=True)
    build.add_argument("--f15-selected-fields-manifest", type=Path, required=True)
    build.add_argument("--f15-output-root", type=Path, required=True)
    build.add_argument("--flow-cache-root", type=Path, required=True)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--progress-every", type=int, default=8)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--cache-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))

    audit = subparsers.add_parser("audit")
    audit.add_argument("--cache-root", type=Path, required=True)
    audit.add_argument("--flow-cache-root", type=Path, required=True)
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_digest(*values: object) -> str:
    return hashlib.sha256("|".join(str(value) for value in values).encode()).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(f15_parent._sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def exact_change_labels(
    anomaly_xyz: np.ndarray,
    clean_xyz: np.ndarray,
    historical_core: np.ndarray,
) -> np.ndarray:
    anomaly = np.asarray(anomaly_xyz, dtype=np.float32)
    clean = np.asarray(clean_xyz, dtype=np.float32)
    core = np.asarray(historical_core, dtype=bool).reshape(-1)
    if anomaly.shape != clean.shape or anomaly.ndim != 2 or anomaly.shape[1] != 3:
        raise ValueError("F15 pair geometry must be aligned Nx3")
    if core.shape != (anomaly.shape[0],):
        raise ValueError("F15 historical core shape drift")
    exact = np.any(anomaly != clean, axis=1)
    if not bool(exact.any()):
        raise RuntimeError("F15 pair has no exact changed point")
    return exact.astype(np.uint8)


def support_provenance(
    exact_change: np.ndarray,
    active_support: np.ndarray,
    historical_core: np.ndarray,
) -> dict[str, int | bool]:
    """Audit generator support without using it as the detector target."""

    exact = np.asarray(exact_change, dtype=bool).reshape(-1)
    active = np.asarray(active_support, dtype=bool).reshape(-1)
    core = np.asarray(historical_core, dtype=bool).reshape(-1)
    if exact.shape != active.shape or exact.shape != core.shape:
        raise ValueError("F15 support provenance shape drift")
    if bool(np.any(core & ~active)):
        raise RuntimeError("F15 historical core lies outside active support")
    exact_outside_active = exact & ~active
    if bool(np.any(exact_outside_active)):
        raise RuntimeError("F15 exact geometric change lies outside active support")
    active_overlap = active & exact
    active_zero = active & ~exact
    core_overlap = core & exact
    core_zero = core & ~exact
    return {
        "active_support_points": int(active.sum()),
        "active_support_exact_overlap_points": int(active_overlap.sum()),
        "active_support_zero_displacement_points": int(active_zero.sum()),
        "active_support_subset_of_exact_change": not bool(active_zero.any()),
        "exact_change_outside_active_support_points": int(exact_outside_active.sum()),
        "historical_core_positive_points": int(core.sum()),
        "historical_core_exact_overlap_points": int(core_overlap.sum()),
        "historical_core_zero_displacement_points": int(core_zero.sum()),
        "historical_core_subset_of_exact_change": not bool(core_zero.any()),
    }


def select_f15_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    class_name: str,
    split: str,
) -> list[dict[str, Any]]:
    source = [dict(row) for row in rows]
    if split == "val":
        if len(source) != VALIDATION_PAIRS_PER_CLASS:
            raise RuntimeError(f"{class_name}/val F15 count drift")
        return sorted(
            source, key=lambda row: _stable_digest(SEED, "val", class_name, row["row_id"])
        )
    selected: list[dict[str, Any]] = []
    for operation in ("bulge", "dent"):
        candidates = [row for row in source if str(row["op_type"]) == operation]
        ranked = sorted(
            candidates,
            key=lambda row: _stable_digest(
                SEED,
                "train",
                class_name,
                operation,
                row["row_id"],
            ),
        )
        if len(ranked) < TRAIN_PAIRS_PER_OPERATION:
            raise RuntimeError(f"{class_name}/{operation}: insufficient F15 train rows")
        selected.extend(ranked[:TRAIN_PAIRS_PER_OPERATION])
    selected.sort(key=lambda row: _stable_digest(SEED, "train-final", class_name, row["row_id"]))
    if len(selected) != TRAIN_PAIRS_PER_CLASS:
        raise RuntimeError(f"{class_name}: matched F15 train count drift")
    return selected


def _validate_inputs(args: argparse.Namespace) -> None:
    helper = argparse.Namespace(
        archive_root=Path(args.archive_root),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.reference_contract_document),
        f15_result=Path(args.f15_result),
        f15_selection_manifest=Path(args.f15_selection_manifest),
        f15_selected_fields_manifest=Path(args.f15_selected_fields_manifest),
        f15_output_root=Path(args.f15_output_root),
        output=Path(args.output_root) / "unused.pt",
    )
    f15_parent._validate(helper)
    flow_class = Path(args.flow_cache_root) / str(args.class_name)
    manifest = json.loads((flow_class / "class_manifest.json").read_text())
    if (
        manifest.get("format") != flow_cache.FORMAT
        or manifest.get("reference_source") != "authoritative_aligned_normal_references"
        or manifest.get("staging_retained") is not True
    ):
        raise RuntimeError("flow ECRMF cache is not the authoritative shared normal branch")


def _flow_references(flow_cache_root: Path, class_name: str) -> np.ndarray:
    path = Path(flow_cache_root) / class_name / "references" / "xyz.npy"
    values = np.asarray(np.load(path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    if values.shape != (4, flow_cache.POINT_COUNT, 3):
        raise RuntimeError(f"{class_name}: flow reference shape drift")
    return values


def _stores(root: Path, records: int) -> dict[str, np.memmap]:
    return {
        "xyz": flow_cache._open_memmap(
            root / "xyz.npy", "<f4", (records, flow_cache.POINT_COUNT, 3)
        ),
        "labels": flow_cache._open_memmap(
            root / "labels.npy", "u1", (records, flow_cache.POINT_COUNT)
        ),
        "local": flow_cache._open_memmap(
            root / "local.npy",
            "<u2",
            (records, flow_cache.POINT_COUNT, flow_cache.FULL_NEIGHBOURS),
        ),
        "coarse": flow_cache._open_memmap(
            root / "coarse.npy", "<u2", (records, flow_cache.COARSE_POINTS)
        ),
        "coarse_local": flow_cache._open_memmap(
            root / "coarse_local.npy",
            "<u2",
            (records, flow_cache.COARSE_POINTS, flow_cache.COARSE_NEIGHBOURS),
        ),
        "interpolation": flow_cache._open_memmap(
            root / "interpolation.npy",
            "<u2",
            (records, flow_cache.POINT_COUNT, flow_cache.INTERPOLATION_NEIGHBOURS),
        ),
        "cross": flow_cache._open_memmap(
            root / "cross.npy",
            "<u2",
            (
                records,
                4,
                flow_cache.POINT_COUNT,
                flow_cache.REFERENCE_NEIGHBOURS,
            ),
        ),
    }


def _write_record(
    stores: Mapping[str, np.memmap],
    index: int,
    xyz: np.ndarray,
    labels: np.ndarray,
    references: np.ndarray,
) -> None:
    local = flow_cache._tree_index(xyz, xyz, flow_cache.FULL_NEIGHBOURS)
    hierarchy = flow_cache.hierarchy_indices_numpy(
        xyz,
        coarse_points=flow_cache.COARSE_POINTS,
        coarse_neighbours=flow_cache.COARSE_NEIGHBOURS,
        interpolation_neighbours=flow_cache.INTERPOLATION_NEIGHBOURS,
    )
    cross = np.stack(
        [
            flow_cache._tree_index(xyz, reference, flow_cache.REFERENCE_NEIGHBOURS)
            for reference in references
        ]
    ).astype(np.uint16)
    stores["xyz"][index] = xyz
    stores["labels"][index] = labels
    stores["local"][index] = local
    stores["coarse"][index] = hierarchy["coarse_index"]
    stores["coarse_local"][index] = hierarchy["coarse_local_index"]
    stores["interpolation"][index] = hierarchy["interpolation_index"]
    stores["cross"][index] = cross


def _build_split(
    args: argparse.Namespace,
    split: str,
    selected_rows: Sequence[Mapping[str, Any]],
    archive_map: Mapping[tuple[str, int], Any],
    reader: Any,
    frame: Any,
    references: np.ndarray,
    output: Path,
) -> dict[str, Any]:
    pair_count = len(selected_rows)
    records = pair_count * 2
    output.mkdir(parents=True, exist_ok=False)
    stores = _stores(output, records)
    metadata: list[dict[str, Any]] = []
    try:
        for rank, row in enumerate(selected_rows):
            identity = (str(row["archive_shard"]), int(row["archive_local_index"]))
            reference = archive_map.get(identity)
            if reference is None:
                raise RuntimeError(f"{row['row_id']}: clean archive lineage not found")
            restored = reader.restore(reference)
            fps = np.asarray(restored.fps_indices, dtype=np.int64)
            clean = np.asarray(restored.clean_points[fps], dtype=np.float32)
            if clean.shape != (flow_cache.POINT_COUNT, 3):
                raise RuntimeError(f"{row['row_id']}: clean point-count drift")
            clean_sha = hashlib.sha256(clean.tobytes()).hexdigest()
            if clean_sha != str(row["clean_sha256"]):
                raise RuntimeError(f"{row['row_id']}: clean SHA mismatch")
            query, active, core = f15_parent._load_f15_geometry(
                row,
                clean=clean,
                f15_root=Path(args.f15_output_root),
            )
            exact = exact_change_labels(query, clean, core)
            provenance = support_provenance(exact, active, core)
            query_local = frame.transform_points(query).astype(np.float32)
            clean_local = frame.transform_points(clean).astype(np.float32)
            anomaly_index = 2 * rank
            clean_index = anomaly_index + 1
            _write_record(stores, anomaly_index, query_local, exact, references)
            _write_record(
                stores,
                clean_index,
                clean_local,
                np.zeros_like(exact),
                references,
            )
            common = {
                "pair_id": str(row["row_id"]),
                "f15_row_id": str(row["row_id"]),
                "op_type": str(row["op_type"]),
                "source_index": int(row["source_index"]),
                "archive_shard": str(row["archive_shard"]),
                "archive_local_index": int(row["archive_local_index"]),
                "clean_sha256": clean_sha,
                "active_for_training": True,
                "exact_change_positive_points": int(exact.sum()),
                **provenance,
                "continuous_point_weight_used": False,
            }
            metadata.append(
                {
                    **common,
                    "index": anomaly_index,
                    "pair_role": "anomaly",
                    "positive_points": int(exact.sum()),
                }
            )
            metadata.append(
                {
                    **common,
                    "index": clean_index,
                    "pair_role": "clean",
                    "positive_points": 0,
                }
            )
            if int(args.progress_every) > 0 and (rank + 1) % int(args.progress_every) == 0:
                print(
                    f"[f15-ecrmf-cache] class={args.class_name} split={split} "
                    f"pair={rank + 1}/{pair_count}",
                    flush=True,
                )
    finally:
        for store in stores.values():
            store.flush()
    _write_json(output / "rows.json", {"rows": metadata})
    files = {name: flow_cache._array_manifest(output / f"{name}.npy") for name in stores}
    manifest = {
        "format": FORMAT,
        "class_name": str(args.class_name),
        "split": split,
        "pairs": pair_count,
        "records": records,
        "point_count": flow_cache.POINT_COUNT,
        "graph_contract": flow_cache.GRAPH_CONTRACT,
        "geometry_dtype": "float32",
        "label_contract": "exact_pair_change",
        "support_provenance_contract": "descriptive_active_core_vs_exact_xyz_v1",
        "reference_source": "shared_flow_ecrmf_authoritative_references",
        "files": files,
        "rows_sha256": _sha256(output / "rows.json"),
        "official_labels_loaded": False,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def build_class(args: argparse.Namespace) -> Path:
    _validate_inputs(args)
    if int(args.progress_every) < 0:
        raise ValueError("progress-every must be non-negative")
    class_name = str(args.class_name)
    output = Path(args.output_root).expanduser().resolve() / class_name
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing existing F15 ECRMF class cache: {output}")
    temporary.mkdir(parents=True, exist_ok=False)
    train_source = f15_parent._selected_rows(Path(args.f15_selection_manifest), class_name, "train")
    val_source = f15_parent._selected_rows(Path(args.f15_selection_manifest), class_name, "val")
    train_rows = select_f15_rows(train_source, class_name=class_name, split="train")
    val_rows = select_f15_rows(val_source, class_name=class_name, split="val")
    if {str(row["row_id"]) for row in train_rows} & {str(row["row_id"]) for row in val_rows}:
        raise RuntimeError(f"{class_name}: F15 train/validation overlap")
    helper = argparse.Namespace(
        class_name=class_name,
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.reference_contract_document),
    )
    checkpoint, _, _, reference_points, _, _, _, frame = reference_cache._reference_context(helper)
    if bool(checkpoint.get("real_anomalies_used", False)):
        raise RuntimeError("normal reference checkpoint reports real-anomaly use")
    expected_refs = np.stack(
        [frame.transform_points(np.asarray(row, dtype=np.float32)) for row in reference_points]
    ).astype(np.float32)
    references = _flow_references(Path(args.flow_cache_root), class_name)
    if not np.array_equal(expected_refs, references):
        raise RuntimeError(f"{class_name}: F15/flow authoritative reference drift")
    archive_map = f15_parent._archive_map(Path(args.archive_root), class_name)
    reader = f15_parent.ArchiveClassReader()
    try:
        train_manifest = _build_split(
            args,
            "train",
            train_rows,
            archive_map,
            reader,
            frame,
            references,
            temporary / "train",
        )
        val_manifest = _build_split(
            args,
            "val",
            val_rows,
            archive_map,
            reader,
            frame,
            references,
            temporary / "val",
        )
        class_manifest = {
            "format": FORMAT,
            "class_name": class_name,
            "train_manifest_sha256": _sha256(temporary / "train" / "manifest.json"),
            "validation_manifest_sha256": _sha256(temporary / "val" / "manifest.json"),
            "train_pairs": train_manifest["pairs"],
            "validation_pairs": val_manifest["pairs"],
            "flow_reference_manifest_sha256": _sha256(
                Path(args.flow_cache_root) / class_name / "references" / "manifest.json"
            ),
            "flow_reference_manifest": str(
                (Path(args.flow_cache_root) / class_name / "references" / "manifest.json").resolve()
            ),
            "f15_result_sha256": _sha256(Path(args.f15_result)),
            "f15_selection_sha256": _sha256(Path(args.f15_selection_manifest)),
            "f15_selected_fields_sha256": _sha256(Path(args.f15_selected_fields_manifest)),
            "float16_dense_cache_used": False,
            "official_labels_loaded": False,
        }
        _write_json(temporary / "class_manifest.json", class_manifest)
        os.replace(temporary, output)
    except Exception:
        raise
    result = output / "class_manifest.json"
    print(result, flush=True)
    return result


def finalize(args: argparse.Namespace) -> Path:
    root = Path(args.cache_root).resolve()
    classes: dict[str, Any] = {}
    for class_name in args.classes:
        path = root / class_name / "class_manifest.json"
        row = json.loads(path.read_text())
        if (
            row.get("format") != FORMAT
            or int(row.get("train_pairs", -1)) != TRAIN_PAIRS_PER_CLASS
            or int(row.get("validation_pairs", -1)) != VALIDATION_PAIRS_PER_CLASS
            or row.get("float16_dense_cache_used") is not False
        ):
            raise RuntimeError(f"invalid F15 ECRMF class manifest: {path}")
        classes[class_name] = {"path": str(path.resolve()), "sha256": _sha256(path)}
    result = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED",
        "classes": list(args.classes),
        "train_pairs_per_class": TRAIN_PAIRS_PER_CLASS,
        "validation_pairs_per_class": VALIDATION_PAIRS_PER_CLASS,
        "graph_contract": flow_cache.GRAPH_CONTRACT,
        "geometry_dtype": "float32",
        "label_contract": "exact_pair_change",
        "support_provenance_contract": "descriptive_active_core_vs_exact_xyz_v1",
        "selection_seed": SEED,
        "class_manifests": classes,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), result)
    print(args.output, flush=True)
    return Path(args.output)


def _audit_split(
    class_root: Path,
    split: str,
    references: np.ndarray,
) -> dict[str, Any]:
    root = class_root / split
    manifest = json.loads((root / "manifest.json").read_text())
    for row in manifest["files"].values():
        path = root / str(row["relative_path"])
        if _sha256(path) != str(row["sha256"]):
            raise RuntimeError(f"F15 ECRMF cache SHA drift: {path}")
    rows = json.loads((root / "rows.json").read_text())["rows"]
    xyz = np.load(root / "xyz.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(root / "labels.npy", mmap_mode="r", allow_pickle=False)
    local = np.load(root / "local.npy", mmap_mode="r", allow_pickle=False)
    coarse = np.load(root / "coarse.npy", mmap_mode="r", allow_pickle=False)
    coarse_local = np.load(root / "coarse_local.npy", mmap_mode="r", allow_pickle=False)
    interpolation = np.load(root / "interpolation.npy", mmap_mode="r", allow_pickle=False)
    cross = np.load(root / "cross.npy", mmap_mode="r", allow_pickle=False)
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["pair_id"])].append(row)
    for pair_id, pair_rows in grouped.items():
        if len(pair_rows) != 2:
            raise RuntimeError(f"{class_root.name}/{split}: incomplete pair {pair_id}")
        anomaly = next(row for row in pair_rows if row["pair_role"] == "anomaly")
        clean = next(row for row in pair_rows if row["pair_role"] == "clean")
        for field in (
            "active_support_points",
            "active_support_exact_overlap_points",
            "active_support_zero_displacement_points",
            "exact_change_outside_active_support_points",
            "historical_core_positive_points",
            "historical_core_exact_overlap_points",
            "historical_core_zero_displacement_points",
        ):
            if int(anomaly.get(field, -1)) < 0:
                raise RuntimeError(f"{pair_id}: missing F15 support provenance {field}")
        if int(anomaly["exact_change_outside_active_support_points"]) != 0:
            raise RuntimeError(f"{pair_id}: exact change escaped F15 active support")
        if int(anomaly["active_support_points"]) != (
            int(anomaly["active_support_exact_overlap_points"])
            + int(anomaly["active_support_zero_displacement_points"])
        ):
            raise RuntimeError(f"{pair_id}: F15 active-support provenance drift")
        if int(anomaly["historical_core_positive_points"]) != (
            int(anomaly["historical_core_exact_overlap_points"])
            + int(anomaly["historical_core_zero_displacement_points"])
        ):
            raise RuntimeError(f"{pair_id}: F15 core provenance drift")
        if bool(anomaly["historical_core_subset_of_exact_change"]) != (
            int(anomaly["historical_core_zero_displacement_points"]) == 0
        ):
            raise RuntimeError(f"{pair_id}: F15 core subset audit drift")
        mask = labels[int(anomaly["index"])].astype(bool)
        if not bool(mask.any()) or bool(labels[int(clean["index"])].any()):
            raise RuntimeError(f"{pair_id}: F15 exact label drift")
        if not np.array_equal(
            xyz[int(anomaly["index"])][~mask],
            xyz[int(clean["index"])][~mask],
        ):
            raise RuntimeError(f"{pair_id}: F15 far geometry drift")
    sampled = sorted({0, len(xyz) // 2, len(xyz) - 1})
    for index in sampled:
        current = np.asarray(xyz[index])
        if not np.array_equal(
            local[index],
            flow_cache._tree_index(current, current, flow_cache.FULL_NEIGHBOURS),
        ):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: local graph drift")
        hierarchy = flow_cache.hierarchy_indices_numpy(
            current,
            coarse_points=flow_cache.COARSE_POINTS,
            coarse_neighbours=flow_cache.COARSE_NEIGHBOURS,
            interpolation_neighbours=flow_cache.INTERPOLATION_NEIGHBOURS,
        )
        if not np.array_equal(coarse[index], hierarchy["coarse_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: FPS drift")
        if not np.array_equal(coarse_local[index], hierarchy["coarse_local_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: coarse KNN drift")
        if not np.array_equal(interpolation[index], hierarchy["interpolation_index"]):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: interpolation drift")
        expected_cross = np.stack(
            [
                flow_cache._tree_index(
                    current,
                    reference,
                    flow_cache.REFERENCE_NEIGHBOURS,
                )
                for reference in references
            ]
        )
        if not np.array_equal(cross[index], expected_cross):
            raise RuntimeError(f"{class_root.name}/{split}/{index}: cross KNN drift")
    return {
        "pairs": len(grouped),
        "records": len(rows),
        "positive_points": int(labels.sum()),
        "graph_replay_rows": len(sampled),
    }


def audit(args: argparse.Namespace) -> Path:
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get("format") != FORMAT or manifest.get("status") != "COMPLETE / PASSED":
        raise RuntimeError("F15 ECRMF global manifest drift")
    root = Path(args.cache_root).resolve()
    per_class = {
        class_name: {
            split: _audit_split(
                root / class_name,
                split,
                _flow_references(Path(args.flow_cache_root), class_name),
            )
            for split in ("train", "val")
        }
        for class_name in args.classes
    }
    result = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED",
        "manifest_sha256": _sha256(Path(args.manifest)),
        "classes": list(args.classes),
        "per_class": per_class,
        "float32_reconstruction": True,
        "float16_dense_cache_used": False,
        "support_provenance_is_descriptive_only": True,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), result)
    print(args.output, flush=True)
    return Path(args.output)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.command == "build-class":
        build_class(args)
    elif args.command == "finalize":
        finalize(args)
    elif args.command == "audit":
        audit(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
