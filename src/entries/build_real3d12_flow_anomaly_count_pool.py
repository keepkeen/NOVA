#!/usr/bin/env python3
"""Build the frozen 192-pair/class Flow pool for anomaly-count ablations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from entries import build_real3d12_flow_archive_ecrmf_cache as old
from entries import cache_ncrf_flow_canonical_offset_repair as reference_cache
from entries import prepare_real3d12_flow_archive_e3rmf as planner

FORMAT = "real3d12_flow_anomaly_count_pool_v1"
PLAN_FORMAT = "real3d12_flow_anomaly_count_pool_plan_v1"
MAX_COUNT = 192
PAIRS_PER_OPERATION = 96
SCAN_HARD_PER_CLASS = 64
SEED = planner.SEED
CLASSES = planner.CLASSES


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--archive-root", type=Path, required=True)
    plan.add_argument("--historical-selection", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    build = sub.add_parser("build-class")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--class-name", choices=CLASSES, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--aligned-root", type=Path, required=True)
    build.add_argument("--upstream-code-root", type=Path, required=True)
    build.add_argument("--reference-contract-document", type=Path, required=True)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--progress-every", type=int, default=32)
    finalize = sub.add_parser("finalize")
    finalize.add_argument("--plan", type=Path, required=True)
    finalize.add_argument("--cache-root", type=Path, required=True)
    finalize.add_argument("--output", type=Path, required=True)
    finalize.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    audit = sub.add_parser("audit")
    audit.add_argument("--plan", type=Path, required=True)
    audit.add_argument("--cache-root", type=Path, required=True)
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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _pair_ids_by_operation(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    seen: dict[str, set[str]] = {"bulge": set(), "dent": set()}
    result: dict[str, list[str]] = {"bulge": [], "dent": []}
    for descriptor in rows:
        metadata = descriptor["metadata"]
        if metadata.get("pair_role") != "anomaly":
            continue
        operation = str(metadata.get("op_type"))
        pair_id = str(metadata.get("pair_id"))
        if operation in result and pair_id not in seen[operation]:
            result[operation].append(pair_id)
            seen[operation].add(pair_id)
    return result


def nested_pair_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    by_op = _pair_ids_by_operation(rows)
    if any(len(by_op[op]) != PAIRS_PER_OPERATION for op in ("bulge", "dent")):
        raise RuntimeError("expanded Flow pool does not contain 96 pairs/op")
    result: list[str] = []
    for index in range(PAIRS_PER_OPERATION):
        result.extend((by_op["bulge"][index], by_op["dent"][index]))
    if len(result) != MAX_COUNT or len(set(result)) != MAX_COUNT:
        raise RuntimeError("invalid nested Flow pair order")
    return result


def _historical_pair_ids(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        str(row["metadata"]["pair_id"])
        for row in rows
        if row["metadata"].get("pair_role") == "anomaly"
    }


def _scan_record_keys(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return [
        str(row["record_key"]) for row in rows if row["metadata"].get("pair_role") == "negative"
    ]


def plan_pool(args: argparse.Namespace) -> Path:
    quota = planner.SelectionQuota(
        train_pairs_per_op=PAIRS_PER_OPERATION,
        train_scan_hard=SCAN_HARD_PER_CLASS,
        validation_pairs_per_op=48,
        reference_pairs_per_op=2,
    )
    expanded = planner.build_selection_manifest(
        Path(args.archive_root), tuple(args.classes), seed=SEED, quota=quota
    )
    historical = json.loads(Path(args.historical_selection).read_text())
    if historical.get("format") != planner.SELECTION_FORMAT:
        raise RuntimeError("invalid historical Flow selection")
    class_audit: dict[str, Any] = {}
    for class_name in args.classes:
        current = expanded["class_payload"][class_name]
        old_class = historical["class_payload"][class_name]
        nested = nested_pair_ids(current["train"]["rows"])
        old_pairs = _historical_pair_ids(old_class["train"]["rows"])
        current_scans = _scan_record_keys(current["train"]["rows"])
        old_scans = _scan_record_keys(old_class["train"]["rows"])
        if set(nested[:64]) != old_pairs or current_scans != old_scans:
            raise RuntimeError(f"{class_name}: historical Flow prefix/scan drift")
        current["nested_pair_ids"] = nested
        class_audit[class_name] = {
            "nested_pairs": len(nested),
            "historical_64_pair_prefix_exact": True,
            "historical_scan_hard_exact": True,
            "scan_hard": len(current_scans),
        }
    result = {
        "format": PLAN_FORMAT,
        "status": "COMPLETE / FROZEN",
        "seed": SEED,
        "classes": list(args.classes),
        "archive_root": expanded["archive_root"],
        "archive_summary_sha256": expanded["archive_summary_sha256"],
        "historical_selection": str(Path(args.historical_selection).resolve()),
        "historical_selection_sha256": _sha256(Path(args.historical_selection)),
        "max_anomaly_pairs_per_class": MAX_COUNT,
        "pairs_per_operation": PAIRS_PER_OPERATION,
        "scan_hard_per_class": SCAN_HARD_PER_CLASS,
        "nested_rule": "bulge0_dent0_bulge1_dent1_prefix_v1",
        "class_payload": expanded["class_payload"],
        "class_audit": class_audit,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), result)
    print(args.output, flush=True)
    return Path(args.output)


def _load_plan(path: Path) -> dict[str, Any]:
    row = json.loads(Path(path).read_text())
    if (
        row.get("format") != PLAN_FORMAT
        or row.get("status") != "COMPLETE / FROZEN"
        or int(row.get("max_anomaly_pairs_per_class", -1)) != MAX_COUNT
        or int(row.get("scan_hard_per_class", -1)) != SCAN_HARD_PER_CLASS
    ):
        raise RuntimeError("invalid Flow anomaly-count pool plan")
    return row


def _reference_context(args: argparse.Namespace, class_name: str) -> tuple[np.ndarray, Any]:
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
    references = np.stack(
        [frame.transform_points(np.asarray(row, dtype=np.float32)) for row in reference_points]
    ).astype(np.float32)
    if references.shape != (4, old.POINT_COUNT, 3):
        raise RuntimeError("reference shape drift")
    return references, frame


def _write_record(
    stores: Mapping[str, np.memmap],
    index: int,
    xyz: np.ndarray,
    labels: np.ndarray,
    references: np.ndarray,
    frame: Any,
) -> None:
    local_xyz = frame.transform_points(np.asarray(xyz, dtype=np.float32)).astype(np.float32)
    local = old._tree_index(local_xyz, local_xyz, old.FULL_NEIGHBOURS)
    cross = np.stack(
        [
            old._tree_index(local_xyz, reference, old.REFERENCE_NEIGHBOURS)
            for reference in references
        ]
    ).astype(np.uint16)
    stores["xyz"][index] = local_xyz
    stores["labels"][index] = np.asarray(labels, dtype=np.uint8)
    stores["local"][index] = local
    stores["cross"][index] = cross


def _slim_stores(output_root: Path, rows: int) -> dict[str, np.memmap]:
    """Materialize only tensors consumed by Spatial-v2 forward/loss."""

    return {
        "xyz": old._open_memmap(output_root / "xyz.npy", "<f4", (rows, old.POINT_COUNT, 3)),
        "labels": old._open_memmap(output_root / "labels.npy", "u1", (rows, old.POINT_COUNT)),
        "local": old._open_memmap(
            output_root / "local.npy",
            "<u2",
            (rows, old.POINT_COUNT, old.FULL_NEIGHBOURS),
        ),
        "cross": old._open_memmap(
            output_root / "cross.npy",
            "<u2",
            (rows, 4, old.POINT_COUNT, old.REFERENCE_NEIGHBOURS),
        ),
    }


def build_class(args: argparse.Namespace) -> Path:
    plan = _load_plan(Path(args.plan))
    class_name = str(args.class_name)
    archive_root = Path(plan["archive_root"])
    payload = plan["class_payload"][class_name]
    train_rows = payload["train"]["rows"]
    nested = list(payload["nested_pair_ids"])
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    scans: list[Mapping[str, Any]] = []
    for descriptor in train_rows:
        role = descriptor["metadata"].get("pair_role")
        if role in {"anomaly", "clean"}:
            grouped[str(descriptor["metadata"]["pair_id"])].append(descriptor)
        elif role == "negative":
            scans.append(descriptor)
    if len(grouped) != MAX_COUNT or len(scans) != SCAN_HARD_PER_CLASS:
        raise RuntimeError(f"{class_name}: expanded train pool count drift")
    output = Path(args.output_root).resolve() / class_name
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"refusing existing count pool class: {output}")
    temporary.mkdir(parents=True, exist_ok=False)
    reference_values, frame = old._build_reference_cache(args, temporary / "references")
    references = np.asarray(reference_values["xyz"], dtype=np.float32)
    stores = _slim_stores(temporary, 2 * MAX_COUNT + SCAN_HARD_PER_CLASS)
    metadata: list[dict[str, Any]] = []
    index = 0
    try:
        for nested_rank, pair_id in enumerate(nested):
            rows = grouped[pair_id]
            anomaly_desc = next(
                row for row in rows if row["metadata"].get("pair_role") == "anomaly"
            )
            clean_desc = next(row for row in rows if row["metadata"].get("pair_role") == "clean")
            anomaly_arrays, anomaly_fps = planner.decode_descriptor(archive_root, anomaly_desc)
            clean_arrays, _ = planner.decode_descriptor(archive_root, clean_desc)
            anomaly_xyz, _ = old._sample_record(anomaly_arrays, anomaly_fps)
            clean_xyz, clean_labels = old._sample_record(clean_arrays, anomaly_fps)
            if bool(clean_labels.any()):
                raise RuntimeError(f"{class_name}/{pair_id}: clean label drift")
            exact = old.exact_pair_change_labels(anomaly_xyz, clean_xyz)
            if not bool(exact.any()):
                raise RuntimeError(f"{class_name}/{pair_id}: empty exact change")
            operation = str(anomaly_desc["metadata"]["op_type"])
            for role, xyz, labels, descriptor in (
                ("anomaly", anomaly_xyz, exact, anomaly_desc),
                ("clean", clean_xyz, np.zeros_like(exact), clean_desc),
            ):
                _write_record(stores, index, xyz, labels, references, frame)
                metadata.append(
                    {
                        "index": index,
                        "pair_id": pair_id,
                        "pair_role": role,
                        "op_type": operation,
                        "nested_rank": nested_rank,
                        "active_for_training": True,
                        "record_key": str(descriptor["record_key"]),
                        "positive_points": int(exact.sum()) if role == "anomaly" else 0,
                    }
                )
                index += 1
            if args.progress_every > 0 and (nested_rank + 1) % args.progress_every == 0:
                print(
                    f"[count-pool] class={class_name} pair={nested_rank + 1}/{MAX_COUNT}",
                    flush=True,
                )
        for scan_rank, descriptor in enumerate(scans):
            arrays, fps = planner.decode_descriptor(archive_root, descriptor)
            xyz, labels = old._sample_record(arrays, fps)
            if bool(labels.any()):
                raise RuntimeError(f"{class_name}/scan{scan_rank}: normal label drift")
            _write_record(stores, index, xyz, labels, references, frame)
            metadata.append(
                {
                    "index": index,
                    "pair_id": str(descriptor["metadata"]["pair_id"]),
                    "pair_role": "negative",
                    "op_type": "scan_hard_negative",
                    "scan_rank": scan_rank,
                    "active_for_training": True,
                    "record_key": str(descriptor["record_key"]),
                    "positive_points": 0,
                }
            )
            index += 1
    finally:
        for store in stores.values():
            store.flush()
    _write_json(temporary / "rows.json", {"rows": metadata})
    files = {name: old._array_manifest(temporary / f"{name}.npy") for name in stores}
    manifest = {
        "format": FORMAT,
        "class_name": class_name,
        "records": len(metadata),
        "anomaly_pairs": MAX_COUNT,
        "pairs_per_operation": PAIRS_PER_OPERATION,
        "scan_hard": SCAN_HARD_PER_CLASS,
        "point_count": old.POINT_COUNT,
        "graph_contract": old.GRAPH_CONTRACT,
        "geometry_dtype": "float32",
        "materialized_graphs": ["local", "cross"],
        "unused_coarse_hierarchy_materialized": False,
        "label_contract": "exact_pair_change",
        "plan_sha256": _sha256(Path(args.plan)),
        "historical_64_pair_prefix_exact": True,
        "historical_scan_hard_exact": True,
        "files": files,
        "rows_sha256": _sha256(temporary / "rows.json"),
        "official_labels_loaded": False,
    }
    _write_json(temporary / "manifest.json", manifest)
    os.replace(temporary, output)
    print(output / "manifest.json", flush=True)
    return output / "manifest.json"


def finalize(args: argparse.Namespace) -> Path:
    plan = _load_plan(Path(args.plan))
    cache_root = Path(args.cache_root).resolve()
    classes: dict[str, Any] = {}
    for class_name in args.classes:
        path = cache_root / class_name / "manifest.json"
        row = json.loads(path.read_text())
        if (
            row.get("format") != FORMAT
            or int(row.get("anomaly_pairs", -1)) != MAX_COUNT
            or int(row.get("scan_hard", -1)) != SCAN_HARD_PER_CLASS
            or row.get("historical_64_pair_prefix_exact") is not True
        ):
            raise RuntimeError(f"invalid count pool class manifest: {path}")
        classes[class_name] = {"path": str(path.resolve()), "sha256": _sha256(path)}
    result = {
        "format": FORMAT,
        "status": "COMPLETE / PASSED",
        "classes": list(args.classes),
        "max_anomaly_pairs_per_class": MAX_COUNT,
        "scan_hard_per_class": SCAN_HARD_PER_CLASS,
        "plan": str(Path(args.plan).resolve()),
        "plan_sha256": _sha256(Path(args.plan)),
        "archive_summary_sha256": plan["archive_summary_sha256"],
        "class_manifests": classes,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), result)
    print(args.output, flush=True)
    return Path(args.output)


def audit(args: argparse.Namespace) -> Path:
    plan = _load_plan(Path(args.plan))
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest.get("format") != FORMAT or manifest.get("status") != "COMPLETE / PASSED":
        raise RuntimeError("count pool global manifest drift")
    per_class: dict[str, Any] = {}
    for class_name in args.classes:
        root = Path(args.cache_root) / class_name
        rows = json.loads((root / "rows.json").read_text())["rows"]
        labels = np.load(root / "labels.npy", mmap_mode="r", allow_pickle=False)
        anomaly = [row for row in rows if row["pair_role"] == "anomaly"]
        clean = [row for row in rows if row["pair_role"] == "clean"]
        scans = [row for row in rows if row["pair_role"] == "negative"]
        nested = list(plan["class_payload"][class_name]["nested_pair_ids"])
        ordered = [row["pair_id"] for row in sorted(anomaly, key=lambda row: row["nested_rank"])]
        if (
            len(anomaly) != MAX_COUNT
            or len(clean) != MAX_COUNT
            or len(scans) != SCAN_HARD_PER_CLASS
            or ordered != nested
        ):
            raise RuntimeError(f"{class_name}: count pool row audit failed")
        if not all(bool(labels[int(row["index"])].any()) for row in anomaly):
            raise RuntimeError(f"{class_name}: anomaly label audit failed")
        if any(bool(labels[int(row["index"])].any()) for row in clean + scans):
            raise RuntimeError(f"{class_name}: normal label audit failed")
        per_class[class_name] = {
            "anomaly_pairs": len(anomaly),
            "scan_hard": len(scans),
            "nested_order_exact": True,
            "historical_64_pair_prefix_exact": True,
        }
    result = {
        "format": FORMAT + "_audit_v1",
        "status": "COMPLETE / PASSED",
        "manifest_sha256": _sha256(Path(args.manifest)),
        "plan_sha256": _sha256(Path(args.plan)),
        "per_class": per_class,
        "official_labels_loaded": False,
    }
    _write_json(Path(args.output), result)
    print(args.output, flush=True)
    return Path(args.output)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.command == "plan":
        plan_pool(args)
    elif args.command == "build-class":
        build_class(args)
    elif args.command == "finalize":
        finalize(args)
    elif args.command == "audit":
        audit(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
