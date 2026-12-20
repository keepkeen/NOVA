#!/usr/bin/env python3
"""Plan and selectively materialise the frozen flow archive for E3-RMF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.detection.experiment_archive import (  # noqa: E402
    ARCHIVE_VERSION,
    decode_archive_record,
    decode_array_bundle,
)

SELECTION_FORMAT = "real3d12_flow_archive_e3rmf_selection_v1"
SEED = 20260812
POINT_COUNT = 16384
FULL_NEIGHBOURS = 16
COARSE_POINTS = 512
COARSE_NEIGHBOURS = 16
INTERPOLATION_NEIGHBOURS = 3
REFERENCE_NEIGHBOURS = 4
CLASSES = (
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


@dataclass(frozen=True)
class SelectionQuota:
    train_pairs_per_op: int = 32
    train_scan_hard: int = 64
    validation_pairs_per_op: int = 48
    reference_pairs_per_op: int = 2

    @property
    def train_records(self) -> int:
        return 4 * int(self.train_pairs_per_op) + int(self.train_scan_hard)

    @property
    def validation_records(self) -> int:
        return 4 * int(self.validation_pairs_per_op)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan = subparsers.add_parser("plan")
    plan.add_argument("--archive-root", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    plan.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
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


def _stable_digest(*values: object) -> str:
    return hashlib.sha256("|".join(str(value) for value in values).encode("utf-8")).hexdigest()


def _archive_class_root(archive_root: Path, split: str, class_name: str) -> Path:
    return Path(archive_root).resolve() / split / "root" / class_name


def load_archive_descriptors(
    archive_root: Path,
    split: str,
    class_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read verified shard manifests and Phase5 metadata without decoding arrays."""

    root = _archive_class_root(archive_root, split, class_name)
    report_path = root / "archive_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("archive_version") != ARCHIVE_VERSION
        or report.get("archive_complete") is not True
        or report.get("roundtrip_verified") is not True
        or report.get("kind") != "root"
        or report.get("class_name") != class_name
    ):
        raise RuntimeError(f"invalid archive report: {report_path}")
    expected_shards = {
        str(row["shard"]): str(row["archive_sha256"]) for row in report.get("shards", [])
    }
    descriptors: list[dict[str, Any]] = []
    for shard_path in sorted((root / "shards").glob("shard_*.zip")):
        expected_sha = expected_shards.get(shard_path.name)
        if expected_sha is None:
            raise RuntimeError(f"unreported archive shard: {shard_path}")
        with zipfile.ZipFile(shard_path, "r") as handle:
            manifest = json.loads(handle.read("manifest.json"))
            if manifest.get("archive_version") != ARCHIVE_VERSION or manifest.get("kind") != "root":
                raise RuntimeError(f"invalid shard manifest: {shard_path}")
            for archive_row in manifest["records"]:
                meta_entry = str(archive_row.get("meta_entry", ""))
                if not meta_entry:
                    raise RuntimeError(f"record has no Phase5 metadata: {shard_path}")
                metadata = json.loads(handle.read(meta_entry))
                descriptors.append(
                    {
                        "split": split,
                        "class_name": class_name,
                        "shard": shard_path.name,
                        "shard_expected_sha256": expected_sha,
                        "archive_row": dict(archive_row),
                        "metadata": metadata,
                        "record_key": f"{shard_path.name}:{archive_row['record_entry']}",
                    }
                )
    if len(descriptors) != int(report["records"]):
        raise RuntimeError(
            f"{split}/{class_name}: {len(descriptors)} descriptors != "
            f"{report['records']} reported records"
        )
    return descriptors, {
        "archive_report": str(report_path.resolve()),
        "archive_report_sha256": _sha256_file(report_path),
        "records": len(descriptors),
        "archive_bytes": int(report["archive_bytes"]),
    }


def _exact_groups(
    descriptors: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for descriptor in descriptors:
        pair_id = str(descriptor["metadata"].get("pair_id", "")).strip()
        if not pair_id:
            raise RuntimeError("archive row has no pair_id")
        grouped[pair_id].append(dict(descriptor))
    pairs: dict[str, list[dict[str, Any]]] = {}
    scan_hard: list[dict[str, Any]] = []
    for pair_id, rows in grouped.items():
        roles = Counter(str(row["metadata"].get("pair_role", "")) for row in rows)
        operations = Counter(str(row["metadata"].get("op_type", "")) for row in rows)
        if len(rows) == 2 and roles == {"anomaly": 1, "clean": 1}:
            anomaly = next(row for row in rows if row["metadata"].get("pair_role") == "anomaly")
            if str(anomaly["metadata"].get("op_type")) in {"bulge", "dent"}:
                pairs[pair_id] = rows
                continue
        if len(rows) == 1 and roles == {"negative": 1} and operations == {"scan_hard_negative": 1}:
            scan_hard.append(rows[0])
    return pairs, scan_hard


def select_class_records(
    descriptors_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    class_name: str,
    seed: int = SEED,
    quota: SelectionQuota | None = None,
) -> dict[str, Any]:
    """Freeze exactly 192 train and 192 validation records for one class."""

    cfg = quota or SelectionQuota()
    output: dict[str, Any] = {}
    reference_pair_ids: list[str] = []
    train_pair_ids: set[str] = set()
    for split in ("train", "val"):
        pairs, scan_hard = _exact_groups(descriptors_by_split[split])
        by_operation: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {
            "bulge": [],
            "dent": [],
        }
        for pair_id, rows in pairs.items():
            anomaly = next(row for row in rows if row["metadata"].get("pair_role") == "anomaly")
            by_operation[str(anomaly["metadata"]["op_type"])].append((pair_id, rows))
        wanted = (
            int(cfg.train_pairs_per_op) if split == "train" else int(cfg.validation_pairs_per_op)
        )
        selected_pairs: list[tuple[str, str, list[dict[str, Any]]]] = []
        for operation in ("bulge", "dent"):
            ranked = sorted(
                by_operation[operation],
                key=lambda item: _stable_digest(seed, split, class_name, operation, item[0]),
            )
            if len(ranked) < wanted:
                raise RuntimeError(
                    f"{split}/{class_name}/{operation}: {len(ranked)} < {wanted} pairs"
                )
            selected_pairs.extend((operation, pair_id, rows) for pair_id, rows in ranked[:wanted])
        selected_scan: list[dict[str, Any]] = []
        if split == "train":
            train_pair_ids = {pair_id for _, pair_id, _ in selected_pairs}
            selected_scan = sorted(
                scan_hard,
                key=lambda row: _stable_digest(
                    seed,
                    split,
                    class_name,
                    "scan_hard_negative",
                    row["metadata"]["pair_id"],
                ),
            )[: int(cfg.train_scan_hard)]
            if len(selected_scan) != int(cfg.train_scan_hard):
                raise RuntimeError(f"train/{class_name}: insufficient scan-hard rows")
            for operation in ("bulge", "dent"):
                candidates = [
                    (pair_id, rows)
                    for current, pair_id, rows in selected_pairs
                    if current == operation
                ]
                ranked_refs = sorted(
                    candidates,
                    key=lambda item: _stable_digest(
                        seed, "reference", class_name, operation, item[0]
                    ),
                )
                reference_pair_ids.extend(
                    pair_id for pair_id, _ in ranked_refs[: int(cfg.reference_pairs_per_op)]
                )
        selected_rows: list[dict[str, Any]] = []
        for operation, pair_id, pair_rows in selected_pairs:
            for descriptor in sorted(
                pair_rows,
                key=lambda row: 0 if row["metadata"].get("pair_role") == "anomaly" else 1,
            ):
                row = dict(descriptor)
                row["selection_stratum"] = f"{operation}_pair"
                row["reserved_reference_pair"] = bool(
                    split == "train" and pair_id in reference_pair_ids
                )
                selected_rows.append(row)
        for descriptor in selected_scan:
            row = dict(descriptor)
            row["selection_stratum"] = "scan_hard_negative"
            row["reserved_reference_pair"] = False
            selected_rows.append(row)
        expected = cfg.train_records if split == "train" else cfg.validation_records
        if len(selected_rows) != expected:
            raise RuntimeError(f"{split}/{class_name}: selected {len(selected_rows)} != {expected}")
        output[split] = {
            "records": len(selected_rows),
            "pair_count": len(selected_pairs),
            "scan_hard_count": len(selected_scan),
            "rows": selected_rows,
        }
    validation_ids = {str(row["metadata"]["pair_id"]) for row in output["val"]["rows"]}
    if train_pair_ids & validation_ids:
        raise RuntimeError(f"{class_name}: train/validation pair overlap")
    if len(reference_pair_ids) != 4:
        raise RuntimeError(f"{class_name}: expected four reference pairs")
    output["reference_pair_ids"] = reference_pair_ids
    output["quota"] = asdict(cfg)
    return output


def build_selection_manifest(
    archive_root: Path,
    classes: Sequence[str],
    *,
    seed: int = SEED,
    quota: SelectionQuota | None = None,
) -> dict[str, Any]:
    root = Path(archive_root).resolve()
    summary_path = root / "archive_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("archive_complete") is not True:
        raise RuntimeError("flow archive summary is incomplete")
    class_payload: dict[str, Any] = {}
    archive_inputs: dict[str, Any] = {}
    for class_name in classes:
        descriptors: dict[str, list[dict[str, Any]]] = {}
        for split in ("train", "val"):
            descriptors[split], archive_inputs[f"{split}/{class_name}"] = load_archive_descriptors(
                root, split, class_name
            )
        class_payload[class_name] = select_class_records(
            descriptors,
            class_name=class_name,
            seed=seed,
            quota=quota,
        )
    cfg = quota or SelectionQuota()
    return {
        "format": SELECTION_FORMAT,
        "archive_version": ARCHIVE_VERSION,
        "archive_root": str(root),
        "archive_summary_sha256": _sha256_file(summary_path),
        "seed": int(seed),
        "classes": list(classes),
        "quota": asdict(cfg),
        "train_records_per_class": cfg.train_records,
        "validation_records_per_class": cfg.validation_records,
        "selection_rule": "ascending_sha256_seed_split_class_stratum_group_id_v1",
        "class_payload": class_payload,
        "archive_inputs": archive_inputs,
        "official_labels_loaded": False,
    }


def decode_descriptor(
    archive_root: Path,
    descriptor: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Decode one selected record and verify its embedded array/FPS digests."""

    root = _archive_class_root(
        archive_root,
        str(descriptor["split"]),
        str(descriptor["class_name"]),
    )
    shard_path = root / "shards" / str(descriptor["shard"])
    archive_row = dict(descriptor["archive_row"])
    with zipfile.ZipFile(shard_path, "r") as handle:
        base_payload = (
            handle.read(str(archive_row["base_entry"])) if archive_row.get("base_entry") else None
        )
        arrays, _ = decode_archive_record(
            handle.read(str(archive_row["record_entry"])),
            codec=str(archive_row["codec"]),
            base_payload=base_payload,
            verify=True,
        )
        fps_candidates = [
            dict(value)
            for value in archive_row.get("fps", [])
            if tuple(int(item) for item in value.get("shape", [])) == (POINT_COUNT,)
        ]
        if len(fps_candidates) != 1:
            raise RuntimeError(
                f"{descriptor['record_key']}: expected one FPS-{POINT_COUNT} sidecar"
            )
        fps_meta = fps_candidates[0]
        if bool(fps_meta.get("identity")):
            fps = np.arange(POINT_COUNT, dtype=np.dtype(str(fps_meta["dtype"])))
        else:
            values, _ = decode_array_bundle(handle.read(str(fps_meta["entry"])), verify=True)
            fps = np.asarray(values["fps"])
    if fps.shape != (POINT_COUNT,):
        raise RuntimeError(f"invalid FPS shape: {fps.shape}")
    return arrays, fps.astype(np.int64, copy=False)


def _point_array(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    value = arrays.get("points", arrays.get("P_anom"))
    if value is None:
        raise KeyError("archive row has neither points nor P_anom")
    points = np.asarray(value, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"invalid point array: {points.shape}")
    xyz = points[:, :3]
    if not np.all(np.isfinite(xyz)):
        raise ValueError("point array contains non-finite XYZ")
    return xyz


def _label_array(arrays: Mapping[str, np.ndarray], size: int) -> np.ndarray:
    for key in ("train_anomaly_mask", "train_labels", "labels"):
        if key in arrays:
            labels = np.asarray(arrays[key]).reshape(-1)
            if labels.size != int(size):
                raise ValueError(f"{key} length {labels.size} != {size}")
            return (labels > 0).astype(np.uint8)
    raise KeyError("archive row has no binary anomaly label array")


def pair_shared_sample(
    arrays: Mapping[str, np.ndarray],
    clean_fps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the paired clean carrier's frozen FPS to XYZ and current labels."""

    points = _point_array(arrays)
    labels = _label_array(arrays, len(points))
    fps = np.asarray(clean_fps, dtype=np.int64).reshape(-1)
    if fps.shape != (POINT_COUNT,):
        raise ValueError(f"pair-shared FPS must contain {POINT_COUNT} indices")
    if int(fps.min()) < 0 or int(fps.max()) >= len(points):
        raise ValueError("pair-shared FPS is outside the source carrier")
    return points[fps].astype(np.float32, copy=False), labels[fps]


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.command != "plan":
        raise ValueError(args.command)
    payload = build_selection_manifest(
        args.archive_root,
        args.classes,
        seed=args.seed,
    )
    _write_json(args.output, payload)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
