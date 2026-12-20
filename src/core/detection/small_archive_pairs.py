from __future__ import annotations

"""Read a small exact-pair subset from the verified Phase5 reproduction archive."""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
import zipfile

import numpy as np


ARCHIVE_VERSION = "phase5_repro_archive_v1"


@dataclass(frozen=True)
class ArchiveRecordRef:
    class_name: str
    split: str
    shard_path: Path
    local_index: int
    metadata: Mapping[str, Any]

    @property
    def pair_id(self) -> str:
        return str(self.metadata.get("pair_id", ""))

    @property
    def op_type(self) -> str:
        return str(self.metadata.get("op_type", "")).strip().lower()

    @property
    def prototype_stem(self) -> str:
        explicit = str(self.metadata.get("prototype_stem", "")).strip()
        if explicit:
            return explicit
        source = str(
            self.metadata.get("source_case_name") or self.metadata.get("case_name") or "unknown"
        )
        token = source.split("__", 1)[0]
        for suffix in ("__clean", "_clean"):
            if token.endswith(suffix):
                token = token[: -len(suffix)]
        return token or "unknown"

    @property
    def official_like_type(self) -> str:
        return str(self.metadata.get("official_like_type", self.op_type)).strip().lower()


@dataclass(frozen=True)
class RestoredReferencePair:
    clean_points: np.ndarray
    changed_indices: np.ndarray
    changed_xyz: np.ndarray
    labels: np.ndarray
    fps_indices: np.ndarray
    record_arrays: Mapping[str, np.ndarray]
    archive_metadata: Mapping[str, Any]

    def points_at(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        clean = np.asarray(self.clean_points[idx], dtype=np.float32)
        anomaly = clean.copy()
        changed = np.asarray(self.changed_indices, dtype=np.int64).reshape(-1)
        if changed.size:
            order = np.argsort(changed, kind="mergesort")
            changed_sorted = changed[order]
            pos = np.searchsorted(changed_sorted, idx)
            valid = (pos < changed_sorted.size) & (
                changed_sorted[np.minimum(pos, changed_sorted.size - 1)] == idx
            )
            if np.any(valid):
                anomaly[valid] = np.asarray(self.changed_xyz, dtype=np.float32)[order[pos[valid]]]
        return anomaly.astype(np.float32, copy=False), clean.astype(np.float32, copy=False)


def _decode_json_bytes(array: np.ndarray) -> Dict[str, Any]:
    raw = np.asarray(array, dtype=np.uint8).reshape(-1).tobytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("archive metadata JSON is not a mapping")
    return dict(payload)


def decode_archive_bundle(raw: bytes) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if "__archive_meta_json" not in archive.files:
            raise ValueError("archive bundle lacks __archive_meta_json")
        metadata = _decode_json_bytes(np.asarray(archive["__archive_meta_json"]))
        if str(metadata.get("archive_version", "")) != ARCHIVE_VERSION:
            raise ValueError(f"unsupported archive version: {metadata.get('archive_version')}")
        key_to_slot = metadata.get("key_to_slot", {})
        if not isinstance(key_to_slot, Mapping):
            raise ValueError("archive key_to_slot is not a mapping")
        arrays: Dict[str, np.ndarray] = {}
        for key, slot in key_to_slot.items():
            if str(slot) not in archive.files:
                raise KeyError(f"archive slot missing for {key}: {slot}")
            arrays[str(key)] = np.asarray(archive[str(slot)])
        for special in ("__archive_changed_index", "__archive_changed_xyz"):
            if special in archive.files:
                arrays[special] = np.asarray(archive[special])
    return arrays, metadata


def _record_name(local_index: int) -> str:
    return f"records/{int(local_index):06d}.npz"


def _fps_name(local_index: int) -> str:
    return f"fps/{int(local_index):06d}_00.npz"


def _fps_names(local_index: int) -> tuple[str, ...]:
    """Known lossless archive FPS sidecar names, newest contract first."""

    value = int(local_index)
    return (
        _fps_name(value),
        f"fps/{value:06d}.npz",
    )


def scan_class_archive(
    class_root: Path,
    *,
    class_name: str,
    split: str,
) -> list[ArchiveRecordRef]:
    root = Path(class_root)
    report_path = root / "archive_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("archive_complete") is not True or report.get("roundtrip_verified") is not True:
        raise ValueError(f"archive is not verified complete: {report_path}")
    rows: list[ArchiveRecordRef] = []
    for shard in report.get("shards", []):
        shard_path = root / "shards" / str(shard["shard"])
        if not shard_path.is_file():
            raise FileNotFoundError(shard_path)
        with zipfile.ZipFile(shard_path, "r") as handle:
            meta_names = sorted(
                name
                for name in handle.namelist()
                if name.startswith("meta/") and name.endswith(".json")
            )
            for name in meta_names:
                local_index = int(Path(name).stem)
                metadata = json.loads(handle.read(name).decode("utf-8"))
                if not isinstance(metadata, dict):
                    continue
                rows.append(
                    ArchiveRecordRef(
                        class_name=str(class_name),
                        split=str(split),
                        shard_path=shard_path,
                        local_index=local_index,
                        metadata=dict(metadata),
                    )
                )
    expected = int(report.get("records", -1))
    if expected >= 0 and expected != len(rows):
        raise ValueError(
            f"archive row mismatch for {class_name}/{split}: {len(rows)} != {expected}"
        )
    return rows


def _stable_key(seed: int, *parts: str) -> str:
    return hashlib.sha256((str(seed) + "::" + "::".join(parts)).encode("utf-8")).hexdigest()


def select_balanced_positive_refs(
    records: Sequence[ArchiveRecordRef],
    *,
    total: int,
    seed: int,
    allowed_ops: Sequence[str] = ("dent", "bulge"),
) -> list[ArchiveRecordRef]:
    """Select positives evenly by operator and round-robin over carriers."""

    total = int(total)
    if total <= 0:
        return []
    ops = [str(value).strip().lower() for value in allowed_ops]
    candidates = [
        row
        for row in records
        if str(row.metadata.get("pair_role", "")).lower() == "anomaly" and row.op_type in ops
    ]
    unique: Dict[str, ArchiveRecordRef] = {}
    for row in candidates:
        key = row.pair_id or f"{row.shard_path}:{row.local_index}"
        unique.setdefault(key, row)
    candidates = list(unique.values())
    base = total // len(ops)
    quotas = {op: base for op in ops}
    for op in ops[: total - base * len(ops)]:
        quotas[op] += 1

    selected: list[ArchiveRecordRef] = []
    for op in ops:
        groups: Dict[str, list[ArchiveRecordRef]] = {}
        for row in candidates:
            if row.op_type != op:
                continue
            groups.setdefault(row.prototype_stem, []).append(row)
        if not groups:
            raise RuntimeError(f"no archive positives for operator {op}")
        for prototype, values in groups.items():
            values.sort(
                key=lambda row: _stable_key(
                    seed,
                    row.class_name,
                    row.split,
                    op,
                    prototype,
                    row.official_like_type,
                    row.pair_id,
                )
            )
        prototypes = sorted(groups, key=lambda value: _stable_key(seed, op, value))
        op_selected: list[ArchiveRecordRef] = []
        cursor = 0
        while len(op_selected) < int(quotas[op]):
            progress = False
            for prototype in prototypes:
                values = groups[prototype]
                if cursor < len(values):
                    op_selected.append(values[cursor])
                    progress = True
                    if len(op_selected) >= int(quotas[op]):
                        break
            if not progress:
                break
            cursor += 1
        if len(op_selected) != int(quotas[op]):
            raise RuntimeError(
                f"insufficient {op} positives: selected={len(op_selected)} target={quotas[op]}"
            )
        selected.extend(op_selected)
    selected.sort(key=lambda row: _stable_key(seed, row.op_type, row.prototype_stem, row.pair_id))
    return selected


class ArchiveClassReader:
    """Small class-local reader with clean-base caching."""

    def __init__(self) -> None:
        self._base_cache: Dict[str, np.ndarray] = {}

    def clear(self) -> None:
        self._base_cache.clear()

    def _base(self, handle: zipfile.ZipFile, digest: str) -> np.ndarray:
        cached = self._base_cache.get(str(digest))
        if cached is not None:
            return cached
        name = f"bases/{digest}.npz"
        if name not in handle.namelist():
            raise KeyError(f"base {digest} not present in {handle.filename}")
        arrays, _ = decode_archive_bundle(handle.read(name))
        if "P_clean" not in arrays:
            raise KeyError(f"base bundle {name} does not contain P_clean")
        points = np.asarray(arrays["P_clean"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"invalid P_clean shape: {points.shape}")
        self._base_cache[str(digest)] = points
        return points

    @staticmethod
    def _record_value(
        ref: ArchiveRecordRef,
        metadata: Mapping[str, Any],
        key: str,
        default: Any = "",
    ) -> Any:
        if key in ref.metadata:
            return ref.metadata[key]
        record_meta = metadata.get("record_meta", {})
        if isinstance(record_meta, Mapping) and key in record_meta:
            return record_meta[key]
        return metadata.get(key, default)

    @classmethod
    def _array_bundle_points(
        cls,
        arrays: Mapping[str, np.ndarray],
        ref: ArchiveRecordRef,
        metadata: Mapping[str, Any],
        *,
        record_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        role = str(cls._record_value(ref, metadata, "pair_role", "")).strip().lower()
        op_type = str(cls._record_value(ref, metadata, "op_type", "")).strip().lower()
        if role != "negative" and op_type != "scan_hard_negative":
            raise ValueError(
                "array_bundle restoration is restricted to verified normal negatives: "
                f"role={role!r} op_type={op_type!r} record={record_name}"
            )
        sample_index = int(cls._record_value(ref, metadata, "sample_idx", 0) or 0)
        points: np.ndarray | None = None
        for key in (
            "P_anom",
            "points",
            "train_points",
            "points_anom",
            "P_clean",
            "xyz",
            "pointcloud",
        ):
            if key not in arrays:
                continue
            candidate = np.asarray(arrays[key], dtype=np.float32)
            while candidate.ndim > 3 and candidate.shape[0] == 1:
                candidate = candidate[0]
            if candidate.ndim == 3:
                row_index = 0 if candidate.shape[0] == 1 else sample_index
                if not 0 <= row_index < candidate.shape[0]:
                    raise IndexError(
                        f"sample_idx={sample_index} outside {key} shape={candidate.shape} "
                        f"for {record_name}"
                    )
                candidate = candidate[row_index]
            if candidate.ndim == 2 and candidate.shape[1] >= 3:
                points = candidate[:, :3]
                break
        if points is None:
            raise KeyError(
                f"normal-negative array_bundle lacks an Nx3 point array: "
                f"keys={sorted(arrays)} record={record_name}"
            )
        labels: np.ndarray | None = None
        for key in (
            "labels",
            "train_labels",
            "train_anomaly_mask",
            "anomaly_mask",
            "point_labels",
        ):
            if key not in arrays:
                continue
            candidate = np.asarray(arrays[key])
            while candidate.ndim > 2 and candidate.shape[0] == 1:
                candidate = candidate[0]
            if candidate.ndim == 2:
                if candidate.shape[0] == points.shape[0] and candidate.shape[1] == 1:
                    candidate = candidate[:, 0]
                else:
                    row_index = 0 if candidate.shape[0] == 1 else sample_index
                    if not 0 <= row_index < candidate.shape[0]:
                        raise IndexError(
                            f"sample_idx={sample_index} outside {key} shape={candidate.shape} "
                            f"for {record_name}"
                        )
                    candidate = candidate[row_index]
            labels = np.asarray(candidate, dtype=np.uint8).reshape(-1)
            break
        if labels is None:
            labels = np.zeros((points.shape[0],), dtype=np.uint8)
        if labels.shape[0] != points.shape[0]:
            raise ValueError(
                f"normal-negative label/point mismatch: {labels.shape[0]} != "
                f"{points.shape[0]} for {record_name}"
            )
        if np.any(labels > 0):
            raise ValueError(
                f"normal-negative array_bundle contains positive labels for {record_name}"
            )
        return points.astype(np.float32, copy=False), labels

    def restore_open(
        self,
        handle: zipfile.ZipFile,
        ref: ArchiveRecordRef,
    ) -> RestoredReferencePair:
        record_name = _record_name(ref.local_index)
        if record_name not in handle.namelist():
            raise KeyError(record_name)
        arrays, metadata = decode_archive_bundle(handle.read(record_name))
        bundle_type = str(metadata.get("bundle_type", ""))
        if bundle_type == "reference_edit":
            digest = str(metadata.get("reference_digest", ""))
            if not digest:
                raise ValueError(f"reference record has no clean digest: {record_name}")
            clean = self._base(handle, digest)
            labels = np.asarray(arrays.get("labels"), dtype=np.uint8).reshape(-1)
            changed_index = np.asarray(
                arrays.get("__archive_changed_index", np.empty((0,), dtype=np.int32)),
                dtype=np.int64,
            ).reshape(-1)
            changed_xyz = np.asarray(
                arrays.get("__archive_changed_xyz", np.empty((0, 3), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(-1, 3)
        elif bundle_type == "dense_edit":
            # Anomaly-ShapeNet dense archives keep the exact clean and
            # anomalous semantic aliases in ``metadata.special`` while the
            # physical payload is factored as one shared clean base plus
            # sparse changed rows. Reconstruct that exact counterfactual
            # directly instead of treating the aliases as array slots.
            digest = str(metadata.get("clean_digest", ""))
            if not digest:
                raise ValueError(f"dense_edit record has no clean digest: {record_name}")
            clean = self._base(handle, digest)
            label_source = arrays.get("labels", arrays.get("train_labels"))
            if label_source is None:
                raise KeyError(f"dense_edit record lacks labels: {record_name}")
            labels = np.asarray(label_source, dtype=np.uint8).reshape(-1)
            changed_index = np.asarray(
                arrays.get("__archive_changed_index", np.empty((0,), dtype=np.int32)),
                dtype=np.int64,
            ).reshape(-1)
            changed_xyz = np.asarray(
                arrays.get("__archive_changed_xyz", np.empty((0, 3), dtype=np.float32)),
                dtype=np.float32,
            ).reshape(-1, 3)
        elif bundle_type == "array_bundle":
            clean, labels = self._array_bundle_points(
                arrays,
                ref,
                metadata,
                record_name=record_name,
            )
            changed_index = np.empty((0,), dtype=np.int64)
            changed_xyz = np.empty((0, 3), dtype=np.float32)
        else:
            raise ValueError(
                f"selected record has unsupported exact-pair bundle_type="
                f"{bundle_type!r}: {record_name}"
            )
        fps_name = next(
            (name for name in _fps_names(ref.local_index) if name in handle.namelist()),
            "",
        )
        if fps_name:
            fps_arrays, _ = decode_archive_bundle(handle.read(fps_name))
            fps = np.asarray(fps_arrays.get("fps"), dtype=np.int64).reshape(-1)
        else:
            # Some late roots were already materialized at exactly 16384
            # points. Their identity FPS sidecars were intentionally omitted.
            fps = np.arange(clean.shape[0], dtype=np.int64)
        if labels.shape[0] != clean.shape[0]:
            raise ValueError(f"label/base size mismatch: {labels.shape[0]} != {clean.shape[0]}")
        if changed_index.shape[0] != changed_xyz.shape[0]:
            raise ValueError("changed-index/xyz size mismatch")
        if fps.size <= 0 or np.any(fps < 0) or np.any(fps >= clean.shape[0]):
            raise ValueError("invalid archived FPS indices")
        return RestoredReferencePair(
            clean_points=clean,
            changed_indices=changed_index,
            changed_xyz=changed_xyz,
            labels=labels,
            fps_indices=fps,
            record_arrays=arrays,
            archive_metadata=metadata,
        )

    def restore(self, ref: ArchiveRecordRef) -> RestoredReferencePair:
        with zipfile.ZipFile(ref.shard_path, "r") as handle:
            return self.restore_open(handle, ref)


def reference_pair_audit(pair: RestoredReferencePair) -> Dict[str, float | int | bool]:
    anomaly, clean = pair.points_at(pair.fps_indices)
    labels = np.asarray(pair.labels[pair.fps_indices], dtype=np.uint8)
    delta = np.linalg.norm(anomaly - clean, axis=1)
    core = labels > 0
    return {
        "sampled_points": int(labels.size),
        "positive_points": int(core.sum()),
        "changed_points": int(np.sum(delta > 0.0)),
        "core_changed_fraction": float(np.mean(delta[core] > 0.0)) if np.any(core) else 0.0,
        "label0_changed_fraction": float(np.mean(delta[~core] > 0.0)) if np.any(~core) else 0.0,
        "finite": bool(np.all(np.isfinite(anomaly)) and np.all(np.isfinite(clean))),
    }


__all__ = [
    "ARCHIVE_VERSION",
    "ArchiveClassReader",
    "ArchiveRecordRef",
    "RestoredReferencePair",
    "decode_archive_bundle",
    "reference_pair_audit",
    "scan_class_archive",
    "select_balanced_positive_refs",
]
