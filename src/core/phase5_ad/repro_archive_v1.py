"""Portable lossless decoder for the verified Phase5 reproducibility archive.

The archive is immutable and lives outside this repository.  This module keeps
only the small, dependency-free codec required to selectively rehydrate frozen
records and to verify every decoded array digest.  It intentionally does not
provide archive mutation or source-release operations.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

ARCHIVE_VERSION = "phase5_repro_archive_v1"
_META_KEY = "__archive_meta_json"
_CHANGED_INDEX_KEY = "__archive_changed_index"
_CHANGED_XYZ_KEY = "__archive_changed_xyz"


def array_sha256(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(arr.view(np.uint8).reshape(-1).tobytes())
    return digest.hexdigest()


def arrays_sha256(
    values: Mapping[str, np.ndarray],
    key_order: Sequence[str] | None = None,
) -> str:
    keys = list(key_order) if key_order is not None else sorted(values)
    digest = hashlib.sha256()
    for key in keys:
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\0")
        digest.update(array_sha256(np.asarray(values[key])).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _json_array(payload: Mapping[str, Any]) -> np.ndarray:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()


def _read_json_array(value: np.ndarray) -> dict[str, Any]:
    raw = np.asarray(value, dtype=np.uint8).reshape(-1).tobytes()
    return dict(json.loads(raw.decode("utf-8")))


def _write_npz_bytes(values: Mapping[str, np.ndarray]) -> bytes:
    out = io.BytesIO()
    np.savez_compressed(out, **values)
    return out.getvalue()


def _read_npz_bytes(payload: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as npz:
        return {key: np.asarray(npz[key]) for key in npz.files}


def _deduplicate_arrays(
    values: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, str]]:
    slots: dict[str, np.ndarray] = {}
    key_to_slot: dict[str, str] = {}
    key_digests: dict[str, str] = {}
    identity_to_slot: dict[tuple[str, tuple[int, ...], str], str] = {}
    for key, value in values.items():
        arr = np.asarray(value)
        digest = array_sha256(arr)
        identity = (arr.dtype.str, tuple(int(item) for item in arr.shape), digest)
        slot = identity_to_slot.get(identity)
        if slot is None:
            slot = f"array_{len(slots):04d}"
            slots[slot] = arr
            identity_to_slot[identity] = slot
        key_to_slot[str(key)] = slot
        key_digests[str(key)] = digest
    return slots, key_to_slot, key_digests


def _verify_decoded(values: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> None:
    expected_keys = [str(key) for key in meta["key_order"]]
    if list(values) != expected_keys:
        raise ValueError(f"decoded key order mismatch: {list(values)} != {expected_keys}")
    expected = {str(key): str(value) for key, value in dict(meta["key_digests"]).items()}
    for key in expected_keys:
        actual = array_sha256(np.asarray(values[key]))
        if actual != expected[key]:
            raise ValueError(f"decoded array digest mismatch for {key}")
    if arrays_sha256(values, expected_keys) != str(meta["arrays_digest"]):
        raise ValueError("decoded array bundle digest mismatch")


def encode_array_bundle(
    values: Mapping[str, np.ndarray],
    *,
    record_meta: Mapping[str, Any] | None = None,
) -> bytes:
    """Test/support encoder matching the immutable archive format exactly."""

    key_order = [str(key) for key in values]
    arrays = {str(key): np.asarray(value) for key, value in values.items()}
    slots, key_to_slot, key_digests = _deduplicate_arrays(arrays)
    meta = {
        "archive_version": ARCHIVE_VERSION,
        "bundle_type": "array_bundle",
        "key_order": key_order,
        "key_to_slot": key_to_slot,
        "key_digests": key_digests,
        "arrays_digest": arrays_sha256(arrays, key_order),
        "record_meta": dict(record_meta or {}),
    }
    payload = dict(slots)
    payload[_META_KEY] = _json_array(meta)
    return _write_npz_bytes(payload)


def decode_array_bundle(
    payload: bytes,
    *,
    verify: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    stored = _read_npz_bytes(payload)
    if _META_KEY not in stored:
        raise KeyError(f"archive payload is missing {_META_KEY}")
    meta = _read_json_array(stored.pop(_META_KEY))
    if meta.get("archive_version") != ARCHIVE_VERSION or meta.get("bundle_type") != "array_bundle":
        raise ValueError("unsupported array archive metadata")
    values: dict[str, np.ndarray] = {}
    for key in meta["key_order"]:
        slot = str(meta["key_to_slot"][key])
        if slot not in stored:
            raise KeyError(f"archive payload is missing slot {slot} for {key}")
        values[str(key)] = np.asarray(stored[slot])
    if verify:
        _verify_decoded(values, meta)
    return values, dict(meta.get("record_meta") or {})


def encode_clean_base(clean: np.ndarray) -> bytes:
    arr = np.asarray(clean)
    return encode_array_bundle({"P_clean": arr}, record_meta={"clean_digest": array_sha256(arr)})


def decode_clean_base(payload: bytes, *, verify: bool = True) -> np.ndarray:
    values, meta = decode_array_bundle(payload, verify=verify)
    clean = np.asarray(values["P_clean"])
    expected = str(meta.get("clean_digest", ""))
    if verify and expected and array_sha256(clean) != expected:
        raise ValueError("decoded clean base digest mismatch")
    return clean


def encode_reference_edit(
    values: Mapping[str, np.ndarray],
    *,
    reference: np.ndarray,
    primary_key: str = "P_anom",
    record_meta: Mapping[str, Any] | None = None,
) -> tuple[bytes, str]:
    """Test/support encoder matching a reference-edit archive record."""

    arrays = {str(key): np.asarray(value) for key, value in values.items()}
    if primary_key not in arrays:
        raise KeyError(f"reference edit requires {primary_key}")
    anomaly = np.asarray(arrays[primary_key])
    clean = np.asarray(reference)
    if anomaly.shape != clean.shape or anomaly.dtype != clean.dtype:
        raise ValueError("reference shape/dtype mismatch")
    changed = np.flatnonzero(np.any(clean != anomaly, axis=1)).astype(np.int32)
    special: dict[str, str] = {}
    residual: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if (
            arr.shape == anomaly.shape
            and arr.dtype == anomaly.dtype
            and np.array_equal(arr, anomaly)
        ):
            special[key] = "anomaly"
        elif arr.shape == clean.shape and arr.dtype == clean.dtype and np.array_equal(arr, clean):
            special[key] = "reference"
        else:
            residual[key] = arr
    slots, key_to_slot, _ = _deduplicate_arrays(residual)
    meta = {
        "archive_version": ARCHIVE_VERSION,
        "bundle_type": "reference_edit",
        "key_order": list(arrays),
        "primary_key": str(primary_key),
        "special": special,
        "key_to_slot": key_to_slot,
        "key_digests": {key: array_sha256(value) for key, value in arrays.items()},
        "arrays_digest": arrays_sha256(arrays, list(arrays)),
        "anomaly_dtype": anomaly.dtype.str,
        "anomaly_shape": list(anomaly.shape),
        "reference_digest": array_sha256(clean),
        "record_meta": dict(record_meta or {}),
    }
    packed = dict(slots)
    packed[_CHANGED_INDEX_KEY] = changed
    packed[_CHANGED_XYZ_KEY] = anomaly[changed]
    packed[_META_KEY] = _json_array(meta)
    return _write_npz_bytes(packed), str(meta["reference_digest"])


def decode_reference_edit(
    payload: bytes,
    *,
    reference: np.ndarray,
    verify: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    stored = _read_npz_bytes(payload)
    required = {_META_KEY, _CHANGED_INDEX_KEY, _CHANGED_XYZ_KEY}
    missing = sorted(required.difference(stored))
    if missing:
        raise KeyError(f"reference archive payload is missing keys: {missing}")
    meta = _read_json_array(stored.pop(_META_KEY))
    if (
        meta.get("archive_version") != ARCHIVE_VERSION
        or meta.get("bundle_type") != "reference_edit"
    ):
        raise ValueError("unsupported reference archive metadata")
    clean = np.asarray(reference)
    if array_sha256(clean) != str(meta["reference_digest"]):
        raise ValueError("reference base digest mismatch")
    shape = tuple(int(value) for value in meta["anomaly_shape"])
    dtype = np.dtype(str(meta["anomaly_dtype"]))
    if clean.shape != shape or clean.dtype != dtype:
        raise ValueError("reference base shape/dtype mismatch")
    anomaly = clean.copy()
    changed = np.asarray(stored.pop(_CHANGED_INDEX_KEY), dtype=np.int64).reshape(-1)
    anomaly[changed] = np.asarray(stored.pop(_CHANGED_XYZ_KEY))
    special = {str(key): str(value) for key, value in dict(meta["special"]).items()}
    values: dict[str, np.ndarray] = {}
    for key_raw in meta["key_order"]:
        key = str(key_raw)
        if special.get(key) == "anomaly":
            values[key] = anomaly
        elif special.get(key) == "reference":
            values[key] = clean
        else:
            slot = str(meta["key_to_slot"][key])
            if slot not in stored:
                raise KeyError(f"archive payload is missing slot {slot} for {key}")
            values[key] = np.asarray(stored[slot])
    if verify:
        _verify_decoded(values, meta)
    return values, dict(meta.get("record_meta") or {})


def decode_archive_record(
    payload: bytes,
    *,
    codec: str,
    base_payload: bytes | None = None,
    verify: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if str(codec) == "array_bundle":
        return decode_array_bundle(payload, verify=verify)
    if str(codec) == "reference_edit":
        if base_payload is None:
            raise ValueError("reference-edit record requires a clean base payload")
        reference = decode_clean_base(base_payload, verify=verify)
        return decode_reference_edit(payload, reference=reference, verify=verify)
    raise ValueError(f"unsupported archive record codec: {codec}")


__all__ = [
    "ARCHIVE_VERSION",
    "array_sha256",
    "arrays_sha256",
    "decode_archive_record",
    "decode_array_bundle",
    "decode_clean_base",
    "decode_reference_edit",
    "encode_array_bundle",
    "encode_clean_base",
    "encode_reference_edit",
]
