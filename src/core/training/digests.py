"""Digests for training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

FORMAT = "real3d12_ecrmf_synthesis_source_comparison_training_v1"


def _model_state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode())
        digest.update(b"\0")
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _update_content_digest(digest: Any, value: Any) -> None:
    if isinstance(value, Mapping):
        digest.update(b"mapping\0")
        for key in sorted(value, key=lambda item: repr(item)):
            _update_content_digest(digest, key)
            _update_content_digest(digest, value[key])
        return
    if isinstance(value, list) or isinstance(value, tuple):
        digest.update(type(value).__name__.encode() + b"\0")
        for item in value:
            _update_content_digest(digest, item)
        return
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(b"torch\0")
        digest.update(str(tensor.dtype).encode() + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
        digest.update(tensor.numpy().tobytes())
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"numpy\0")
        digest.update(array.dtype.str.encode() + b"\0")
        digest.update(json.dumps(list(array.shape)).encode() + b"\0")
        digest.update(array.view(np.uint8).reshape(-1).tobytes())
        return
    if isinstance(value, np.generic):
        _update_content_digest(digest, value.item())
        return
    if (
        value is None
        or isinstance(value, str)
        or isinstance(value, bytes)
        or isinstance(value, bool)
        or isinstance(value, int)
        or isinstance(value, float)
    ):
        digest.update(type(value).__name__.encode() + b"\0")
        digest.update(repr(value).encode() + b"\0")
        return
    raise TypeError(f"unsupported deterministic digest value: {type(value)!r}")


def _torch_payload_sha256(payload: Any) -> str:
    digest = hashlib.sha256()
    _update_content_digest(digest, payload)
    return digest.hexdigest()
