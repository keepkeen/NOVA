"""Training schedules, sample groups and atomic checkpoint metadata."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from core.detection.reference_mixture import (
    E3ReferenceMixtureFieldConfig,
)
from core.geometry import neighbors as cache

FORMAT = "real3d12_flow_archive_ecrmf_training_manifest_v1"
SEED = 20260812
STAGE_A_EPOCHS = 4
STAGE_B_EPOCHS = 8
LOGICAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 8
GRADIENT_CLIP = 1.0
POINT_COUNT = cache.POINT_COUNT
CLASSES = cache.CLASSES
MODEL_CONFIG = E3ReferenceMixtureFieldConfig()

STAGE_A_NORMALS_PER_CLASS = 128
STAGE_B_UNITS_PER_CLASS = 128
STAGE_A_UPDATES_PER_EPOCH = len(CLASSES) * STAGE_A_NORMALS_PER_CLASS // 8
STAGE_B_UPDATES_PER_EPOCH = len(CLASSES) * STAGE_B_UNITS_PER_CLASS // 8
STAGE_A_UPDATES = STAGE_A_EPOCHS * STAGE_A_UPDATES_PER_EPOCH
STAGE_B_UPDATES = STAGE_B_EPOCHS * STAGE_B_UPDATES_PER_EPOCH


class Unit(NamedTuple):
    class_id: int
    kind: str
    indices: tuple[int, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list) or isinstance(value, tuple):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.detach().cpu())
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
