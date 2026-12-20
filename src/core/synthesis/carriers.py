"""Carriers for synthesis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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


def _load_carriers(pool_root: Path, class_name: str) -> tuple[list[str], np.ndarray]:
    root = pool_root / class_name / "references"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    reference_ids = [str(value) for value in manifest["reference_ids"]]
    points = np.load(root / "xyz.npy", allow_pickle=False).astype(np.float32, copy=False)
    if (
        len(reference_ids) < 2
        or points.ndim != 3
        or points.shape[0] != len(reference_ids)
        or points.shape[1:] != (16384, 3)
    ):
        raise RuntimeError(f"{class_name}: invalid all-normal 16K reference bank")
    return reference_ids, points
