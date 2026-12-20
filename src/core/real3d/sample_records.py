"""Sample records for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch

from core.real3d import coordinates as stage8i

FORMAT = "stage9a_counterfactual_patch_verifier_v1"
DEV_CLASSES = {
    "real3d": ("airplane", "diamond", "fish", "starfish"),
    "asn": ("bag0", "bottle3", "bowl3", "cap2"),
}


@dataclass
class PairRecord:
    case_id: str
    source_index: int
    op_type: str
    zones: np.ndarray
    anomaly_features: torch.Tensor  # [R,N,12], float16 CPU
    clean_features: torch.Tensor  # [R,N,12], float16 CPU
    clean_points: np.ndarray  # [N,3]


@dataclass
class ClassRecord:
    key: str
    dataset: str
    class_name: str
    reference_ids: tuple[str, ...]
    pairs: list[PairRecord]
    official_features: torch.Tensor  # [O,R,N,12], float16 CPU
    official_points: list[np.ndarray]
    official_labels: np.ndarray  # [O,N]
    official_rows: list[Mapping[str, Any]]


def _source_id(case_id: str) -> str:
    value = str(case_id)
    if "__seed" not in value:
        raise ValueError(f"cannot parse source carrier from {value!r}")
    return value.split("__seed", 1)[0]


def _extend_upstream_namespace(upstream_code_root: Path) -> None:
    code_root = Path(upstream_code_root).expanduser().resolve()
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    import entries

    upstream_entries = str(code_root / "entries")
    if upstream_entries not in entries.__path__:
        entries.__path__.insert(0, upstream_entries)


def _load_class(path: Path, args: argparse.Namespace) -> ClassRecord | None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    dataset = str(payload.get("dataset", ""))
    class_name = str(payload.get("class_name", ""))
    if class_name not in DEV_CLASSES.get(dataset, ()):
        return None
    synthetic = payload.get("synthetic", {})
    official = payload.get("official", {})
    if "feature_stacks" not in synthetic or "feature_stacks" not in official:
        raise RuntimeError(f"{path}: Stage9A requires full feature stacks")
    reference_ids = tuple(str(row["target"]) for row in payload["calibration_rows"])
    helper = SimpleNamespace(
        dataset=dataset,
        class_name=class_name,
        official_root=Path(args.official_root),
        data_root=Path(args.data_root),
        fps_cache_root=Path(args.fps_cache_root),
        synthetic_panel_root=Path(args.synthetic_panel_root),
    )
    synthetic_points, official_points = stage8i._coordinate_maps(payload, helper)
    by_case: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(synthetic["rows"]):
        by_case[str(row["case_id"])][str(row["role"])] = int(index)
    pairs: list[PairRecord] = []
    for case_id, roles in sorted(by_case.items()):
        if "anomaly" not in roles or "clean" not in roles:
            continue
        anomaly_index, clean_index = roles["anomaly"], roles["clean"]
        source = _source_id(case_id)
        if source not in reference_ids:
            raise RuntimeError(f"{dataset}::{class_name}/{case_id}: unknown source={source}")
        coordinates = synthetic_points[(case_id, "clean")]
        if coordinates.shape[0] != int(synthetic["feature_stacks"].shape[2]):
            raise RuntimeError(f"{dataset}::{class_name}/{case_id}: coordinate length mismatch")
        pairs.append(
            PairRecord(
                case_id=case_id,
                source_index=int(reference_ids.index(source)),
                op_type=str(synthetic["rows"][anomaly_index].get("op_type", "unknown")),
                zones=synthetic["zones"][anomaly_index].numpy().astype(np.uint8),
                anomaly_features=synthetic["feature_stacks"][anomaly_index].to(torch.float16),
                clean_features=synthetic["feature_stacks"][clean_index].to(torch.float16),
                clean_points=np.asarray(coordinates, dtype=np.float32),
            )
        )
    ordered_official_points = [
        np.asarray(official_points[str(row["stem"])], dtype=np.float32) for row in official["rows"]
    ]
    record = ClassRecord(
        key=f"{dataset}::{class_name}",
        dataset=dataset,
        class_name=class_name,
        reference_ids=reference_ids,
        pairs=pairs,
        official_features=official["feature_stacks"].to(torch.float16),
        official_points=ordered_official_points,
        official_labels=official["labels"].numpy().astype(np.uint8),
        official_rows=[dict(row) for row in official["rows"]],
    )
    if len(record.pairs) != 12 or len(record.reference_ids) != 4:
        raise RuntimeError(
            f"{record.key}: expected 12 pairs and four references, got "
            f"{len(record.pairs)}/{len(record.reference_ids)}"
        )
    return record
