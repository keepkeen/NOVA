"""Upstream data for Real3D-AD evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def _load_model(args: argparse.Namespace):
    code_root = Path(args.upstream_code_root).expanduser().resolve()
    sys.path.insert(0, str(code_root))
    from core.generative.point_scorer import MonotonePointMLP
    from entries.train_eval_real3d_synthesis_quality import Config

    checkpoint = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    allowed = {field.name for field in fields(Config)}
    config = Config(
        **{key: value for key, value in checkpoint["feature_config"].items() if key in allowed}
    )
    if args.feature_mode_override is not None:
        config = Config(
            **{
                **asdict(config),
                "feature_mode": str(args.feature_mode_override),
            }
        )
    model = MonotonePointMLP(int(checkpoint["feature_dim"]), tuple(checkpoint["hidden_dims"]))
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    model.to(device).eval()
    return checkpoint, config, model, device


def _official_objects(args: argparse.Namespace, config) -> Iterable[dict[str, Any]]:
    if args.dataset == "real3d":
        if args.official_root is None:
            raise ValueError("--official-root is required for Real3D")
        from entries.run_asn_minimal_real3d import _defect_type, _gt_labels, _sample

        root = Path(args.official_root) / args.class_name
        for path in sorted((root / "test").glob("*_clipped.ply")):
            points, index = _sample(path, config.point_count)
            labels = _gt_labels(root, path, index).astype(np.uint8)
            yield {
                "points": points,
                "labels": labels,
                "stem": path.stem,
                "defect_type": _defect_type(path),
                "object_label": int(labels.any()),
            }
        return

    if args.fps_cache_root is None:
        raise ValueError("--fps-cache-root is required for ASN")
    from entries.train_eval_asn_synthesis_quality import _sample, count_path

    root = Path(args.data_root) / args.class_name
    for meta_path in sorted((root / "test").glob("*/*_aligned_meta.json")):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cloud = meta_path.with_name(meta_path.name.replace("_aligned_meta.json", "_aligned.ply"))
        defect = str(metadata.get("defect_type", "unknown"))
        points, index = _sample(
            cloud,
            cache_root=Path(args.fps_cache_root) / count_path(args.class_name, defect),
            count=config.point_count,
        )
        full_mask = np.asarray(
            np.load(Path(metadata["point_gt_mask_path"])), dtype=np.uint8
        ).reshape(-1)
        labels = (full_mask[index] > 0).astype(np.uint8)
        object_label = int(
            metadata.get(
                "pointcloud_object_label",
                metadata.get("object_label", int(labels.any())),
            )
        )
        yield {
            "points": points,
            "labels": labels,
            "stem": cloud.stem,
            "defect_type": defect,
            "object_label": object_label,
        }


def _synthetic_objects(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    if args.synthetic_panel_root is None:
        return
    class_key = f"{args.dataset}__{args.class_name}"
    class_root = Path(args.synthetic_panel_root) / class_key
    if not class_root.is_dir():
        return
    for archive_path in sorted(class_root.glob("*/generative_counterfactual.npz")):
        case_root = archive_path.parent
        metadata_path = case_root / "metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        )
        with np.load(archive_path, allow_pickle=False) as archive:
            clean = np.asarray(archive["P_clean"], dtype=np.float32)
            anomaly = np.asarray(archive["P_anom"], dtype=np.float32)
            soft = np.asarray(archive["soft_labels"], dtype=np.float32).reshape(-1)
        if clean.shape != anomaly.shape or clean.shape[0] != soft.size:
            raise ValueError(f"synthetic pair mismatch: {archive_path}")
        displacement = np.linalg.norm(anomaly - clean, axis=1).astype(np.float32)
        core = soft >= 0.999
        support = (displacement > 1.0e-8) & ~core
        zones = np.zeros((soft.size,), dtype=np.uint8)
        zones[support] = 1
        zones[core] = 2
        common = {
            "stem": case_root.name,
            "case_id": case_root.name,
            "defect_type": str(
                metadata.get("official_like_type", metadata.get("op_type", "synthetic"))
            ),
            "op_type": str(metadata.get("op_type", "")),
        }
        yield {
            **common,
            "points": anomaly,
            "labels": core.astype(np.uint8),
            "object_label": 1,
            "role": "anomaly",
            "zones": zones,
            "displacement": displacement,
        }
        yield {
            **common,
            "points": clean,
            "labels": np.zeros_like(core, dtype=np.uint8),
            "object_label": 0,
            "role": "clean",
            "zones": np.zeros_like(zones),
            "displacement": np.zeros_like(displacement),
        }
