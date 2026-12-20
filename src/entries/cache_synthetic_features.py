#!/usr/bin/env python3
from __future__ import annotations

"""Cache official and existing-Phase3 normal-relative features for Stage 8.

The script deliberately imports the frozen Stage7 scorer/reference code from an
explicit upstream code root.  It does not train, select a checkpoint, or change
the synthetic point clouds.  Official labels are stored only for retrospective
causal diagnosis.
"""

import argparse
from dataclasses import asdict, fields
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


def _score_slices(feature_dim: int) -> dict[str, slice]:
    dimension = int(feature_dim)
    if dimension % 4 != 0:
        raise ValueError(
            f"normal-relative feature dimension must contain four equal blocks, got {dimension}"
        )
    width = dimension // 4
    return {
        "excess_raw": slice(0, width),
        "excess_local": slice(width, 2 * width),
        "relative_raw": slice(2 * width, 3 * width),
        "relative_local": slice(3 * width, 4 * width),
        "excess_all": slice(0, 2 * width),
        "relative_all": slice(2 * width, 4 * width),
        "uniform": slice(0, 4 * width),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real3d", "asn"), required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aligned-root", type=Path)
    parser.add_argument("--official-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--fps-cache-root", type=Path)
    parser.add_argument("--synthetic-panel-root", type=Path)
    parser.add_argument(
        "--feature-mode-override",
        choices=("relative_plus_excess", "relative_plus_excess_radial"),
    )
    parser.add_argument("--save-feature-stack", action="store_true")
    parser.add_argument("--point-probe-count", type=int, default=128)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _stable_rows(indices: np.ndarray, count: int) -> np.ndarray:
    rows = np.asarray(indices, dtype=np.int64).reshape(-1)
    if rows.size <= int(count):
        return rows
    positions = np.floor(np.linspace(0, rows.size, num=int(count), endpoint=False)).astype(np.int64)
    return rows[positions]


def _quantile_descriptor(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    quantiles = np.quantile(array, (0.50, 0.90, 0.95, 0.99), axis=0)
    return np.concatenate(
        [
            np.mean(array, axis=0),
            quantiles[0],
            quantiles[1],
            quantiles[2],
            quantiles[3],
            np.max(array, axis=0),
        ],
        axis=0,
    ).astype(np.float32)


def _score_feature_stack(
    feature_stack: np.ndarray,
    *,
    model: torch.nn.Module,
    device: torch.device,
) -> dict[str, np.ndarray]:
    features = np.asarray(feature_stack, dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f"expected [R,N,D], got {features.shape}")
    output: dict[str, np.ndarray] = {}
    model_dimension = int(model.layers[0].raw_weight.shape[0])
    if features.shape[-1] == model_dimension:
        learned_rows: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for reference_features in features:
                chunks: list[np.ndarray] = []
                for start in range(0, reference_features.shape[0], 8192):
                    chunks.append(
                        model(torch.from_numpy(reference_features[start : start + 8192]).to(device))
                        .cpu()
                        .numpy()
                    )
                learned_rows.append(np.concatenate(chunks).astype(np.float32, copy=False))
        output["learned"] = np.min(np.stack(learned_rows, axis=0), axis=0)
    slices = _score_slices(features.shape[-1])
    for name, channel_slice in slices.items():
        per_reference = np.mean(features[:, :, channel_slice], axis=2)
        output[name] = np.min(per_reference, axis=0).astype(np.float32, copy=False)
    block_width = features.shape[-1] // 4
    if block_width >= 5:
        outward_indices = np.asarray(
            [3, block_width + 3, 2 * block_width + 3, 3 * block_width + 3],
            dtype=np.int64,
        )
        inward_indices = outward_indices + 1
        outward_per_reference = np.mean(features[:, :, outward_indices], axis=2)
        inward_per_reference = np.mean(features[:, :, inward_indices], axis=2)
        output["radial_outward_all"] = np.min(outward_per_reference, axis=0).astype(
            np.float32, copy=False
        )
        output["radial_inward_all"] = np.min(inward_per_reference, axis=0).astype(
            np.float32, copy=False
        )
        output["radial_max_sign"] = np.min(
            np.maximum(outward_per_reference, inward_per_reference), axis=0
        ).astype(np.float32, copy=False)
    return output


def _object_descriptor(
    feature_stack: np.ndarray,
    score_maps: Mapping[str, np.ndarray],
) -> np.ndarray:
    # Feature-wise minimum is used only as a domain descriptor.  It is not a
    # deployment score and cannot select a detector branch.
    feature_min = np.min(np.asarray(feature_stack, dtype=np.float32), axis=0)
    pieces = [_quantile_descriptor(feature_min)]
    for name in sorted(score_maps):
        pieces.append(_quantile_descriptor(np.asarray(score_maps[name])))
    return np.concatenate(pieces, axis=0).astype(np.float32)


def _point_probe(
    feature_stack: np.ndarray,
    labels: np.ndarray,
    *,
    count: int,
    prefer_positive: bool,
) -> tuple[np.ndarray, np.ndarray]:
    feature_min = np.min(np.asarray(feature_stack, dtype=np.float32), axis=0)
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    candidate = np.flatnonzero(y > 0) if prefer_positive and np.any(y > 0) else np.arange(y.size)
    selected = _stable_rows(candidate, int(count))
    return feature_min[selected].astype(np.float32), y[selected]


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


def _references_and_features(args: argparse.Namespace, config):
    from entries.train_eval_real3d_synthesis_quality import (
        _build_references,
        _features,
        _fit_calibration,
    )

    if args.dataset == "real3d":
        if args.aligned_root is None:
            raise ValueError("--aligned-root is required for Real3D")
        references, _ = _build_references(Path(args.aligned_root), args.class_name, config)
    else:
        if args.data_root is None:
            raise ValueError("--data-root is required for ASN")
        from entries.train_eval_asn_synthesis_quality import _references

        references, _ = _references(Path(args.data_root), args.class_name, config)
    calibration, calibration_rows = _fit_calibration(references, config)

    def make_stack(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                _features(
                    points,
                    reference,
                    calibration,
                    config,
                    normals=normals,
                )
                for reference in references
            ],
            axis=0,
        ).astype(np.float32)

    return references, calibration_rows, make_stack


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


def _cache_cohort(
    objects: Iterable[dict[str, Any]],
    *,
    domain: str,
    make_stack,
    estimate_normals,
    model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    labels: list[torch.Tensor] = []
    zones: list[torch.Tensor] = []
    displacements: list[torch.Tensor] = []
    score_buffers: dict[str, list[torch.Tensor]] = {}
    descriptors: list[torch.Tensor] = []
    probe_features: list[torch.Tensor] = []
    probe_labels: list[torch.Tensor] = []
    probe_object_ids: list[torch.Tensor] = []
    feature_stacks: list[torch.Tensor] = []

    for object_id, item in enumerate(objects):
        points = np.asarray(item["points"], dtype=np.float32).reshape(-1, 3)
        point_labels = np.asarray(item["labels"], dtype=np.uint8).reshape(-1)
        normals = estimate_normals(points, k=int(args._normal_k))
        feature_stack = make_stack(points, normals)
        score_maps = _score_feature_stack(feature_stack, model=model, device=device)
        for name, values in score_maps.items():
            score_buffers.setdefault(name, []).append(
                torch.from_numpy(np.asarray(values, dtype=np.float16))
            )
        descriptors.append(torch.from_numpy(_object_descriptor(feature_stack, score_maps)))
        selected_features, selected_labels = _point_probe(
            feature_stack,
            point_labels,
            count=int(args.point_probe_count),
            prefer_positive=bool(item.get("object_label", 0)),
        )
        probe_features.append(torch.from_numpy(selected_features.astype(np.float16)))
        probe_labels.append(torch.from_numpy(selected_labels.astype(np.uint8)))
        probe_object_ids.append(
            torch.full((selected_labels.size,), int(object_id), dtype=torch.int32)
        )
        labels.append(torch.from_numpy(point_labels))
        zone_values = np.asarray(item.get("zones", np.zeros_like(point_labels)), dtype=np.uint8)
        displacement_values = np.asarray(
            item.get("displacement", np.zeros_like(point_labels, dtype=np.float32)),
            dtype=np.float16,
        )
        zones.append(torch.from_numpy(zone_values))
        displacements.append(torch.from_numpy(displacement_values))
        if bool(args.save_feature_stack):
            feature_stacks.append(torch.from_numpy(feature_stack.astype(np.float16)))
        row = {
            key: _sanitize(value)
            for key, value in item.items()
            if key not in {"points", "labels", "zones", "displacement"}
        }
        row.update(
            {
                "domain": domain,
                "object_id": int(object_id),
                "point_count": int(point_labels.size),
                "positive_points": int(point_labels.sum()),
            }
        )
        rows.append(row)
        print(
            f"[stage8-cache] {args.dataset}/{args.class_name} {domain} "
            f"{object_id + 1} {row.get('stem')} pos={int(point_labels.sum())}",
            flush=True,
        )

    if not rows:
        return {"rows": [], "scores": {}}
    output: dict[str, Any] = {
        "rows": rows,
        "labels": torch.stack(labels),
        "zones": torch.stack(zones),
        "displacement": torch.stack(displacements),
        "scores": {name: torch.stack(values) for name, values in score_buffers.items()},
        "descriptors": torch.stack(descriptors),
        "point_probe_features": torch.cat(probe_features, dim=0),
        "point_probe_labels": torch.cat(probe_labels, dim=0),
        "point_probe_object_ids": torch.cat(probe_object_ids, dim=0),
    }
    if feature_stacks:
        output["feature_stacks"] = torch.stack(feature_stacks)
    return output


def run(args: argparse.Namespace) -> Path:
    checkpoint, config, model, device = _load_model(args)
    from core.minimal.reference import estimate_normals

    _, calibration_rows, make_stack = _references_and_features(args, config)
    args._normal_k = int(config.normal_k)
    official = _cache_cohort(
        _official_objects(args, config),
        domain="official",
        make_stack=make_stack,
        estimate_normals=estimate_normals,
        model=model,
        device=device,
        args=args,
    )
    synthetic = _cache_cohort(
        _synthetic_objects(args),
        domain="synthetic",
        make_stack=make_stack,
        estimate_normals=estimate_normals,
        model=model,
        device=device,
        args=args,
    )
    payload = {
        "format": "stage8_existing_synthetic_feature_cache_v1",
        "dataset": args.dataset,
        "class_name": args.class_name,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "feature_config": asdict(config),
        "score_names": sorted(official.get("scores", {})),
        "calibration_rows": calibration_rows,
        "official_labels_used_for_diagnosis": True,
        "official_labels_used_for_training_or_selection": False,
        "save_feature_stack": bool(args.save_feature_stack),
        "official": official,
        "synthetic": synthetic,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    summary = {
        "format": payload["format"],
        "dataset": args.dataset,
        "class_name": args.class_name,
        "score_names": payload["score_names"],
        "official_objects": len(official.get("rows", [])),
        "synthetic_objects": len(synthetic.get("rows", [])),
        "save_feature_stack": bool(args.save_feature_stack),
        "output": str(output),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    print(run(args))


if __name__ == "__main__":
    main()
