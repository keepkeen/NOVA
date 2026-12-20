#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.dataset import (  # noqa: E402
    deterministic_fps_indices,
    phase5_fps_sidecar_path,
)
from core.phase5_ad.io import load_point_cloud  # noqa: E402

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _scalar_string(value: str) -> np.ndarray:
    return np.asarray(str(value))


def _normal_paths(clean_root: Path, class_name: str) -> List[Path]:
    train_root = Path(clean_root) / str(class_name) / "train"
    if not train_root.exists():
        raise FileNotFoundError(f"missing aligned train root: {train_root}")
    paths = sorted(train_root.glob("*.aligned.ply"))
    if not paths:
        paths = sorted(train_root.glob("*_aligned.ply"))
    if not paths:
        paths = sorted(train_root.glob("*.ply"))
    if not paths:
        raise FileNotFoundError(f"no aligned normal PLY files under {train_root}")
    return paths


def _unit_random(rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=(3,)).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-6:
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def _bbox_distance(points: np.ndarray) -> np.ndarray:
    lo = np.min(points, axis=0, keepdims=True)
    hi = np.max(points, axis=0, keepdims=True)
    span = np.maximum(hi - lo, 1.0e-6)
    rel = np.minimum(points - lo, hi - points) / span
    return np.min(rel, axis=1).astype(np.float32, copy=False)


def _capsule_distance(
    points: np.ndarray,
    *,
    anchor: np.ndarray,
    direction: np.ndarray,
    half_length: float,
) -> Tuple[np.ndarray, np.ndarray]:
    rel = points - anchor.reshape(1, 3)
    axial = rel @ direction.reshape(3, 1)
    axial = axial.reshape(-1).astype(np.float32, copy=False)
    axial_clipped = np.clip(axial, -float(half_length), float(half_length)).astype(np.float32)
    closest = anchor.reshape(1, 3) + axial_clipped.reshape(-1, 1) * direction.reshape(1, 3)
    radial = np.linalg.norm(points - closest, axis=1).astype(np.float32, copy=False)
    return radial, axial


def _local_metric_bank(points: np.ndarray, *, k: int, workers: int = -1) -> Dict[str, np.ndarray]:
    pts = np.asarray(points[:, :3], dtype=np.float32)
    n = int(pts.shape[0])
    bbox_dist = _bbox_distance(pts)
    nan = np.full((n,), np.nan, dtype=np.float32)
    zeros = np.zeros((n,), dtype=np.float32)
    if cKDTree is None or n <= max(int(k), 2):
        return {
            "bbox_dist": bbox_dist,
            "knn_radius": nan,
            "curvature": zeros,
            "normal_instability": zeros,
            "normal": np.zeros((n, 3), dtype=np.float32),
        }

    tree = cKDTree(pts)
    dists, nn = tree.query(pts, k=min(int(k) + 1, n), workers=int(workers))
    dists = np.asarray(dists, dtype=np.float32)
    nn = np.asarray(nn, dtype=np.int64)
    if dists.ndim == 1:
        dists = dists.reshape(-1, 1)
        nn = nn.reshape(-1, 1)
    neigh = nn[:, 1:] if nn.shape[1] > 1 else nn
    local = pts[neigh]
    centered = local - np.mean(local, axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / float(max(centered.shape[1] - 1, 1))
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0).astype(np.float32, copy=False)
    denom = np.maximum(np.sum(evals, axis=1), 1.0e-12)
    curvature = (evals[:, 0] / denom).astype(np.float32, copy=False)
    normals = evecs[:, :, 0].astype(np.float32, copy=False)
    neigh_normals = normals[neigh]
    dots = np.abs(np.einsum("ni,nki->nk", normals, neigh_normals))
    normal_instability = (1.0 - np.mean(dots, axis=1)).astype(np.float32, copy=False)
    return {
        "bbox_dist": bbox_dist,
        "knn_radius": dists[:, -1].astype(np.float32, copy=False),
        "curvature": curvature,
        "normal_instability": normal_instability,
        "normal": normals,
    }


def _finite_quantile(values: np.ndarray, q: float, *, default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float(default)
    return float(np.quantile(arr, float(q)))


def _metric_norm(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    lo = _finite_quantile(arr, 0.05)
    hi = _finite_quantile(arr, 0.98, default=lo + 1.0)
    return np.clip((arr - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0).astype(np.float32, copy=False)


def _sample_metric_anchor(metric: np.ndarray, rng: np.random.Generator, *, q: float = 0.85) -> int:
    arr = np.asarray(metric, dtype=np.float32).reshape(-1)
    threshold = _finite_quantile(arr, q)
    pool = np.flatnonzero(arr >= threshold)
    if pool.size <= 0:
        return int(rng.integers(0, arr.shape[0]))
    return int(pool[int(rng.integers(0, pool.size))])


def _scan_keep_probability(
    points: np.ndarray,
    *,
    variant: str,
    rng: np.random.Generator,
    metrics: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pts = np.asarray(points[:, :3], dtype=np.float32)
    n = int(pts.shape[0])
    keep_prob = np.full((n,), float(rng.uniform(0.62, 0.92)), dtype=np.float32)
    meta: Dict[str, Any] = {
        "variant": str(variant),
        "base_keep_prob": float(keep_prob[0]),
    }

    if variant == "global_density":
        gradient_axis = int(rng.integers(0, 3))
        coord = pts[:, gradient_axis]
        denom = max(float(coord.max() - coord.min()), 1.0e-6)
        rel = (coord - float(coord.min())) / denom
        slope = float(rng.uniform(-0.25, 0.25))
        keep_prob *= np.clip(1.0 + slope * (rel - 0.5), 0.45, 1.0).astype(np.float32)
        meta.update({"gradient_axis": gradient_axis, "gradient_slope": slope})
    elif variant == "local_sparse":
        anchor = pts[int(rng.integers(0, n))]
        radius = float(rng.uniform(0.08, 0.22))
        drop = float(rng.uniform(0.25, 0.55))
        dist2 = np.sum((pts - anchor.reshape(1, 3)) ** 2, axis=1, dtype=np.float32)
        sparse = np.exp(-dist2 / max(radius * radius, 1.0e-8)).astype(np.float32)
        keep_prob *= np.clip(1.0 - drop * sparse, 0.25, 1.0).astype(np.float32)
        meta.update({"anchor": anchor.tolist(), "local_radius": radius, "local_drop": drop})
    elif variant == "strip_sparse":
        anchor = pts[int(rng.integers(0, n))]
        direction = _unit_random(rng)
        half_length = float(rng.uniform(0.18, 0.42))
        width = float(rng.uniform(0.025, 0.075))
        drop = float(rng.uniform(0.20, 0.45))
        radial, axial = _capsule_distance(
            pts, anchor=anchor, direction=direction, half_length=half_length
        )
        axial_gate = np.exp(
            -(np.maximum(np.abs(axial) - half_length, 0.0) ** 2) / max(width * width, 1.0e-8)
        )
        strip = np.exp(-(radial**2) / max(width * width, 1.0e-8)) * axial_gate
        keep_prob *= np.clip(1.0 - drop * strip.astype(np.float32), 0.30, 1.0).astype(np.float32)
        meta.update(
            {
                "anchor": anchor.tolist(),
                "direction": direction.tolist(),
                "strip_half_length": half_length,
                "strip_width": width,
                "strip_drop": drop,
            }
        )
    elif variant == "side_crop":
        normal = _unit_random(rng)
        proj = pts @ normal.reshape(3, 1)
        proj = proj.reshape(-1)
        side = int(rng.choice([-1, 1]))
        q = float(rng.uniform(0.025, 0.10))
        threshold = float(np.quantile(proj, q if side > 0 else 1.0 - q))
        margin = float(rng.uniform(0.015, 0.055))
        signed = side * (proj - threshold)
        crop_soft = 1.0 / (1.0 + np.exp(-signed / max(margin, 1.0e-6)))
        keep_prob *= np.clip(0.30 + 0.70 * crop_soft, 0.25, 1.0).astype(np.float32)
        meta.update(
            {"crop_normal": normal.tolist(), "crop_side": side, "crop_q": q, "crop_margin": margin}
        )
    elif variant == "boundary_emphasis":
        dist = _bbox_distance(pts)
        q = float(rng.uniform(0.05, 0.16))
        boundary = dist <= float(np.quantile(dist, q))
        keep_prob *= float(rng.uniform(0.50, 0.80))
        keep_prob[boundary] = np.maximum(keep_prob[boundary], float(rng.uniform(0.82, 0.98)))
        meta.update({"boundary_q": q, "boundary_fraction": float(np.mean(boundary))})
    elif variant == "high_curvature_focus":
        if metrics is None:
            raise ValueError("high_curvature_focus requires local geometry metrics")
        curvature = np.asarray(metrics["curvature"], dtype=np.float32)
        curv_norm = _metric_norm(curvature)
        q = float(rng.uniform(0.82, 0.93))
        high = curvature >= _finite_quantile(curvature, q)
        keep_prob = np.full((n,), float(rng.uniform(0.015, 0.045)), dtype=np.float32)
        keep_prob = np.maximum(keep_prob, 0.08 + 0.86 * curv_norm)
        keep_prob[~high] *= float(rng.uniform(0.25, 0.55))
        meta.update({"curvature_q": q, "high_curvature_fraction": float(np.mean(high))})
    elif variant == "curvature_edge_focus":
        if metrics is None:
            raise ValueError("curvature_edge_focus requires local geometry metrics")
        curvature = np.asarray(metrics["curvature"], dtype=np.float32)
        ninst = np.asarray(metrics["normal_instability"], dtype=np.float32)
        bbox_dist = np.asarray(metrics["bbox_dist"], dtype=np.float32)
        high_curv = curvature >= _finite_quantile(curvature, float(rng.uniform(0.78, 0.90)))
        unstable = ninst >= _finite_quantile(ninst, float(rng.uniform(0.78, 0.90)))
        boundary = bbox_dist <= _finite_quantile(bbox_dist, float(rng.uniform(0.08, 0.22)))
        focus = high_curv & (unstable | boundary)
        if int(focus.sum()) < max(128, int(0.002 * n)):
            focus = high_curv
        keep_prob = np.full((n,), float(rng.uniform(0.015, 0.040)), dtype=np.float32)
        keep_prob[high_curv] = np.maximum(keep_prob[high_curv], float(rng.uniform(0.25, 0.50)))
        keep_prob[focus] = np.maximum(keep_prob[focus], float(rng.uniform(0.80, 0.98)))
        meta.update(
            {
                "high_curvature_fraction": float(np.mean(high_curv)),
                "focus_fraction": float(np.mean(focus)),
                "unstable_fraction": float(np.mean(unstable)),
                "boundary_fraction": float(np.mean(boundary)),
            }
        )
    elif variant == "curvature_strip_focus":
        if metrics is None:
            raise ValueError("curvature_strip_focus requires local geometry metrics")
        curvature = np.asarray(metrics["curvature"], dtype=np.float32)
        anchor_idx = _sample_metric_anchor(curvature, rng, q=float(rng.uniform(0.82, 0.94)))
        anchor = pts[anchor_idx]
        direction = _unit_random(rng)
        normals = metrics.get("normal") if metrics is not None else None
        if normals is not None:
            normal = np.asarray(normals[anchor_idx], dtype=np.float32)
            direction = direction - float(np.dot(direction, normal)) * normal
            direction = direction / max(float(np.linalg.norm(direction)), 1.0e-6)
        half_length = float(rng.uniform(0.16, 0.42))
        width = float(rng.uniform(0.018, 0.060))
        radial, axial = _capsule_distance(
            pts, anchor=anchor, direction=direction.astype(np.float32), half_length=half_length
        )
        axial_gate = np.exp(
            -(np.maximum(np.abs(axial) - half_length, 0.0) ** 2) / max(width * width, 1.0e-8)
        )
        strip = (np.exp(-(radial**2) / max(width * width, 1.0e-8)) * axial_gate).astype(np.float32)
        curv_norm = _metric_norm(curvature)
        keep_prob = np.full((n,), float(rng.uniform(0.015, 0.040)), dtype=np.float32)
        keep_prob = np.maximum(
            keep_prob, np.clip(0.12 + 0.82 * strip * (0.55 + curv_norm), 0.0, 1.0)
        )
        meta.update(
            {
                "anchor": anchor.tolist(),
                "direction": direction.astype(np.float32).tolist(),
                "strip_half_length": half_length,
                "strip_width": width,
                "anchor_curvature": float(curvature[anchor_idx]),
            }
        )
    elif variant == "cut_curvature_surface":
        if metrics is None:
            raise ValueError("cut_curvature_surface requires local geometry metrics")
        curvature = np.asarray(metrics["curvature"], dtype=np.float32)
        anchor_idx = _sample_metric_anchor(curvature, rng, q=float(rng.uniform(0.80, 0.94)))
        anchor = pts[anchor_idx]
        normal = np.asarray(metrics.get("normal", np.zeros_like(pts))[anchor_idx], dtype=np.float32)
        if float(np.linalg.norm(normal)) < 1.0e-6:
            normal = _unit_random(rng)
        normal = normal / max(float(np.linalg.norm(normal)), 1.0e-6)
        side = int(rng.choice([-1, 1]))
        proj = (pts - anchor.reshape(1, 3)) @ normal.reshape(3, 1)
        proj = proj.reshape(-1)
        margin = float(rng.uniform(0.012, 0.045))
        crop_arg = np.clip(-(side * proj) / max(margin, 1.0e-6), -40.0, 40.0)
        crop_soft = 1.0 / (1.0 + np.exp(crop_arg))
        near_cut = np.exp(-(proj**2) / max((2.0 * margin) ** 2, 1.0e-8)).astype(np.float32)
        curv_norm = _metric_norm(curvature)
        keep_prob = np.clip(
            0.025 + 0.72 * crop_soft + 0.35 * near_cut * curv_norm, 0.02, 1.0
        ).astype(np.float32)
        meta.update(
            {
                "anchor": anchor.tolist(),
                "cut_normal": normal.astype(np.float32).tolist(),
                "cut_side": side,
                "cut_margin": margin,
                "anchor_curvature": float(curvature[anchor_idx]),
            }
        )
    elif variant == "normal_instability_focus":
        if metrics is None:
            raise ValueError("normal_instability_focus requires local geometry metrics")
        ninst = np.asarray(metrics["normal_instability"], dtype=np.float32)
        ninst_norm = _metric_norm(ninst)
        q = float(rng.uniform(0.82, 0.93))
        high = ninst >= _finite_quantile(ninst, q)
        keep_prob = np.full((n,), float(rng.uniform(0.015, 0.045)), dtype=np.float32)
        keep_prob = np.maximum(keep_prob, 0.08 + 0.86 * ninst_norm)
        keep_prob[~high] *= float(rng.uniform(0.25, 0.55))
        meta.update({"normal_instability_q": q, "high_instability_fraction": float(np.mean(high))})
    else:
        raise ValueError(f"unsupported scan hard-negative variant: {variant}")

    return np.clip(keep_prob, 0.02, 1.0).astype(np.float32, copy=False), meta


def _make_sidecar_indices(
    points: np.ndarray,
    *,
    rng: np.random.Generator,
    variant: str,
    num_points: int,
    max_candidate_points: int,
    metrics: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    keep_prob, meta = _scan_keep_probability(points, variant=variant, rng=rng, metrics=metrics)
    candidate = np.flatnonzero(rng.random(keep_prob.shape[0]) < keep_prob).astype(np.int64)
    if candidate.size < max(int(num_points), 1):
        fill_size = int(num_points) - int(candidate.size)
        fill = rng.choice(
            points.shape[0],
            size=max(fill_size, 0),
            replace=False if points.shape[0] >= fill_size else True,
        )
        candidate = np.unique(np.concatenate([candidate, fill.astype(np.int64)], axis=0)).astype(
            np.int64
        )
    if candidate.size > int(max_candidate_points):
        candidate = rng.choice(candidate, size=int(max_candidate_points), replace=False).astype(
            np.int64
        )
    local = deterministic_fps_indices(points[candidate], num_points=int(num_points))
    indices = candidate[local].astype(np.int64, copy=False)
    meta.update(
        {
            "candidate_count": int(candidate.size),
            "candidate_ratio": float(candidate.size) / float(max(points.shape[0], 1)),
            "fps_num_points": int(num_points),
            "max_candidate_points": int(max_candidate_points),
        }
    )
    return indices, meta


def _jitter_points(
    points: np.ndarray, *, rng: np.random.Generator, jitter_std: float
) -> np.ndarray:
    pts = np.asarray(points[:, :3], dtype=np.float32).copy()
    std = float(jitter_std)
    if std > 0.0:
        pts += rng.normal(scale=std, size=pts.shape).astype(np.float32)
    return pts.astype(np.float32, copy=False)


def _write_case(
    *,
    out_case: Path,
    points: np.ndarray,
    sidecar_idx: np.ndarray,
    class_name: str,
    stem: str,
    sample_idx: int,
    variant: str,
    variant_meta: Mapping[str, Any],
    num_points: int,
    compress: bool,
    overwrite: bool,
) -> None:
    export_path = out_case / "edit_export.npz"
    if export_path.exists() and not bool(overwrite):
        raise FileExistsError(f"refusing to overwrite existing hard-negative export: {export_path}")
    out_case.mkdir(parents=True, exist_ok=True)
    labels = np.zeros((points.shape[0],), dtype=np.int64)
    payload = {
        "points": points.astype(np.float32, copy=False),
        "P_anom": points.astype(np.float32, copy=False),
        "P_raw": points.astype(np.float32, copy=False),
        "labels": labels,
        "train_labels": labels,
        "train_anomaly_mask": labels,
        "semantic_anomaly_mask": labels,
        "op_type": _scalar_string("scan_hard_negative"),
        "scan_variant": _scalar_string(variant),
        "class_name": _scalar_string(class_name),
        "stem": _scalar_string(stem),
        "prototype_stem": _scalar_string(stem),
        "sample_idx": np.asarray(int(sample_idx), dtype=np.int64),
        "severity": np.asarray(0.0, dtype=np.float32),
        "center_mode": _scalar_string("scan_like_hard_negative"),
        "strength_bucket": _scalar_string("clean_hard_negative"),
        "quality_effective_strength_bucket": _scalar_string("clean_hard_negative"),
        "range_bucket": _scalar_string("scan_like"),
        "placement_bucket": _scalar_string("scan_like"),
        "phase3_export_mode": _scalar_string("scan_like_hard_negative"),
        "scan_hard_negative_meta": np.asarray(json.dumps(dict(variant_meta), ensure_ascii=False)),
    }
    if bool(compress):
        np.savez_compressed(export_path, **payload)
    else:
        np.savez(export_path, **payload)
    sidecar = phase5_fps_sidecar_path(export_path, num_points=int(num_points))
    np.save(sidecar, np.asarray(sidecar_idx, dtype=np.int64))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate Phase5 scan-like all-zero hard negatives from aligned normal point clouds."
    )
    ap.add_argument("--clean-root", type=str, required=True)
    ap.add_argument("--class-name", type=str, default="airplane")
    ap.add_argument("--out-root", type=str, required=True)
    ap.add_argument("--cases-per-normal", type=int, default=250)
    ap.add_argument("--num-points", type=int, default=16384)
    ap.add_argument("--max-candidate-points", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=20260428)
    ap.add_argument("--curvature-k", type=int, default=12)
    ap.add_argument("--jitter-std-min", type=float, default=0.0)
    ap.add_argument("--jitter-std-max", type=float, default=0.0015)
    ap.add_argument(
        "--variants",
        nargs="+",
        default=[
            "global_density",
            "local_sparse",
            "strip_sparse",
            "side_crop",
            "boundary_emphasis",
        ],
    )
    ap.add_argument("--compress", action="store_true")
    ap.add_argument("--export-sampled-points", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--progress-every", type=int, default=25)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    clean_root = Path(args.clean_root).resolve()
    out_root = Path(args.out_root).resolve()
    class_name = str(args.class_name)
    variants = [str(v).strip() for v in args.variants if str(v).strip()]
    if not variants:
        raise ValueError("--variants must contain at least one variant")
    normal_paths = _normal_paths(clean_root, class_name)

    rows: List[Dict[str, Any]] = []
    sample_idx = 0
    for normal_path in normal_paths:
        stem = normal_path.stem
        points = load_point_cloud(normal_path).astype(np.float32, copy=False)
        needs_metrics = any(
            str(v)
            in {
                "high_curvature_focus",
                "curvature_edge_focus",
                "curvature_strip_focus",
                "cut_curvature_surface",
                "normal_instability_focus",
            }
            for v in variants
        )
        metrics = _local_metric_bank(points, k=int(args.curvature_k)) if needs_metrics else None
        for local_idx in range(int(args.cases_per_normal)):
            variant = variants[int(sample_idx) % len(variants)]
            case_rng = np.random.default_rng(int(args.seed) + sample_idx * 1009 + local_idx)
            sidecar_idx, variant_meta = _make_sidecar_indices(
                points,
                rng=case_rng,
                variant=variant,
                num_points=int(args.num_points),
                max_candidate_points=int(args.max_candidate_points),
                metrics=metrics,
            )
            jitter_std = float(
                case_rng.uniform(float(args.jitter_std_min), float(args.jitter_std_max))
            )
            case_points = _jitter_points(points, rng=case_rng, jitter_std=jitter_std)
            export_sidecar_idx = sidecar_idx
            export_point_count = int(case_points.shape[0])
            if bool(args.export_sampled_points):
                case_points = case_points[sidecar_idx].astype(np.float32, copy=False)
                export_sidecar_idx = np.arange(int(case_points.shape[0]), dtype=np.int64)
                export_point_count = int(case_points.shape[0])
            case_name = f"{stem}__scanhn_{sample_idx:05d}_{variant}"
            out_case = out_root / class_name / case_name
            variant_meta = dict(variant_meta)
            variant_meta["jitter_std"] = jitter_std
            variant_meta["source_path"] = str(normal_path)
            row = {
                "status": "ok",
                "class_name": class_name,
                "case_name": case_name,
                "op_type": "scan_hard_negative",
                "scan_variant": variant,
                "stem": stem,
                "sample_idx": int(sample_idx),
                "source_path": str(normal_path),
                "out_dir": str(out_case),
                "num_points": export_point_count,
                "source_num_points": int(points.shape[0]),
                "train_anomaly_mask_sum": 0,
                "fps_num_points": int(args.num_points),
                "fps_candidate_count": int(variant_meta["candidate_count"]),
                "fps_candidate_ratio": float(variant_meta["candidate_ratio"]),
                "jitter_std": jitter_std,
            }
            if not bool(args.dry_run):
                _write_case(
                    out_case=out_case,
                    points=case_points,
                    sidecar_idx=export_sidecar_idx,
                    class_name=class_name,
                    stem=stem,
                    sample_idx=sample_idx,
                    variant=variant,
                    variant_meta=variant_meta,
                    num_points=int(args.num_points),
                    compress=bool(args.compress),
                    overwrite=bool(args.overwrite),
                )
            rows.append(row)
            sample_idx += 1
            if int(args.progress_every) > 0 and (sample_idx % int(args.progress_every) == 0):
                print(
                    f"[scan_hard_negative] class={class_name} done={sample_idx} "
                    f"variant_counts={dict(Counter(row['scan_variant'] for row in rows))}",
                    flush=True,
                )

    summary = {
        "format": "phase5_scan_hard_negative_v1",
        "class_name": class_name,
        "clean_root": str(clean_root),
        "out_root": str(out_root),
        "normal_count": len(normal_paths),
        "cases_per_normal": int(args.cases_per_normal),
        "total_cases": int(len(rows)),
        "num_points": int(args.num_points),
        "max_candidate_points": int(args.max_candidate_points),
        "export_sampled_points": bool(args.export_sampled_points),
        "curvature_k": int(args.curvature_k),
        "variants": variants,
        "variant_counts": dict(Counter(row["scan_variant"] for row in rows)),
        "dry_run": bool(args.dry_run),
    }
    if not bool(args.dry_run):
        _save_json(out_root / "generation_manifest.json", summary)
        _save_json(out_root / "generation_rows.json", {"rows": rows})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return out_root


if __name__ == "__main__":
    main()
