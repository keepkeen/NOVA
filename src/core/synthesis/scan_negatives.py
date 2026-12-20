"""Scan negatives for synthesis."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from core.detection.dataset import (
    deterministic_fps_indices,
)

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None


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
