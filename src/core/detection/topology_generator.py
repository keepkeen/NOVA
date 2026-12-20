"""Independent analytic topology events for cross-generator validation.

This module deliberately does not import Phase1, Phase2, Phase3, or their
rasterizers.  It constructs deletion events directly on dense train-normal
carriers in a local PCA frame.  The retained visible rim is the only strong
point label; deleted points never become labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree


EVENT_MODES = ("crack", "hole", "broken")


@dataclass(frozen=True)
class GeneratorBEvent:
    mode: str
    length_spacing: float
    width_spacing: float
    rim_spacing: float
    curvature: float = 0.0
    rotation_radians: float = 0.0
    normal_band_spacing: float = 8.0
    broken_inward_shift: float = 0.35

    def __post_init__(self) -> None:
        if self.mode not in EVENT_MODES:
            raise ValueError(f"unsupported topology event mode: {self.mode}")
        if min(self.length_spacing, self.width_spacing, self.rim_spacing) <= 0.0:
            raise ValueError("event scales must be positive")


def estimate_spacing(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float32)[:, :3]
    if points.shape[0] < 2:
        raise ValueError("spacing needs at least two points")
    distance, _ = cKDTree(points).query(points, k=2, workers=-1)
    return max(float(np.median(distance[:, 1])), 1.0e-6)


def local_frame(
    points: np.ndarray,
    anchor_index: int,
    *,
    knn: int = 256,
    preferred_tangent: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return anchor origin and orthonormal columns (tangent1, tangent2, normal)."""

    points = np.asarray(points, dtype=np.float32)[:, :3]
    anchor = points[int(anchor_index)]
    k = min(max(int(knn), 16), points.shape[0])
    _, index = cKDTree(points).query(anchor, k=k, workers=-1)
    local = points[np.asarray(index, dtype=np.int64)] - anchor
    covariance = local.T @ local / float(max(local.shape[0] - 1, 1))
    _, vectors = np.linalg.eigh(covariance.astype(np.float64))
    normal = vectors[:, 0]
    tangent1 = vectors[:, 2]
    if preferred_tangent is not None:
        preferred = np.asarray(preferred_tangent, dtype=np.float64).reshape(3)
        preferred -= normal * float(np.dot(preferred, normal))
        norm = float(np.linalg.norm(preferred))
        if norm > 1.0e-8:
            tangent1 = preferred / norm
    tangent1 -= normal * float(np.dot(tangent1, normal))
    tangent1 /= max(float(np.linalg.norm(tangent1)), 1.0e-12)
    tangent2 = np.cross(normal, tangent1)
    tangent2 /= max(float(np.linalg.norm(tangent2)), 1.0e-12)
    normal = np.cross(tangent1, tangent2)
    normal /= max(float(np.linalg.norm(normal)), 1.0e-12)
    return anchor.astype(np.float32), np.column_stack((tangent1, tangent2, normal)).astype(
        np.float32
    )


def _rotated_coordinates(
    points: np.ndarray,
    origin: np.ndarray,
    frame: np.ndarray,
    rotation: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    local = (np.asarray(points, dtype=np.float32)[:, :3] - origin) @ frame
    cosine = float(np.cos(rotation))
    sine = float(np.sin(rotation))
    u = cosine * local[:, 0] + sine * local[:, 1]
    v = -sine * local[:, 0] + cosine * local[:, 1]
    return u, v, local[:, 2]


def construct_event_masks(
    points: np.ndarray,
    *,
    origin: np.ndarray,
    frame: np.ndarray,
    spacing: float,
    event: GeneratorBEvent,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Return deletion, strong visible rim, and weak/ignore halo masks."""

    spacing = max(float(spacing), 1.0e-6)
    u, v, normal = _rotated_coordinates(points, origin, frame, event.rotation_radians)
    normal_ok = np.abs(normal) <= float(event.normal_band_spacing) * spacing
    rim_width = float(event.rim_spacing) * spacing
    halo_width = rim_width + 2.0 * spacing

    if event.mode == "crack":
        half_length = 0.5 * float(event.length_spacing) * spacing
        half_width = 0.5 * float(event.width_spacing) * spacing
        normalized_u = np.clip(u / max(half_length, spacing), -1.0, 1.0)
        centerline = float(event.curvature) * half_width * np.sin(0.5 * np.pi * normalized_u)
        cross_distance = np.abs(v - centerline)
        along = np.abs(u) <= half_length
        delete = along & (cross_distance <= half_width) & normal_ok
        strong = (
            along
            & (cross_distance > half_width)
            & (cross_distance <= half_width + rim_width)
            & normal_ok
        )
        halo = (
            (np.abs(u) <= half_length + halo_width)
            & (cross_distance > half_width + rim_width)
            & (cross_distance <= half_width + rim_width + halo_width)
            & normal_ok
        )
        meta = {
            "event_length": 2.0 * half_length,
            "event_width": 2.0 * half_width,
            "event_rim_width": rim_width,
        }
    else:
        radius_u = 0.5 * float(event.length_spacing) * spacing
        radius_v = 0.5 * float(event.width_spacing) * spacing
        if event.mode == "broken":
            u = u - float(event.broken_inward_shift) * radius_u
        radius = np.sqrt(
            np.square(u / max(radius_u, spacing)) + np.square(v / max(radius_v, spacing))
        )
        rim_scale = rim_width / max(min(radius_u, radius_v), spacing)
        halo_scale = halo_width / max(min(radius_u, radius_v), spacing)
        delete = (radius <= 1.0) & normal_ok
        strong = (radius > 1.0) & (radius <= 1.0 + rim_scale) & normal_ok
        halo = (radius > 1.0 + rim_scale) & (radius <= 1.0 + rim_scale + halo_scale) & normal_ok
        meta = {
            "event_length": 2.0 * radius_u,
            "event_width": 2.0 * radius_v,
            "event_rim_width": rim_width,
        }

    strong &= ~delete
    halo &= ~(delete | strong)
    return delete, strong, halo, meta


def paired_resample_indices(
    *,
    canonical_ids: np.ndarray,
    delete_mask: np.ndarray,
    strong_mask: np.ndarray,
    halo_mask: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep canonical retained points and fill deleted slots from safe dense points."""

    canonical = np.asarray(canonical_ids, dtype=np.int64).reshape(-1)
    deleted = np.asarray(delete_mask, dtype=bool).reshape(-1)
    strong = np.asarray(strong_mask, dtype=bool).reshape(-1)
    halo = np.asarray(halo_mask, dtype=bool).reshape(-1)
    canonical_retained = canonical[~deleted[canonical]]
    fill_count = int(canonical.size - canonical_retained.size)
    safe = np.flatnonzero(~(deleted | strong | halo)).astype(np.int64)
    safe = safe[~np.isin(safe, canonical_retained, assume_unique=False)]
    if safe.size < fill_count:
        raise RuntimeError(f"not enough safe replacement points: {safe.size} < {fill_count}")
    rng = np.random.default_rng(int(seed))
    fill = rng.choice(safe, size=fill_count, replace=False).astype(np.int64)
    sampled = np.concatenate((canonical_retained, fill))
    replacement = np.concatenate(
        (
            np.zeros(canonical_retained.size, dtype=np.uint8),
            np.ones(fill.size, dtype=np.uint8),
        )
    )
    order = rng.permutation(sampled.size)
    sampled = sampled[order]
    replacement = replacement[order]
    if sampled.size != canonical.size or np.unique(sampled).size != sampled.size:
        raise RuntimeError("independent paired resampling violated cardinality/uniqueness")
    if np.any(deleted[sampled]):
        raise RuntimeError("deleted source point survived paired resampling")
    return sampled, replacement
