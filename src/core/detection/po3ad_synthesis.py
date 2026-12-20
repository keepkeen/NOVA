from __future__ import annotations

"""Paper-faithful signed-normal PO3AD Norm-AS realization."""

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class NormASRealization:
    points: np.ndarray
    displacement: np.ndarray
    support_mask: np.ndarray
    active_mask: np.ndarray
    center_index: int
    alpha: float
    beta: float
    op_type: str
    audit: Mapping[str, Any]


def _normalize_rows(values: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    length = np.linalg.norm(array, axis=1, keepdims=True)
    output = array / np.maximum(length, float(eps))
    invalid = length[:, 0] <= float(eps)
    output[invalid] = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return output.astype(np.float32)


def orient_normals_outward(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Give local PCA normal axes a deterministic signed orientation."""

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    axes = _normalize_rows(normals)
    if axes.shape != pts.shape:
        raise ValueError("points/normals shape mismatch")
    radial = pts.astype(np.float64) - pts.mean(axis=0, dtype=np.float64)
    alignment = np.sum(axes.astype(np.float64) * radial, axis=1)
    axes[alignment < 0.0] *= -1.0
    return axes


def unit_sphere_contract(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """PO3AD NormalizeCoord: subtract centroid and divide by max radius."""

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] < 64 or not np.all(np.isfinite(pts)):
        raise ValueError("Norm-AS requires at least 64 finite points")
    centroid = pts.mean(axis=0, dtype=np.float64)
    centered = pts.astype(np.float64) - centroid[None, :]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if not np.isfinite(scale) or scale <= 1.0e-12:
        raise ValueError("degenerate point-cloud scale")
    return (centered / scale).astype(np.float32), centroid.astype(np.float32), scale


def random_nearest_partition(
    points: np.ndarray,
    *,
    patch_count: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[int]]:
    """Random seed plus nearest unused points, as described by Norm-AS."""

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    count = int(patch_count)
    if count <= 1 or pts.shape[0] % count != 0:
        raise ValueError("point count must be divisible by patch_count")
    patch_size = pts.shape[0] // count
    remaining = np.ones((pts.shape[0],), dtype=bool)
    tree = cKDTree(pts)
    patches: list[np.ndarray] = []
    centers: list[int] = []
    for _ in range(count):
        candidates = np.flatnonzero(remaining)
        center_index = int(candidates[int(rng.integers(candidates.size))])
        query_k = min(pts.shape[0], max(patch_size * 2, patch_size + 1))
        while True:
            _, index = tree.query(pts[center_index], k=query_k, workers=1)
            ordered = np.asarray(index, dtype=np.int64).reshape(-1)
            available = ordered[remaining[ordered]]
            if available.size >= patch_size:
                selected = available[:patch_size]
                break
            if query_k >= pts.shape[0]:
                raise RuntimeError("unable to recover enough unused neighbours")
            query_k = min(pts.shape[0], query_k * 2)
        remaining[selected] = False
        patches.append(np.asarray(selected, dtype=np.int64))
        centers.append(center_index)
    if np.any(remaining):
        raise RuntimeError("partition left unassigned points")
    if np.unique(np.concatenate(patches)).size != pts.shape[0]:
        raise RuntimeError("partition contains duplicate assignments")
    return patches, centers


def paper_norm_as(
    clean_points: np.ndarray,
    clean_normals: np.ndarray,
    *,
    seed: int,
    patch_count: int = 64,
    beta_min: float = 0.06,
    beta_max: float = 0.12,
) -> NormASRealization:
    """Apply PO3AD Eq. (4) using signed normals and paper parameters."""

    clean = np.asarray(clean_points, dtype=np.float32).reshape(-1, 3)
    normalized, centroid, object_scale = unit_sphere_contract(clean)
    normals = orient_normals_outward(clean, clean_normals)
    rng = np.random.default_rng(int(seed))
    patches, centers = random_nearest_partition(normalized, patch_count=int(patch_count), rng=rng)
    selected_patch = int(rng.integers(int(patch_count)))
    support_indices = patches[selected_patch]
    center_index = int(centers[selected_patch])
    alpha = float(rng.choice(np.asarray([-1.0, 1.0], dtype=np.float64)))
    beta = float(rng.uniform(float(beta_min), float(beta_max)))

    distance = np.linalg.norm(
        normalized[support_indices] - normalized[center_index][None, :], axis=1
    ).astype(np.float64)
    maximum = float(distance.max(initial=0.0))
    if maximum <= 1.0e-12:
        raise RuntimeError("selected Norm-AS patch has zero radius")
    w = np.clip(distance / maximum, 0.0, 1.0)
    normalized_height = (1.0 - w) * beta
    normalized_delta = (
        alpha * normals[support_indices].astype(np.float64) * normalized_height[:, None]
    )
    displacement = np.zeros_like(clean, dtype=np.float64)
    displacement[support_indices] = normalized_delta * object_scale
    points = clean.astype(np.float64) + displacement

    support_mask = np.zeros((clean.shape[0],), dtype=bool)
    support_mask[support_indices] = True
    magnitude = np.linalg.norm(displacement, axis=1)
    active_mask = magnitude > max(object_scale * 1.0e-7, 1.0e-12)
    signed_projection = alpha * np.sum(
        displacement[support_indices] * normals[support_indices].astype(np.float64),
        axis=1,
    )
    tangential = displacement - (
        np.sum(displacement * normals.astype(np.float64), axis=1)[:, None]
        * normals.astype(np.float64)
    )
    support_magnitude = magnitude[support_mask]
    op_type = "bulge" if alpha > 0.0 else "dent"
    audit = {
        "paper_equation": "p_hat=p+alpha*n*(1-w)*beta",
        "patch_count": int(patch_count),
        "patch_size": int(support_indices.size),
        "selected_patch": selected_patch,
        "center_index": center_index,
        "alpha": alpha,
        "beta_normalized": beta,
        "object_scale": object_scale,
        "support_count": int(support_mask.sum()),
        "active_count": int(active_mask.sum()),
        "active_fraction_within_support": float(active_mask[support_mask].mean()),
        "normalized_distance_min": float(w.min(initial=0.0)),
        "normalized_distance_max": float(w.max(initial=0.0)),
        "displacement_p50": float(np.quantile(support_magnitude, 0.50)),
        "displacement_p95": float(np.quantile(support_magnitude, 0.95)),
        "displacement_max": float(support_magnitude.max(initial=0.0)),
        "normalized_displacement_p95": float(np.quantile(support_magnitude / object_scale, 0.95)),
        "sign_agreement": float(np.mean(signed_projection >= -1.0e-10)),
        "normal_fraction": float(
            np.sum(
                np.abs(
                    np.sum(
                        displacement[support_mask] * normals[support_mask].astype(np.float64),
                        axis=1,
                    )
                )
            )
            / max(float(np.sum(support_magnitude)), 1.0e-12)
        ),
        "tangential_fraction": float(
            np.sum(np.linalg.norm(tangential[support_mask], axis=1))
            / max(float(np.sum(support_magnitude)), 1.0e-12)
        ),
        "far_field_max": float(magnitude[~support_mask].max(initial=0.0)),
        "op_type": op_type,
        "unit_sphere_centroid_x": float(centroid[0]),
        "unit_sphere_centroid_y": float(centroid[1]),
        "unit_sphere_centroid_z": float(centroid[2]),
    }
    return NormASRealization(
        points=points.astype(np.float32),
        displacement=displacement.astype(np.float32),
        support_mask=support_mask,
        active_mask=active_mask,
        center_index=center_index,
        alpha=alpha,
        beta=beta,
        op_type=op_type,
        audit=audit,
    )


def official_code_norm_as(
    clean_points: np.ndarray,
    clean_normals: np.ndarray,
    *,
    seed: int,
    patch_count: int = 64,
    beta_min: float = 0.06,
    beta_max: float = 0.12,
) -> NormASRealization:
    """Reproduce the released PO3AD Norm-AS implementation.

    The CVPR paper describes signed normal displacement.  The released code
    instead applies ``abs(normal)`` component-wise, samples one of the first
    half of the randomly ordered patches, samples beta, and then samples the
    global direction sign.  This function deliberately preserves those code
    semantics so that the paper algorithm and released implementation can be
    compared without conflating either with our matched manual heightfield.

    The official implementation runs after unit-sphere normalization.  Here
    the generated displacement is converted back to the caller's coordinate
    system so it can be consumed by the shared detector without changing its
    reference coordinate contract.
    """

    clean = np.asarray(clean_points, dtype=np.float32).reshape(-1, 3)
    normalized, centroid, object_scale = unit_sphere_contract(clean)
    normals = _normalize_rows(clean_normals)
    if normals.shape != clean.shape:
        raise ValueError("points/normals shape mismatch")
    rng = np.random.default_rng(int(seed))
    patches, centers = random_nearest_partition(normalized, patch_count=int(patch_count), rng=rng)
    selectable = max(int(patch_count) // 2, 1)
    selected_patch = int(rng.integers(selectable))
    support_indices = patches[selected_patch]
    center_index = int(centers[selected_patch])

    # Match the evaluation order in the released trainMerge call: beta is
    # evaluated as a function argument before generate_pseudo_anomaly samples
    # the global movement direction.
    beta = float(rng.uniform(float(beta_min), float(beta_max)))
    alpha = float(rng.choice(np.asarray([-1.0, 1.0], dtype=np.float64)))
    distance = np.linalg.norm(
        normalized[support_indices] - normalized[center_index][None, :], axis=1
    ).astype(np.float64)
    maximum = float(distance.max(initial=0.0))
    if maximum <= 1.0e-12:
        raise RuntimeError("selected Norm-AS patch has zero radius")
    movement_ratio = 1.0 - distance / maximum
    ratio_min = float(movement_ratio.min(initial=0.0))
    ratio_max = float(movement_ratio.max(initial=0.0))
    if ratio_max - ratio_min <= 1.0e-12:
        raise RuntimeError("selected Norm-AS patch has constant movement ratio")
    movement_ratio = (movement_ratio - ratio_min) / (ratio_max - ratio_min)
    normalized_delta = (
        alpha
        * np.abs(normals[support_indices].astype(np.float64))
        * (movement_ratio * beta)[:, None]
    )
    displacement = np.zeros_like(clean, dtype=np.float64)
    displacement[support_indices] = normalized_delta * object_scale
    points = clean.astype(np.float64) + displacement

    support_mask = np.zeros((clean.shape[0],), dtype=bool)
    support_mask[support_indices] = True
    magnitude = np.linalg.norm(displacement, axis=1)
    active_mask = magnitude > max(object_scale * 1.0e-7, 1.0e-12)
    support_magnitude = magnitude[support_mask]
    signed_normal_projection = np.sum(
        displacement[support_mask] * normals[support_mask].astype(np.float64),
        axis=1,
    )
    tangential = displacement[support_mask] - (
        signed_normal_projection[:, None] * normals[support_mask].astype(np.float64)
    )
    op_type = "positive_coordinate_offset" if alpha > 0.0 else "negative_coordinate_offset"
    audit = {
        "implementation": "official_release_abs_normal",
        "official_source": "datasets/{Real3D,AnomalyShapeNet}/dataset_preprocess.py",
        "equation_realized": "p_hat=p+alpha*abs(n)*(1-w)*beta",
        "patch_count": int(patch_count),
        "selectable_patch_count": selectable,
        "patch_size": int(support_indices.size),
        "selected_patch": selected_patch,
        "center_index": center_index,
        "alpha": alpha,
        "beta_normalized": beta,
        "object_scale": object_scale,
        "support_count": int(support_mask.sum()),
        "active_count": int(active_mask.sum()),
        "active_fraction_within_support": float(active_mask[support_mask].mean()),
        "displacement_p50": float(np.quantile(support_magnitude, 0.50)),
        "displacement_p95": float(np.quantile(support_magnitude, 0.95)),
        "displacement_max": float(support_magnitude.max(initial=0.0)),
        "normalized_displacement_p95": float(np.quantile(support_magnitude / object_scale, 0.95)),
        "normal_projection_fraction": float(
            np.sum(np.abs(signed_normal_projection))
            / max(float(np.sum(support_magnitude)), 1.0e-12)
        ),
        "tangential_fraction": float(
            np.sum(np.linalg.norm(tangential, axis=1))
            / max(float(np.sum(support_magnitude)), 1.0e-12)
        ),
        "far_field_max": float(magnitude[~support_mask].max(initial=0.0)),
        "op_type": op_type,
        "unit_sphere_centroid_x": float(centroid[0]),
        "unit_sphere_centroid_y": float(centroid[1]),
        "unit_sphere_centroid_z": float(centroid[2]),
    }
    return NormASRealization(
        points=points.astype(np.float32),
        displacement=displacement.astype(np.float32),
        support_mask=support_mask,
        active_mask=active_mask,
        center_index=center_index,
        alpha=alpha,
        beta=beta,
        op_type=op_type,
        audit=audit,
    )
