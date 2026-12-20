#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Anomaly-ShapeNet / ShapeNet-style point cloud train preprocessing:
    raw point cloud -> class-wise aligned + class-wise normalized point cloud (.npz/.ply)

This is a simplified version of the uploaded SDF script. It keeps only:
  1) robust class-wise rigid alignment: TEASER/RANSAC + PCA/random multi-init + ICP best-of-many
  2) train-only class-wise normalization meta: center0 + align_T + norm_center + norm_scale
  3) out-of-bound statistics after normalization

It removes all Poisson / mesh / SDF / redistance / libigl / trimesh / skfmm code.

Important for anomaly detection:
  - No hard clipping by default.
  - No soft clipping by default.
  - Keep points outside [-1, 1] and log oob ratios instead.
  - Fit class meta on train only. Do not refit class meta on test.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


# =============================================================================
# JSON utils
# =============================================================================

def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else None

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())

    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]

    return obj


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(obj), f, ensure_ascii=False, indent=2, allow_nan=False)


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_jsonable(obj), ensure_ascii=False, allow_nan=False) + "\n")


# =============================================================================
# IO + geometry helpers
# =============================================================================

def _pcd_from_points(pts: np.ndarray) -> o3d.geometry.PointCloud:
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    return p


def aabb_diag(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=np.float32)
    if points.size == 0:
        return 0.0
    mn, mx = points.min(axis=0), points.max(axis=0)
    return float(np.linalg.norm(mx - mn))


def _load_points(path: Path) -> np.ndarray:
    suf = path.suffix.lower()
    if suf in (".pcd", ".ply"):
        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float32)
    elif suf == ".csv":
        pts = np.loadtxt(path, delimiter=",", dtype=np.float32)
    elif suf in (".txt", ".xyz", ".xyzrgb"):
        pts = np.loadtxt(path, dtype=np.float32)
    elif suf == ".npz":
        with np.load(path, allow_pickle=False) as data:
            for key in ("points", "xyz", "pc"):
                if key in data:
                    pts = data[key].astype(np.float32)
                    break
            else:
                raise KeyError(f"{path} 缺少 'points/xyz/pc' 数组")
    else:
        raise ValueError(f"不支持的点云格式: {path}")

    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"{path} 点云维度异常，shape={pts.shape}")

    pts = pts[:, :3].astype(np.float32)
    ok = np.isfinite(pts).all(axis=1)
    pts = pts[ok]
    if pts.shape[0] == 0:
        raise ValueError(f"{path} 没有有效点")
    return pts


def write_pointcloud_ply(points: np.ndarray, ply_path: Path) -> None:
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float32)))
    o3d.io.write_point_cloud(str(ply_path), pcd, write_ascii=False)


# =============================================================================
# Normalization meta
# =============================================================================

def compute_center_only_meta(
    points: np.ndarray,
    *,
    method: str = "robust_aabb",
    q: float = 0.005,
) -> Dict[str, np.ndarray]:
    """
    Per-sample center-only meta.

    scale is always 1.0 here to avoid per-sample scale drift.
    For anomaly detection, robust_aabb is slightly safer than raw min/max AABB,
    especially when applying the same pipeline to anomalous test samples later.
    """
    pts = np.asarray(points, dtype=np.float32)
    method = str(method).lower()

    if method == "aabb":
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        center = (mn + mx) / 2.0
    elif method == "robust_aabb":
        q = float(np.clip(q, 0.0, 0.49))
        lo = np.quantile(pts, q, axis=0)
        hi = np.quantile(pts, 1.0 - q, axis=0)
        center = (lo + hi) / 2.0
    elif method == "centroid":
        center = pts.mean(axis=0)
    elif method == "median":
        center = np.median(pts, axis=0)
    else:
        raise ValueError(f"未知 center method: {method}")

    return {"center": center.astype(np.float32), "scale": np.float32(1.0)}


def apply_meta(points: np.ndarray, meta: Dict[str, np.ndarray]) -> np.ndarray:
    return ((points - meta["center"]) / meta["scale"]).astype(np.float32)


def compute_class_meta_robust(
    aligned_points_list: List[np.ndarray],
    pad: float = 0.08,
    q: float = 0.001,
) -> Dict[str, np.ndarray]:
    """
    Compute one shared class-level bbox meta from aligned TRAIN samples.

    points_norm = (aligned_centered - norm_center) / norm_scale

    q controls tail ignoring. pad adds extra margin.
    For anomaly detection, use a looser bbox than SDF generation and do not clip.
    """
    if not aligned_points_list:
        raise ValueError("empty aligned_points_list")

    all_pts = np.concatenate(aligned_points_list, axis=0).astype(np.float32)
    q = float(np.clip(q, 0.0, 0.49))

    lo = np.quantile(all_pts, q, axis=0)
    hi = np.quantile(all_pts, 1.0 - q, axis=0)
    center = (lo + hi) / 2.0
    scale = (hi - lo).max() / 2.0

    if not np.isfinite(scale) or scale <= 0:
        mn, mx = all_pts.min(axis=0), all_pts.max(axis=0)
        center = (mn + mx) / 2.0
        scale = (mx - mn).max() / 2.0

    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0

    scale *= (1.0 + float(pad))
    return {"center": center.astype(np.float32), "scale": np.float32(scale)}


def normalized_oob_stats(points_norm_raw: np.ndarray) -> Dict[str, float]:
    pts = np.asarray(points_norm_raw, dtype=np.float32)
    if pts.size == 0:
        return {"oob_coord_ratio": float("nan"), "oob_point_ratio": float("nan"), "max_abs": float("nan")}

    return {
        "oob_coord_ratio": float((np.abs(pts) > 1.0).mean()),
        "oob_point_ratio": float((np.abs(pts) > 1.0).any(axis=1).mean()),
        "max_abs": float(np.abs(pts).max()),
    }


# =============================================================================
# Registration helpers: FPFH, TEASER/RANSAC, PCA/Rand + ICP best-of-many
# =============================================================================

def _preprocess_for_registration(
    pts: np.ndarray,
    voxel_size: float,
    *,
    normal_r_mult: float = 2.0,
    feat_r_mult: float = 5.0,
) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    pcd = _pcd_from_points(pts)
    pcd_down = pcd.voxel_down_sample(float(voxel_size)) if voxel_size > 0 else pcd

    radius_normal = max(1e-6, float(normal_r_mult) * float(voxel_size))
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = max(1e-6, float(feat_r_mult) * float(voxel_size))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    return pcd_down, fpfh


def _fpfh_mat(f: o3d.pipelines.registration.Feature) -> np.ndarray:
    m = np.asarray(f.data, dtype=np.float32).T  # N x 33
    n = np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    return (m / n).astype(np.float32)


def correspondences_from_fpfh(
    f_s: o3d.pipelines.registration.Feature,
    f_t: o3d.pipelines.registration.Feature,
    *,
    mutual: bool = True,
    max_corr: int = 3000,
) -> np.ndarray:
    Fs = _fpfh_mat(f_s)
    Ft = _fpfh_mat(f_t)
    if Fs.shape[0] == 0 or Ft.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int64)

    tree_t = cKDTree(Ft)
    dist_st, idx_st = tree_t.query(Fs, k=1, workers=-1)

    if mutual:
        tree_s = cKDTree(Fs)
        _, idx_ts = tree_s.query(Ft, k=1, workers=-1)
        mask = np.zeros(Fs.shape[0], dtype=bool)
        for i_s, j_t in enumerate(idx_st):
            if idx_ts[j_t] == i_s:
                mask[i_s] = True
        src_idx = np.where(mask)[0]
        tgt_idx = idx_st[src_idx]
        d = dist_st[src_idx]
    else:
        src_idx = np.arange(Fs.shape[0])
        tgt_idx = idx_st
        d = dist_st

    if src_idx.size == 0:
        return np.zeros((0, 2), dtype=np.int64)

    order = np.argsort(d)[: min(int(max_corr), d.size)]
    return np.stack([src_idx[order], tgt_idx[order]], axis=1).astype(np.int64)


def _coarse_ransac(
    pcd_s: o3d.geometry.PointCloud,
    pcd_t: o3d.geometry.PointCloud,
    f_s: o3d.pipelines.registration.Feature,
    f_t: o3d.pipelines.registration.Feature,
    voxel_size: float,
    ransac_mult: float,
    max_iter: int,
) -> np.ndarray:
    dist = float(ransac_mult) * float(voxel_size)
    res = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        pcd_s,
        pcd_t,
        f_s,
        f_t,
        mutual_filter=True,
        max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(int(max_iter), 0.999),
    )
    return np.asarray(res.transformation, dtype=np.float64)


def _coarse_teaser(
    pcd_s: o3d.geometry.PointCloud,
    pcd_t: o3d.geometry.PointCloud,
    f_s: o3d.pipelines.registration.Feature,
    f_t: o3d.pipelines.registration.Feature,
    noise_bound: float,
    *,
    max_corr: int = 3000,
) -> Optional[np.ndarray]:
    try:
        import teaserpp_python  # type: ignore
    except Exception:
        return None

    corr = correspondences_from_fpfh(f_s, f_t, mutual=True, max_corr=max_corr)
    if corr.shape[0] < 30:
        return None

    idx_s = corr[:, 0].astype(np.int64)
    idx_t = corr[:, 1].astype(np.int64)

    Ps = np.asarray(pcd_s.points, dtype=np.float64)[idx_s].T
    Pt = np.asarray(pcd_t.points, dtype=np.float64)[idx_t].T

    params = teaserpp_python.RobustRegistrationSolver.Params()
    params.cbar2 = 1.0
    params.noise_bound = float(noise_bound)
    params.estimate_scaling = False
    params.rotation_estimation_algorithm = teaserpp_python.RobustRegistrationSolver.ROTATION_ESTIMATION_ALGORITHM.GNC_TLS
    params.rotation_gnc_factor = 1.4
    params.rotation_max_iterations = 100
    params.rotation_cost_threshold = 1e-12

    solver = teaserpp_python.RobustRegistrationSolver(params)
    solver.solve(Ps, Pt)
    sol = solver.getSolution()

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(sol.rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(sol.translation, dtype=np.float64).reshape(3,)
    return T


def _right_handed(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).copy()
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    return R


def pca_basis(pts: np.ndarray) -> np.ndarray:
    X = np.asarray(pts, dtype=np.float64)
    c = X.mean(axis=0, keepdims=True)
    Xc = X - c
    C = (Xc.T @ Xc) / max(Xc.shape[0] - 1, 1)
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1]
    R = evecs[:, idx]
    return _right_handed(R)


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3,)
    return T


def pca_init_transforms(
    src_xyz: np.ndarray,
    tgt_xyz: np.ndarray,
    *,
    permute_axes: bool = False,
) -> List[Tuple[str, np.ndarray]]:
    src_xyz = np.asarray(src_xyz, dtype=np.float64)
    tgt_xyz = np.asarray(tgt_xyz, dtype=np.float64)

    cs = src_xyz.mean(axis=0)
    ct = tgt_xyz.mean(axis=0)

    Bs = pca_basis(src_xyz)
    Bt = pca_basis(tgt_xyz)

    perms = list(itertools.permutations([0, 1, 2], 3)) if permute_axes else [(0, 1, 2)]
    signs = list(itertools.product([1.0, -1.0], repeat=3))

    out: List[Tuple[str, np.ndarray]] = []
    for perm in perms:
        P = np.eye(3, dtype=np.float64)[:, list(perm)]
        for sx, sy, sz in signs:
            S = np.diag([sx, sy, sz]).astype(np.float64)
            R = Bt @ (S @ P) @ Bs.T
            R = _right_handed(R)
            t = ct - R @ cs
            out.append((f"pca_perm{perm}_s{int(sx)},{int(sy)},{int(sz)}", make_T(R, t)))
    return out


def random_rotations(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    u1 = rng.random(n)
    u2 = rng.random(n)
    u3 = rng.random(n)
    q1 = np.sqrt(1 - u1) * np.sin(2 * np.pi * u2)
    q2 = np.sqrt(1 - u1) * np.cos(2 * np.pi * u2)
    q3 = np.sqrt(u1) * np.sin(2 * np.pi * u3)
    q4 = np.sqrt(u1) * np.cos(2 * np.pi * u3)

    R = np.zeros((n, 3, 3), dtype=np.float64)
    x, y, z, w = q1, q2, q3, q4
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def random_init_transforms(
    src_xyz: np.ndarray,
    tgt_xyz: np.ndarray,
    *,
    n: int,
    seed: int = 0,
) -> List[Tuple[str, np.ndarray]]:
    if n <= 0:
        return []

    src_xyz = np.asarray(src_xyz, dtype=np.float64)
    tgt_xyz = np.asarray(tgt_xyz, dtype=np.float64)
    cs = src_xyz.mean(axis=0)
    ct = tgt_xyz.mean(axis=0)
    Rs = random_rotations(int(n), seed=int(seed))

    out: List[Tuple[str, np.ndarray]] = []
    for i in range(Rs.shape[0]):
        R = _right_handed(Rs[i])
        t = ct - R @ cs
        out.append((f"rand_{i}", make_T(R, t)))
    return out


def eval_reg(src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, T: np.ndarray, thr: float) -> Tuple[float, float]:
    eva = o3d.pipelines.registration.evaluate_registration(src, tgt, float(thr), T)
    fit = float(getattr(eva, "fitness", np.nan))
    rmse = float(getattr(eva, "inlier_rmse", np.nan))
    return fit, rmse


def icp_refine_two_stage(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    init_T: np.ndarray,
    *,
    voxel_abs: float,
    icp_mult: float,
    p2p_iter: int = 20,
    p2l_iter: int = 50,
) -> np.ndarray:
    dist = float(icp_mult) * float(voxel_abs)

    res1 = o3d.pipelines.registration.registration_icp(
        src,
        tgt,
        max_correspondence_distance=dist,
        init=init_T,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(p2p_iter)),
    )
    T1 = np.asarray(res1.transformation, dtype=np.float64)

    try:
        res2 = o3d.pipelines.registration.registration_icp(
            src,
            tgt,
            max_correspondence_distance=dist,
            init=T1,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(p2l_iter)),
        )
        return np.asarray(res2.transformation, dtype=np.float64)
    except Exception:
        return T1


def best_icp_over_inits(
    src_pcd: o3d.geometry.PointCloud,
    tgt_pcd: o3d.geometry.PointCloud,
    init_list: List[Tuple[str, np.ndarray]],
    *,
    voxel_abs: float,
    icp_mult: float,
    thr_strict: float,
    thr_tight: float,
    p2p_iter: int = 20,
    p2l_iter: int = 50,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    def _better(info: Dict[str, Any], best: Dict[str, Any]) -> bool:
        fs = info.get("fit_strict", np.nan)
        rs = info.get("rmse_strict", np.nan)
        ft = info.get("fit_tight", np.nan)
        bfs = best.get("fit_strict", np.nan)
        brs = best.get("rmse_strict", np.nan)
        bft = best.get("fit_tight", np.nan)

        if (not np.isfinite(bfs)) and np.isfinite(fs):
            return True
        if np.isfinite(bfs) and (not np.isfinite(fs)):
            return False
        if (not np.isfinite(brs)) and np.isfinite(rs):
            return True
        if np.isfinite(brs) and (not np.isfinite(rs)):
            return False

        if fs > bfs + 1e-6:
            return True
        if abs(fs - bfs) <= 1e-6:
            if rs < brs - 1e-6:
                return True
            if abs(rs - brs) <= 1e-6:
                if ft > bft + 1e-6:
                    return True
        return False

    best_T = None
    best_info = None

    if not init_list:
        init_list = [("I", np.eye(4, dtype=np.float64))]

    for name, T0 in init_list:
        try:
            T = icp_refine_two_stage(
                src_pcd,
                tgt_pcd,
                T0,
                voxel_abs=voxel_abs,
                icp_mult=icp_mult,
                p2p_iter=p2p_iter,
                p2l_iter=p2l_iter,
            )
            fit_s, rmse_s = eval_reg(src_pcd, tgt_pcd, T, thr_strict)
            fit_t, rmse_t = eval_reg(src_pcd, tgt_pcd, T, thr_tight)

            info = {
                "init": name,
                "fit_strict": float(fit_s),
                "rmse_strict": float(rmse_s),
                "fit_tight": float(fit_t),
                "rmse_tight": float(rmse_t),
            }

            if best_T is None or _better(info, best_info):
                best_T, best_info = T, info
        except Exception:
            continue

    if best_T is None:
        best_T = np.eye(4, dtype=np.float64)
        best_info = {
            "init": "fallback_I",
            "fit_strict": np.nan,
            "rmse_strict": np.nan,
            "fit_tight": np.nan,
            "rmse_tight": np.nan,
        }

    return best_T, best_info


def _apply_transform_pts(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    R = T[:3, :3].astype(np.float32)
    t = T[:3, 3].astype(np.float32)
    return (pts @ R.T) + t


def eval_open3d_registration(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    T: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    eva = o3d.pipelines.registration.evaluate_registration(src, tgt, float(threshold), T)
    return {
        "fitness": float(getattr(eva, "fitness", np.nan)),
        "rmse": float(getattr(eva, "inlier_rmse", np.nan)),
    }


def chamfer_stats_sym(src_xyz: np.ndarray, tgt_xyz: np.ndarray) -> Dict[str, float]:
    if src_xyz.size == 0 or tgt_xyz.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan")}

    tree_t = cKDTree(tgt_xyz)
    d_st, _ = tree_t.query(src_xyz, k=1, workers=-1)
    tree_s = cKDTree(src_xyz)
    d_ts, _ = tree_s.query(tgt_xyz, k=1, workers=-1)
    d = np.concatenate([d_st, d_ts], axis=0)
    return {
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p95": float(np.quantile(d, 0.95)),
    }


def overlap_ratio(src_xyz: np.ndarray, tgt_xyz: np.ndarray, thr: float) -> float:
    if src_xyz.size == 0 or tgt_xyz.size == 0:
        return float("nan")

    tree_t = cKDTree(tgt_xyz)
    d_st, _ = tree_t.query(src_xyz, k=1, workers=-1)
    tree_s = cKDTree(src_xyz)
    d_ts, _ = tree_s.query(tgt_xyz, k=1, workers=-1)
    return float(0.5 * (np.mean(d_st <= thr) + np.mean(d_ts <= thr)))


def choose_reference_index_medoid(
    paths: List[Path],
    pts_by_path: Dict[Path, np.ndarray],
    voxel_size: float,
    backend: str,
    *,
    teaser_noise_bound: float,
    ransac_mult: float,
    ransac_max_iter: int,
    icp_mult: float,
) -> int:
    n = len(paths)
    if n <= 1:
        return 0

    pcds, feats = {}, {}
    for p in paths:
        pd, ff = _preprocess_for_registration(pts_by_path[p], voxel_size)
        pcds[p] = pd
        feats[p] = ff

    rmse_sum = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int32)

    for i, pi in enumerate(paths):
        for j, pj in enumerate(paths):
            if i == j:
                continue
            try:
                T0 = None
                if backend == "teaser":
                    T0 = _coarse_teaser(pcds[pi], pcds[pj], feats[pi], feats[pj], teaser_noise_bound)
                if T0 is None:
                    T0 = _coarse_ransac(
                        pcds[pi], pcds[pj], feats[pi], feats[pj], voxel_size, ransac_mult, ransac_max_iter
                    )

                T = icp_refine_two_stage(
                    pcds[pi],
                    pcds[pj],
                    T0,
                    voxel_abs=voxel_size,
                    icp_mult=icp_mult,
                    p2p_iter=10,
                    p2l_iter=20,
                )
                eva = o3d.pipelines.registration.evaluate_registration(pcds[pi], pcds[pj], voxel_size * 1.5, T)
                rmse_sum[i] += float(getattr(eva, "inlier_rmse", 1e3))
                cnt[i] += 1
            except Exception:
                rmse_sum[i] += 1e3
                cnt[i] += 1

    avg = rmse_sum / np.maximum(cnt, 1)
    return int(np.argmin(avg))


def align_group_to_ref(
    paths: List[Path],
    pts_centered: Dict[Path, np.ndarray],
    *,
    backend: str,
    align_voxel_abs: float,
    teaser_noise_bound_abs: float,
    ransac_mult: float,
    ransac_max_iter: int,
    icp_mult: float,
    args: argparse.Namespace,
) -> Tuple[Path, Dict[Path, np.ndarray], Dict[Path, np.ndarray], Dict[Path, Dict[str, Any]]]:
    if len(paths) == 0:
        raise ValueError("empty group")

    ref_idx = choose_reference_index_medoid(
        paths,
        pts_centered,
        align_voxel_abs,
        backend,
        teaser_noise_bound=teaser_noise_bound_abs,
        ransac_mult=ransac_mult,
        ransac_max_iter=ransac_max_iter,
        icp_mult=icp_mult,
    )
    ref_path = paths[ref_idx]

    pcds, feats = {}, {}
    for p in paths:
        pd, ff = _preprocess_for_registration(pts_centered[p], align_voxel_abs)
        pcds[p] = pd
        feats[p] = ff

    ref_pcd = pcds[ref_path]
    ref_feat = feats[ref_path]
    ref_xyz = np.asarray(ref_pcd.points, dtype=np.float32)

    thr_loose = 2.5 * align_voxel_abs
    thr_strict = 1.5 * align_voxel_abs
    thr_tight = 0.8 * align_voxel_abs

    aligned: Dict[Path, np.ndarray] = {ref_path: pts_centered[ref_path]}
    Tmap: Dict[Path, np.ndarray] = {ref_path: np.eye(4, dtype=np.float32)}
    quality: Dict[Path, Dict[str, Any]] = {}

    quality[ref_path] = {
        "label": "REF",
        "backend": backend,
        "coarse_method": "REF",
        "voxel_abs": float(align_voxel_abs),
        "thr_loose": float(thr_loose),
        "thr_strict": float(thr_strict),
        "thr_tight": float(thr_tight),
        "loose": {"fitness": 1.0, "rmse": 0.0},
        "strict": {"fitness": 1.0, "rmse": 0.0},
        "tight": {"fitness": 1.0, "rmse": 0.0},
        "chamfer_mean": 0.0,
        "chamfer_p95": 0.0,
        "overlap_sym_strict": 1.0,
    }

    for p in paths:
        if p == ref_path:
            continue

        src_pcd = pcds[p]
        src_feat = feats[p]
        src_xyz = np.asarray(src_pcd.points, dtype=np.float32)
        init_list: List[Tuple[str, np.ndarray]] = []

        T0 = None
        coarse_name = "ransac"
        if backend == "teaser":
            T0 = _coarse_teaser(src_pcd, ref_pcd, src_feat, ref_feat, teaser_noise_bound_abs)
            if T0 is not None:
                coarse_name = "teaser"
        if T0 is None:
            T0 = _coarse_ransac(src_pcd, ref_pcd, src_feat, ref_feat, align_voxel_abs, ransac_mult, ransac_max_iter)
            coarse_name = "ransac"
        if T0 is not None:
            init_list.append((coarse_name, T0))

        if bool(args.align_pca_init):
            init_list.extend(pca_init_transforms(src_xyz, ref_xyz, permute_axes=bool(args.align_pca_permute)))

        if int(args.align_rand_init_n) > 0:
            init_list.extend(
                random_init_transforms(src_xyz, ref_xyz, n=int(args.align_rand_init_n), seed=int(args.align_rand_seed))
            )

        T, best_info = best_icp_over_inits(
            src_pcd,
            ref_pcd,
            init_list,
            voxel_abs=align_voxel_abs,
            icp_mult=icp_mult,
            thr_strict=thr_strict,
            thr_tight=thr_tight,
            p2p_iter=int(args.align_icp_p2p_iter),
            p2l_iter=int(args.align_icp_p2l_iter),
        )

        q_loose = eval_open3d_registration(src_pcd, ref_pcd, T, thr_loose)
        q_strict = eval_open3d_registration(src_pcd, ref_pcd, T, thr_strict)
        q_tight = eval_open3d_registration(src_pcd, ref_pcd, T, thr_tight)

        src_xyz_T = _apply_transform_pts(src_xyz, T.astype(np.float32))
        cham = chamfer_stats_sym(src_xyz_T, ref_xyz)
        ov = overlap_ratio(src_xyz_T, ref_xyz, thr=thr_strict)

        quality[p] = {
            "label": "OK",
            "backend": backend,
            "coarse_method": str(best_info.get("init", "unknown")),
            "voxel_abs": float(align_voxel_abs),
            "thr_loose": float(thr_loose),
            "thr_strict": float(thr_strict),
            "thr_tight": float(thr_tight),
            "loose": q_loose,
            "strict": q_strict,
            "tight": q_tight,
            "chamfer_mean": float(cham["mean"]),
            "chamfer_p95": float(cham["p95"]),
            "overlap_sym_strict": float(ov),
        }

        aligned[p] = _apply_transform_pts(pts_centered[p], T.astype(np.float32))
        Tmap[p] = T.astype(np.float32)

    return ref_path, aligned, Tmap, quality


# =============================================================================
# Borderline detection + optional auto repair
# =============================================================================

def _safe_get(d: Any, *keys: str, default: float = float("nan")) -> float:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or (k not in cur):
            return default
        cur = cur[k]
    try:
        return float(cur)
    except Exception:
        return default


def _nanquantile_safe(vals: List[float], q: float) -> float:
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.quantile(a, float(q)))


def _get_qvals(q: Dict[str, Any]) -> Tuple[float, float, float, float]:
    strict = q.get("strict", {}) or {}
    strict_fit = float(strict.get("fitness", np.nan))
    strict_rmse = float(strict.get("rmse", np.nan))
    overlap = float(q.get("overlap_sym_strict", np.nan))
    ch_p95 = float(q.get("chamfer_p95", np.nan))
    return strict_fit, strict_rmse, overlap, ch_p95


def should_auto_repair(q: Dict[str, Any], *, fit_th: float = 0.90, ov_th: float = 0.90) -> Tuple[bool, List[str]]:
    strict_fit, _, overlap, _ = _get_qvals(q)
    reasons: List[str] = []
    if np.isfinite(strict_fit) and strict_fit < float(fit_th):
        reasons.append(f"strict_fit<{fit_th}")
    if np.isfinite(overlap) and overlap < float(ov_th):
        reasons.append(f"overlap<{ov_th}")
    return (len(reasons) > 0), reasons


def accept_repair(pre: Dict[str, Any], post: Dict[str, Any], voxel_abs: float) -> bool:
    pre_fit, pre_rmse, pre_ov, pre_p95 = _get_qvals(pre)
    pst_fit, pst_rmse, pst_ov, pst_p95 = _get_qvals(post)

    if np.isfinite(pre_fit) and np.isfinite(pst_fit) and pst_fit < pre_fit - 1e-3:
        return False
    if np.isfinite(pre_ov) and np.isfinite(pst_ov) and pst_ov < pre_ov - 1e-3:
        return False

    vx = float(voxel_abs) if np.isfinite(voxel_abs) else 0.0
    margin = 0.02 * vx
    improved = False

    if (not np.isfinite(pre_p95)) and np.isfinite(pst_p95):
        improved = True
    if (not np.isfinite(pre_rmse)) and np.isfinite(pst_rmse):
        improved = True
    if np.isfinite(pre_p95) and np.isfinite(pst_p95) and (pst_p95 < pre_p95 - margin):
        improved = True
    if np.isfinite(pre_rmse) and np.isfinite(pst_rmse) and (pst_rmse < pre_rmse - margin):
        improved = True

    return bool(improved)


def mark_borderline_samples(
    paths: List[Path],
    quality_map: Dict[Path, Dict[str, Any]],
    *,
    p10: float,
    p90: float,
    fit_min: float,
    overlap_min: float,
    chamferp95_ratio_max: float,
) -> Tuple[List[Path], Dict[str, float]]:
    strict_fits: List[float] = []
    overlaps: List[float] = []
    ratios: List[float] = []

    for p in paths:
        q = quality_map.get(p, {})
        if str(q.get("label", "")) == "REF":
            continue
        sf, _, ov, ch95 = _get_qvals(q)
        vx = float(q.get("voxel_abs", np.nan))
        strict_fits.append(sf)
        overlaps.append(ov)
        if np.isfinite(ch95) and np.isfinite(vx) and vx > 0:
            ratios.append(float(ch95 / vx))
        else:
            ratios.append(float("nan"))

    thr_fit_p10 = _nanquantile_safe(strict_fits, p10)
    thr_ov_p10 = _nanquantile_safe(overlaps, p10)
    thr_ratio_p90 = _nanquantile_safe(ratios, p90)

    stats = {
        "p10_fit": thr_fit_p10,
        "p10_overlap": thr_ov_p10,
        "p90_chamfer_ratio": thr_ratio_p90,
        "hard_fit_min": float(fit_min),
        "hard_overlap_min": float(overlap_min),
        "hard_chamferp95_ratio_max": float(chamferp95_ratio_max),
    }

    borderline: List[Path] = []
    for p in paths:
        q = quality_map.get(p, {})
        if str(q.get("label", "")) == "REF":
            continue

        sf, _, ov, ch95 = _get_qvals(q)
        vx = float(q.get("voxel_abs", np.nan))
        ratio = float("nan")
        if np.isfinite(ch95) and np.isfinite(vx) and vx > 0:
            ratio = float(ch95 / vx)

        reasons: List[str] = []

        if np.isfinite(sf) and np.isfinite(thr_fit_p10) and sf < thr_fit_p10:
            reasons.append(f"strict_fit<p{int(p10 * 100)}({thr_fit_p10:.4f})")
        if np.isfinite(ov) and np.isfinite(thr_ov_p10) and ov < thr_ov_p10:
            reasons.append(f"overlap<p{int(p10 * 100)}({thr_ov_p10:.4f})")
        if np.isfinite(ratio) and np.isfinite(thr_ratio_p90) and ratio > thr_ratio_p90:
            reasons.append(f"ch_ratio>p{int(p90 * 100)}({thr_ratio_p90:.4f})")

        if np.isfinite(sf) and sf < float(fit_min):
            reasons.append(f"strict_fit<{fit_min}")
        if np.isfinite(ov) and ov < float(overlap_min):
            reasons.append(f"overlap<{overlap_min}")
        if np.isfinite(ratio) and ratio > float(chamferp95_ratio_max):
            reasons.append(f"ch_p95/voxel>{chamferp95_ratio_max}")

        if reasons:
            q["borderline"] = True
            q["borderline_reasons"] = reasons
            if q.get("label") in ("OK", "REF"):
                q["label"] = "BORDERLINE"
            borderline.append(p)
        else:
            q["borderline"] = False

        quality_map[p] = q

    return borderline, stats


def select_anchors_for_repair(
    paths: List[Path],
    quality_map: Dict[Path, Dict[str, Any]],
    *,
    k: int,
) -> List[Path]:
    cand = []
    for p in paths:
        q = quality_map.get(p, {})
        if bool(q.get("borderline", False)):
            continue
        sf, _, ov, ch95 = _get_qvals(q)
        if not np.isfinite(sf):
            continue
        if not np.isfinite(ov):
            ov = -1.0
        if not np.isfinite(ch95):
            ch95 = 1e9
        cand.append((p, sf, ov, ch95))

    cand.sort(key=lambda x: (-x[1], -x[2], x[3]))
    return [c[0] for c in cand[: max(0, int(k))]]


def align_one_to_fused_target(
    src_pts_centered: np.ndarray,
    target_pts: np.ndarray,
    *,
    backend: str,
    align_voxel_abs: float,
    teaser_noise_bound_abs: float,
    ransac_mult: float,
    ransac_max_iter: int,
    icp_mult: float,
    args: argparse.Namespace,
    anchors: List[Path],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    pcd_s, f_s = _preprocess_for_registration(src_pts_centered, align_voxel_abs)
    pcd_t, f_t = _preprocess_for_registration(target_pts, align_voxel_abs)

    src_xyz = np.asarray(pcd_s.points, dtype=np.float32)
    tgt_xyz = np.asarray(pcd_t.points, dtype=np.float32)
    init_list: List[Tuple[str, np.ndarray]] = []

    T0 = None
    coarse_name = "ransac"
    if backend == "teaser":
        T0 = _coarse_teaser(pcd_s, pcd_t, f_s, f_t, teaser_noise_bound_abs)
        if T0 is not None:
            coarse_name = "teaser"
    if T0 is None:
        T0 = _coarse_ransac(pcd_s, pcd_t, f_s, f_t, align_voxel_abs, ransac_mult, ransac_max_iter)
        coarse_name = "ransac"
    if T0 is not None:
        init_list.append((coarse_name, T0))

    if bool(args.align_pca_init):
        init_list.extend(pca_init_transforms(src_xyz, tgt_xyz, permute_axes=bool(args.align_pca_permute)))

    if int(args.align_rand_init_n) > 0:
        init_list.extend(random_init_transforms(src_xyz, tgt_xyz, n=int(args.align_rand_init_n), seed=int(args.align_rand_seed)))

    thr_loose = 2.5 * align_voxel_abs
    thr_strict = 1.5 * align_voxel_abs
    thr_tight = 0.8 * align_voxel_abs

    T, best_info = best_icp_over_inits(
        pcd_s,
        pcd_t,
        init_list,
        voxel_abs=align_voxel_abs,
        icp_mult=float(icp_mult),
        thr_strict=thr_strict,
        thr_tight=thr_tight,
        p2p_iter=int(args.align_icp_p2p_iter),
        p2l_iter=int(args.align_icp_p2l_iter),
    )

    q_loose = eval_open3d_registration(pcd_s, pcd_t, T, thr_loose)
    q_strict = eval_open3d_registration(pcd_s, pcd_t, T, thr_strict)
    q_tight = eval_open3d_registration(pcd_s, pcd_t, T, thr_tight)

    src_xyz_T = _apply_transform_pts(src_xyz, T.astype(np.float32))
    cham = chamfer_stats_sym(src_xyz_T, tgt_xyz)
    ov = overlap_ratio(src_xyz_T, tgt_xyz, thr=thr_strict)

    align_quality = {
        "label": "OK_REPAIR_AUTO",
        "borderline": True,
        "backend": backend,
        "coarse_method": str(best_info.get("init", "unknown")),
        "voxel_abs": float(align_voxel_abs),
        "thr_loose": float(thr_loose),
        "thr_strict": float(thr_strict),
        "thr_tight": float(thr_tight),
        "loose": q_loose,
        "strict": q_strict,
        "tight": q_tight,
        "chamfer_mean": float(cham["mean"]),
        "chamfer_p95": float(cham["p95"]),
        "overlap_sym_strict": float(ov),
        "anchors": [a.name for a in anchors],
        "anchor_ref": "FUSED_TARGET",
    }
    return T.astype(np.float32), align_quality


def eval_to_target(
    src_pts_centered: np.ndarray,
    target_pts: np.ndarray,
    T: np.ndarray,
    *,
    align_voxel_abs: float,
) -> Dict[str, Any]:
    pcd_s, _ = _preprocess_for_registration(src_pts_centered, align_voxel_abs)
    pcd_t, _ = _preprocess_for_registration(target_pts, align_voxel_abs)

    src_xyz = np.asarray(pcd_s.points, dtype=np.float32)
    tgt_xyz = np.asarray(pcd_t.points, dtype=np.float32)

    thr_loose = 2.5 * align_voxel_abs
    thr_strict = 1.5 * align_voxel_abs
    thr_tight = 0.8 * align_voxel_abs

    q_loose = eval_open3d_registration(pcd_s, pcd_t, T, thr_loose)
    q_strict = eval_open3d_registration(pcd_s, pcd_t, T, thr_strict)
    q_tight = eval_open3d_registration(pcd_s, pcd_t, T, thr_tight)

    src_xyz_T = _apply_transform_pts(src_xyz, T.astype(np.float32))
    cham = chamfer_stats_sym(src_xyz_T, tgt_xyz)
    ov = overlap_ratio(src_xyz_T, tgt_xyz, thr=thr_strict)

    return {
        "voxel_abs": float(align_voxel_abs),
        "strict": q_strict,
        "tight": q_tight,
        "loose": q_loose,
        "chamfer_p95": float(cham["p95"]),
        "overlap_sym_strict": float(ov),
    }


# =============================================================================
# Save aligned normalized point cloud + train/test mode helpers
# =============================================================================

SUPPORTED_POINT_SUFFIXES = {".pcd", ".ply", ".txt", ".xyz", ".xyzrgb", ".csv", ".npz"}


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_point_files(split_dir: Path) -> List[Path]:
    """Find point cloud files recursively, preserving deterministic order."""
    if not split_dir.is_dir():
        return []
    return sorted([p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_POINT_SUFFIXES])


def rel_file_key(path: Path, split_dir: Path) -> str:
    return path.relative_to(split_dir).as_posix()


def npz_path_for_rel(out_root: Path, class_name: str, split: str, rel_file: str) -> Path:
    return out_root / class_name / split / Path(rel_file).with_suffix(".npz")


def ply_path_for_rel(out_root: Path, class_name: str, split: str, rel_file: str) -> Path:
    r = Path(rel_file)
    return out_root / class_name / split / r.parent / f"{r.stem}_aligned_norm.ply"


def choose_anchor_files_from_quality(
    files: List[Path],
    quality_map: Dict[Path, Dict[str, Any]],
    rel_by_path: Dict[Path, str],
    ref_path: Path,
    *,
    k: int,
) -> List[str]:
    anchors = select_anchors_for_repair(files, quality_map, k=int(k))
    if not anchors:
        anchors = [ref_path]

    # 确保 ref 至少可追溯；如果 k 允许，保留在 anchor 列表中。
    if ref_path not in anchors and len(anchors) < max(1, int(k)):
        anchors = [ref_path] + anchors

    out: List[str] = []
    seen = set()
    for p in anchors:
        key = rel_by_path[p]
        if key not in seen:
            out.append(key)
            seen.add(key)
        if len(out) >= max(1, int(k)):
            break
    return out


def save_aligned_normalized_pointcloud(
    *,
    class_name: str,
    split: str,
    rel_file: str,
    pcd_path: Path,
    pts_norm_raw: np.ndarray,
    center0: np.ndarray,
    align_T: np.ndarray,
    norm_center: np.ndarray,
    norm_scale: np.ndarray,
    align_quality: Dict[str, Any],
    out_root: Path,
    val_path: Path,
    args: argparse.Namespace,
    status: str,
    pts_aligned_centered: Optional[np.ndarray] = None,
    pts_centered: Optional[np.ndarray] = None,
) -> Path:
    """
    Save point cloud after class-wise alignment + class-wise normalization.

    - points: aligned + normalized, no hard/soft clipping.
    - points_aligned_centered: aligned but before class-level normalization.
      This is important for using TRAIN anchors as TEST registration targets later.
    - points_centered: after per-sample center-only normalization, before rigid alignment.
    """
    t0 = time.time()
    pts_norm = pts_norm_raw.astype(np.float32)
    oob = normalized_oob_stats(pts_norm)

    out_npz = npz_path_for_rel(out_root, class_name, split, rel_file)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    out_ply = ply_path_for_rel(out_root, class_name, split, rel_file)
    if bool(args.save_ply):
        out_ply.parent.mkdir(parents=True, exist_ok=True)
        write_pointcloud_ply(pts_norm, out_ply)

    meta = {
        "class_name": class_name,
        "split": split,
        "file": pcd_path.name,
        "rel_file": rel_file,
        "pcd_path": str(pcd_path.resolve()),
        "output_type": "aligned_normalized_point_cloud",
        "no_clip": True,
        "center_method": str(args.center_method),
        "center_q": float(args.center_q),
        "norm_meta": {
            "center0": center0.tolist(),
            "align_T": align_T.tolist(),
            "norm_center": norm_center.tolist(),
            "norm_scale": float(norm_scale[0]),
        },
        "oob_stats": oob,
        "align_quality": align_quality,
        "time_sec": round(time.time() - t0, 4),
    }

    arrays: Dict[str, Any] = {
        "points": pts_norm,
        "center0": center0.astype(np.float32),
        "align_T": align_T.astype(np.float32),
        "norm_center": norm_center.astype(np.float32),
        "norm_scale": norm_scale.astype(np.float32),
        "oob_coord_ratio": np.array([oob["oob_coord_ratio"]], dtype=np.float32),
        "oob_point_ratio": np.array([oob["oob_point_ratio"]], dtype=np.float32),
        "max_abs": np.array([oob["max_abs"]], dtype=np.float32),
        "meta_json": np.array(json.dumps(_jsonable(meta), ensure_ascii=False), dtype=np.str_),
    }
    if pts_aligned_centered is not None:
        arrays["points_aligned_centered"] = pts_aligned_centered.astype(np.float32)
    if pts_centered is not None:
        arrays["points_centered"] = pts_centered.astype(np.float32)

    np.savez_compressed(str(out_npz), **arrays)

    rec = {
        "class_name": class_name,
        "split": split,
        "file": pcd_path.name,
        "rel_file": rel_file,
        "status": status,
        "n_points": int(pts_norm.shape[0]),
        "out_npz": str(out_npz),
        "out_ply": str(out_ply) if bool(args.save_ply) else None,
        "oob_stats": oob,
        "align_quality": _jsonable(align_quality),
    }
    append_jsonl(val_path, rec)
    return out_npz


# =============================================================================
# Train processing
# =============================================================================

def run_one_class_train(cls_dir: Path, out_root: Path, args: argparse.Namespace, val_path: Path) -> None:
    train_dir = cls_dir / "train"
    if not train_dir.is_dir():
        return

    files = find_point_files(train_dir)
    if not files:
        return

    class_name = cls_dir.name
    print(f"\n[TRAIN][CLASS] {class_name} | train={len(files)} | align={args.align_backend}")

    rel_by_path = {p: rel_file_key(p, train_dir) for p in files}
    pts_centered: Dict[Path, np.ndarray] = {}
    center0_map: Dict[Path, np.ndarray] = {}
    raw_point_counts: Dict[Path, int] = {}
    diags: List[float] = []

    for p in files:
        pts_w = _load_points(p)
        m0 = compute_center_only_meta(pts_w, method=str(args.center_method), q=float(args.center_q))
        pts0 = apply_meta(pts_w, m0)
        pts_centered[p] = pts0.astype(np.float32)
        center0_map[p] = m0["center"].astype(np.float32)
        raw_point_counts[p] = int(pts_w.shape[0])
        diags.append(aabb_diag(pts0))

    diags_np = np.array(diags, dtype=np.float64)
    diag_ref = float(np.median(diags_np)) if np.all(np.isfinite(diags_np)) else float(np.nanmax(diags_np))
    diag_ref = max(diag_ref, 1e-6)

    align_voxel_abs = max(float(args.align_voxel_ratio) * diag_ref, 1e-6)
    teaser_noise_bound_abs = max(float(args.teaser_noise_ratio) * diag_ref, 1e-6)

    ref_path, aligned_centered, Tmap, quality_map = align_group_to_ref(
        files,
        pts_centered,
        backend=str(args.align_backend),
        align_voxel_abs=float(align_voxel_abs),
        teaser_noise_bound_abs=float(teaser_noise_bound_abs),
        ransac_mult=float(args.align_ransac_mult),
        ransac_max_iter=int(args.align_ransac_max_iter),
        icp_mult=float(args.align_icp_mult),
        args=args,
    )
    print(f"[TRAIN][ALIGN] ref={rel_by_path[ref_path]} diag_ref={diag_ref:.4f} voxel_abs={align_voxel_abs:.4f}")

    borderline_paths, bl_stats = mark_borderline_samples(
        files,
        quality_map,
        p10=float(args.borderline_p10),
        p90=float(args.borderline_p90),
        fit_min=float(args.borderline_fit_min),
        overlap_min=float(args.borderline_overlap_min),
        chamferp95_ratio_max=float(args.borderline_chamferp95_ratio),
    )

    if borderline_paths:
        print(
            f"[TRAIN][BORDERLINE] n={len(borderline_paths)} | "
            f"p{int(float(args.borderline_p10) * 100)}_fit={bl_stats['p10_fit']:.4f} "
            f"p{int(float(args.borderline_p10) * 100)}_ov={bl_stats['p10_overlap']:.4f} "
            f"p{int(float(args.borderline_p90) * 100)}_ch_ratio={bl_stats['p90_chamfer_ratio']:.4f} | "
            f"hard: fit<{bl_stats['hard_fit_min']}, ov<{bl_stats['hard_overlap_min']}, "
            f"ch95/vx>{bl_stats['hard_chamferp95_ratio_max']}"
        )

    if bool(args.auto_repair_borderline) and borderline_paths:
        anchors = select_anchors_for_repair(files, quality_map, k=int(args.borderline_anchors))
        if len(anchors) < 2:
            print(f"[TRAIN][AUTO_REPAIR] skip: not enough anchors (need>=2, got={len(anchors)})")
        else:
            merged_pts = np.concatenate([aligned_centered[a] for a in anchors], axis=0).astype(np.float32)
            merged_pcd = _pcd_from_points(merged_pts).voxel_down_sample(float(align_voxel_abs))
            target_pts = np.asarray(merged_pcd.points, dtype=np.float32)
            print(f"[TRAIN][AUTO_REPAIR] anchors={','.join([rel_by_path[a] for a in anchors])} target_pts={len(target_pts)}")

            for p in borderline_paths:
                qa0 = quality_map.get(p, {})
                fit_th_trig = max(float(args.borderline_fit_min), float(bl_stats["p10_fit"]))
                ov_th_trig = max(float(args.borderline_overlap_min), float(bl_stats["p10_overlap"]))
                do_repair, repair_reasons = should_auto_repair(qa0, fit_th=fit_th_trig, ov_th=ov_th_trig)

                if not do_repair:
                    qa0["auto_repair_skipped"] = True
                    qa0["auto_repair_skip_reasons"] = repair_reasons
                    quality_map[p] = qa0
                    continue

                pre_q = copy.deepcopy(qa0)
                try:
                    T_rep, q_rep = align_one_to_fused_target(
                        pts_centered[p],
                        target_pts,
                        backend=str(args.align_backend),
                        align_voxel_abs=float(align_voxel_abs),
                        teaser_noise_bound_abs=float(teaser_noise_bound_abs),
                        ransac_mult=float(args.align_ransac_mult),
                        ransac_max_iter=int(args.align_ransac_max_iter),
                        icp_mult=float(args.align_icp_mult),
                        args=args,
                        anchors=anchors,
                    )
                    q_rep["pre"] = {
                        "label": str(pre_q.get("label", "")),
                        "coarse_method": str(pre_q.get("coarse_method", "")),
                        "strict": pre_q.get("strict", {}),
                        "tight": pre_q.get("tight", {}),
                        "chamfer_p95": float(_safe_get(pre_q, "chamfer_p95")),
                        "overlap_sym_strict": float(_safe_get(pre_q, "overlap_sym_strict")),
                        "borderline_reasons": pre_q.get("borderline_reasons", []),
                    }
                    q_rep["auto_repair_trigger_reasons"] = repair_reasons

                    pre_on_target = eval_to_target(
                        pts_centered[p],
                        target_pts,
                        Tmap[p],
                        align_voxel_abs=float(align_voxel_abs),
                    )
                    ok = accept_repair(pre_on_target, q_rep, voxel_abs=float(align_voxel_abs))

                    if ok:
                        aligned_centered[p] = _apply_transform_pts(pts_centered[p], T_rep)
                        Tmap[p] = T_rep.astype(np.float32)
                        q_rep["repair_accepted"] = True
                        quality_map[p] = q_rep
                        print(
                            f"[TRAIN][AUTO_REPAIR][ACCEPT] {rel_by_path[p]} "
                            f"pre_fit={_safe_get(pre_q, 'strict', 'fitness'):.3f} -> fit={_safe_get(q_rep, 'strict', 'fitness'):.3f} "
                            f"pre_ov={_safe_get(pre_q, 'overlap_sym_strict'):.3f} -> ov={_safe_get(q_rep, 'overlap_sym_strict'):.3f} "
                            f"pre_ch95={_safe_get(pre_q, 'chamfer_p95'):.3f} -> ch95={_safe_get(q_rep, 'chamfer_p95'):.3f}"
                        )
                    else:
                        keep_q = copy.deepcopy(pre_q)
                        keep_q["auto_repair_attempted"] = True
                        keep_q["repair_rejected"] = True
                        keep_q["repair_reject_reason"] = "no_improvement_or_worse"
                        keep_q["auto_repair_trigger_reasons"] = repair_reasons
                        keep_q["repair_post_brief"] = {
                            "strict": q_rep.get("strict", {}),
                            "overlap_sym_strict": float(_safe_get(q_rep, "overlap_sym_strict")),
                            "chamfer_p95": float(_safe_get(q_rep, "chamfer_p95")),
                            "coarse_method": str(q_rep.get("coarse_method", "")),
                        }
                        keep_q["borderline"] = True
                        if keep_q.get("label") in ("OK", "REF"):
                            keep_q["label"] = "BORDERLINE"
                        quality_map[p] = keep_q
                        print(
                            f"[TRAIN][AUTO_REPAIR][REJECT] {rel_by_path[p]} "
                            f"pre_fit={_safe_get(pre_q, 'strict', 'fitness'):.3f} post_fit={_safe_get(q_rep, 'strict', 'fitness'):.3f} "
                            f"pre_ov={_safe_get(pre_q, 'overlap_sym_strict'):.3f} post_ov={_safe_get(q_rep, 'overlap_sym_strict'):.3f} "
                            f"pre_ch95={_safe_get(pre_q, 'chamfer_p95'):.3f} post_ch95={_safe_get(q_rep, 'chamfer_p95'):.3f}"
                        )
                except Exception as exc:
                    print(f"[TRAIN][AUTO_REPAIR][ERROR] {rel_by_path[p]}: {exc}")
                    q = quality_map.get(p, {})
                    q["auto_repair_attempted"] = True
                    q["auto_repair_error"] = str(exc)
                    q["borderline"] = True
                    if q.get("label") in ("OK", "REF"):
                        q["label"] = "BORDERLINE"
                    quality_map[p] = q

    class_meta = compute_class_meta_robust(
        list(aligned_centered.values()),
        pad=float(args.padding),
        q=float(args.robust_bbox_q),
    )
    norm_center = class_meta["center"].astype(np.float32)
    norm_scale = np.array([float(class_meta["scale"])], dtype=np.float32)

    anchor_files = choose_anchor_files_from_quality(
        files,
        quality_map,
        rel_by_path,
        ref_path,
        k=int(args.test_anchors),
    )

    class_meta_json = {
        "class_name": class_name,
        "split": "train",
        "root_class_dir": str(cls_dir.resolve()),
        "ref_file": rel_by_path[ref_path],
        "anchor_files": anchor_files,
        "n_train_files": len(files),
        "diag_ref": float(diag_ref),
        "align_voxel_abs": float(align_voxel_abs),
        "teaser_noise_bound_abs": float(teaser_noise_bound_abs),
        "center_method": str(args.center_method),
        "center_q": float(args.center_q),
        "norm_center": norm_center.tolist(),
        "norm_scale": float(norm_scale[0]),
        "padding": float(args.padding),
        "robust_bbox_q": float(args.robust_bbox_q),
        "no_clip": True,
        "borderline_stats": bl_stats,
        "files": [rel_by_path[p] for p in files],
        "raw_point_counts": {rel_by_path[p]: raw_point_counts[p] for p in files},
        "quality_by_file": {rel_by_path[p]: _jsonable(quality_map.get(p, {})) for p in files},
    }
    write_json(out_root / class_name / "class_meta_train.json", class_meta_json)

    oob_point_ratios = []
    oob_coord_ratios = []
    max_abs_vals = []

    for p in files:
        pts_norm_raw = apply_meta(aligned_centered[p], class_meta)

        oob = normalized_oob_stats(pts_norm_raw)
        oob_point_ratios.append(oob["oob_point_ratio"])
        oob_coord_ratios.append(oob["oob_coord_ratio"])
        max_abs_vals.append(oob["max_abs"])

        aq = quality_map.get(p, {})
        is_bl = bool(aq.get("borderline", False)) or (str(aq.get("label", "")) == "BORDERLINE")
        is_rep = str(aq.get("label", "")).startswith("OK_REPAIR_AUTO")

        if is_bl and is_rep:
            status = "OK_REPAIR_AUTO_BORDERLINE"
        elif is_bl:
            status = "OK_BORDERLINE"
        else:
            status = "OK"

        try:
            save_aligned_normalized_pointcloud(
                class_name=class_name,
                split="train",
                rel_file=rel_by_path[p],
                pcd_path=p,
                pts_norm_raw=pts_norm_raw,
                center0=center0_map[p],
                align_T=Tmap[p].astype(np.float32),
                norm_center=norm_center,
                norm_scale=norm_scale,
                align_quality=aq,
                out_root=out_root,
                val_path=val_path,
                args=args,
                status=status,
                pts_aligned_centered=aligned_centered[p],
                pts_centered=pts_centered[p],
            )
        except Exception as exc:
            rec = {
                "class_name": class_name,
                "split": "train",
                "file": p.name,
                "rel_file": rel_by_path[p],
                "status": "ERROR",
                "error": str(exc),
                "align_quality": _jsonable(aq),
            }
            append_jsonl(val_path, rec)
            print(f"[ERROR] {class_name}/train/{rel_by_path[p]}: {exc}")

        try:
            os.sync()
        except Exception:
            pass
        time.sleep(0.005)

    print(
        f"[TRAIN][SAVE] {class_name} | anchors={anchor_files} | "
        f"mean_oob_point={np.nanmean(oob_point_ratios):.6f} "
        f"mean_oob_coord={np.nanmean(oob_coord_ratios):.6f} max_abs={np.nanmax(max_abs_vals):.4f}"
    )


# =============================================================================
# Test processing: align each test sample to TRAIN anchors and reuse TRAIN class meta
# =============================================================================

def load_train_anchor_points(
    *,
    out_root: Path,
    class_name: str,
    class_meta: Dict[str, Any],
    anchor_files: List[str],
) -> Tuple[np.ndarray, List[str]]:
    norm_center = np.asarray(class_meta["norm_center"], dtype=np.float32)
    norm_scale = float(class_meta["norm_scale"])

    used: List[str] = []
    pts_list: List[np.ndarray] = []
    for rel in anchor_files:
        npz_path = npz_path_for_rel(out_root, class_name, "train", rel)
        if not npz_path.exists():
            print(f"[TEST][WARN] missing train anchor npz: {npz_path}")
            continue
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                if "points_aligned_centered" in data:
                    pts = data["points_aligned_centered"].astype(np.float32)
                elif "points" in data:
                    # Backward-compatible recovery from normalized points.
                    pts = (data["points"].astype(np.float32) * norm_scale + norm_center).astype(np.float32)
                else:
                    print(f"[TEST][WARN] anchor npz lacks points arrays: {npz_path}")
                    continue
            if pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] > 0:
                pts_list.append(pts)
                used.append(rel)
        except Exception as exc:
            print(f"[TEST][WARN] failed to read anchor {npz_path}: {exc}")

    if not pts_list:
        raise FileNotFoundError(f"{class_name}: no usable train anchors found")

    return np.concatenate(pts_list, axis=0).astype(np.float32), used


def run_one_class_test(cls_dir: Path, out_root: Path, args: argparse.Namespace, val_path: Path) -> None:
    test_dir = cls_dir / "test"
    if not test_dir.is_dir():
        return

    files = find_point_files(test_dir)
    if not files:
        return

    class_name = cls_dir.name
    meta_path = out_root / class_name / "class_meta_train.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"缺少 {meta_path}。请先运行 --mode train 生成 train meta 和 anchors，再运行 test。"
        )

    class_meta = read_json(meta_path)
    norm_center = np.asarray(class_meta["norm_center"], dtype=np.float32)
    norm_scale = np.array([float(class_meta["norm_scale"])], dtype=np.float32)
    align_voxel_abs = float(class_meta.get("align_voxel_abs", 0.0))
    teaser_noise_bound_abs = float(class_meta.get("teaser_noise_bound_abs", 0.0))
    if align_voxel_abs <= 0 or teaser_noise_bound_abs <= 0:
        raise ValueError(f"{meta_path} 缺少有效 align_voxel_abs / teaser_noise_bound_abs")

    center_method = str(class_meta.get("center_method", args.center_method))
    center_q = float(class_meta.get("center_q", args.center_q))

    anchor_files = list(class_meta.get("anchor_files") or [])
    if not anchor_files:
        ref_file = class_meta.get("ref_file")
        if ref_file:
            anchor_files = [str(ref_file)]
        else:
            anchor_files = list(class_meta.get("files", []))[: max(1, int(args.test_anchors))]
    anchor_files = anchor_files[: max(1, int(args.test_anchors))]

    anchor_pts, used_anchor_files = load_train_anchor_points(
        out_root=out_root,
        class_name=class_name,
        class_meta=class_meta,
        anchor_files=anchor_files,
    )

    # Fused train anchor target. Downsample using TRAIN absolute voxel size.
    target_pcd = _pcd_from_points(anchor_pts).voxel_down_sample(float(align_voxel_abs))
    target_pts = np.asarray(target_pcd.points, dtype=np.float32)
    if target_pts.shape[0] == 0:
        raise ValueError(f"{class_name}: empty fused train anchor target")

    rel_by_path = {p: rel_file_key(p, test_dir) for p in files}
    print(
        f"\n[TEST][CLASS] {class_name} | test={len(files)} | "
        f"anchors={used_anchor_files} | target_pts={len(target_pts)}"
    )

    oob_point_ratios = []
    oob_coord_ratios = []
    max_abs_vals = []

    for p in files:
        rel = rel_by_path[p]
        try:
            pts_w = _load_points(p)
            m0 = compute_center_only_meta(pts_w, method=center_method, q=center_q)
            pts_centered = apply_meta(pts_w, m0).astype(np.float32)

            T_test, aq = align_one_to_fused_target(
                pts_centered,
                target_pts,
                backend=str(args.align_backend),
                align_voxel_abs=float(align_voxel_abs),
                teaser_noise_bound_abs=float(teaser_noise_bound_abs),
                ransac_mult=float(args.align_ransac_mult),
                ransac_max_iter=int(args.align_ransac_max_iter),
                icp_mult=float(args.align_icp_mult),
                args=args,
                anchors=[Path(x) for x in used_anchor_files],
            )
            aq["label"] = "TEST_TO_TRAIN_ANCHORS"
            aq["split"] = "test"
            aq["train_anchor_files"] = used_anchor_files
            aq["train_meta"] = str(meta_path)
            aq["center_method_from_train_meta"] = center_method
            aq["center_q_from_train_meta"] = center_q

            pts_aligned_centered = _apply_transform_pts(pts_centered, T_test.astype(np.float32))
            pts_norm_raw = ((pts_aligned_centered - norm_center) / norm_scale[0]).astype(np.float32)

            oob = normalized_oob_stats(pts_norm_raw)
            oob_point_ratios.append(oob["oob_point_ratio"])
            oob_coord_ratios.append(oob["oob_coord_ratio"])
            max_abs_vals.append(oob["max_abs"])

            # 不把低 overlap 自动视为错误：test 里 anomaly 本身可能导致 overlap/Chamfer 变差。
            status = "OK_TEST"

            save_aligned_normalized_pointcloud(
                class_name=class_name,
                split="test",
                rel_file=rel,
                pcd_path=p,
                pts_norm_raw=pts_norm_raw,
                center0=m0["center"].astype(np.float32),
                align_T=T_test.astype(np.float32),
                norm_center=norm_center,
                norm_scale=norm_scale,
                align_quality=aq,
                out_root=out_root,
                val_path=val_path,
                args=args,
                status=status,
                pts_aligned_centered=pts_aligned_centered,
                pts_centered=pts_centered,
            )
        except Exception as exc:
            rec = {
                "class_name": class_name,
                "split": "test",
                "file": p.name,
                "rel_file": rel,
                "status": "ERROR",
                "error": str(exc),
            }
            append_jsonl(val_path, rec)
            print(f"[ERROR] {class_name}/test/{rel}: {exc}")

        try:
            os.sync()
        except Exception:
            pass
        time.sleep(0.005)

    if oob_point_ratios:
        print(
            f"[TEST][SAVE] {class_name} | mean_oob_point={np.nanmean(oob_point_ratios):.6f} "
            f"mean_oob_coord={np.nanmean(oob_coord_ratios):.6f} max_abs={np.nanmax(max_abs_vals):.4f}"
        )


# =============================================================================
# Main traversal + CLI
# =============================================================================

def list_class_dirs(root_dir: Path, classes_filter: Optional[List[str]]) -> List[Path]:
    classes = sorted([d for d in root_dir.iterdir() if d.is_dir() and d.name != "stats"])
    if classes_filter:
        keep = set(classes_filter)
        classes = [d for d in classes if d.name in keep]
    if not classes:
        raise FileNotFoundError(f"没有找到可处理类别目录: {root_dir}")
    return classes


def walk_train(root_dir: Path, out_root: Path, args: argparse.Namespace, val_path: Path) -> None:
    for cls_dir in list_class_dirs(root_dir, args.classes):
        run_one_class_train(cls_dir, out_root, args, val_path)


def walk_test(root_dir: Path, out_root: Path, args: argparse.Namespace, val_path: Path) -> None:
    for cls_dir in list_class_dirs(root_dir, args.classes):
        run_one_class_test(cls_dir, out_root, args, val_path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Class-wise point cloud alignment + normalization for Anomaly-ShapeNet-style datasets. No Poisson/SDF, no clipping."
    )
    ap.add_argument("--root", type=str, required=True, help="数据集 pcd 根目录，结构应为 root/<class>/train 和/或 root/<class>/test")
    ap.add_argument("--out", type=str, required=True, help="输出根目录")
    ap.add_argument("--mode", type=str, default="train", choices=["train", "test", "all"], help="train: 拟合 train meta；test: 读取 train meta 处理 test；all: 先 train 后 test")
    ap.add_argument("--classes", nargs="*", default=None, help="只处理指定类别名，例如 --classes bottle0 bag0")
    ap.add_argument("--overwrite-val", action="store_true", help="覆盖 out_root/val.jsonl")

    # Save options
    ap.add_argument("--save-ply", action="store_true", help="额外保存 *_aligned_norm.ply 用于可视化检查")

    # Per-sample center-only normalization
    ap.add_argument(
        "--center-method",
        type=str,
        default="robust_aabb",
        choices=["aabb", "robust_aabb", "centroid", "median"],
        help="每个样本先只去中心；默认 robust_aabb 对异常/离群点更稳，scale 始终为 1",
    )
    ap.add_argument("--center-q", type=float, default=0.005, help="center-method=robust_aabb 时的分位数，默认 0.005")

    # Class-level bbox normalization. Defaults are looser than SDF generation.
    ap.add_argument("--padding", type=float, default=0.08, help="class bbox padding；点云 AD 推荐 0.08")
    ap.add_argument("--robust-bbox-q", type=float, default=0.001, help="class bbox 分位数；点云 AD 推荐 0.001")

    # Alignment
    ap.add_argument("--align-backend", type=str, default="teaser", choices=["teaser", "ransac"])
    ap.add_argument("--align-voxel-ratio", type=float, default=0.02)
    ap.add_argument("--teaser-noise-ratio", type=float, default=0.02)
    ap.add_argument("--align-ransac-mult", type=float, default=1.5)
    ap.add_argument("--align-ransac-max-iter", type=int, default=300000)
    ap.add_argument("--align-icp-mult", type=float, default=1.5)

    # Robust alignment multi-init. PCA init is on by default for Anomaly-ShapeNet.
    ap.add_argument("--align-pca-init", action=argparse.BooleanOptionalAction, default=True, help="启用/关闭 PCA 多初值")
    ap.add_argument("--align-pca-permute", action="store_true", help="额外枚举 PCA 轴置换；默认关闭，只有轴乱时才开")
    ap.add_argument("--align-rand-init-n", type=int, default=8, help="随机旋转初值数量；Anomaly-ShapeNet 默认 8")
    ap.add_argument("--align-rand-seed", type=int, default=0)
    ap.add_argument("--align-icp-p2p-iter", type=int, default=20)
    ap.add_argument("--align-icp-p2l-iter", type=int, default=50)

    # Borderline / auto repair. Thresholds are looser than the SDF script defaults.
    ap.add_argument(
        "--auto-repair-borderline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train 阶段自动修复明显对齐差的样本；默认开启，阈值较松",
    )
    ap.add_argument("--borderline-anchors", type=int, default=3, help="train repair 使用的 anchor 数量")
    ap.add_argument("--test-anchors", type=int, default=3, help="写入 class_meta_train.json 并供 test 对齐使用的 train anchor 数量")
    ap.add_argument("--borderline-p10", type=float, default=0.05)
    ap.add_argument("--borderline-p90", type=float, default=0.95)
    ap.add_argument("--borderline-fit-min", type=float, default=0.90)
    ap.add_argument("--borderline-overlap-min", type=float, default=0.90)
    ap.add_argument("--borderline-chamferp95-ratio", type=float, default=1.5)

    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_root = Path(args.out).resolve()
    if not root.exists():
        raise FileNotFoundError(f"root 不存在: {root}")
    out_root.mkdir(parents=True, exist_ok=True)

    val_path = out_root / "val.jsonl"
    if val_path.exists() and bool(args.overwrite_val):
        val_path.unlink()

    config_name = "run_config.json" if args.mode in ("train", "all") else "run_config_test.json"
    write_json(
        out_root / config_name,
        {
            "script": Path(__file__).name,
            "mode": str(args.mode),
            "note": "aligned normalized point clouds only; no Poisson/SDF; no clipping; test reuses train class_meta and train anchors",
            "args": vars(args),
        },
    )

    if args.mode in ("train", "all"):
        walk_train(root, out_root, args, val_path)
    if args.mode in ("test", "all"):
        walk_test(root, out_root, args, val_path)


if __name__ == "__main__":
    main()
