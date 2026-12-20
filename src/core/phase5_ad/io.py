from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

PointLabels = Tuple[np.ndarray, Optional[np.ndarray]]


def _load_open3d():
    try:
        import open3d as o3d  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("open3d is required to read .ply/.pcd point clouds") from exc
    return o3d


def _ensure_xyz(points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"expected point array shaped (N,>=3), got {arr.shape}")
    return arr[:, :3].astype(np.float32, copy=False)


def load_point_cloud(path: Path) -> np.ndarray:
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".npy":
        return _ensure_xyz(np.load(path))
    if suf == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            for key in ("points", "P_anom", "P_clean", "P_raw"):
                if key in npz.files:
                    return _ensure_xyz(np.asarray(npz[key]))
        raise KeyError(f"no point array found in {path}")
    if suf == ".ply":
        from plyfile import PlyData

        vertex = PlyData.read(str(path))["vertex"]
        return _ensure_xyz(np.column_stack([vertex[axis] for axis in ("x", "y", "z")]))
    if suf == ".pcd":
        o3d = _load_open3d()
        pcd = o3d.io.read_point_cloud(str(path))
        return _ensure_xyz(np.asarray(pcd.points, dtype=np.float32))
    raise ValueError(f"unsupported point cloud file type: {path}")


def load_phase1_clean(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=True) as npz:
        if "P_clean" in npz.files:
            return _ensure_xyz(np.asarray(npz["P_clean"]))
        if "P_raw" in npz.files:
            return _ensure_xyz(np.asarray(npz["P_raw"]))
    raise KeyError(f"phase1 clean export missing P_clean/P_raw: {npz_path}")


def load_real3dad_gt_txt(txt_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(np.genfromtxt(Path(txt_path), delimiter=" "), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(
            f"Real3D-AD gt txt must have >=4 columns [x y z label], got {arr.shape} from {txt_path}"
        )
    points = _ensure_xyz(arr[:, :3])
    labels = np.asarray(arr[:, 3]).reshape(-1).astype(np.int64)
    if points.shape[0] != labels.shape[0]:
        raise ValueError(
            f"points/labels length mismatch in {txt_path}: {points.shape[0]} vs {labels.shape[0]}"
        )
    return points, labels


def load_real3dad_gt_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(Path(npz_path), allow_pickle=True) as npz:
        if "pcd_labels_dense" not in npz.files:
            raise KeyError(f"Real3D-AD gt npz missing 'pcd_labels_dense': {npz_path}")
        labels = np.asarray(npz["pcd_labels_dense"]).reshape(-1).astype(np.int64)
        if "pcd_points" in npz.files:
            points = _ensure_xyz(np.asarray(npz["pcd_points"]))
        elif "points" in npz.files:
            points = _ensure_xyz(np.asarray(npz["points"]))
        else:
            points = np.zeros((labels.shape[0], 3), dtype=np.float32)
        if points.shape[0] not in {0, labels.shape[0]}:
            raise ValueError(
                f"points/labels length mismatch in {npz_path}: {points.shape[0]} vs {labels.shape[0]}"
            )
        return points.astype(np.float32, copy=False), labels.astype(np.int64, copy=False)


def load_phase4_anomaly(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as npz:
        labels = None
        for key in (
            "train_labels",
            "train_anomaly_mask",
            "anomaly_mask",
            "labels",
            "label",
            "anomaly_labels",
        ):
            if key in npz.files:
                labels = np.asarray(npz[key]).reshape(-1).astype(np.int64)
                break
        if labels is None:
            raise KeyError(f"phase4 export missing labels: {npz_path}")

        for point_key in (
            "P_anom",
            "points",
            "P_label_base",
            "train_points",
            "P_raw",
            "P_clean",
            "points_anom",
            "P_anom_visible",
        ):
            if point_key in npz.files:
                points = _ensure_xyz(np.asarray(npz[point_key]))
                if points.shape[0] == labels.shape[0]:
                    break
        else:
            raise KeyError(
                f"phase4 export missing aligned anomaly points with same length as labels: {npz_path}"
            )

        meta: Dict[str, Any] = {}
        for key in ("op_type", "op_family", "class_name", "object_id", "stem"):
            if key in npz.files:
                value = np.asarray(npz[key])
                if value.size == 1:
                    meta[key] = (
                        value.reshape(-1)[0].item()
                        if hasattr(value.reshape(-1)[0], "item")
                        else value.reshape(-1)[0]
                    )
                else:
                    meta[key] = value
        return points.astype(np.float32, copy=False), labels.astype(np.int64, copy=False), meta


def load_anomaly_gt(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as npz:
        labels = None
        for label_key in ("train_labels", "train_anomaly_mask", "labels", "anomaly_mask"):
            if label_key in npz.files:
                labels = np.asarray(npz[label_key]).reshape(-1).astype(np.int64)
                break
        if labels is None:
            raise KeyError(f"anomaly_gt file must contain labels/anomaly_mask: {npz_path}")

        points = None
        point_key_used = ""
        shape_notes = []
        for point_key in ("points_anom", "P_anom", "points"):
            if point_key not in npz.files:
                continue
            candidate = _ensure_xyz(np.asarray(npz[point_key]))
            shape_notes.append(f"{point_key}={candidate.shape[0]}")
            if candidate.shape[0] == labels.shape[0]:
                points = candidate
                point_key_used = point_key
                break
        if points is None:
            if not shape_notes:
                raise KeyError(
                    f"anomaly_gt file must contain points/P_anom/points_anom: {npz_path}"
                )
            joined = ", ".join(shape_notes)
            raise ValueError(
                f"anomaly_gt file has no point array aligned with labels in {npz_path}: "
                f"labels={labels.shape[0]}, candidates: {joined}"
            )

        meta: Dict[str, Any] = {}
        for key in ("op_type", "class_name", "stem", "sample_idx", "severity", "center_mode"):
            if key in npz.files:
                value = np.asarray(npz[key])
                meta[key] = value.reshape(-1)[0] if value.size == 1 else value
        meta["point_key"] = point_key_used
        return points.astype(np.float32, copy=False), labels.astype(np.int64, copy=False), meta
