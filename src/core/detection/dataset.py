from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

from core.detection.io import (
    load_anomaly_gt,
    load_phase1_clean,
    load_phase4_anomaly,
    load_point_cloud,
    load_real3dad_gt_txt,
    load_real3dad_gt_npz,
)


@dataclass(frozen=True)
class CategorySample:
    class_name: str
    stem: str
    kind: str  # normal | synthetic
    points_path: Path
    labels_path: Optional[Path] = None
    op_type: str = "normal"
    source: str = ""
    prototype_stem: str = ""
    sample_idx: int = -1
    severity: float = float("nan")
    center_mode: str = ""
    strength_bucket: str = ""
    effective_strength_bucket: str = ""
    range_bucket: str = ""
    placement_bucket: str = ""
    pair_id: str = ""
    pair_role: str = ""
    context_family: str = ""
    official_like_type: str = ""
    source_case_name: str = ""
    context_variant: str = ""
    fps_positive_count: int = -1


@dataclass(frozen=True)
class OfficialTestSample:
    class_name: str
    stem: str
    points_path: Path
    gt_path: Optional[Path]
    aligned_points_path: Optional[Path] = None
    label_name: str = "good"
    source: str = "official_test"


_NORMAL_EXPORT = "phase1_clean_export.npz"
_SYNTH_EXPORTS = ("phase4_export.npz", "edit_export.npz", "anomaly_gt.npz")
_NORMAL_POINT_SUFFIXES = (".ply", ".pcd", ".npy")
_TOPOLOGY_SYNTH_OPS = {
    "missing",
    "chip",
    "crack",
    "gap",
    "tear",
    "split",
    "hole",
    "open_seam",
    "seam",
}
_REAL3DAD_CLASSES = (
    "airplane",
    "car",
    "candybar",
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

_INPUT_FEATURE_MODES = (
    "canonical_xyz",
    "xyz_relative",
    "canonical_xyz_geom",
    "xyz_relative_geom",
    "canonical_xyz_normalref_geom",
    "canonical_xyz_normalref_loo_geom",
)


@dataclass(frozen=True)
class Phase5SDN:
    class_name: str
    center: Tuple[float, float, float]
    radius: float
    source: str = "normal_train_bounding_sphere"
    downsample: str = "deterministic_fps_sidecar"

    def as_dict(self) -> Dict[str, object]:
        return {
            "class_name": str(self.class_name),
            "center": [float(x) for x in self.center],
            "radius": float(self.radius),
            "source": str(self.source),
            "downsample": str(self.downsample),
        }


def real3dad_classes() -> Tuple[str, ...]:
    return _REAL3DAD_CLASSES


def _infer_stem(path: Path) -> str:
    name = path.name
    if name in set(_SYNTH_EXPORTS) | {_NORMAL_EXPORT}:
        return path.parent.name
    stem = path.stem
    return stem


def _infer_class_name(path: Path) -> str:
    parent = path.parent
    if parent.parent != parent:
        return parent.parent.name
    return "unknown"


def _read_synthetic_meta(path: Path) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    try:
        sidecar = Path(path).parent / "phase5_meta.json"
        if sidecar.is_file():
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for key, value in payload.items():
                    if value is None:
                        continue
                    meta[str(key)] = str(value)
        suffix = path.suffix.lower()
        if suffix != ".npz":
            return meta
        raw_meta = {}
        # Metadata fields are stored as small scalar arrays in Phase3/4 NPZ
        # exports. Reading them directly avoids decompressing the full point
        # cloud while building the Phase5 record list.
        with np.load(path, allow_pickle=True) as npz:
            for key in (
                "stem",
                "op_type",
                "class_name",
                "sample_idx",
                "severity",
                "center_mode",
                "strength_bucket",
                "quality_effective_strength_bucket",
                "range_bucket",
                "placement_bucket",
                "pair_id",
                "pair_role",
                "context_family",
                "official_like_type",
                "source_case_name",
                "source_op_type",
                "context_variant",
                "scan_variant",
                "fps_positive_count",
                "phase5_abnormal_points",
            ):
                if key in npz.files:
                    raw_meta[key] = np.asarray(npz[key])
        for key in (
            "stem",
            "op_type",
            "class_name",
            "sample_idx",
            "severity",
            "center_mode",
            "strength_bucket",
            "quality_effective_strength_bucket",
            "range_bucket",
            "placement_bucket",
            "pair_id",
            "pair_role",
            "context_family",
            "official_like_type",
            "source_case_name",
            "source_op_type",
            "context_variant",
            "scan_variant",
            "fps_positive_count",
            "phase5_abnormal_points",
        ):
            value = raw_meta.get(key)
            if value is None:
                continue
            arr = np.asarray(value).reshape(-1)
            if arr.size == 0:
                continue
            meta.setdefault(key, str(arr[0]))
    except Exception:
        return {}
    return meta


def _is_topology_synthetic_op(op_type: str) -> bool:
    return str(op_type).strip().lower() in _TOPOLOGY_SYNTH_OPS


def _safe_int_meta(value: object, default: int = -1) -> int:
    try:
        text = str(value).strip()
        if not text:
            return int(default)
        out = float(text)
        if not np.isfinite(out):
            return int(default)
        return int(out)
    except Exception:
        return int(default)


def _is_usable_normal_path(path: Path) -> bool:
    try:
        if _is_phase5_sidecar_path(path):
            return False
        if path.suffix.lower() in _NORMAL_POINT_SUFFIXES:
            points = load_point_cloud(path)
        else:
            points = load_phase1_clean(path)
        return int(np.asarray(points).shape[0]) > 0
    except Exception:
        return False


def _is_phase5_sidecar_path(path: Path) -> bool:
    name = Path(path).name
    if not name.endswith(".npy"):
        return False
    return ".fps_" in name or ".features_" in name


def phase5_input_feature_modes() -> Tuple[str, ...]:
    return _INPUT_FEATURE_MODES


def phase5_feature_dim(feature_mode: str) -> int:
    mode = str(feature_mode).strip().lower()
    if mode == "canonical_xyz":
        return 3
    if mode == "xyz_relative":
        return 6
    if mode == "canonical_xyz_geom":
        return 9
    if mode == "xyz_relative_geom":
        return 12
    if mode in {"canonical_xyz_normalref_geom", "canonical_xyz_normalref_loo_geom"}:
        return 12
    raise ValueError(f"unsupported phase5 input_feature_mode: {feature_mode}")


def _phase5_sdn_cache_key(sdn: Optional["Phase5SDN"]) -> str:
    if sdn is None:
        return "nosdn"
    payload = json.dumps(sdn.as_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def apply_phase5_sdn(points: np.ndarray, *, sdn: Optional[Phase5SDN]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if sdn is None:
        return pts.astype(np.float32, copy=False)
    center = np.asarray(sdn.center, dtype=np.float32).reshape(1, 3)
    radius = max(float(sdn.radius), 1.0e-6)
    out = pts.astype(np.float32, copy=True)
    out[:, :3] = (out[:, :3] - center) / radius
    return out.astype(np.float32, copy=False)


def save_phase5_sdn_manifest(sdn: Phase5SDN, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sdn.as_dict(), indent=2), encoding="utf-8")
    return out


def load_phase5_sdn_manifest(path: Path | str) -> Phase5SDN:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return phase5_sdn_from_mapping(payload)


def phase5_sdn_from_mapping(payload: Mapping[str, object]) -> Phase5SDN:
    center = tuple(
        float(x) for x in np.asarray(payload["center"], dtype=np.float32).reshape(3).tolist()
    )
    radius = float(payload["radius"])
    if radius <= 0.0 or not np.isfinite(radius):
        raise ValueError(f"invalid Phase5 SDN radius: {radius}")
    return Phase5SDN(
        class_name=str(payload.get("class_name", "unknown")),
        center=center,
        radius=radius,
        source=str(payload.get("source", "normal_train_bounding_sphere")),
        downsample=str(payload.get("downsample", "deterministic_fps_sidecar")),
    )


def _local_geometry_features(points: np.ndarray, *, k: int = 16) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    n = int(pts.shape[0])
    if n <= 2 or cKDTree is None:
        normals = np.zeros((n, 3), dtype=np.float32)
        if n > 0:
            normals[:, 2] = 1.0
        return np.concatenate([normals, np.zeros((n, 3), dtype=np.float32)], axis=1)

    kk = min(max(int(k), 4), n - 1)
    tree = cKDTree(pts[:, :3])
    worker_count = int(os.environ.get("PHASE5_GEOM_WORKERS", "1") or "1")
    worker_count = -1 if worker_count <= 0 else worker_count
    try:
        dist, idx = tree.query(pts[:, :3], k=kk + 1, workers=worker_count)
    except TypeError:  # Older scipy does not support the workers argument.
        dist, idx = tree.query(pts[:, :3], k=kk + 1)
    idx = np.asarray(idx[:, 1:], dtype=np.int64)
    dist = np.asarray(dist[:, 1:], dtype=np.float32)
    nbr = pts[idx, :3]
    centered = nbr - nbr.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered, optimize=True) / float(max(kk - 1, 1))
    evals, evecs = np.linalg.eigh(cov.astype(np.float32))
    evals = np.clip(evals.astype(np.float32), 0.0, None)
    normals = evecs[:, :, 0].astype(np.float32)
    radial = pts[:, :3] - pts[:, :3].mean(axis=0, keepdims=True)
    sign = np.sum(normals * radial, axis=1, keepdims=True)
    normals = np.where(sign < 0.0, -normals, normals).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1.0e-6)

    total = evals.sum(axis=1, keepdims=True).clip(min=1.0e-12)
    curvature = (evals[:, 0:1] / total).astype(np.float32)
    spacing = dist.mean(axis=1, keepdims=True).astype(np.float32)
    spacing_med = float(np.median(spacing[np.isfinite(spacing)])) if spacing.size else 1.0
    spacing_norm = spacing / max(spacing_med, 1.0e-6)
    height_std = np.sqrt(evals[:, 0:1]).astype(np.float32) / max(spacing_med, 1.0e-6)
    return np.concatenate(
        [
            normals,
            np.clip(curvature, 0.0, 1.0),
            np.clip(spacing_norm, 0.0, 10.0),
            np.clip(height_std, 0.0, 10.0),
        ],
        axis=1,
    ).astype(np.float32, copy=False)


def _prepare_sample_features(
    points: np.ndarray, *, feature_mode: str = "canonical_xyz"
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=np.float32)
    mode = str(feature_mode).strip().lower()
    if mode in {"canonical_xyz_normalref_geom", "canonical_xyz_normalref_loo_geom"}:
        raise ValueError(
            f"{mode} requires a precomputed feature sidecar "
            "built from an explicit train-normal reference; runtime fallback would "
            "silently change the feature contract"
        )
    if mode in {"canonical_xyz", "canonical_xyz_geom"}:
        base = pts.astype(np.float32, copy=False)
    elif mode in {"xyz_relative", "xyz_relative_geom"}:
        point_mean = pts.mean(axis=0, keepdims=True)
        rel = pts - point_mean
        point_scale = float(np.linalg.norm(rel, axis=1).max())
        point_scale = max(point_scale, 1.0e-6)
        rel = rel / point_scale
        base = np.concatenate([pts, rel], axis=1).astype(np.float32)
    else:
        raise ValueError(f"unsupported phase5 input_feature_mode: {feature_mode}")
    if mode.endswith("_geom"):
        feats = np.concatenate([base, _local_geometry_features(pts)], axis=1).astype(np.float32)
    else:
        feats = base.astype(np.float32, copy=False)
    return pts.astype(np.float32, copy=False), feats


def _strip_all_suffixes(path: Path) -> str:
    name = path.name
    suffix = "".join(path.suffixes)
    if suffix:
        return name[: -len(suffix)]
    return name


def phase5_fps_sidecar_path(anchor_path: Path, *, num_points: int) -> Path:
    anchor = Path(anchor_path)
    base = _strip_all_suffixes(anchor)
    return anchor.with_name(f"{base}.fps_{int(num_points)}.npy")


def phase5_feature_sidecar_path(
    anchor_path: Path,
    *,
    num_points: int,
    feature_mode: str,
    sdn: Optional[Phase5SDN] = None,
) -> Path:
    anchor = Path(anchor_path)
    base = _strip_all_suffixes(anchor)
    mode = str(feature_mode).strip().lower()
    sdn_key = _phase5_sdn_cache_key(sdn)
    return anchor.with_name(f"{base}.features_{mode}_fps_{int(num_points)}_sdn_{sdn_key}.npy")


def load_phase5_feature_sidecar(
    *,
    anchor_path: Path,
    num_points: int,
    feature_mode: str,
    sdn: Optional[Phase5SDN],
) -> Optional[np.ndarray]:
    sidecar = phase5_feature_sidecar_path(
        anchor_path,
        num_points=num_points,
        feature_mode=feature_mode,
        sdn=sdn,
    )
    if not sidecar.exists():
        return None
    try:
        feats = np.asarray(np.load(sidecar), dtype=np.float32)
    except Exception:
        # Feature sidecars are a cache. A partial/corrupt write should not
        # break eval; fall back to computing features from the sampled points.
        return None
    expected_dim = phase5_feature_dim(feature_mode)
    if feats.shape != (int(num_points), expected_dim):
        raise ValueError(
            f"feature sidecar shape mismatch for {sidecar}: "
            f"expected {(int(num_points), expected_dim)} got {feats.shape}"
        )
    return feats.astype(np.float32, copy=False)


def save_phase5_feature_sidecar(
    *,
    anchor_path: Path,
    features: np.ndarray,
    num_points: int,
    feature_mode: str,
    sdn: Optional[Phase5SDN],
    overwrite: bool = False,
) -> Path:
    sidecar = phase5_feature_sidecar_path(
        anchor_path,
        num_points=num_points,
        feature_mode=feature_mode,
        sdn=sdn,
    )
    if sidecar.exists() and not bool(overwrite):
        return sidecar
    feats = np.asarray(features, dtype=np.float32)
    expected_dim = phase5_feature_dim(feature_mode)
    if feats.shape != (int(num_points), expected_dim):
        raise ValueError(
            f"cannot save feature sidecar with shape {feats.shape}; "
            f"expected {(int(num_points), expected_dim)}"
        )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    np.save(sidecar, feats.astype(np.float32, copy=False))
    return sidecar


def deterministic_fps_indices(points: np.ndarray, *, num_points: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"expected points shaped (N,>=3), got {pts.shape}")
    pts = pts[:, :3].astype(np.float32, copy=False)
    target = int(num_points)
    if target <= 0:
        raise ValueError(f"num_points must be positive, got {num_points}")
    n = int(pts.shape[0])
    if n <= 0:
        raise ValueError("cannot run deterministic FPS on an empty point set")

    centroid = pts.mean(axis=0, keepdims=True)
    dist_to_centroid = np.sum((pts - centroid) ** 2, axis=1, dtype=np.float32)
    farthest = int(np.argmax(dist_to_centroid))

    if n > target:
        try:
            from torch_geometric.nn import fps as pyg_fps  # type: ignore
        except Exception:
            pyg_fps = None
        if pyg_fps is not None:
            perm = np.arange(n, dtype=np.int64)
            if farthest != 0:
                perm[0], perm[farthest] = perm[farthest], perm[0]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pos = torch.from_numpy(pts[perm]).to(device=device, dtype=torch.float32)
            batch = torch.zeros((n,), dtype=torch.long, device=device)
            want = int(target)
            ratio = min(1.0, float(want) / float(n))
            with torch.no_grad():
                try:
                    idx_perm = pyg_fps(pos, batch, ratio=ratio, random_start=False)
                    fps_backend = pyg_fps
                except ImportError:
                    try:
                        from torch_cluster import fps as cluster_fps  # type: ignore
                    except Exception:
                        idx_perm = None
                        fps_backend = None
                    else:
                        fps_backend = cluster_fps
                        idx_perm = fps_backend(pos, batch, ratio=ratio, random_start=False)
                if idx_perm is None:
                    fps_backend = None
                probe_ratio = ratio
                while (
                    fps_backend is not None and int(idx_perm.numel()) < want and probe_ratio < 1.0
                ):
                    probe_ratio = min(1.0, probe_ratio * 1.15 + (1.0 / float(n)))
                    idx_perm = fps_backend(pos, batch, ratio=probe_ratio, random_start=False)
            if idx_perm is not None:
                idx_perm_np = idx_perm.detach().cpu().numpy().reshape(-1).astype(np.int64)
                if idx_perm_np.size >= want:
                    return perm[idx_perm_np[:want]].astype(np.int64, copy=False)

    # Only compute the requested prefix; this is the identical greedy FPS
    # sequence, without visiting every remaining point when n >> target.
    steps = min(n, target)
    order = np.empty(steps, dtype=np.int64)
    available = np.ones(n, dtype=bool)
    min_dist2 = np.full(n, np.inf, dtype=np.float32)

    for i in range(steps):
        order[i] = farthest
        available[farthest] = False
        pivot = pts[farthest]
        dist2 = np.sum((pts - pivot) ** 2, axis=1, dtype=np.float32)
        min_dist2 = np.minimum(min_dist2, dist2)
        if i + 1 >= steps:
            break
        masked = np.where(available, min_dist2, -1.0)
        farthest = int(np.argmax(masked))

    if n >= target:
        return order[:target].astype(np.int64, copy=False)
    reps = int(np.ceil(float(target) / float(n)))
    tiled = np.tile(order, reps)[:target]
    return tiled.astype(np.int64, copy=False)


def save_phase5_fps_sidecar(
    *,
    anchor_path: Path,
    points: np.ndarray,
    num_points: int,
    overwrite: bool = False,
) -> Path:
    sidecar = phase5_fps_sidecar_path(anchor_path, num_points=num_points)
    if sidecar.exists() and not bool(overwrite):
        return sidecar
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    idx = deterministic_fps_indices(points, num_points=num_points)
    np.save(sidecar, idx.astype(np.int64, copy=False))
    return sidecar


def load_phase5_fps_sidecar(
    *,
    anchor_path: Path,
    num_points: int,
    expected_num_points: int,
) -> np.ndarray:
    sidecar = phase5_fps_sidecar_path(anchor_path, num_points=num_points)
    if not sidecar.exists():
        raise FileNotFoundError(
            f"missing Phase5 FPS sidecar: {sidecar}. "
            f"Precompute deterministic FPS indices before training/eval."
        )
    idx = np.asarray(np.load(sidecar), dtype=np.int64).reshape(-1)
    if int(idx.shape[0]) != int(num_points):
        raise ValueError(
            f"fps sidecar length mismatch for {sidecar}: "
            f"expected {int(num_points)} got {int(idx.shape[0])}"
        )
    n = int(expected_num_points)
    if n <= 0:
        raise ValueError(f"expected_num_points must be positive, got {expected_num_points}")
    if np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(
            f"fps sidecar index out of range for {sidecar}: "
            f"points={n}, min={int(idx.min())}, max={int(idx.max())}"
        )
    return idx.astype(np.int64, copy=False)


def _stable_ratio(text: str) -> float:
    digest = hashlib.sha1(str(text).encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return float(value) / float(2**64 - 1)


def _record_kind_hist(records: Sequence[CategorySample]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for rec in records:
        hist[rec.kind] = hist.get(rec.kind, 0) + 1
    return hist


def _record_proto_hist(records: Sequence[CategorySample]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for rec in records:
        key = str(rec.prototype_stem or rec.stem)
        hist[key] = hist.get(key, 0) + 1
    return hist


def _record_op_hist(records: Sequence[CategorySample]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for rec in records:
        hist[rec.op_type] = hist.get(rec.op_type, 0) + 1
    return hist


def build_phase5_sdn_from_records(
    records: Sequence[CategorySample], *, class_name: str
) -> Phase5SDN:
    chunks: List[np.ndarray] = []
    seen: set[str] = set()
    for rec in records:
        if rec.kind != "normal":
            continue
        key = str(Path(rec.points_path).resolve())
        if key in seen:
            continue
        seen.add(key)
        points, _ = load_category_sample_points_and_labels(rec)
        if points.size:
            chunks.append(np.asarray(points[:, :3], dtype=np.float32))
    if not chunks:
        raise ValueError(f"cannot build Phase5 SDN: no normal records for class={class_name}")
    pts = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    center = ((lo + hi) * 0.5).astype(np.float32)
    radius = float(np.linalg.norm(pts - center.reshape(1, 3), axis=1).max())
    radius = max(radius, 1.0e-6)
    return Phase5SDN(
        class_name=str(class_name),
        center=tuple(float(x) for x in center.tolist()),
        radius=radius,
    )


def load_category_sample_points_and_labels(
    rec: CategorySample,
    *,
    keep_topology_label_two: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if rec.kind == "normal":
        if rec.points_path.suffix.lower() in _NORMAL_POINT_SUFFIXES:
            points = load_point_cloud(rec.points_path)
        else:
            points = load_phase1_clean(rec.points_path)
        labels = np.zeros((points.shape[0],), dtype=np.int64)
    else:
        if rec.points_path.name in {"phase4_export.npz", "edit_export.npz"}:
            points, labels, _ = load_phase4_anomaly(rec.points_path)
        else:
            points, labels, _ = load_anomaly_gt(rec.points_path)
    if not bool(keep_topology_label_two):
        labels = (labels != 0).astype(np.int64)
    return points.astype(np.float32, copy=False), labels.astype(np.int64, copy=False)


def _load_phase5_ignore_mask(path: Path, *, expected_len: int) -> np.ndarray:
    out = np.zeros((int(expected_len),), dtype=np.bool_)
    sidecar_candidates = (
        Path(str(path) + ".ignore_mask.npy"),
        Path(path).with_name(f"{Path(path).stem}.ignore_mask.npy"),
        Path(path).parent / "phase5_ignore_mask.npy",
    )
    for sidecar in sidecar_candidates:
        if not sidecar.exists():
            continue
        arr = np.asarray(np.load(sidecar)).reshape(-1)
        if int(arr.shape[0]) != int(expected_len):
            raise ValueError(
                f"ignore mask length mismatch in {sidecar}: "
                f"{int(arr.shape[0])} != {int(expected_len)}"
            )
        return (arr != 0).astype(np.bool_, copy=False)
    if Path(path).suffix.lower() != ".npz":
        return out
    try:
        with np.load(path, allow_pickle=True) as npz:
            for key in ("ignore_mask", "train_ignore_mask", "loss_ignore_mask"):
                if key not in npz.files:
                    continue
                arr = np.asarray(npz[key]).reshape(-1)
                if int(arr.shape[0]) != int(expected_len):
                    raise ValueError(
                        f"ignore mask length mismatch in {path}: "
                        f"{int(arr.shape[0])} != {int(expected_len)}"
                    )
                return (arr != 0).astype(np.bool_, copy=False)
    except KeyError:
        return out
    return out


def _load_phase5_aux_mask(path: Path, *, expected_len: int, keys: Sequence[str]) -> np.ndarray:
    out = np.zeros((int(expected_len),), dtype=np.bool_)
    if Path(path).suffix.lower() != ".npz":
        return out
    try:
        with np.load(path, allow_pickle=True) as npz:
            for key in keys:
                if key not in npz.files:
                    continue
                arr = np.asarray(npz[key]).reshape(-1)
                if int(arr.shape[0]) != int(expected_len):
                    raise ValueError(
                        f"{key} mask length mismatch in {path}: "
                        f"{int(arr.shape[0])} != {int(expected_len)}"
                    )
                out |= arr != 0
    except KeyError:
        return out
    return out.astype(np.bool_, copy=False)


def _load_phase5_residual_teacher(
    path: Path,
    *,
    labels: np.ndarray,
    sdn: Optional[Phase5SDN],
) -> np.ndarray:
    expected_len = int(np.asarray(labels).reshape(-1).shape[0])
    out = np.zeros((expected_len,), dtype=np.float32)
    if expected_len <= 0 or Path(path).suffix.lower() != ".npz":
        return out
    try:
        with np.load(path, allow_pickle=True) as npz:
            for key in (
                "semantic_teacher_score",
                "residual_teacher_score",
                "residual_teacher",
                "teacher_residual_score",
                "teacher_scores",
                "lcr_teacher_score",
                "rim_teacher_score",
                "skeleton_teacher_score",
                "density_teacher_score",
                "repair_magnitude_teacher",
            ):
                if key not in npz.files:
                    continue
                arr = np.asarray(npz[key], dtype=np.float32).reshape(-1)
                if int(arr.shape[0]) != expected_len:
                    raise ValueError(
                        f"{key} length mismatch in {path}: {int(arr.shape[0])} != {expected_len}"
                    )
                out = arr.astype(np.float32, copy=False)
                break
            else:
                points = None
                for point_key in ("P_anom", "points", "train_points", "points_anom"):
                    if point_key in npz.files:
                        candidate = np.asarray(npz[point_key], dtype=np.float32)
                        if (
                            candidate.ndim == 2
                            and candidate.shape[0] == expected_len
                            and candidate.shape[1] >= 3
                        ):
                            points = candidate[:, :3]
                            break
                if points is None or "P_clean" not in npz.files:
                    return out
                clean = np.asarray(npz["P_clean"], dtype=np.float32)
                if clean.ndim != 2 or clean.shape[1] < 3 or int(clean.shape[0]) <= 0:
                    return out
                clean = clean[:, :3]
                if "source_index" in npz.files:
                    src = np.asarray(npz["source_index"]).reshape(-1).astype(np.int64, copy=False)
                    if int(src.shape[0]) != expected_len:
                        raise ValueError(
                            f"source_index length mismatch in {path}: "
                            f"{int(src.shape[0])} != {expected_len}"
                        )
                    valid = (src >= 0) & (src < int(clean.shape[0]))
                    if np.any(valid):
                        delta = points[valid] - clean[src[valid]]
                        out[valid] = np.linalg.norm(delta, axis=1).astype(np.float32)
                elif int(clean.shape[0]) == expected_len:
                    out = np.linalg.norm(points - clean, axis=1).astype(np.float32)
    except Exception:
        return np.zeros((expected_len,), dtype=np.float32)

    out = np.asarray(out, dtype=np.float32).reshape(-1)
    out = np.where(np.isfinite(out), out, 0.0).astype(np.float32, copy=False)
    out = np.maximum(out, 0.0)
    radius = float(sdn.radius) if sdn is not None else 1.0
    radius = max(radius, 1.0e-6)
    out = out / radius
    labels_arr = np.asarray(labels).reshape(-1)
    pos_values = out[(labels_arr > 0) & np.isfinite(out) & (out > 0.0)]
    if int(pos_values.shape[0]) <= 0:
        return np.zeros_like(out, dtype=np.float32)
    denom = float(np.quantile(pos_values.astype(np.float64), 0.90))
    if not np.isfinite(denom) or denom <= 1.0e-8:
        denom = float(np.max(pos_values))
    if not np.isfinite(denom) or denom <= 1.0e-8:
        return np.zeros_like(out, dtype=np.float32)
    return np.clip(out / denom, 0.0, 1.0).astype(np.float32, copy=False)


def _npz_scalar_text(npz: Mapping[str, np.ndarray], key: str, default: str = "") -> str:
    if key not in npz:
        return default
    arr = np.asarray(npz[key]).reshape(-1)
    if int(arr.size) <= 0:
        return default
    return str(arr[0])


def _finalize_phase5_correction_target(
    target: np.ndarray,
    *,
    labels: np.ndarray,
    sdn: Optional[Phase5SDN],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    radius = float(sdn.radius) if sdn is not None else 1.0
    radius = max(radius, 1.0e-6)
    target = (np.asarray(target, dtype=np.float32) / radius).astype(np.float32, copy=False)
    target = np.where(np.isfinite(target), target, 0.0).astype(np.float32, copy=False)
    labels_arr = np.asarray(labels).reshape(-1)
    mask = (labels_arr > 0) & (np.linalg.norm(target, axis=1) > 1.0e-8)
    weight = mask.astype(np.float32, copy=False)
    return target, mask.astype(np.bool_, copy=False), weight, False


def _load_phase5_correction_target(
    path: Path,
    *,
    labels: np.ndarray,
    sdn: Optional[Phase5SDN],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    expected_len = int(np.asarray(labels).reshape(-1).shape[0])
    target = np.zeros((expected_len, 3), dtype=np.float32)
    mask = np.zeros((expected_len,), dtype=np.bool_)
    weight = np.zeros((expected_len,), dtype=np.float32)
    if expected_len <= 0 or Path(path).suffix.lower() != ".npz":
        return target, mask, weight, False
    sidecar = Path(path).parent / "po3ad_offset_target.npz"
    try:
        if sidecar.exists():
            with np.load(sidecar, allow_pickle=True) as side:
                encoding = _npz_scalar_text(side, "target_encoding", "dense").strip().lower()
                if encoding == "sparse_indices":
                    indices = (
                        np.asarray(side["repair_indices"]).reshape(-1).astype(np.int64, copy=False)
                    )
                    vectors = np.asarray(side["repair_vectors"], dtype=np.float32)
                    if vectors.shape != (int(indices.shape[0]), 3):
                        raise ValueError(
                            f"repair_vectors shape mismatch in {sidecar}: "
                            f"{vectors.shape} != {(int(indices.shape[0]), 3)}"
                        )
                    valid = (indices >= 0) & (indices < expected_len)
                    if not np.all(valid):
                        raise ValueError(f"{sidecar} contains out-of-range repair_indices")
                    target[indices] = vectors.astype(np.float32, copy=False)
                else:
                    for repair_key in (
                        "repair_vector",
                        "repair_target",
                        "correction_target",
                        "repair_vectors",
                    ):
                        if repair_key not in side.files:
                            continue
                        arr = np.asarray(side[repair_key], dtype=np.float32)
                        if arr.shape != (expected_len, 3):
                            raise ValueError(
                                f"{repair_key} shape mismatch in {sidecar}: "
                                f"{arr.shape} != {(expected_len, 3)}"
                            )
                        target = arr.astype(np.float32, copy=False)
                        break
                    else:
                        raise KeyError(f"{sidecar} missing dense repair target array")
            return _finalize_phase5_correction_target(target, labels=labels, sdn=sdn)

        with np.load(path, allow_pickle=True) as npz:
            for repair_key in ("repair_vector", "repair_target", "correction_target"):
                if repair_key not in npz.files:
                    continue
                arr = np.asarray(npz[repair_key], dtype=np.float32)
                if arr.shape != (expected_len, 3):
                    raise ValueError(
                        f"{repair_key} shape mismatch in {path}: {arr.shape} != {(expected_len, 3)}"
                    )
                target = arr.astype(np.float32, copy=False)
                if "repair_target_mask" in npz.files:
                    mask_arr = np.asarray(npz["repair_target_mask"]).reshape(-1)
                    if int(mask_arr.shape[0]) != expected_len:
                        raise ValueError(
                            f"repair_target_mask length mismatch in {path}: "
                            f"{int(mask_arr.shape[0])} != {expected_len}"
                        )
                    mask = mask_arr != 0
                else:
                    mask = np.linalg.norm(target, axis=1) > 1.0e-8
                labels_arr = np.asarray(labels).reshape(-1)
                mask = mask & ((labels_arr > 0) | (np.linalg.norm(target, axis=1) > 1.0e-8))
                has_weight = "repair_target_weight" in npz.files
                if has_weight:
                    weight_arr = np.asarray(npz["repair_target_weight"], dtype=np.float32).reshape(
                        -1
                    )
                    if int(weight_arr.shape[0]) != expected_len:
                        raise ValueError(
                            f"repair_target_weight length mismatch in {path}: "
                            f"{int(weight_arr.shape[0])} != {expected_len}"
                        )
                    weight = np.clip(
                        np.where(np.isfinite(weight_arr), weight_arr, 0.0), 0.0, 1.0
                    ).astype(np.float32, copy=False)
                else:
                    weight = mask.astype(np.float32, copy=False)
                weight = np.where(mask, weight, 0.0).astype(np.float32, copy=False)
                return (
                    target.astype(np.float32, copy=False),
                    mask.astype(np.bool_, copy=False),
                    weight,
                    bool(has_weight),
                )
            points = None
            for point_key in ("P_anom", "points", "train_points", "points_anom"):
                if point_key not in npz.files:
                    continue
                candidate = np.asarray(npz[point_key], dtype=np.float32)
                if (
                    candidate.ndim == 2
                    and candidate.shape[0] == expected_len
                    and candidate.shape[1] >= 3
                ):
                    points = candidate[:, :3]
                    break
            if points is None or "P_clean" not in npz.files:
                return target, mask, weight, False
            clean = np.asarray(npz["P_clean"], dtype=np.float32)
            if clean.ndim != 2 or clean.shape[1] < 3 or int(clean.shape[0]) <= 0:
                return target, mask, weight, False
            clean = clean[:, :3]
            if "source_index" in npz.files:
                src = np.asarray(npz["source_index"]).reshape(-1).astype(np.int64, copy=False)
                if int(src.shape[0]) != expected_len:
                    raise ValueError(
                        f"source_index length mismatch in {path}: "
                        f"{int(src.shape[0])} != {expected_len}"
                    )
                valid = (src >= 0) & (src < int(clean.shape[0]))
                if np.any(valid):
                    target[valid] = clean[src[valid]] - points[valid]
            elif int(clean.shape[0]) == expected_len:
                target = clean - points
            else:
                return target, mask, weight, False
    except Exception as exc:
        if sidecar.exists():
            raise ValueError(f"failed to load correction sidecar {sidecar}") from exc
        return (
            np.zeros((expected_len, 3), dtype=np.float32),
            np.zeros((expected_len,), dtype=np.bool_),
            np.zeros((expected_len,), dtype=np.float32),
            False,
        )

    return _finalize_phase5_correction_target(target, labels=labels, sdn=sdn)


def load_category_sample_points_labels_valid_mask(
    rec: CategorySample,
    *,
    keep_topology_label_two: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    points, labels = load_category_sample_points_and_labels(
        rec,
        keep_topology_label_two=keep_topology_label_two,
    )
    ignore = _load_phase5_ignore_mask(rec.points_path, expected_len=int(labels.shape[0]))
    # The ignore halo is only meant to remove ambiguous non-core supervision.
    # If an export accidentally overlaps ignore/core, keep the positive core valid.
    valid_mask = ~(ignore & (labels <= 0))
    return (
        points.astype(np.float32, copy=False),
        labels.astype(np.int64, copy=False),
        valid_mask.astype(np.bool_, copy=False),
    )


def category_sample_fps_anchor_path(rec: CategorySample) -> Path:
    return Path(rec.points_path)


def load_official_sample_points_and_labels(
    rec: OfficialTestSample,
    *,
    keep_topology_label_two: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if rec.gt_path is not None:
        if rec.gt_path.suffix.lower() == ".txt":
            _, labels = load_real3dad_gt_txt(rec.gt_path)
        else:
            _, labels = load_real3dad_gt_npz(rec.gt_path)
        points = load_point_cloud(rec.aligned_points_path or rec.points_path)
        if points.shape[0] != labels.shape[0]:
            raise ValueError(
                f"official test point count mismatch for {rec.points_path}: "
                f"{points.shape[0]} vs dense labels {labels.shape[0]} from {rec.gt_path}"
            )
    else:
        points = load_point_cloud(rec.aligned_points_path or rec.points_path)
        labels = np.zeros((points.shape[0],), dtype=np.int64)
    if not bool(keep_topology_label_two):
        labels = (labels != 0).astype(np.int64)
    return points.astype(np.float32, copy=False), labels.astype(np.int64, copy=False)


def official_sample_fps_anchor_path(rec: OfficialTestSample) -> Path:
    return Path(rec.aligned_points_path or rec.points_path)


def _rotation_matrix(axis: str, angle_rad: float, rng: np.random.Generator) -> np.ndarray:
    axis = str(axis).strip().lower()
    if axis in {"none", "off", "disabled"}:
        return np.eye(3, dtype=np.float32)
    if axis == "z":
        vec = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    elif axis == "y":
        vec = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    elif axis == "x":
        vec = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    elif axis == "xyz":
        vec = rng.normal(size=(3,)).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1.0e-6)
    else:
        raise ValueError(f"unsupported rotation_axis: {axis}")
    x, y, z = [float(v) for v in vec.tolist()]
    c = float(math.cos(angle_rad))
    s = float(math.sin(angle_rad))
    t = 1.0 - c
    return np.asarray(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float32,
    )


def _apply_random_rotation(
    points: np.ndarray,
    *,
    rng: np.random.Generator,
    max_deg: float,
    axis: str,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).copy()
    max_rad = math.radians(max(float(max_deg), 0.0))
    if max_rad <= 0.0:
        return pts
    angle = float(rng.uniform(-max_rad, max_rad))
    rot = _rotation_matrix(axis, angle, rng)
    pts[:, :3] = pts[:, :3] @ rot.T
    return pts.astype(np.float32, copy=False)


def _split_meta_payload(
    *,
    split_mode: str,
    train: Sequence[CategorySample],
    val: Sequence[CategorySample],
    holdout_prototype_stem: str = "",
) -> Dict[str, object]:
    return {
        "split_mode": str(split_mode),
        "holdout_prototype_stem": str(holdout_prototype_stem),
        "train_kind_hist": _record_kind_hist(train),
        "val_kind_hist": _record_kind_hist(val),
        "train_prototype_hist": _record_proto_hist(train),
        "val_prototype_hist": _record_proto_hist(val),
        "train_op_hist": _record_op_hist(train),
        "val_op_hist": _record_op_hist(val),
    }


class MixedKindBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        records: Sequence[CategorySample],
        *,
        batch_size: int,
        normal_ratio: float = 0.25,
        min_normal: int = 1,
        drop_last: bool = False,
        seed: int = 1337,
    ) -> None:
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0
        self.normal_indices = [idx for idx, rec in enumerate(records) if rec.kind == "normal"]
        self.synthetic_indices = [idx for idx, rec in enumerate(records) if rec.kind != "normal"]
        self.synthetic_by_op: Dict[str, List[int]] = {}
        for idx in self.synthetic_indices:
            self.synthetic_by_op.setdefault(str(records[idx].op_type), []).append(idx)
        if self.batch_size < 2:
            raise ValueError("mixed batch requires batch_size >= 2")
        if not self.normal_indices or not self.synthetic_indices:
            raise ValueError("mixed batch requires both normal and synthetic records")
        resolved = int(round(float(self.batch_size) * float(normal_ratio)))
        resolved = max(int(min_normal), resolved)
        resolved = min(max(resolved, 1), self.batch_size - 1)
        self.normal_per_batch = int(resolved)
        self.synthetic_per_batch = int(self.batch_size - self.normal_per_batch)
        normal_batches = int(np.ceil(len(self.normal_indices) / max(self.normal_per_batch, 1)))
        synth_batches = int(np.ceil(len(self.synthetic_indices) / max(self.synthetic_per_batch, 1)))
        self.num_batches = max(normal_batches, synth_batches, 1)

    def __len__(self) -> int:
        return int(self.num_batches)

    @staticmethod
    def _take_cycle(
        pool: List[int], ptr: int, count: int, rng: random.Random
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        if not pool:
            return out, ptr
        while len(out) < count:
            if ptr >= len(pool):
                rng.shuffle(pool)
                ptr = 0
            take = min(count - len(out), len(pool) - ptr)
            out.extend(pool[ptr : ptr + take])
            ptr += take
        return out, ptr

    @classmethod
    def _take_cycle_unique(
        cls,
        pool: List[int],
        ptr: int,
        count: int,
        rng: random.Random,
        banned: set[int],
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        if not pool or count <= 0:
            return out, ptr
        attempts = 0
        max_attempts = max(len(pool) * 2, count)
        while len(out) < count and attempts < max_attempts:
            taken, ptr = cls._take_cycle(pool, ptr, 1, rng)
            attempts += 1
            if not taken:
                break
            idx = int(taken[0])
            if idx in banned:
                continue
            out.append(idx)
            banned.add(idx)
        return out, ptr

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        normals = list(self.normal_indices)
        synthetics = list(self.synthetic_indices)
        synth_by_op = {op: list(indices) for op, indices in self.synthetic_by_op.items() if indices}
        rng.shuffle(normals)
        rng.shuffle(synthetics)
        for indices in synth_by_op.values():
            rng.shuffle(indices)
        n_ptr = 0
        s_ptr = 0
        op_ptr = {op: 0 for op in synth_by_op}
        op_cycle = sorted(synth_by_op.keys())
        rng.shuffle(op_cycle)
        op_cursor = 0
        for _ in range(self.num_batches):
            batch_n, n_ptr = self._take_cycle(normals, n_ptr, self.normal_per_batch, rng)
            batch_s: List[int] = []
            if synth_by_op and self.synthetic_per_batch > 0:
                while len(batch_s) < self.synthetic_per_batch:
                    op = op_cycle[op_cursor % len(op_cycle)]
                    op_cursor += 1
                    pool = synth_by_op[op]
                    taken, new_ptr = self._take_cycle(pool, op_ptr[op], 1, rng)
                    op_ptr[op] = new_ptr
                    batch_s.extend(taken)
            else:
                batch_s, s_ptr = self._take_cycle(synthetics, s_ptr, self.synthetic_per_batch, rng)
            batch = list(batch_n) + list(batch_s)
            rng.shuffle(batch)
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch


def _counterfactual_pair_key(rec: CategorySample) -> str:
    if str(rec.pair_id).strip():
        return str(rec.pair_id).strip()
    name = Path(rec.points_path).parent.name
    if name.endswith("__clean"):
        return name[: -len("__clean")]
    return name


class CounterfactualBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        records: Sequence[CategorySample],
        *,
        batch_size: int,
        paired_positive_ops: Sequence[str] = ("bulge", "dent"),
        pairs_per_batch: int = 1,
        focus_tiny_cut_ratio: float = 0.0,
        focus_tiny_threshold: int = 60,
        focus_include_cut: bool = True,
        focus_include_tiny: bool = True,
        drop_last: bool = False,
        seed: int = 1337,
    ) -> None:
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0
        self.pairs_per_batch = min(max(int(pairs_per_batch), 1), max(self.batch_size // 2, 1))
        self.focus_tiny_cut_ratio = min(max(float(focus_tiny_cut_ratio), 0.0), 1.0)
        self.focus_tiny_threshold = int(focus_tiny_threshold)
        self.focus_include_cut = bool(focus_include_cut)
        self.focus_include_tiny = bool(focus_include_tiny)
        if self.batch_size < 4:
            raise ValueError("counterfactual batch sampler requires batch_size >= 4")

        positive_ops = {str(op).strip().lower() for op in paired_positive_ops if str(op).strip()}
        clean_by_key: Dict[str, List[int]] = {}
        positive_by_key: Dict[str, List[int]] = {}
        self.positive_indices: List[int] = []
        self.negative_indices: List[int] = []
        self.positive_by_op: Dict[str, List[int]] = {}
        self._records = list(records)
        for idx, rec in enumerate(records):
            op = str(rec.op_type).strip().lower()
            role = str(rec.pair_role).strip().lower()
            if (
                rec.kind == "normal"
                or op in {"clean_pass", "scan_hard_negative"}
                or role in {"clean", "negative"}
            ):
                self.negative_indices.append(idx)
            if op == "clean_pass" or role == "clean":
                clean_by_key.setdefault(_counterfactual_pair_key(rec), []).append(idx)
            elif op in positive_ops or role == "anomaly":
                positive_by_key.setdefault(_counterfactual_pair_key(rec), []).append(idx)
                self.positive_indices.append(idx)
                self.positive_by_op.setdefault(op, []).append(idx)

        self.pairs: List[Tuple[int, int]] = []
        self.focus_pairs: List[Tuple[int, int]] = []
        self.nonfocus_pairs: List[Tuple[int, int]] = []
        for key, pos_indices in positive_by_key.items():
            clean_pool = clean_by_key.get(key) or []
            if not clean_pool:
                continue
            clean_idx = int(clean_pool[0])
            for pos_idx in pos_indices:
                pair = (int(pos_idx), clean_idx)
                self.pairs.append(pair)
                if self._is_focus_positive(records[int(pos_idx)]):
                    self.focus_pairs.append(pair)
                else:
                    self.nonfocus_pairs.append(pair)
        if not self.pairs:
            raise ValueError("counterfactual batch sampler found no positive/clean pairs")
        if not self.negative_indices:
            raise ValueError("counterfactual batch sampler requires at least one negative record")

        self.extra_positive_per_batch = max(0, self.batch_size - 2 * self.pairs_per_batch - 1)
        pair_batches = int(np.ceil(len(self.pairs) / max(self.pairs_per_batch, 1)))
        pos_batches = int(
            np.ceil(len(self.positive_indices) / max(self.extra_positive_per_batch + 1, 1))
        )
        self.num_batches = max(pair_batches, pos_batches, 1)

    def _is_focus_positive(self, rec: CategorySample) -> bool:
        text = " ".join(
            str(value).strip().lower()
            for value in (
                rec.op_type,
                rec.official_like_type,
                rec.context_family,
                rec.context_variant,
                rec.placement_bucket,
                rec.source_case_name,
            )
            if str(value).strip()
        )
        is_cut = "cut" in text or "boundary" in text
        is_tiny = int(rec.fps_positive_count) >= 0 and int(rec.fps_positive_count) <= int(
            self.focus_tiny_threshold
        )
        return (bool(self.focus_include_cut) and is_cut) or (
            bool(self.focus_include_tiny) and is_tiny
        )

    def __len__(self) -> int:
        return int(self.num_batches)

    @staticmethod
    def _take_cycle(
        pool: List[int], ptr: int, count: int, rng: random.Random
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        if not pool:
            return out, ptr
        while len(out) < count:
            if ptr >= len(pool):
                rng.shuffle(pool)
                ptr = 0
            take = min(count - len(out), len(pool) - ptr)
            out.extend(pool[ptr : ptr + take])
            ptr += take
        return out, ptr

    @classmethod
    def _take_cycle_unique(
        cls,
        pool: List[int],
        ptr: int,
        count: int,
        rng: random.Random,
        banned: set[int],
    ) -> Tuple[List[int], int]:
        out: List[int] = []
        if not pool or count <= 0:
            return out, ptr
        attempts = 0
        max_attempts = max(len(pool) * 2, count)
        while len(out) < count and attempts < max_attempts:
            taken, ptr = cls._take_cycle(pool, ptr, 1, rng)
            attempts += 1
            if not taken:
                break
            idx = int(taken[0])
            if idx in banned:
                continue
            out.append(idx)
            banned.add(idx)
        return out, ptr

    @classmethod
    def _take_pair_cycle_unique(
        cls,
        pool: List[Tuple[int, int]],
        ptr: int,
        count: int,
        rng: random.Random,
        banned: set[int],
    ) -> Tuple[List[Tuple[int, int]], int]:
        out: List[Tuple[int, int]] = []
        if not pool or count <= 0:
            return out, ptr
        attempts = 0
        max_attempts = max(len(pool) * 3, count)
        while len(out) < count and attempts < max_attempts:
            if ptr >= len(pool):
                rng.shuffle(pool)
                ptr = 0
            pos_idx, clean_idx = pool[ptr]
            ptr += 1
            attempts += 1
            if int(pos_idx) in banned or int(clean_idx) in banned:
                continue
            out.append((int(pos_idx), int(clean_idx)))
            banned.add(int(pos_idx))
            banned.add(int(clean_idx))
        return out, ptr

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        pairs = list(self.pairs)
        focus_pairs = list(self.focus_pairs)
        nonfocus_pairs = list(self.nonfocus_pairs)
        positives = list(self.positive_indices)
        negatives = list(self.negative_indices)
        rng.shuffle(pairs)
        rng.shuffle(focus_pairs)
        rng.shuffle(nonfocus_pairs)
        rng.shuffle(positives)
        rng.shuffle(negatives)
        pair_ptr = 0
        focus_ptr = 0
        nonfocus_ptr = 0
        pos_ptr = 0
        neg_ptr = 0
        for _ in range(self.num_batches):
            batch: List[int] = []
            used: set[int] = set()
            target_pairs = min(self.pairs_per_batch, max(self.batch_size // 2, 1))
            focus_target = 0
            if focus_pairs and self.focus_tiny_cut_ratio > 0.0:
                focus_target = int(round(float(target_pairs) * self.focus_tiny_cut_ratio))
                focus_target = min(max(focus_target, 1), target_pairs)
            selected_pairs, focus_ptr = self._take_pair_cycle_unique(
                focus_pairs,
                focus_ptr,
                focus_target,
                rng,
                used,
            )
            selected_pairs_extra, nonfocus_ptr = self._take_pair_cycle_unique(
                nonfocus_pairs,
                nonfocus_ptr,
                target_pairs - len(selected_pairs),
                rng,
                used,
            )
            selected_pairs.extend(selected_pairs_extra)
            if len(selected_pairs) < target_pairs:
                fallback_pairs, pair_ptr = self._take_pair_cycle_unique(
                    pairs,
                    pair_ptr,
                    target_pairs - len(selected_pairs),
                    rng,
                    used,
                )
                selected_pairs.extend(fallback_pairs)
            for pos_idx, clean_idx in selected_pairs:
                batch.extend([int(pos_idx), int(clean_idx)])
            extra_pos, pos_ptr = self._take_cycle_unique(
                positives,
                pos_ptr,
                min(self.extra_positive_per_batch, max(self.batch_size - len(batch) - 1, 0)),
                rng,
                used,
            )
            batch.extend(extra_pos)
            extra_neg, neg_ptr = self._take_cycle_unique(
                negatives,
                neg_ptr,
                self.batch_size - len(batch),
                rng,
                used,
            )
            batch.extend(extra_neg)
            rng.shuffle(batch)
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch


class Real3DADSyntheticSegDataset(Dataset):
    def __init__(
        self,
        records: Sequence[CategorySample],
        *,
        num_points: int = 16384,
        training: bool = True,
        jitter_std: float = 0.002,
        coord_noise_std: float = 0.001,
        dropout_ratio: float = 0.0,
        rotation_max_deg: float = 5.0,
        rotation_axis: str = "z",
        use_normals: bool = False,
        keep_topology_label_two: bool = False,
        input_feature_mode: str = "canonical_xyz",
        sdn: Optional[Phase5SDN] = None,
        positive_sample_min: int = 0,
        positive_sample_ratio: float = 0.0,
        positive_sample_max_ratio: float = 0.0,
        use_feature_sidecar_when_training: bool = False,
        load_correction_targets: bool = False,
        rng_seed: int = 1337,
    ) -> None:
        self.records = list(records)
        self.num_points = int(num_points)
        self.training = bool(training)
        self.jitter_std = float(jitter_std)
        self.coord_noise_std = float(coord_noise_std)
        self.dropout_ratio = float(dropout_ratio)
        self.rotation_max_deg = float(rotation_max_deg)
        self.rotation_axis = str(rotation_axis).strip().lower()
        self.use_normals = bool(use_normals)
        self.keep_topology_label_two = bool(keep_topology_label_two)
        self.input_feature_mode = str(input_feature_mode).strip().lower()
        self.sdn = sdn
        self.positive_sample_min = int(positive_sample_min)
        self.positive_sample_ratio = float(positive_sample_ratio)
        self.positive_sample_max_ratio = float(positive_sample_max_ratio)
        self.use_feature_sidecar_when_training = bool(use_feature_sidecar_when_training)
        self.load_correction_targets = bool(load_correction_targets)
        phase5_feature_dim(self.input_feature_mode)
        self.rng = np.random.default_rng(int(rng_seed))

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, rec: CategorySample) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return load_category_sample_points_labels_valid_mask(
            rec,
            keep_topology_label_two=self.keep_topology_label_two,
        )

    def _sample_indices(self, rec: CategorySample, n: int) -> np.ndarray:
        anchor = category_sample_fps_anchor_path(rec)
        return load_phase5_fps_sidecar(
            anchor_path=anchor,
            num_points=self.num_points,
            expected_num_points=n,
        )

    def _sample_indices_positive_aware(
        self, rec: CategorySample, labels: np.ndarray, n: int
    ) -> np.ndarray:
        base = self._sample_indices(rec, n)
        if (not self.training) or rec.kind == "normal" or int(self.positive_sample_min) <= 0:
            return base
        labels = np.asarray(labels).reshape(-1)
        pos_idx = np.flatnonzero(labels > 0).astype(np.int64)
        if pos_idx.size == 0:
            return base
        target = int(self.num_points)
        desired = max(
            int(self.positive_sample_min),
            int(round(target * max(float(self.positive_sample_ratio), 0.0))),
        )
        max_pos = max(
            1, int(round(target * min(max(float(self.positive_sample_max_ratio), 0.0), 1.0)))
        )
        desired = min(desired, max_pos, target)
        desired = min(desired, int(pos_idx.size))
        if desired <= 0:
            return base
        base_pos = base[labels[base] > 0].astype(np.int64, copy=False)
        if int(base_pos.shape[0]) >= desired:
            return base
        need_pos = desired - int(base_pos.shape[0])
        extra_pool = pos_idx[~np.isin(pos_idx, base, assume_unique=False)]
        if extra_pool.shape[0] <= 0:
            return base
        extra_pos = self.rng.choice(
            extra_pool,
            size=min(need_pos, int(extra_pool.shape[0])),
            replace=False,
        ).astype(np.int64)
        drop_count = int(extra_pos.shape[0])
        if drop_count <= 0:
            return base
        base_neg_positions = np.flatnonzero(labels[base] <= 0).astype(np.int64)
        if base_neg_positions.shape[0] < drop_count:
            drop_positions = self.rng.choice(
                np.arange(target, dtype=np.int64), size=drop_count, replace=False
            )
        else:
            drop_positions = self.rng.choice(base_neg_positions, size=drop_count, replace=False)
        out = base.copy()
        out[drop_positions] = extra_pos
        self.rng.shuffle(out)
        return out.astype(np.int64, copy=False)

    def _augment(self, points: np.ndarray) -> np.ndarray:
        pts = points.astype(np.float32, copy=True)
        if self.training and self.rotation_max_deg > 0.0:
            pts = _apply_random_rotation(
                pts,
                rng=self.rng,
                max_deg=float(self.rotation_max_deg),
                axis=str(self.rotation_axis),
            )
        if self.training and self.coord_noise_std > 0.0:
            pts += self.rng.normal(scale=self.coord_noise_std, size=(1, pts.shape[1])).astype(
                np.float32
            )
        if self.training and self.jitter_std > 0.0:
            pts += self.rng.normal(scale=self.jitter_std, size=pts.shape).astype(np.float32)
        if self.training and self.dropout_ratio > 0.0:
            keep = self.rng.random(pts.shape[0]) >= self.dropout_ratio
            if keep.any() and not keep.all():
                kept = pts[keep]
                extra_idx = self.rng.choice(
                    kept.shape[0], size=pts.shape[0] - kept.shape[0], replace=True
                )
                pts = np.concatenate([kept, kept[extra_idx]], axis=0)
        return pts.astype(np.float32, copy=False)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        rec = self.records[int(index)]
        points, labels, valid_mask = self._load(rec)
        weak_positive_mask = _load_phase5_aux_mask(
            rec.points_path,
            expected_len=int(labels.shape[0]),
            keys=("weak_positive_mask", "carrier_weak_mask", "train_weak_positive_mask"),
        )
        hard_negative_mask = _load_phase5_aux_mask(
            rec.points_path,
            expected_len=int(labels.shape[0]),
            keys=("hard_negative_mask", "train_hard_negative_mask"),
        )
        # Weak positives have their own optional soft target; keep them out of
        # the default binary BCE/Dice path so they are not treated as clean.
        valid_mask = valid_mask & ~(weak_positive_mask & (labels <= 0))
        residual_teacher = _load_phase5_residual_teacher(
            rec.points_path,
            labels=labels,
            sdn=self.sdn,
        )
        if self.load_correction_targets:
            correction_target, correction_mask, correction_weight, correction_weight_explicit = (
                _load_phase5_correction_target(
                    rec.points_path,
                    labels=labels,
                    sdn=self.sdn,
                )
            )
            if not bool(correction_weight_explicit):
                correction_weight = correction_weight * valid_mask.astype(np.float32, copy=False)
        else:
            correction_target = np.zeros((int(labels.shape[0]), 3), dtype=np.float32)
            correction_mask = np.zeros((int(labels.shape[0]),), dtype=np.bool_)
            correction_weight = np.zeros((int(labels.shape[0]),), dtype=np.float32)
        idx = self._sample_indices_positive_aware(rec, labels, points.shape[0])
        points = points[idx]
        labels = labels[idx]
        valid_mask = valid_mask[idx]
        weak_positive_mask = weak_positive_mask[idx]
        hard_negative_mask = hard_negative_mask[idx]
        residual_teacher = residual_teacher[idx]
        correction_target = correction_target[idx]
        correction_mask = correction_mask[idx]
        correction_weight = correction_weight[idx]
        points = apply_phase5_sdn(points, sdn=self.sdn)
        points = self._augment(points)

        feats = None
        if (not self.training) or bool(self.use_feature_sidecar_when_training):
            feats = load_phase5_feature_sidecar(
                anchor_path=category_sample_fps_anchor_path(rec),
                num_points=self.num_points,
                feature_mode=self.input_feature_mode,
                sdn=self.sdn,
            )
        if feats is None:
            points, feats = _prepare_sample_features(points, feature_mode=self.input_feature_mode)
        if self.input_feature_mode in {
            "canonical_xyz_normalref_geom",
            "canonical_xyz_normalref_loo_geom",
        }:
            # Channels 3:6 are train-normal xyz, geometry and joint residuals.
            # Use the joint residual as the teacher for core ranking so this
            # experiment does not silently fall back to an operator-authored
            # synthetic teacher.
            residual_teacher = np.asarray(feats[:, 5], dtype=np.float32).copy()
        object_label = np.int64(labels.max() > 0)
        return {
            "points": torch.from_numpy(points.astype(np.float32)),
            "features": torch.from_numpy(feats),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "valid_mask": torch.from_numpy(valid_mask.astype(np.bool_)),
            "weak_positive_mask": torch.from_numpy(weak_positive_mask.astype(np.bool_)),
            "hard_negative_mask": torch.from_numpy(hard_negative_mask.astype(np.bool_)),
            "residual_teacher": torch.from_numpy(residual_teacher.astype(np.float32)),
            "correction_target": torch.from_numpy(correction_target.astype(np.float32)),
            "correction_mask": torch.from_numpy(correction_mask.astype(np.bool_)),
            "correction_weight": torch.from_numpy(correction_weight.astype(np.float32)),
            "object_label": torch.tensor(object_label, dtype=torch.int64),
            "sample_indices": torch.from_numpy(idx.astype(np.int64, copy=False)),
            "class_name": rec.class_name,
            "stem": rec.stem,
            "kind": rec.kind,
            "op_type": rec.op_type,
            "pair_id": rec.pair_id,
            "pair_role": rec.pair_role,
            "context_family": rec.context_family,
            "official_like_type": rec.official_like_type,
            "source_case_name": rec.source_case_name,
            "context_variant": rec.context_variant,
            "prototype_stem": rec.prototype_stem,
            "fps_positive_count": torch.tensor(int(rec.fps_positive_count), dtype=torch.int64),
        }


class Real3DADOfficialTestDataset(Dataset):
    def __init__(
        self,
        records: Sequence[OfficialTestSample],
        *,
        num_points: int = 16384,
        keep_topology_label_two: bool = False,
        input_feature_mode: str = "canonical_xyz",
        sdn: Optional[Phase5SDN] = None,
        rng_seed: int = 2026,
    ) -> None:
        self.records = list(records)
        self.num_points = int(num_points)
        self.keep_topology_label_two = bool(keep_topology_label_two)
        self.input_feature_mode = str(input_feature_mode).strip().lower()
        self.sdn = sdn
        phase5_feature_dim(self.input_feature_mode)

    def __len__(self) -> int:
        return len(self.records)

    def _load(self, rec: OfficialTestSample) -> Tuple[np.ndarray, np.ndarray]:
        return load_official_sample_points_and_labels(
            rec,
            keep_topology_label_two=self.keep_topology_label_two,
        )

    def _sample_indices(self, rec: OfficialTestSample, n: int) -> np.ndarray:
        anchor = official_sample_fps_anchor_path(rec)
        return load_phase5_fps_sidecar(
            anchor_path=anchor,
            num_points=self.num_points,
            expected_num_points=n,
        )

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        rec = self.records[int(index)]
        points, labels = self._load(rec)
        object_label = np.int64(labels.max() > 0)
        idx = self._sample_indices(rec, points.shape[0])
        points = points[idx]
        labels = labels[idx]
        points = apply_phase5_sdn(points, sdn=self.sdn)
        feats = load_phase5_feature_sidecar(
            anchor_path=official_sample_fps_anchor_path(rec),
            num_points=self.num_points,
            feature_mode=self.input_feature_mode,
            sdn=self.sdn,
        )
        if feats is None:
            points, feats = _prepare_sample_features(points, feature_mode=self.input_feature_mode)
        return {
            "points": torch.from_numpy(points.astype(np.float32)),
            "features": torch.from_numpy(feats),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "object_label": torch.tensor(object_label, dtype=torch.int64),
            "sample_indices": torch.from_numpy(idx.astype(np.int64, copy=False)),
            "class_name": rec.class_name,
            "stem": rec.stem,
            "kind": "official_test",
            "op_type": rec.label_name,
            "pair_id": "",
            "pair_role": "",
            "context_family": "",
            "official_like_type": rec.label_name,
            "source_case_name": "",
            "context_variant": "",
            "prototype_stem": "",
            "fps_positive_count": torch.tensor(int(labels.sum()), dtype=torch.int64),
        }


def build_category_records(
    *,
    clean_root: Path,
    synthetic_root: Path,
    class_name: str,
    normal_repeat: int = 1,
    include_topology_synthetic: bool = False,
) -> List[CategorySample]:
    clean_root = Path(clean_root)
    synthetic_root = Path(synthetic_root) if str(synthetic_root).strip() else None
    cls = str(class_name)
    records: List[CategorySample] = []

    normal_paths: List[Path] = sorted((clean_root / cls).rglob(_NORMAL_EXPORT))
    if not normal_paths:
        train_root = clean_root / cls / "train"
        if train_root.exists():
            for suffix in _NORMAL_POINT_SUFFIXES:
                normal_paths.extend(sorted(train_root.glob(f"*{suffix}")))
        else:
            for suffix in _NORMAL_POINT_SUFFIXES:
                normal_paths.extend(sorted((clean_root / cls).rglob(f"*{suffix}")))

    seen_normal = set()
    for path in normal_paths:
        path = Path(path)
        if _is_phase5_sidecar_path(path):
            continue
        if path in seen_normal:
            continue
        seen_normal.add(path)
        if not _is_usable_normal_path(path):
            continue
        stem = _infer_stem(path)
        for rep in range(max(int(normal_repeat), 1)):
            rep_stem = stem if rep == 0 else f"{stem}__rep{rep}"
            records.append(
                CategorySample(
                    class_name=cls,
                    stem=rep_stem,
                    kind="normal",
                    points_path=path,
                    op_type="normal",
                    source="phase1",
                    prototype_stem=stem,
                )
            )

    synth_class_root = (synthetic_root / cls) if synthetic_root is not None else None
    if synth_class_root is not None and synth_class_root.exists():
        seen_synthetic_cases: set[Path] = set()
        for export_name in _SYNTH_EXPORTS:
            for path in sorted(synth_class_root.rglob(export_name)):
                case_root = path.parent.resolve()
                if case_root in seen_synthetic_cases:
                    continue
                meta = _read_synthetic_meta(path)
                stem = str(meta.get("stem") or _infer_stem(path))
                op_type = str(
                    meta.get("op_type")
                    or (path.parent.name if path.parent.name != stem else "synthetic")
                )
                if _is_topology_synthetic_op(op_type) and not bool(include_topology_synthetic):
                    continue
                seen_synthetic_cases.add(case_root)
                sample_idx = (
                    int(meta.get("sample_idx", -1))
                    if str(meta.get("sample_idx", "")).strip()
                    else -1
                )
                severity = (
                    float(meta.get("severity", "nan"))
                    if str(meta.get("severity", "")).strip()
                    else float("nan")
                )
                center_mode = str(meta.get("center_mode", ""))
                fps_positive_count = _safe_int_meta(
                    meta.get("fps_positive_count") or meta.get("phase5_abnormal_points") or -1, -1
                )
                context_variant = str(meta.get("context_variant") or meta.get("scan_variant") or "")
                pair_id = str(meta.get("pair_id", ""))
                pair_role = str(meta.get("pair_role", ""))
                if not pair_role:
                    if op_type == "clean_pass":
                        pair_role = "clean"
                    elif op_type == "scan_hard_negative":
                        pair_role = "negative"
                    else:
                        pair_role = "anomaly"
                official_like_type = str(meta.get("official_like_type", ""))
                if not official_like_type:
                    official_like_type = "sink" if op_type == "dent" else op_type
                records.append(
                    CategorySample(
                        class_name=cls,
                        stem=stem,
                        kind="synthetic",
                        points_path=path,
                        op_type=op_type,
                        source="phase4",
                        prototype_stem=stem,
                        sample_idx=sample_idx,
                        severity=severity,
                        center_mode=center_mode,
                        strength_bucket=str(meta.get("strength_bucket", "")),
                        effective_strength_bucket=str(
                            meta.get("quality_effective_strength_bucket", "")
                        ),
                        range_bucket=str(meta.get("range_bucket", "")),
                        placement_bucket=str(meta.get("placement_bucket", "")),
                        pair_id=pair_id,
                        pair_role=pair_role,
                        context_family=str(meta.get("context_family", "")),
                        official_like_type=official_like_type,
                        source_case_name=str(meta.get("source_case_name", "")),
                        context_variant=context_variant,
                        fps_positive_count=fps_positive_count,
                    )
                )

    if not records:
        raise FileNotFoundError(
            f"no records found for class={cls} under clean_root={clean_root} synthetic_root={synthetic_root}"
        )
    return records


def build_official_test_records(
    *,
    official_root: Path,
    class_name: str,
    aligned_root: Optional[Path] = None,
    require_aligned: bool = False,
) -> List[OfficialTestSample]:
    official_root = Path(official_root)
    cls = str(class_name)
    class_root = official_root / cls
    test_root = class_root / "test"
    gt_root = class_root / "gt"
    if not test_root.exists():
        raise FileNotFoundError(f"missing official test root: {test_root}")

    records: List[OfficialTestSample] = []
    aligned_test_root = (Path(aligned_root) / cls / "test") if aligned_root is not None else None

    seen = set()
    candidates = sorted(test_root.glob("*_clipped.ply"))
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        stem = path.stem
        gt_stem = stem[: -len("_clipped")] if stem.endswith("_clipped") else stem
        gt_npz_candidate = gt_root / f"{gt_stem}.npz"
        gt_txt_candidate = gt_root / f"{gt_stem}.txt"
        if gt_npz_candidate.exists():
            gt_path = gt_npz_candidate
        elif gt_txt_candidate.exists():
            gt_path = gt_txt_candidate
        else:
            gt_path = None
        aligned_path = None
        if aligned_test_root is not None:
            candidate = aligned_test_root / f"{stem}_aligned.ply"
            if candidate.exists():
                aligned_path = candidate
            elif require_aligned:
                raise FileNotFoundError(
                    f"missing aligned test sample for {path}: expected {candidate}"
                )
        label_source = gt_stem if gt_path is not None else stem
        label_name = "good" if gt_path is None else label_source.split("_", 1)[-1]
        records.append(
            OfficialTestSample(
                class_name=cls,
                stem=stem,
                points_path=path,
                gt_path=gt_path if gt_path is not None and gt_path.exists() else None,
                aligned_points_path=aligned_path,
                label_name=label_name,
            )
        )

    if not records:
        raise FileNotFoundError(f"no official test records found for class={cls} under {test_root}")
    return records


def split_records(
    records: Sequence[CategorySample],
    *,
    val_ratio: float = 0.15,
    seed: int = 1337,
    keep_normals_in_train: bool = True,
    split_mode: str = "leave_one_prototype_out",
    holdout_prototype_stem: Optional[str] = None,
) -> Tuple[List[CategorySample], List[CategorySample], Dict[str, object]]:
    rng = random.Random(int(seed))
    split_mode = str(split_mode).strip().lower()
    normals = [r for r in records if r.kind == "normal"]
    synth = [r for r in records if r.kind != "normal"]

    if split_mode == "leave_one_prototype_out":
        proto_candidates = sorted({str(r.prototype_stem or r.stem) for r in normals})
        if len(proto_candidates) >= 2:
            synth_proto_hist = _record_proto_hist(synth)
            preferred_candidates = [
                stem for stem in proto_candidates if int(synth_proto_hist.get(stem, 0)) > 0
            ]
            candidate_pool = preferred_candidates or proto_candidates
            chosen = str(holdout_prototype_stem).strip() if holdout_prototype_stem else ""
            if chosen and chosen not in proto_candidates:
                raise ValueError(f"unknown holdout prototype stem: {chosen}")
            if not chosen:
                chosen = candidate_pool[int(seed) % len(candidate_pool)]
            train = [r for r in records if str(r.prototype_stem or r.stem) != chosen]
            val = [r for r in records if str(r.prototype_stem or r.stem) == chosen]
            if train and val and not synth:
                return (
                    train,
                    val,
                    _split_meta_payload(
                        split_mode=split_mode,
                        train=train,
                        val=val,
                        holdout_prototype_stem=chosen,
                    ),
                )
            train_has_synth = any(r.kind != "normal" for r in train)
            val_has_synth = any(r.kind != "normal" for r in val)
            if train and val and train_has_synth and val_has_synth:
                return (
                    train,
                    val,
                    _split_meta_payload(
                        split_mode=split_mode,
                        train=train,
                        val=val,
                        holdout_prototype_stem=chosen,
                    ),
                )

    if split_mode == "synthetic_holdout":
        val = []
        train = []
        threshold = float(np.clip(val_ratio, 0.0, 0.95))
        for rec in synth:
            sample_token = (
                rec.sample_idx if int(rec.sample_idx) >= 0 else rec.points_path.parent.name
            )
            key = f"{rec.prototype_stem}|{rec.op_type}|{sample_token}"
            if _stable_ratio(key) < threshold:
                val.append(rec)
            else:
                train.append(rec)
        if keep_normals_in_train:
            train = normals + train
            unique_normals: Dict[str, CategorySample] = {}
            for rec in normals:
                unique_normals.setdefault(str(rec.prototype_stem or rec.stem), rec)
            val.extend(unique_normals.values())
        else:
            pool = list(normals)
            rng.shuffle(pool)
            cut = max(1, int(round(len(pool) * threshold))) if pool else 0
            val.extend(pool[:cut])
            train = pool[cut:] + train
        train_synth = [r for r in train if r.kind != "normal"]
        val_synth = [r for r in val if r.kind != "normal"]
        if synth and not val_synth:
            donor = train_synth[:1]
            if donor:
                moved = donor[0]
                train.remove(moved)
                val.append(moved)
                train_synth = [r for r in train if r.kind != "normal"]
                val_synth = [r for r in val if r.kind != "normal"]
        if len(synth) >= 2 and not train_synth:
            donor = val_synth[:1]
            if donor:
                moved = donor[0]
                val.remove(moved)
                train.append(moved)
        if train and val:
            return train, val, _split_meta_payload(split_mode=split_mode, train=train, val=val)

    if split_mode not in {"legacy_random", "leave_one_prototype_out", "synthetic_holdout"}:
        raise ValueError(f"unsupported split_mode: {split_mode}")

    rng.shuffle(synth)
    val_count = max(1, int(round(len(synth) * float(val_ratio)))) if synth else 0
    val = synth[:val_count]
    train = synth[val_count:]
    if keep_normals_in_train:
        train = normals + train
        if normals:
            val = val + normals[: min(len(normals), max(1, len(normals) // 2))]
    else:
        pool = list(normals)
        rng.shuffle(pool)
        cut = max(1, int(round(len(pool) * float(val_ratio)))) if pool else 0
        val.extend(pool[:cut])
        train = pool[cut:] + train
    return train, val, _split_meta_payload(split_mode="legacy_random", train=train, val=val)
