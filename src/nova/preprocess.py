"""Row-preserving replay of recorded pose/normalization and frozen FPS.

This is NOT a replacement registration estimator. Pose estimation provenance
belongs to the supplied transforms; unknown historical estimators are not guessed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def xyz_digest(xyz):
    value = np.ascontiguousarray(xyz, dtype="<f4")
    return hashlib.sha256(str(value.shape).encode() + value.tobytes()).hexdigest()


def index_digest(index):
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


def mask_digest(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def clean_transform(record):
    """Whitelist numerical fields, never copy private paths or free-form metadata."""
    if "step1_center_only" in record:
        record = {
            "center0": record["step1_center_only"]["center0"],
            "align_T": record["step2_alignment"]["align_T"],
            "norm_center": record["step3_class_normalization"]["norm_center"],
            "norm_scale": record["step3_class_normalization"]["norm_scale"],
        }
    result = {
        k: np.asarray(record[k], dtype=np.float64).tolist()
        for k in ("center0", "align_T", "norm_center", "norm_scale")
    }
    if "input_norm_center" in record or "input_norm_scale" in record:
        for k in ("input_norm_center", "input_norm_scale"):
            result[k] = np.asarray(record[k], dtype=np.float64).tolist()
        result["clip_stats"] = {"clip_bound": float(record["clip_stats"]["clip_bound"])}
    replay_transform(np.zeros((1, 3), dtype=np.float32), result)
    return result


def validate_xyz(xyz):
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected finite nonempty Nx3 coordinates; no silent filtering")
    return xyz


def replay_transform(xyz, transform):
    """Historical saved-transform convention, including float32 operation order."""
    xyz = validate_xyz(xyz)
    center = np.asarray(transform["center0"], dtype=np.float32).reshape(3)
    matrix = np.asarray(transform["align_T"], dtype=np.float32).reshape(4, 4)
    norm = np.asarray(transform["norm_center"], dtype=np.float32).reshape(3)
    scale = float(np.asarray(transform["norm_scale"], dtype=np.float32).reshape(-1)[0])
    if (
        not all(np.isfinite(v).all() for v in (center, matrix, norm))
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("invalid saved transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("invalid affine last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-3) or np.linalg.det(rotation) < 0:
        raise ValueError("pose must be a proper rigid rotation; scale is separate")
    centered = xyz - center[None, :]
    aligned = centered @ rotation.T + matrix[:3, 3][None, :]
    if "input_norm_center" in transform or "input_norm_scale" in transform:
        # Recorded Real3D test rebase: preserve the original float32 normalized
        # intermediate, then the archived float64 class-scale remapping.
        old_center = np.asarray(transform["input_norm_center"], dtype=np.float64).reshape(3)
        old_scale = float(
            np.asarray(transform["input_norm_scale"], dtype=np.float64).reshape(-1)[0]
        )
        new_scale = float(np.asarray(transform["norm_scale"], dtype=np.float64).reshape(-1)[0])
        if not np.isfinite(old_scale) or old_scale <= 0 or not np.isfinite(old_center).all():
            raise ValueError("invalid previous normalization contract")
        previous = (
            (aligned - old_center.astype(np.float32)[None, :]) / float(np.float32(old_scale))
        ).astype(np.float32)
        current = (
            old_scale * previous.astype(np.float64)
            + old_center[None, :]
            - np.asarray(transform["norm_center"], dtype=np.float64)[None, :]
        ) / new_scale
        bound = float(transform["clip_stats"]["clip_bound"])
        if not 0 < bound <= 1:
            raise ValueError("invalid recorded clipping bound")
        return np.clip(current, -bound, bound).astype(np.float32)
    return ((aligned - norm[None, :]) / scale).astype(np.float32)


def point_mask(points, gt_points, gt_labels, tolerance=1e-5):
    """Map transformed XYZ+label GT to unchanged point rows; reject ambiguity."""
    points = validate_xyz(points)
    gt_points = validate_xyz(gt_points)
    labels = np.asarray(gt_labels).reshape(-1)
    if len(labels) != len(gt_points) or not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid GT labels")
    if len(points) == len(gt_points) and np.all(
        np.linalg.norm(points - gt_points, axis=1) <= tolerance
    ):
        return labels.astype(np.uint8)
    distance, index = cKDTree(points).query(gt_points, k=1, workers=1)
    if (distance > tolerance).any():
        raise ValueError("unmatched GT coordinates")
    mask = np.zeros(len(points), dtype=np.uint8)
    seen = {}
    for idx, label in zip(index, labels):
        if int(idx) in seen and seen[int(idx)] != int(label):
            raise ValueError("conflicting GT rows")
        seen[int(idx)] = int(label)
        mask[int(idx)] = int(label)
    return mask


def check_indices(indices, n, count):
    raw = np.asarray(indices)
    if raw.dtype.kind not in "iu":
        raise ValueError("FPS indices must be integers")
    index = raw.astype(np.int64).reshape(-1)
    if (
        len(index) != count
        or len(np.unique(index)) != count
        or (index < 0).any()
        or (index >= n).any()
    ):
        raise ValueError("FPS index shape/range/uniqueness mismatch")
    return index


def resolve(root, value):
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("manifest paths must be relative")
    path = (root / p).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("manifest path escapes data root")
    return path


def load_xyz(path):
    if path.suffix == ".npy":
        return validate_xyz(np.load(path, allow_pickle=False))
    from core.detection.io import load_point_cloud

    return validate_xyz(load_point_cloud(path))


def run(manifest_path, data_root, output, classes, num_points=16384):
    manifest = json.loads(Path(manifest_path).read_text())
    rows = manifest["samples"]
    root = Path(data_root)
    output = Path(output)
    if output.exists():
        raise FileExistsError("use a new output directory")
    if set(row["class_name"] for row in rows) != set(classes):
        raise ValueError("manifest category scope mismatch")
    seen = set()
    report = []
    # Validate identities and paths before emitting any output.
    for row in rows:
        cls, split, stem = row["class_name"], row["split"], row["stem"]
        if (
            split not in ("train", "test")
            or not stem
            or "/" in stem
            or "\\" in stem
            or stem in (".", "..")
        ):
            raise ValueError("invalid sample identity")
        key = (cls, split, stem)
        if key in seen:
            raise ValueError("duplicate sample identity")
        seen.add(key)
        for field in ("source", "transform", "fps_indices"):
            resolve(root, row[field])
    output.mkdir(parents=True)
    for row in rows:
        cls, split, stem = row["class_name"], row["split"], row["stem"]
        raw = load_xyz(resolve(root, row["source"]))
        if xyz_digest(raw) != row["source_xyz_sha256"]:
            raise ValueError("source coordinates/row order changed")
        path = resolve(root, row["transform"])
        if path.suffix == ".json":
            transform = json.loads(path.read_text())
        else:
            with np.load(path, allow_pickle=False) as z:
                transform = {k: z[k] for k in ("center0", "align_T", "norm_center", "norm_scale")}
        transform = clean_transform(transform)
        points = replay_transform(raw, transform)
        if xyz_digest(points) != row["processed_xyz_sha256"]:
            raise ValueError("saved transform does not reproduce expected coordinates")
        index = check_indices(
            np.load(resolve(root, row["fps_indices"]), allow_pickle=False), len(raw), num_points
        )
        if index_digest(index) != row["fps_sha256"]:
            raise ValueError("frozen FPS indices/order changed")
        label = row["object_label"]
        if label not in (0, 1) or split == "train" and label != 0:
            raise ValueError("invalid normal training/object label")
        label = int(label)
        if "point_mask" in row:
            mask = np.asarray(
                np.load(resolve(root, row["point_mask"]), allow_pickle=False)
            ).reshape(-1)
            if len(mask) != len(raw) or not np.isin(mask, [0, 1]).all():
                raise ValueError("invalid raw point mask")
        elif "gt_xyz_labels" in row:
            gt = np.loadtxt(
                resolve(root, row["gt_xyz_labels"]), delimiter=row.get("gt_delimiter", ","), ndmin=2
            )
            if gt.shape[1] != 4:
                raise ValueError("GT must contain x,y,z,label")
            mask = point_mask(points, replay_transform(gt[:, :3], transform), gt[:, 3])
        elif label == 0:
            mask = np.zeros(len(raw), dtype=np.uint8)
        else:
            raise ValueError("anomalous test sample requires point GT")
        if bool(np.any(mask)) != bool(label):
            raise ValueError("object/point label inconsistency")
        from plyfile import PlyData, PlyElement

        from core.detection.io import load_point_cloud  # ensure optional point I/O dependency loads

        folder = output / "aligned" / cls / split
        folder.mkdir(parents=True, exist_ok=True)
        ply = folder / f"{stem}_aligned_norm.ply"
        vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
        for i, name in enumerate(("x", "y", "z")):
            vertex[name] = points[:, i]
        PlyData([PlyElement.describe(vertex, "vertex")], text=False, byte_order="<").write(str(ply))
        if not np.array_equal(np.asarray(load_point_cloud(ply), dtype=np.float32), points):
            raise RuntimeError("PLY row-preservation check failed")
        fps = (
            output / "fps" / cls / "train"
            if split == "train"
            else output / "fps" / "asn" / cls / "test"
        )
        fps.mkdir(parents=True, exist_ok=True)
        np.save(fps / f"{stem}_aligned.fps_{num_points}.npy", index)
        if split == "test":
            defect = str(row.get("defect_type", "good" if not label else "defect"))
            if Path(defect).name != defect or defect in (".", ".."):
                raise ValueError("invalid defect folder")
            meta = output / "metadata" / cls / "test" / defect
            meta.mkdir(parents=True, exist_ok=True)
            np.save(meta / f"{stem}_point_gt_mask.npy", mask.astype(np.uint8))
            (meta / f"{stem}_aligned_meta.json").write_text(
                json.dumps(
                    {
                        "pointcloud_object_label": label,
                        "defect_type": defect,
                        "point_count": len(raw),
                    }
                )
            )
        report.append(
            {
                "class_name": cls,
                "split": split,
                "stem": stem,
                "points": len(points),
                "sampled_points": len(index),
                "object_label": label,
                "point_mask_sha256": mask_digest(mask),
                "source_xyz_sha256": xyz_digest(raw),
                "processed_xyz_sha256": xyz_digest(points),
                "transform": transform,
                "fps_sha256": index_digest(index),
            }
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "classes": classes,
                "mode": "saved_transform_and_FPS_replay",
                "registration_estimated_here": False,
                "samples": report,
            },
            indent=2,
        )
    )
