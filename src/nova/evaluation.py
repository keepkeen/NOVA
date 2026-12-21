"""Evaluate prepared, row-audited queries without historical feature caches."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from .preprocess import mask_digest, xyz_digest
from .protocol import check_checkpoint, classes_for, require_manifest
from .scoring import arm_name


def binary_metrics(labels, scores):
    y = np.asarray(labels).reshape(-1)
    s = np.asarray(scores).reshape(-1)
    if y.shape != s.shape or not np.isfinite(s).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("finite scores and both binary label classes required")
    return {"auroc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s))}


def run(
    dataset,
    processed_root,
    pool_root,
    base_checkpoint,
    head_checkpoint,
    recipe,
    output,
    device="cuda",
    *,
    num_points=16384,
    score_output="scoring",
):
    from core.detection.frozen_fps_contract import load_frozen_fps_indices
    from core.detection.io import load_point_cloud
    from core.detection.tail_calibration import LCOConditionalTailCalibration
    from core.geometry import reference_graph
    from core.training.normal_checkpoint import _load_base
    from entries import evaluate_asn as asn
    from entries import evaluate_real3d as real

    selected_arm = arm_name(recipe, score_output)
    classes = classes_for(dataset)
    processed = Path(processed_root)
    pool = Path(pool_root)
    out = Path(output)
    if out.exists():
        raise FileExistsError("evaluation output already exists")
    provenance = require_manifest(processed, classes, "processed queries")
    if provenance.get("status") != "COMPLETE":
        raise ValueError("preprocessing is incomplete")
    require_manifest(pool, classes, "normal pool")
    for path in (base_checkpoint, head_checkpoint):
        check_checkpoint(path, classes)
    dev = torch.device(device)
    base, bp = _load_base(Path(base_checkpoint), dev)
    normal_cal = LCOConditionalTailCalibration.from_mapping(bp["calibration"])
    if dataset == "asn":
        heads, endpoints = asn._load_heads([Path(head_checkpoint)], dev, {recipe})
    else:
        heads, head_payload = real._load_heads(Path(head_checkpoint), dev, {recipe})
    if set(heads) != {recipe}:
        raise ValueError("requested head recipe absent")
    expected = {
        (r["class_name"], r["stem"]): r for r in provenance["samples"] if r["split"] == "test"
    }
    observed = set()
    per_class = {}
    with torch.inference_mode():
        for cls in classes:
            refs = np.load(pool / cls / "references/xyz.npy", allow_pickle=False)
            local = np.stack([cKDTree(p).query(p, k=16, workers=1)[1] for p in refs])
            if dataset == "real3d":
                frame = _real_frame(
                    processed, pool / cls / "references", cls, provenance["samples"], refs
                )
            reference_batch = (
                reference_graph._prepare_references(refs, dev) if dataset == "real3d" else None
            )
            rows = asn._asn_records(
                processed / "aligned", processed / "metadata", processed / "fps", cls, num_points
            )
            object_y = []
            object_s = []
            point_y = []
            point_s = []
            for row in rows:
                key = (cls, row.stem)
                if key not in expected or key in observed:
                    raise ValueError("query identity differs from manifest")
                observed.add(key)
                item = expected[key]
                xyz = np.asarray(load_point_cloud(row.points_path), dtype=np.float32)
                if xyz_digest(xyz) != item["processed_xyz_sha256"]:
                    raise ValueError("processed point coordinates/order changed")
                index = load_frozen_fps_indices(
                    row.fps_path, source_point_count=len(xyz), num_points=num_points
                )
                if hashlib.sha256(index.astype("<i8").tobytes()).hexdigest() != item["fps_sha256"]:
                    raise ValueError("FPS indices changed")
                labels = np.load(row.mask_path, allow_pickle=False).reshape(-1)
                if (
                    labels.shape != (len(xyz),)
                    or not np.isin(labels, [0, 1]).all()
                    or bool(labels.any()) != bool(row.object_label)
                ):
                    raise ValueError("invalid or inconsistent point labels")
                if (
                    row.object_label != item["object_label"]
                    or mask_digest(labels) != item["point_mask_sha256"]
                ):
                    raise ValueError("test labels changed after preprocessing")
                query = xyz[index]
                if dataset == "asn":
                    scored = asn._scores(
                        base, heads, endpoints, normal_cal, cls, query, refs, local, dev
                    )
                    points, _ = scored[selected_arm]
                else:
                    query = frame.transform_points(query)
                    scored = real._score_query(
                        base=base,
                        heads=heads,
                        checkpoint=head_payload,
                        calibration=normal_cal,
                        selection={"point_candidate": "k16_twohop_mean_z"},
                        class_name=cls,
                        query=query,
                        references=refs,
                        reference_batch=reference_batch,
                        device=dev,
                    )
                    points = scored[selected_arm]["point"]
                point_y.append(labels[index])
                point_s.append(points)
                object_y.append(row.object_label)
                object_s.append(float(np.max(points)))
            per_class[cls] = {
                "point": binary_metrics(np.concatenate(point_y), np.concatenate(point_s)),
                "object": binary_metrics(object_y, object_s),
                "objects": len(rows),
            }
    if observed != set(expected):
        raise ValueError("not all declared test queries were evaluated")
    macro = {
        level + "_" + metric: float(np.mean([r[level][metric] for r in per_class.values()]))
        for level in ("point", "object")
        for metric in ("auroc", "ap")
    }
    result = {
        "status": "COMPLETE" if num_points == 16384 else "DIAGNOSTIC_COMPLETE",
        "paper_eligible": False,
        "benchmark_point_count": num_points == 16384,
        "validation_note": "Full split, checkpoint lineage and protocol audit required before paper use.",
        "num_points": num_points,
        "dataset": dataset,
        "classes": classes,
        "recipe": recipe,
        "score_output": score_output,
        "selected_arm": selected_arm,
        "point_rule": "k16_twohop_mean_z",
        "object_rule": "point_k16_max",
        "per_class": per_class,
        "macro": macro,
        "checkpoint_sha256": {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in [("normal", base_checkpoint), ("head", head_checkpoint)]
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
    return result


def _real_frame(processed, reference_root, cls, samples, refs):
    """Rebuild the training frame from ordered raw-replay references only."""
    from core.detection.flow_canonical_offset_repair import build_reference_patch_frame
    from core.detection.io import load_point_cloud
    from .preprocess import check_indices, index_digest

    ids = json.loads((reference_root / "manifest.json").read_text())["reference_ids"]
    train = {
        row["stem"] + "_aligned": row
        for row in samples
        if row["class_name"] == cls and row["split"] == "train"
    }
    if len(ids) != 4 or len(train) != 4 or set(ids) != set(train):
        raise ValueError(f"{cls}: expected the four recorded training references")
    raw = []
    for name in ids:
        row = train[name]
        path = processed / "aligned" / cls / "train" / f"{name}_norm.ply"
        xyz = load_point_cloud(path)
        fps = processed / "fps" / cls / "train" / f"{name}.fps_{refs.shape[1]}.npy"
        idx = check_indices(np.load(fps, allow_pickle=False), len(xyz), refs.shape[1])
        if xyz_digest(xyz) != row["processed_xyz_sha256"] or index_digest(idx) != row["fps_sha256"]:
            raise ValueError(f"{cls}: reference coordinates or sampling changed")
        raw.append(xyz[idx])
    center = np.mean(np.stack([x.mean(axis=0) for x in raw]), axis=0).astype(np.float32)
    frame = build_reference_patch_frame(center, np.stack(raw), reference_object_center=center)
    if not np.array_equal(np.stack([frame.transform_points(x) for x in raw]), refs):
        raise ValueError(f"{cls}: reference frame differs from the training pool")
    return frame
