"""Small CPU integration, not a benchmark result or a full-budget reproduction."""

import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from nova.preprocess import run as preprocess, xyz_digest, index_digest
from nova import evaluation
from core.phase5_ad.e3_leave_center_out_covariance_field import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from core.phase5_ad.e3_lco_conditional_tail import best_reference_tail_energy
from core.phase5_ad.anomaly_evidence_branch import (
    FrozenFeatureEvidenceHead,
    AnomalyEvidenceConfig,
    rich_all_reference_feature,
    paired_anomaly_evidence_loss,
)


def test_raw_replay_scratch_training_calibration_and_evaluation(tmp_path, monkeypatch):
    torch.manual_seed(17)
    torch.set_num_threads(2)
    xyz = np.random.default_rng(17).normal(0, 0.02, (32, 3)).astype(np.float32)
    refs = np.stack([xyz + i * 0.0002 for i in range(4)])
    anomaly = xyz.copy()
    anomaly[:4, 2] += 0.01
    graph = lambda x: cKDTree(x).query(x, k=16)[1]
    local = np.stack([graph(x) for x in refs])

    def batch(queries, exclude=False):
        valid = torch.ones(1, len(queries), 4, dtype=torch.bool)
        if exclude:
            valid[:, :, 0] = False
        return {
            "query_roles": torch.from_numpy(np.stack(queries)[None]),
            "references": torch.from_numpy(refs[None]),
            "query_local_index": torch.from_numpy(np.stack([graph(q) for q in queries])[None]),
            "reference_local_index": torch.from_numpy(local[None]),
            "reference_valid": valid,
            "cross_reference_index": torch.from_numpy(
                np.stack([np.stack([cKDTree(r).query(q, k=4)[1] for r in refs]) for q in queries])[
                    None
                ]
            ),
        }

    model = LeaveCenterOutEquivariantCovarianceField(
        LeaveCenterOutCovarianceConfig(), baseline_sigma=0.0062600793316960335
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss = model.forward_training_score(**batch([xyz], True))["conditional_nll"].mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        normal = model.forward_evidence_features(**batch([xyz], True))
        tail = best_reference_tail_energy(
            normal["mahalanobis"], normal["reference_valid"], reference_dim=2
        ).flatten()
        q90 = float(torch.quantile(tail, 0.9))
        q99 = max(float(torch.quantile(tail, 0.99)), q90 + 1e-6)
        roles = model.forward_evidence_features(**batch([anomaly, xyz, xyz + 0.0001]))
        feature = rich_all_reference_feature(roles).clone()
    null = feature[0, 1:].reshape(-1, feature.shape[-1])
    mean = null.mean(0)
    std = null.std(0, unbiased=False).clamp_min(1e-5)
    head = FrozenFeatureEvidenceHead(feature.shape[-1], AnomalyEvidenceConfig())
    headopt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    normalized = (feature - mean) / std
    value = head(normalized)
    loss, _ = paired_anomaly_evidence_loss(
        value, torch.from_numpy(np.linalg.norm(anomaly - xyz, axis=1)[None])
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    headopt.step()
    with torch.no_grad():
        scores = head(normalized)[0, 1:].flatten()
        e95 = float(torch.quantile(scores, 0.95))
        e99 = float(torch.quantile(scores, 0.99))
    base_path = tmp_path / "base.pt"
    head_path = tmp_path / "head.pt"
    torch.save(
        {
            "classes": ["ashtray0"],
            "model_config": model.config.as_dict(),
            "model_state": model.state_dict(),
            "baseline_sigma": float(model.baseline_sigma),
            "official_labels_loaded": False,
            "anomaly_members_loaded": False,
            "calibration": {"q90": q90, "q99": q99},
        },
        base_path,
    )
    torch.save(
        {
            "format": "core_all_normal_evidence_ablation_checkpoint_memmap_v1",
            "status": "COMPLETE",
            "normal_base_frozen": True,
            "classes": ["ashtray0"],
            "recipes": ["smoke"],
            "head_config": AnomalyEvidenceConfig().as_dict(),
            "endpoints": {
                "smoke": {
                    "model_state": head.state_dict(),
                    "feature_mean": mean,
                    "feature_std": std,
                    "recipe": {"feature": "rich"},
                    "calibration": {"ashtray0": {"q95": e95, "q99": e99}},
                }
            },
        },
        head_path,
    )
    transform = {
        "center0": [0, 0, 0],
        "align_T": np.eye(4).tolist(),
        "norm_center": [0, 0, 0],
        "norm_scale": [1.0],
    }
    (tmp_path / "transform.json").write_text(json.dumps(transform))
    np.save(tmp_path / "fps.npy", np.arange(32, dtype=np.int64))
    mask = np.zeros(32, dtype=np.uint8)
    mask[:4] = 1
    np.save(tmp_path / "mask.npy", mask)
    rows = []
    for stem, points, label in [("normal", xyz, 0), ("defect", anomaly, 1)]:
        np.save(tmp_path / f"{stem}.npy", points)
        row = {
            "class_name": "ashtray0",
            "split": "test",
            "stem": stem,
            "object_label": label,
            "source": f"{stem}.npy",
            "fps_sha256": index_digest(np.arange(32)),
            "transform": "transform.json",
            "fps_indices": "fps.npy",
            "source_xyz_sha256": xyz_digest(points),
            "processed_xyz_sha256": xyz_digest(points),
        }
        if label:
            row["point_mask"] = "mask.npy"
        rows.append(row)
    (tmp_path / "input.json").write_text(json.dumps({"samples": rows}))
    preprocess(
        tmp_path / "input.json", tmp_path, tmp_path / "processed", ["ashtray0"], num_points=32
    )
    pool = tmp_path / "pool"
    refdir = pool / "ashtray0" / "references"
    refdir.mkdir(parents=True)
    np.save(refdir / "xyz.npy", refs)
    (pool / "manifest.json").write_text(json.dumps({"classes": ["ashtray0"]}))
    monkeypatch.setattr(evaluation, "classes_for", lambda _: ["ashtray0"])
    result = evaluation.run(
        "asn",
        tmp_path / "processed",
        pool,
        base_path,
        head_path,
        "smoke",
        tmp_path / "metrics.json",
        "cpu",
        num_points=32,
    )
    assert result["status"] == "DIAGNOSTIC_COMPLETE" and not result["paper_eligible"]
    assert result["score_output"] == "scoring" and result["selected_arm"] == "smoke__evidence_only"
    assert all(np.isfinite(v) for v in result["macro"].values())
    assert all(p.grad is None or not p.requires_grad for p in model.parameters())
