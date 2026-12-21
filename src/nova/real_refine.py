"""Refine a Real3D model with regenerated normals or the recorded normal quantiles."""

import argparse
import hashlib
import json
import random
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from core.detection.flow_canonical_offset_repair import build_reference_patch_frame
from core.detection.tail_calibration import LCOConditionalTailCalibration
from core.training import gradients, refinement
from core.training.digests import _model_state_sha256
from core.training.optimizer import StageBCosineAdamW
from entries.refine_real3d_geometry import normal_triplet_loss
from .preprocess import load_xyz
from .real_normal import CLASSES, SEED, batch

CALIBRATION_SEED = 20260925
QUANTILES_SHA256 = "d900632910e4a7e2ed3ae301adfbf3069f8f22a0b1aa0c6f77d90227dde8dade"


def recorded_quantiles(state):
    """Only replay the published calibration on its original Stage A model."""
    raw = files("nova").joinpath("resources/real3d_normal_quantiles.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != QUANTILES_SHA256:
        raise ValueError("Real3D calibration record checksum mismatch")
    record = json.loads(raw)
    if _model_state_sha256(state) != record["parent_model_state_sha256"]:
        raise ValueError(
            "Stage A differs from the recorded model. Use --calibration with fresh normals."
        )
    return LCOConditionalTailCalibration.from_mapping(record["calibration"])


def schedule(epoch):
    rows = []
    for ci in range(12):
        row = list(range(128))
        np.random.default_rng(SEED + 1009 * epoch + 7919 * ci + 1000003).shuffle(row)
        rows.append(row)
    classes = list(range(12))
    random.Random(SEED + 17 * epoch + 37).shuffle(classes)
    return [(ci, rows[ci][j]) for j in range(128) for ci in classes]


def variants(processed, pool, output):
    """Eight fixed samples per carrier, separate from the fit queries."""
    output.mkdir(parents=True)
    for ci, c in enumerate(CLASSES):
        root = pool / c / "references"
        ids = json.loads((root / "manifest.json").read_text())["reference_ids"]
        dense = [
            load_xyz(processed / "aligned" / c / "train" / (name + "_norm.ply")) for name in ids
        ]
        raw = [
            x[np.load(processed / "fps" / c / "train" / (name + ".fps_16384.npy"))]
            for name, x in zip(ids, dense)
        ]
        center = np.mean(np.stack([x.mean(axis=0) for x in raw]), axis=0).astype(np.float32)
        frame = build_reference_patch_frame(center, np.stack(raw), reference_object_center=center)
        refs = np.load(root / "xyz.npy")
        if not np.array_equal(refs, np.stack([frame.transform_points(x) for x in raw])):
            raise ValueError("unexpected Real3D reference frame")
        trees = [cKDTree(x) for x in refs]
        xyz = []
        local = []
        cross = []
        for ri, points in enumerate(dense):
            cloud = frame.transform_points(points)
            for j in range(8):
                rng = np.random.default_rng(CALIBRATION_SEED + 7919 * ci + 1009 * ri + j)
                q = cloud[rng.choice(len(cloud), 16384, replace=False)]
                xyz.append(q)
                local.append(cKDTree(q).query(q, k=16, workers=2)[1].astype(np.uint16))
                cross.append(
                    np.stack([t.query(q, k=4, workers=2)[1].astype(np.uint16) for t in trees])
                )
        np.savez(
            output / (c + ".npz"), xyz=np.stack(xyz), local=np.stack(local), cross=np.stack(cross)
        )
        print("Calibration variants", c, flush=True)


@torch.inference_mode()
def calibrate(model, cells, calibration, device):
    model.eval()
    values = []
    for c, cell in zip(CLASSES, cells):
        with np.load(calibration / (c + ".npz"), allow_pickle=False) as f:
            cal = {**cell, **dict(f)}
        for j in range(0, 32, 4):
            raw = refinement._raw_tail(
                refinement._model_output(model, batch(cal, list(range(j, j + 4)), device))
            )
            values.append(raw[..., ::8].cpu().numpy().ravel())
    x = np.concatenate(values).astype(np.float64)
    if not np.isfinite(x).all() or len(x) != 12 * 32 * 2048:
        raise ValueError("invalid normal calibration")
    return LCOConditionalTailCalibration(
        q90=float(np.quantile(x, 0.90)), q99=float(np.quantile(x, 0.99))
    )


def refine(pool, initial, calibration, output, smoke, *, replay_quantiles=False):
    if (calibration is None) != replay_quantiles:
        raise ValueError("Select exactly one normal calibration source")
    checkpoint = torch.load(initial, map_location="cpu", weights_only=True)
    if (
        checkpoint["classes"] != CLASSES
        or checkpoint["stage_a_updates"] != 768
        or checkpoint["learned_checkpoint_weights_loaded"]
        or checkpoint["official_labels_loaded"]
    ):
        raise ValueError("expected a fresh four-epoch initial model")
    if replay_quantiles:
        cal = recorded_quantiles(checkpoint["model_state"])
        provenance = dict(
            calibration_source="recorded_normal_quantiles",
            calibration_seed=None,
            calibration_record_sha256=QUANTILES_SHA256,
        )
    else:
        provenance = dict(
            calibration_source="regenerated_train_variants", calibration_seed=CALIBRATION_SEED
        )
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    cells = []
    clean = []
    for c in CLASSES:
        cells.append(
            {
                k: np.load(pool / c / (k + ".npy"), mmap_mode="r", allow_pickle=False)
                for k in ("xyz", "local", "cross", "references/xyz", "references/local")
            }
        )
        clean.append(json.loads((pool / c / "manifest.json").read_text())["clean_order"])
    device = torch.device("cuda")
    sigma = 0.0062600793316960335
    model = gradients.LeaveCenterOutEquivariantCovarianceField(
        gradients.MODEL_CONFIG, baseline_sigma=sigma
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    torch.cuda.reset_peak_memory_stats()
    if not replay_quantiles:
        cal = calibrate(model, cells, calibration, device)
    optimizer = StageBCosineAdamW(model.parameters())
    history = []
    model.train()
    for epoch in range(1, 9):
        t = time.monotonic()
        steps = schedule(epoch)
        total = 0.0
        for start in range(0, len(steps), 8):
            optimizer.zero_grad()
            for ci, j in steps[start : start + 8]:
                if j < 64:
                    ids = [
                        clean[ci][j],
                        clean[ci][(j + 17 * epoch) % 64],
                        64 + (j + 17 * (epoch - 1)) % 64,
                    ]
                    loss_fn = normal_triplet_loss
                else:
                    ids = [j]
                    loss_fn = refinement._scan_loss
                result = refinement._model_output(model, batch(cells[ci], ids, device))
                loss, _ = loss_fn(result, cal)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite refinement loss")
                (loss / 8).backward()
                total += float(loss.detach()) / 8
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if smoke:
                (output / "smoke.json").write_text(
                    json.dumps(
                        dict(
                            peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                            loss=total,
                            points=16384,
                            logical_batch=8,
                            calibration=cal.as_dict(),
                            **provenance,
                        )
                    )
                )
                return
        history.append(
            dict(
                epoch=epoch,
                updates=len(optimizer.used_learning_rates),
                loss=total / 192,
                seconds=time.monotonic() - t,
            )
        )
        print(history[-1], flush=True)
        torch.save(
            dict(
                model_state=model.state_dict(),
                optimizer=optimizer.state_dict(),
                history=history,
                calibration=cal.as_dict(),
                **provenance,
            ),
            output / f"epoch{epoch}.pt",
        )
    torch.save(
        dict(
            model_state=model.state_dict(),
            model_config=gradients.MODEL_CONFIG.as_dict(),
            baseline_sigma=sigma,
            classes=CLASSES,
            status="COMPLETE",
            arm="normal",
            stage_a_updates=768,
            stage_b_updates=len(optimizer.used_learning_rates),
            initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
            calibration=cal.as_dict(),
            **provenance,
            official_labels_loaded=False,
            anomaly_members_loaded=False,
            learned_checkpoint_weights_loaded=False,
            history=history,
        ),
        output / "final.pt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, keys in [
        ("variants", ("pool", "processed", "output")),
        ("refine", ("pool", "initial", "output")),
    ]:
        cmd = sub.add_parser(action)
        for k in keys:
            cmd.add_argument("--" + k, type=Path, required=True)
        if action == "refine":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--calibration", type=Path, help="Normal variants directory")
            source.add_argument(
                "--replay-quantiles",
                action="store_true",
                help="Reuse the two recorded normal quantiles after checking Stage A weights",
            )
            cmd.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args())
    op = args.pop("action")
    (variants if op == "variants" else refine)(**args)


if __name__ == "__main__":
    main()
