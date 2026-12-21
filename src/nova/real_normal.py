"""Replay the Real3D normal training queries and fit the initial geometry model."""

import argparse
import hashlib
import json
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from core.detection.flow_canonical_offset_repair import build_reference_patch_frame
from core.synthesis.scan_negatives import _jitter_points
from core.training import gradients
from .preprocess import check_indices, index_digest, load_xyz, xyz_digest
from .protocol import classes_for

SAMPLING_SHA256 = "fa446a1f5d88784b854c1fcfdbfe71a73397f1f046380fd7c1fe503a88300b6d"
SEED = 20260812
CLASSES = classes_for("real3d")


def _row(dense, record, idx, frame):
    if idx.shape != (16384,) or idx.max() >= len(dense):
        raise ValueError("invalid normal row indices")
    if "state" in record:
        rng = np.random.Generator(np.random.PCG64(0))
        rng.bit_generator.state = record["state"]
        dense = _jitter_points(dense, rng=rng, jitter_std=record["jitter"])
    query = frame.transform_points(dense[idx])
    if xyz_digest(query) != record["sha"]:
        raise ValueError("reconstructed normal row differs from its recorded hash")
    return query


def prepare(processed, bundle, output):
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != SAMPLING_SHA256:
        raise ValueError("unexpected training sample bundle")
    manifest = json.loads((processed / "manifest.json").read_text())
    train = {
        (r["class_name"], r["stem"] + "_aligned"): r
        for r in manifest["samples"]
        if r["split"] == "train"
    }
    if len(train) != 48:
        raise ValueError("expected 48 Real3D training objects")
    output.mkdir(parents=True)
    with zipfile.ZipFile(bundle) as z:
        info = json.loads(z.read("sampling.json"))
        for c in CLASSES:
            desc = info[c]
            folder = output / c
            refdir = folder / "references"
            refdir.mkdir(parents=True)
            dense, sampled = {}, []
            for name in desc["refs"]:
                item = train[c, name]
                cloud = load_xyz(processed / "aligned" / c / "train" / (name + "_norm.ply"))
                idx = check_indices(
                    np.load(
                        processed / "fps" / c / "train" / (name + ".fps_16384.npy"),
                        allow_pickle=False,
                    ),
                    len(cloud),
                    16384,
                )
                if (
                    xyz_digest(cloud) != item["processed_xyz_sha256"]
                    or index_digest(idx) != item["fps_sha256"]
                ):
                    raise ValueError("reference input mismatch")
                dense[name] = cloud
                sampled.append(cloud[idx])
            center = np.mean(np.stack([x.mean(axis=0) for x in sampled]), axis=0).astype(np.float32)
            frame = build_reference_patch_frame(
                center, np.stack(sampled), reference_object_center=center
            )
            refs = np.stack([frame.transform_points(x) for x in sampled])
            trees = [cKDTree(x) for x in refs]
            np.save(refdir / "xyz.npy", refs)
            np.save(
                refdir / "local.npy",
                np.stack([t.query(x, k=16)[1] for t, x in zip(trees, refs)]).astype(np.uint16),
            )
            (refdir / "manifest.json").write_text(json.dumps({"reference_ids": desc["refs"]}))
            if len(desc["rows"]) != 128 or sorted(desc["order"]) != list(range(64)):
                raise ValueError("invalid query schedule")
            samples = []
            rows = []
            for i, rec in enumerate(desc["rows"]):
                if ("state" in rec) != (i >= 64):
                    raise ValueError("expected clean rows followed by scan rows")
                idx = np.frombuffer(z.read(f"{c}/{i}.bin"), dtype="<u4")
                samples.append(_row(dense[rec["stem"]], rec, idx, frame))
                if i >= 64:
                    rows.append(
                        dict(
                            index=i,
                            scan_rank=i - 64,
                            pair_role="negative",
                            active_for_training=True,
                        )
                    )
            np.save(folder / "xyz.npy", np.stack(samples))
            local = np.stack(
                [cKDTree(q).query(q, k=16, workers=2)[1].astype(np.uint16) for q in samples]
            )
            cross = np.stack(
                [
                    np.stack([tree.query(q, k=4, workers=2)[1].astype(np.uint16) for tree in trees])
                    for q in samples
                ]
            )
            np.save(folder / "local.npy", local)
            np.save(folder / "cross.npy", cross)
            (folder / "rows.json").write_text(json.dumps({"rows": rows}))
            (folder / "manifest.json").write_text(
                json.dumps({"clean_order": desc["order"], "class_name": c})
            )
            print("Rebuilt", c, flush=True)
    (output / "manifest.json").write_text(
        json.dumps({"classes": CLASSES, "status": "COMPLETE", "official_labels_loaded": False})
    )


def order(epoch):
    rngs = [np.random.default_rng(SEED + 1009 * epoch + 7919 * i) for i in range(12)]
    rows = [g.permutation(128).tolist() for g in rngs]
    classes = list(range(12))
    random.Random(SEED + 17 * epoch).shuffle(classes)
    return [(i, rows[i][j]) for j in range(128) for i in classes]


def batch(cell, indices, device):
    def tensor(arr, dtype):
        return torch.tensor(np.asarray(arr).copy(), dtype=dtype, device=device)

    return dict(
        query_roles=tensor(cell["xyz"][indices][None], torch.float32),
        references=tensor(cell["references/xyz"][None], torch.float32),
        reference_valid=torch.ones((1, len(indices), 4), device=device, dtype=torch.bool),
        query_local_index=tensor(cell["local"][indices][None], torch.long),
        reference_local_index=tensor(cell["references/local"][None], torch.long),
        cross_reference_index=tensor(cell["cross"][indices][None], torch.long),
    )


def fit(pool, output, smoke):
    if json.loads((pool / "manifest.json").read_text())["classes"] != CLASSES:
        raise ValueError("incomplete Real3D normal pool")
    output.mkdir(parents=True)
    cells = [
        {
            k: np.load(pool / c / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("xyz", "local", "cross", "references/xyz", "references/local")
        }
        for c in CLASSES
    ]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = gradients.LeaveCenterOutEquivariantCovarianceField(
        gradients.MODEL_CONFIG, baseline_sigma=0.0062600793316960335
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    history = []
    step = 0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, 5):
        start = time.monotonic()
        model.train()
        schedule = order(epoch)
        total = 0.0
        for offset in range(0, len(schedule), 8):
            opt.zero_grad(set_to_none=True)
            for ci, j in schedule[offset : offset + 8]:
                loss = gradients._forward(model, batch(cells[ci], [j], device))[
                    "conditional_nll"
                ].mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite NLL")
                (loss / 8).backward()
                total += float(loss.detach()) / 8
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            for group in opt.param_groups:
                group["lr"] = 3e-4 * 0.5 * (1 + math.cos(math.pi * step / 768))
            opt.step()
            step += 1
            if smoke:
                (output / "smoke.json").write_text(
                    json.dumps(
                        dict(
                            peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                            loss=total,
                            points=16384,
                            logical_batch=8,
                        )
                    )
                )
                return
        history.append(
            dict(epoch=epoch, steps=step, loss=total / 192, seconds=time.monotonic() - start)
        )
        print(history[-1], flush=True)
        torch.save(
            dict(
                model_state=model.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                seed=SEED,
                classes=CLASSES,
                stage_a_updates=step,
                official_labels_loaded=False,
                learned_checkpoint_weights_loaded=False,
            ),
            output / f"epoch{epoch}.pt",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_args = sub.add_parser("prepare")
    for key in ["processed", "bundle", "output"]:
        prepare_args.add_argument("--" + key, type=Path, required=True)
    fit_args = sub.add_parser("fit")
    fit_args.add_argument("--pool", type=Path, required=True)
    fit_args.add_argument("--output", type=Path, required=True)
    fit_args.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args())
    action = args.pop("command")
    (prepare if action == "prepare" else fit)(**args)


if __name__ == "__main__":
    main()
