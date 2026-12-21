"""Run the 32-pair benchmark from official point clouds and recorded preprocessing."""

import argparse
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from .protocol import classes_for
from .replay import BUNDLES

SEEDS = (20260915, 20260916, 20260917)
RELEASE = "https://github.com/keepkeen/NOVA/releases/download/replay-v1"
METRICS = ("object_auroc", "object_ap", "point_auroc", "point_ap")


def download(directory, name, digest):
    """Keep verified files intact, including when an interrupted transfer is retried."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {path}. Move it aside before retrying.")
        return
    url = f"{RELEASE}/{name}"
    print(f"Fetching {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        part = Path(tmp) / name
        check = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as source, part.open("xb") as target:
            while block := source.read(1024 * 1024):
                check.update(block)
                target.write(block)
        if check.hexdigest() != digest:
            raise ValueError(f"Download failed checksum verification: {name}")
        part.replace(path)


def fetch(dataset, directory):
    download(directory, f"{dataset}-replay-v1.zip", BUNDLES[dataset][0])
    if dataset == "real3d":
        from .real_normal import SAMPLING_SHA256

        download(directory, "real3d-normal-sampling-v1.zip", SAMPLING_SHA256)


def recipe(dataset, seed):
    if dataset == "real3d":
        return f"soft_broad__rich_explicit_loo_nodisp__count32__scan__seed{seed}"
    return "soft_broad__rich__count32__scan"


def summarize(dataset, output):
    """Recompute class means, then average the three independently fitted heads."""
    expected = set(classes_for(dataset))
    results = {}
    counts = None
    normal = None
    for seed in SEEDS:
        row = json.loads((output / f"metrics_{seed}.json").read_text())
        per_class = row["per_class"]
        objects = {c: v["objects"] for c, v in per_class.items()}
        if (
            row["status"] != "COMPLETE"
            or row["dataset"] != dataset
            or row["num_points"] != 16384
            or row["recipe"] != recipe(dataset, seed)
            or row["score_output"] != "scoring"
            or row["object_rule"] != "point_k16_max"
            or row["point_rule"] != "k16_twohop_mean_z"
            or set(per_class) != expected
            or any(n <= 0 for n in objects.values())
            or sum(objects.values()) != BUNDLES[dataset][1]
            or (counts is not None and counts != objects)
            or (normal is not None and normal != row["checkpoint_sha256"]["normal"])
        ):
            raise ValueError(f"Unexpected evaluation protocol for seed {seed}")
        normal = row["checkpoint_sha256"]["normal"]
        counts = objects
        results[seed] = {}
        for key in METRICS:
            level, metric = key.split("_")
            values = [item[level][metric] for item in per_class.values()]
            value = statistics.mean(values)
            # Average precision for an all-positive class can round to 1 + one ulp.
            if not all(-1e-12 <= x <= 1 + 1e-12 for x in values) or not math.isclose(
                value, row["macro"][key], rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(f"Inconsistent {key} for seed {seed}")
            results[seed][key] = value
    macro = {k: statistics.mean(r[k] for r in results.values()) for k in METRICS}
    return dict(dataset=dataset, normal_sha256=normal, per_seed=results, macro=macro)


def commands(dataset, data, bundles, root, calibration):
    """Build the same argument lists for dry runs and real executions."""

    def stage(name, *args):
        return ["nova", "run", "--dataset", dataset, name, "--", *args]

    real = dataset == "real3d"
    inputs, pool = root / "processed", root / "pool"
    base = root / "normal" / "final.pt"
    bank, panel, cache = root / "bank", root / "panel", root / "cache"
    yield (
        "inputs",
        [
            "nova.replay",
            "--dataset",
            dataset,
            "--data-root",
            data,
            "--bundle",
            bundles / f"{dataset}-replay-v1.zip",
            "--output",
            inputs,
        ],
    )
    if real:
        yield (
            "pool",
            [
                "nova.real_normal",
                "prepare",
                "--processed",
                inputs,
                "--bundle",
                bundles / "real3d-normal-sampling-v1.zip",
                "--output",
                pool,
            ],
        )
        yield "initial", ["nova.real_normal", "fit", "--pool", pool, "--output", root / "initial"]
        source = ["--replay-quantiles"]
        if calibration == "regenerated":
            yield (
                "variants",
                [
                    "nova.real_refine",
                    "variants",
                    "--processed",
                    inputs,
                    "--pool",
                    pool,
                    "--output",
                    root / "variants",
                ],
            )
            source = ["--calibration", root / "variants"]
        yield (
            "normal",
            [
                "nova.real_refine",
                "refine",
                "--pool",
                pool,
                "--initial",
                root / "initial" / "epoch4.pt",
                *source,
                "--output",
                base.parent,
            ],
        )
    else:
        yield (
            "pool",
            stage(
                "prepare",
                "--aligned-root",
                inputs / "aligned",
                "--fps-root",
                inputs / "fps",
                "--output-root",
                pool,
                "--query-workers",
                "4",
            ),
        )
        config = Path(__file__).parent / "resources" / "normal_model.json"
        yield (
            "normal",
            stage(
                "fit-normal",
                "--pool-root",
                pool,
                "--model-config",
                config,
                "--output-root",
                base.parent,
                "--device",
                "cuda",
                "--epochs",
                "8",
                "--updates-per-epoch",
                "192",
                "--seed",
                "20260820",
            ),
        )
    yield "bank", stage("residual-bank", "--pool-root", pool, "--output-root", bank)
    yield (
        "panel",
        stage(
            "synthesize",
            "--main-only",
            "--pool-root",
            pool,
            "--bank-root",
            bank,
            "--output-root",
            panel,
            "--device",
            "cuda",
        ),
    )
    yield (
        "cache",
        stage(
            "cache-real" if real else "cache-asn",
            "--pool-root",
            pool,
            "--panel-root",
            panel,
            "--base-checkpoint",
            base,
            "--output-root",
            cache,
            *(["--explicit-loo", "--arms", "soft_broad"] if real else []),
        ),
    )
    heads = root / "heads.pt"
    if real:
        yield (
            "heads",
            stage("fit-head-real", "--cache-root", cache, "--output", heads, "--epochs", "8"),
        )
    for seed in SEEDS:
        if not real:
            heads = root / f"head_{seed}.pt"
            yield (
                f"head_{seed}",
                stage(
                    "fit-head-asn",
                    "--cache-root",
                    cache,
                    "--seed",
                    str(seed),
                    "--output",
                    heads,
                    "--epochs",
                    "8",
                ),
            )
        yield (
            f"test_{seed}",
            [
                "nova",
                "evaluate",
                "--dataset",
                dataset,
                "--pool-root",
                pool,
                "--processed-root",
                inputs,
                "--base-checkpoint",
                base,
                "--head-checkpoint",
                heads,
                "--recipe",
                recipe(dataset, seed),
                "--score-output",
                "scoring",
                "--device",
                "cuda",
                "--output",
                root / f"metrics_{seed}.json",
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=BUNDLES, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundles", type=Path, default=Path("artifacts/replay-v1"))
    parser.add_argument(
        "--calibration",
        choices=["recorded", "regenerated"],
        help="Required for Real3D training only",
    )
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print all commands without writing files"
    )
    parser.add_argument("--stop-after", help="Stop after a named stage, e.g. initial or normal")
    parser.add_argument("--resume", action="store_true", help="Continue after a completed stage")
    args = parser.parse_args()
    if args.download_only:
        if args.dry_run:
            parser.error("Choose --dry-run or --download-only")
        fetch(args.dataset, args.bundles)
        return
    if not args.data_root or not args.output:
        parser.error("Specify --data-root and --output")
    if (args.dataset == "real3d") != bool(args.calibration):
        parser.error("Specify --calibration recorded or regenerated for Real3D only")
    root = args.output.resolve()
    data = args.data_root.resolve()
    bundles = args.bundles.resolve()
    plan = list(commands(args.dataset, data, bundles, root, args.calibration))
    if args.stop_after and args.stop_after not in dict(plan):
        parser.error("Unknown stage. Choose from: " + ", ".join(dict(plan)))
    spec = {name: list(map(str, cmd)) for name, cmd in plan}
    if args.dry_run:
        for name, cmd in spec.items():
            print(name, shlex.join([sys.executable, "-m", *cmd]))
        return
    if not data.is_dir():
        parser.error(f"Dataset root missing: {data}")
    metadata = root / "run.json"
    if args.resume:
        if json.loads(metadata.read_text()) != spec:
            parser.error(
                "Run paths or protocol changed. Use the original arguments or a new output."
            )
    else:
        if root.exists():
            parser.error("Output exists. Use a new path or --resume after a completed stage.")
        root.mkdir(parents=True)
        metadata.write_text(json.dumps(spec, indent=2))
    fetch(args.dataset, bundles)
    for name, cmd in spec.items():
        done = root / f"{name}.done"
        if not done.exists():
            if name == "pool" and args.dataset == "asn":
                # An implicit CPU fallback can change the synthetic scan sampling order.
                import torch
                from torch_cluster import fps
                from torch_geometric.nn import fps as pyg_fps

                if not torch.cuda.is_available() or not callable(fps) or not callable(pyg_fps):
                    parser.error("ASN needs CUDA and matching PyG / torch-cluster wheels")
            lock = root / f"{name}.started"
            if lock.exists():
                parser.error(
                    f"Unfinished or active stage {name}. Inspect the run before retrying in a new directory."
                )
            with lock.open("x") as f:
                f.write(str(os.getpid()))
            print(f"[{name}] {shlex.join(cmd)}", flush=True)
            subprocess.run([sys.executable, "-u", "-m", *cmd], check=True)
            lock.rename(done)
        if name == args.stop_after:
            return
    summary = summarize(args.dataset, root)
    summary["normal_calibration"] = args.calibration
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["macro"], indent=2))


if __name__ == "__main__":
    main()
