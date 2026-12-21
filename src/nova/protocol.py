"""Enforce explicit training and evaluation scope at public entry points."""

import json
from pathlib import Path


def classes_for(dataset):
    from importlib.resources import files

    name = "asn_original40" if dataset == "asn" else "real3d"
    return json.loads(files("nova").joinpath(f"resources/{name}.json").read_text())


def require_classes(actual, expected, label):
    if (
        not isinstance(actual, list)
        or len(actual) != len(set(actual))
        or set(actual) != set(expected)
    ):
        raise ValueError(
            f"{label}: category scope does not match the selected protocol; rebuild this artifact with the selected training categories"
        )


def option(argv, name):
    if name not in argv:
        return None
    start = argv.index(name) + 1
    return argv[start] if start < len(argv) and not argv[start].startswith("--") else None


def require_manifest(root, expected, label, *, filename="manifest.json"):
    payload = json.loads((Path(root) / filename).read_text())
    require_classes(payload.get("classes"), expected, label)
    return payload


def check_checkpoint(path, expected, *, chart=False):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    classes = payload.get("classes")
    if chart and classes is None:
        classes = payload.get("diagnostics", {}).get("classes")
    require_classes(classes, expected, "checkpoint")


def prepare_stage(stage, argv, dataset):
    """Return guarded CLI arguments; never restrict only the reported averages."""
    argv = [
        piece
        for arg in argv
        for piece in (arg.split("=", 1) if arg.startswith("--") and "=" in arg else [arg])
    ]
    if "--help" in argv or "-h" in argv:
        return argv
    flags = [arg for arg in argv if arg.startswith("--")]
    if len(flags) != len(set(flags)):
        raise ValueError("duplicate options are not allowed in a scope-checked stage")
    expected = classes_for(dataset)
    if dataset == "asn" and stage.endswith("-real"):
        raise ValueError("this archived stage supports Real3D-AD only; use --dataset real3d")
    if dataset == "real3d" and stage.endswith("-asn"):
        raise ValueError("this stage is for Anomaly-ShapeNet")
    class_stages = {
        "align-asn",
        "prepare",
        "residual-bank",
        "synthesize",
        "fit-normal",
        "cache-asn",
        "cache-real",
        "evaluate-asn",
        "refine-normal-real",
    }
    if stage in class_stages:
        if "--classes" in argv:
            begin = argv.index("--classes") + 1
            end = begin
            while end < len(argv) and not argv[end].startswith("--"):
                end += 1
            require_classes(argv[begin:end], expected, "--classes")
        else:
            argv += ["--classes", *expected]
    if stage == "evaluate-asn":
        if "--dataset" not in argv:
            argv += ["--dataset", "asn"]
        elif option(argv, "--dataset") != "asn":
            raise ValueError("dataset mismatch")
    if stage == "prepare" and "--fps-contract" not in argv:
        argv += ["--fps-contract", "asn_aligned_v2_frozen"]
    for flag in ("--pool-root", "--panel-root", "--bank-root", "--cache-root"):
        path = option(argv, flag)
        if path and stage != "prepare":
            filename = (
                "loo_manifest.json"
                if stage == "fit-head-real" and flag == "--cache-root"
                else "manifest.json"
            )
            require_manifest(path, expected, flag, filename=filename)
    for flag in ("--base-checkpoint", "--head-checkpoint", "--head-checkpoints"):
        if flag not in argv:
            continue
        begin = argv.index(flag) + 1
        for value in argv[begin:]:
            if value.startswith("--"):
                break
            check_checkpoint(value, expected)
    chart = option(argv, "--chart-checkpoint")
    if chart:
        check_checkpoint(chart, expected, chart=True)
    if stage == "fit-head-asn":
        path = option(argv, "--cache-root")
        if path:
            require_manifest(Path(path) / "calibration", expected, "calibration")
        if "--arms" not in argv:
            argv += ["--arms", "soft_broad"]
        if "--recipe-names" not in argv:
            argv += ["--recipe-names", "soft_broad__rich__count32__scan"]
        if "--seed" not in argv:
            argv += ["--seed", "20260915"]
    if stage == "cache-asn":
        if "--arms" not in argv:
            argv += ["--arms", "soft_broad"]
    if stage == "fit-head-real":
        if "--arms" not in argv:
            argv += ["--arms", "soft_broad"]
        if "--counts" not in argv:
            argv += ["--counts", "32"]
        if "--seeds" not in argv:
            argv += ["--seeds", "20260915", "20260916", "20260917"]
    if stage == "fit-chart":
        if "--model-type" not in argv:
            argv += ["--model-type", "generic"]
        if "--target-mode" not in argv:
            argv += ["--target-mode", "fixed_residual_shape"]
        if "--pointwise-only" not in argv:
            argv += ["--pointwise-only"]
    if stage == "align-asn":
        from .alignment import prepare_alignment

        argv = prepare_alignment(argv, expected)
    return argv


def class_streams(classes, offset=0, contract="asn_aligned_v2_frozen"):
    # The strict subset inherited these random streams before category filtering.
    # No additional point clouds, statistics or weights are needed.

    original = classes_for("asn")
    if contract == "asn_aligned_v2_frozen" and set(classes) == set(original):
        if offset:
            raise ValueError("a full ASN40 run requires zero class-index offset")
        slots = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            14,
            17,
            18,
            19,
            21,
            22,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            35,
            38,
            39,
            40,
            41,
            42,
            44,
            45,
            46,
            47,
            49,
            50,
            51,
        ]
        ids = dict(zip(original, slots, strict=True))
        return [ids[c] for c in classes]
    return list(range(offset, offset + len(classes)))
