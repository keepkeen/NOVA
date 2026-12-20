"""Safety/protocol checks around the recovered, unchanged ASN alignment runner."""

import importlib
from pathlib import Path

from .protocol import option


def check_backend():
    try:
        module = importlib.import_module("teaserpp_python")
        module.RobustRegistrationSolver.Params()
    except Exception as exc:
        raise RuntimeError(
            "ASN alignment requires working TEASER++ Python bindings. "
            "Install the upstream dependency described in docs/ASN_ALIGNMENT.md; "
            "the release will not silently substitute RANSAC for a missing backend."
        ) from exc


def prepare_alignment(argv, classes):
    root_value = option(argv, "--root")
    out_value = option(argv, "--out")
    if not root_value or not out_value:
        raise ValueError("align-asn requires --root (original pcd directory) and --out")
    root = Path(root_value).resolve()
    out = Path(out_value).resolve()
    if root == out or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("raw data and output directories must be separate, non-nested roots")
    mode = option(argv, "--mode") or "all"
    if mode not in ("all", "train", "test"):
        raise ValueError("invalid alignment mode")
    if "--overwrite-val" in argv:
        raise ValueError("alignment refuses destructive overwrite; use a fresh output")
    if option(argv, "--align-backend") not in (None, "teaser"):
        raise ValueError("the recorded ASN protocol uses TEASER, not a replacement backend")
    for cls in classes:
        for split in ("train", "test") if mode == "all" else (mode,):
            folder = root / cls / split
            if not folder.is_dir() or not any(p.is_file() for p in folder.rglob("*")):
                raise FileNotFoundError(f"missing or empty raw split: {cls}/{split}")
    if mode in ("all", "train"):
        if out.exists():
            raise FileExistsError("alignment requires a new output directory")
    else:
        for cls in classes:
            if not (out / cls / "class_meta_train.json").is_file():
                raise FileNotFoundError(f"test alignment requires saved train metadata: {cls}")
            if (out / cls / "test").exists():
                raise FileExistsError(f"test outputs already exist: {cls}")
    check_backend()
    if "--mode" not in argv:
        argv += ["--mode", "all"]
    if "--save-ply" not in argv:
        argv += ["--save-ply"]
    return argv
