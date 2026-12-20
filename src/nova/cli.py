"""NOVA commands for synthesis, training and evaluation."""

import argparse
import json
import runpy
import sys
from pathlib import Path

STAGES = {
    "align-asn": "align_asn",
    "prepare": "prepare_residual_pool",
    "residual-bank": "build_context_bank",
    "fit-chart": "train_residual_chart",
    "synthesize": "synthesize_pairs",
    "fit-normal": "train_normal_model",
    "refine-normal-real": "refine_real3d_geometry",
    "cache-asn": "cache_asn_features",
    "cache-real": "cache_real3d_features",
    "fit-head-asn": "train_asn_head",
    "fit-head-real": "train_real3d_head",
    "evaluate-asn": "evaluate_asn",
    "evaluate-real": "evaluate_real3d",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("stages", help="list pipeline stages and their Python modules")
    prep = subs.add_parser(
        "preprocess",
        help="replay saved pose/normalization and frozen FPS without estimating a new registration",
    )
    prep.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--data-root", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--dataset", choices=["asn", "real3d"], default="asn")
    evaluate = subs.add_parser(
        "evaluate", help="score row-audited processed queries; no historical feature caches"
    )
    evaluate.add_argument("--dataset", choices=["asn", "real3d"], default="asn")
    for name in ("processed-root", "pool-root", "base-checkpoint", "head-checkpoint", "output"):
        evaluate.add_argument("--" + name, type=Path, required=True)
    evaluate.add_argument("--recipe", required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument(
        "--score-output",
        choices=["scoring", "normal", "fusion"],
        default="scoring",
        help="scoring is the main method; normal/fusion are explicit ablations",
    )
    legacy = subs.add_parser(
        "run",
        aliases=["legacy"],
        help="run a scope-checked stage; default: Anomaly-ShapeNet original 40 categories",
    )
    legacy.add_argument("--dataset", choices=["asn", "real3d"], default="asn")
    legacy.add_argument("stage", choices=STAGES)
    legacy.add_argument("args", nargs=argparse.REMAINDER)
    score = subs.add_parser(
        "score", help="spatially aggregate the calibrated scoring response and take its maximum"
    )
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--score-output", choices=["scoring", "normal", "fusion"], default="scoring")
    summary = subs.add_parser(
        "summarize", help="select current max-map metric from archived result"
    )
    summary.add_argument("--input", type=Path, required=True)
    summary.add_argument("--classes", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument(
        "--score-output", choices=["scoring", "normal", "fusion", "all"], default="scoring"
    )
    args = parser.parse_args()
    if args.command == "evaluate":
        from .evaluation import run

        run(
            args.dataset,
            args.processed_root,
            args.pool_root,
            args.base_checkpoint,
            args.head_checkpoint,
            args.recipe,
            args.output,
            args.device,
            score_output=args.score_output,
        )
        return
    if args.command == "preprocess":
        from .preprocess import run
        from .protocol import classes_for

        run(args.manifest, args.data_root, args.output, classes_for(args.dataset))
        return
    if args.command == "stages":
        print(json.dumps(STAGES, indent=2))
        return
    if args.command in ("run", "legacy"):
        from .protocol import prepare_stage

        argv = args.args[1:] if args.args[:1] == ["--"] else args.args
        argv = prepare_stage(args.stage, argv, args.dataset)
        sys.argv = [args.stage] + argv
        runpy.run_module("entries." + STAGES[args.stage], run_name="__main__")
        return
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    if args.command == "score":
        import numpy as np
        import torch

        from .scoring import score_responses

        with np.load(args.input, allow_pickle=False) as item:
            normal = torch.from_numpy(item["normal_z"]) if "normal_z" in item else None
            evidence = torch.from_numpy(item["evidence_tail"]) if "evidence_tail" in item else None
            graph = torch.from_numpy(item["local_index"])
        values = score_responses(normal, evidence, graph, output=args.score_output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(
                stream,
                score_output=args.score_output,
                **{k: v.detach().cpu().numpy() for k, v in values.items()},
            )
    else:
        from .reporting import summarize

        result = summarize(
            json.loads(args.input.read_text()),
            json.loads(args.classes.read_text()),
            score_output=args.score_output,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
