#!/usr/bin/env python3
"""Train E2f support-separated generic or affine Airplane Phase1 charts."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.geometry.normal_residual_chart import weighted_quantile  # noqa: E402
from core.geometry.support_residual_chart import (  # noqa: E402
    AffineOneModeNormalResidualChart,
    SupportSeparatedChartConfig,
    SupportSeparatedNormalResidualChart,
    fixed_residual_decomposition,
    fixed_residual_shape_decomposition,
    fixed_smooth_basis,
    reconstruct_basis,
    spatially_disjoint_context_split,
    weighted_huber_reconstruction_loss,
    weighted_ridge_code,
)


def _load_events(root: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    classes = [str(value) for value in manifest["classes"]]
    rows: dict[str, list[np.ndarray]] = {}
    for class_index, class_name in enumerate(classes):
        with np.load(root / class_name / "events.npz", allow_pickle=False) as archive:
            count = len(archive["context_id"])
            for name in archive.files:
                rows.setdefault(name, []).append(np.asarray(archive[name]))
            rows.setdefault("class_index", []).append(np.full(count, class_index, dtype=np.int64))
    return {name: np.concatenate(values, axis=0) for name, values in rows.items()}, classes


def _batch(
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    *,
    target_mode: str,
    ridge: float,
    fixed_dimension: int,
) -> dict[str, torch.Tensor]:
    def tensor(name: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.from_numpy(np.asarray(data[name][indices])).to(device, dtype=dtype)

    batch = {
        "relative": tensor("relative_xyz_event", torch.float32),
        "normal": tensor("normal_event", torch.float32),
        "window": tensor("window", torch.float32),
        "target": tensor("signed_normal_residual", torch.float32),
        "valid": tensor("valid_correspondence", torch.bool),
        "context_id": tensor("context_id", torch.long),
        "class_index": tensor("class_index", torch.long),
        "source_index": tensor("source_index", torch.long),
    }
    weight = batch["window"] * batch["valid"].to(batch["window"].dtype)
    amplitude = weighted_quantile(batch["target"].abs(), weight, 0.95).clamp_min(1.0e-8)
    full_target = batch["target"] / amplitude[:, None]
    if target_mode == "fixed_residual":
        decomposition = fixed_residual_decomposition(
            batch["relative"],
            weight,
            full_target,
            ridge=float(ridge),
            dimension=int(fixed_dimension),
        )
        batch["target"] = decomposition["residual"]
        batch["fixed_reconstruction"] = decomposition["reconstruction"]
        batch["residual_to_full_amplitude"] = torch.ones_like(amplitude)
    elif target_mode == "fixed_residual_shape":
        decomposition = fixed_residual_shape_decomposition(
            batch["relative"],
            weight,
            batch["target"],
            ridge=float(ridge),
            dimension=int(fixed_dimension),
        )
        batch["target"] = decomposition["normalized_residual_shape"]
        batch["fixed_reconstruction"] = decomposition["normalized_low_order"]
        batch["residual_to_full_amplitude"] = decomposition["residual_to_full_amplitude"]
    elif target_mode == "full":
        batch["target"] = full_target
        batch["fixed_reconstruction"] = torch.zeros_like(full_target)
        batch["residual_to_full_amplitude"] = torch.ones_like(amplitude)
    else:
        raise ValueError(f"unsupported target mode: {target_mode}")
    batch["full_target"] = full_target
    return batch


def _r2(prediction: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    mean = (target * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0e-8)
    residual = ((prediction - target).square() * weight).sum(dim=1)
    total = ((target - mean[:, None]).square() * weight).sum(dim=1)
    return 1.0 - residual / total.clamp_min(1.0e-8)


def _context_only_permutation(context_id: torch.Tensor) -> torch.Tensor:
    unique = torch.unique(context_id, sorted=True)
    if len(unique) < 2:
        raise RuntimeError("context-only shuffle needs at least two validation contexts")
    first = {
        int(value): int(torch.nonzero(context_id == value, as_tuple=False).flatten()[0])
        for value in unique
    }
    next_context = {
        int(value): int(unique[(index + 1) % len(unique)]) for index, value in enumerate(unique)
    }
    return torch.as_tensor(
        [first[next_context[int(value)]] for value in context_id.cpu().tolist()],
        device=context_id.device,
        dtype=torch.long,
    )


def _fit_model(model, output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]):
    if isinstance(model, AffineOneModeNormalResidualChart):
        return model.fit(
            output["mean_profile"],
            output["style_axis"],
            batch["window"],
            batch["target"],
            batch["valid"],
        )
    return model.fit(output["basis"], batch["window"], batch["target"], batch["valid"])


@torch.inference_mode()
def _evaluate(
    model,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    classes: list[str],
    device: torch.device,
    *,
    target_mode: str,
    fixed_dimension: int,
) -> dict[str, object]:
    model.eval()
    batch = _batch(
        data,
        indices,
        device,
        target_mode=target_mode,
        ridge=model.config.ridge,
        fixed_dimension=fixed_dimension,
    )
    output = model(batch["relative"], batch["normal"], batch["window"])
    fit = _fit_model(model, output, batch)
    loss = weighted_huber_reconstruction_loss(
        fit["reconstruction"],
        batch["target"],
        fit["weight"],
        epsilon=model.config.epsilon,
    )
    if target_mode in ("fixed_residual", "fixed_residual_shape"):
        learned_residual = fit["reconstruction"]
        if target_mode == "fixed_residual_shape":
            learned_residual = batch["residual_to_full_amplitude"][:, None] * learned_residual
        learned_full = batch["fixed_reconstruction"] + learned_residual
        fixed_full = batch["fixed_reconstruction"]
        learned_r2 = _r2(learned_full, batch["full_target"], fit["weight"])
        fixed_r2 = _r2(fixed_full, batch["full_target"], fit["weight"])
        residual_r2 = _r2(fit["reconstruction"], batch["target"], fit["weight"])
    else:
        learned_r2 = _r2(fit["reconstruction"], batch["target"], fit["weight"])
        fixed_basis = fixed_smooth_basis(batch["relative"], int(fixed_dimension))
        fixed_code = weighted_ridge_code(
            fixed_basis,
            fit["weight"],
            batch["target"],
            ridge=model.config.ridge,
        )
        fixed_r2 = _r2(reconstruct_basis(fixed_basis, fixed_code), batch["target"], fit["weight"])
        residual_r2 = learned_r2
    permutation = _context_only_permutation(batch["context_id"])
    shuffled_output = model(
        batch["relative"],
        batch["normal"],
        batch["window"],
        context_override=output["context"][permutation],
    )
    shuffled_fit = _fit_model(model, shuffled_output, batch)
    shuffled_reconstruction = shuffled_fit["reconstruction"]
    shuffled_target = batch["target"]
    if target_mode in ("fixed_residual", "fixed_residual_shape"):
        shuffled_residual = shuffled_reconstruction
        if target_mode == "fixed_residual_shape":
            shuffled_residual = batch["residual_to_full_amplitude"][:, None] * shuffled_residual
        shuffled_reconstruction = batch["fixed_reconstruction"] + shuffled_residual
        shuffled_target = batch["full_target"]
    shuffled_r2 = _r2(shuffled_reconstruction, shuffled_target, shuffled_fit["weight"])
    eigenvalues = fit["raw_gram_eigenvalues"]
    observable = (eigenvalues > 1.0e-4 * eigenvalues[..., -1:].clamp_min(model.config.epsilon)).sum(
        dim=-1
    )
    learned = learned_r2.cpu().numpy()
    fixed = fixed_r2.cpu().numpy()
    shuffled = shuffled_r2.cpu().numpy()
    per_source = {}
    for source in sorted(set(batch["source_index"].cpu().tolist())):
        selected = batch["source_index"] == int(source)
        values = learned_r2[selected].cpu().numpy()
        controls = fixed_r2[selected].cpu().numpy()
        per_source[str(int(source))] = {
            "median_r2": float(np.median(values)),
            "p10_r2": float(np.quantile(values, 0.10)),
            "fixed_median_r2": float(np.median(controls)),
            "median_learned_minus_fixed_r2": float(np.median(values - controls)),
        }
    return {
        "loss": float(loss.cpu()),
        "mean_r2": float(np.mean(learned)),
        "median_r2": float(np.median(learned)),
        "p10_r2": float(np.quantile(learned, 0.10)),
        "residual_median_r2": float(np.median(residual_r2.cpu().numpy())),
        "fixed_median_r2": float(np.median(fixed)),
        "median_learned_minus_fixed_r2": float(np.median(learned - fixed)),
        "learned_beats_fixed_fraction": float(np.mean(learned > fixed)),
        "context_only_shuffled_median_r2": float(np.median(shuffled)),
        "context_only_shuffle_median_r2_drop": float(np.median(learned - shuffled)),
        "raw_effective_rank_median": float(torch.median(fit["raw_effective_rank"]).cpu()),
        "raw_eigenvalue_ratio_median": float(torch.median(fit["raw_eigenvalue_ratio"]).cpu()),
        "observable_modes_median": float(torch.median(observable.float()).cpu()),
        "per_source": per_source,
        "classes": classes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-type", choices=("generic", "affine"), required=True)
    parser.add_argument("--chart-dim", type=int, default=4)
    parser.add_argument(
        "--target-mode",
        choices=("full", "fixed_residual", "fixed_residual_shape"),
        default="full",
    )
    parser.add_argument("--fixed-dimension", type=int, default=4)
    parser.add_argument("--context-hidden", type=int, default=128)
    parser.add_argument("--basis-hidden", type=int, default=128)
    parser.add_argument(
        "--pointwise-only",
        action="store_true",
        help="predict the basis from per-point geometry without pooled context",
    )
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    parser.add_argument("--validation-contexts-per-source", type=int, default=3)
    parser.add_argument("--maximum-support-overlap", type=float, default=0.10)
    parser.add_argument(
        "--heldout-carrier-index",
        type=int,
        default=None,
        help="exclude this carrier as both source and target; validate on it as source",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data, classes = _load_events(args.bank_root)
    train, validation, split = spatially_disjoint_context_split(
        class_index=data["class_index"],
        source_index=data["source_index"],
        context_id=data["context_id"],
        support_indices=data["support_indices"],
        validation_contexts_per_source=int(args.validation_contexts_per_source),
        maximum_overlap=float(args.maximum_support_overlap),
    )
    if args.heldout_carrier_index is not None:
        heldout = int(args.heldout_carrier_index)
        if not 0 <= heldout < 4:
            parser.error("heldout carrier index must be between zero and three")
        source = np.asarray(data["source_index"], dtype=np.int64)
        target = np.asarray(data["target_index"], dtype=np.int64)
        train = train[(source[train] != heldout) & (target[train] != heldout)]
        validation = np.flatnonzero(source == heldout).astype(np.int64)
        split = {
            **split,
            "carrier_holdout": heldout,
            "carrier_holdout_excludes_target": True,
            "train_events": int(len(train)),
            "validation_events": int(len(validation)),
        }
    device = torch.device(args.device)
    chart_dim = 2 if args.model_type == "affine" else int(args.chart_dim)
    config = SupportSeparatedChartConfig(
        chart_dim=chart_dim,
        context_hidden=int(args.context_hidden),
        basis_hidden=int(args.basis_hidden),
        pooled_context=not bool(args.pointwise_only),
        ridge=float(args.ridge),
    )
    if args.model_type == "affine":
        model = AffineOneModeNormalResidualChart(config).to(device)
    else:
        model = SupportSeparatedNormalResidualChart(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    history = []
    best_state = None
    best_key = (-float("inf"), -float("inf"))
    best_epoch = 0
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(train)
        losses = []
        for start in range(0, len(order), int(args.batch_size)):
            batch = _batch(
                data,
                order[start : start + int(args.batch_size)],
                device,
                target_mode=str(args.target_mode),
                ridge=float(args.ridge),
                fixed_dimension=int(args.fixed_dimension),
            )
            output = model(batch["relative"], batch["normal"], batch["window"])
            fit = _fit_model(model, output, batch)
            loss = weighted_huber_reconstruction_loss(
                fit["reconstruction"],
                batch["target"],
                fit["weight"],
                epsilon=model.config.epsilon,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = _evaluate(
            model,
            data,
            validation,
            classes,
            device,
            target_mode=str(args.target_mode),
            fixed_dimension=int(args.fixed_dimension),
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_loss": metrics["loss"],
            "validation_median_r2": metrics["median_r2"],
            "validation_p10_r2": metrics["p10_r2"],
            "validation_median_learned_minus_fixed_r2": metrics["median_learned_minus_fixed_r2"],
            "validation_context_only_shuffle_drop": metrics["context_only_shuffle_median_r2_drop"],
        }
        history.append(row)
        key = (float(metrics["median_r2"]), float(metrics["p10_r2"]))
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(json.dumps(row), flush=True)
    if best_state is None:
        raise RuntimeError("support-separated training produced no endpoint")
    model.load_state_dict(best_state, strict=True)
    diagnostics = _evaluate(
        model,
        data,
        validation,
        classes,
        device,
        target_mode=str(args.target_mode),
        fixed_dimension=int(args.fixed_dimension),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "support_separated_normal_residual_chart_checkpoint_v3",
        "status": "COMPLETE",
        "model_type": args.model_type,
        "config": config.as_dict(),
        "model_state": {name: value.cpu() for name, value in model.state_dict().items()},
        "target_normalization": (
            "residual_q95" if str(args.target_mode) == "fixed_residual_shape" else "full_q95"
        ),
        "target_mode": str(args.target_mode),
        "fixed_baseline_dimension": int(args.fixed_dimension),
        "style_basis_windowed": False,
        "window_contract": "fit_weight_and_final_emission_only",
        "geometry_conditioning": (
            "pointwise_only" if args.pointwise_only else "pointwise_plus_pooled_context"
        ),
        "split": split,
        "best_epoch": best_epoch,
        "history": history,
        "diagnostics": diagnostics,
        "seed": int(args.seed),
    }
    torch.save(payload, args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {key: value for key, value in payload.items() if key not in {"model_state"}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
