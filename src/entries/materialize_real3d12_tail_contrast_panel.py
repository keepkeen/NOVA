#!/usr/bin/env python3
"""Materialize matched self-normalized residual and Tail-Contrast arms."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    SupportSeparatedNormalResidualChart,
    fixed_residual_shape_decomposition,
    fixed_smooth_basis,
    tail_contrast_profile,
    tail_gap_severity,
    weighted_ridge_code,
)
from entries.build_real3d12_normal_residual_bank import (  # noqa: E402
    CLASSES,
    _load_carriers,
)
from entries.materialize_real3d12_no_flow_normal_residual_panel import (  # noqa: E402
    _append_displacement,
    _event_geometry_from_distance,
    _gaussian_parameters,
    _load_chart,
    _manual_profile,
    _training_indices,
    _write_json,
)
from entries.materialize_real3d12_residual_tail_panel import (  # noqa: E402
    CHALLENGE_ARM,
    _challenge_rows,
    _main_specs,
    _normal_geometry,
    _profile_from_code,
)

TRAIN_ARMS = (
    "fixed_gaussian",
    "manual",
    "learned_residual_shape",
    "tail_contrast",
    "tail_contrast_curriculum",
)


def _load_residual_chart(
    path: Path, device: torch.device
) -> tuple[SupportSeparatedNormalResidualChart, dict[str, object]]:
    model, payload = _load_chart(path, device)
    if payload.get("target_mode") != "fixed_residual_shape":
        raise RuntimeError(f"{path}: expected a self-normalized residual-shape chart")
    return model, payload


def _weighted_rms(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return ((value.square() * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0e-8)).sqrt()


@torch.inference_mode()
def _style_bank(
    chart: SupportSeparatedNormalResidualChart,
    payload: dict[str, object],
    bank_root: Path,
    class_name: str,
    device: torch.device,
) -> dict[str, np.ndarray | float | int]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    classes = [str(value) for value in payload["diagnostics"]["classes"]]
    indices = _training_indices(events, payload, classes.index(class_name))
    fixed_rows, residual_rows, amplitude_rows, ratio_rows = [], [], [], []
    for start in range(0, len(indices), 64):
        row = indices[start : start + 64]
        relative = torch.from_numpy(events["relative_xyz_event"][row]).to(device, torch.float32)
        normal = torch.from_numpy(events["normal_event"][row]).to(device, torch.float32)
        window = torch.from_numpy(events["window"][row]).to(device, torch.float32)
        target = torch.from_numpy(events["signed_normal_residual"][row]).to(device, torch.float32)
        valid = torch.from_numpy(events["valid_correspondence"][row]).to(device, torch.bool)
        weight = window * valid.to(window.dtype)
        decomposition = fixed_residual_shape_decomposition(
            relative,
            weight,
            target,
            ridge=chart.config.ridge,
            dimension=4,
        )
        basis = chart(relative, normal, window)["basis"]
        residual_code = weighted_ridge_code(
            basis,
            weight,
            decomposition["normalized_residual_shape"],
            ridge=chart.config.ridge,
        )
        fixed_rows.append(
            (decomposition["code"] / decomposition["full_amplitude"][:, None]).cpu().numpy()
        )
        residual_rows.append(residual_code.cpu().numpy())
        amplitude_rows.append(decomposition["full_amplitude"].cpu().numpy())
        ratio_rows.append(
            (
                _weighted_rms(decomposition["residual"], weight)
                / _weighted_rms(decomposition["reconstruction"], weight).clamp_min(1.0e-8)
            )
            .cpu()
            .numpy()
        )
    amplitudes = np.concatenate(amplitude_rows).astype(np.float32)
    ratios = np.concatenate(ratio_rows).astype(np.float32)
    return {
        "fixed_code": np.concatenate(fixed_rows).astype(np.float32),
        "residual_code": np.concatenate(residual_rows).astype(np.float32),
        "normal_a90": float(np.quantile(amplitudes, 0.90)),
        "normal_a99": float(np.quantile(amplitudes, 0.99)),
        "normal_rho90": float(np.quantile(ratios, 0.90)),
        "normal_rho99": float(np.quantile(ratios, 0.99)),
        "events": int(len(indices)),
    }


def _paired_interpolation(
    fixed: np.ndarray, residual: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    if len(fixed) != len(residual):
        raise ValueError("paired low/residual code banks must align")
    first, second = rng.integers(0, len(fixed), size=2)
    fraction = float(rng.uniform(0.0, 1.0))
    interpolate = lambda value: np.asarray(  # noqa: E731
        (1.0 - fraction) * value[int(first)] + fraction * value[int(second)],
        dtype=np.float32,
    )
    return (
        interpolate(fixed),
        interpolate(residual),
        {"first": int(first), "second": int(second), "fraction": fraction},
    )


@torch.inference_mode()
def _materialize_class(
    args: argparse.Namespace,
    class_name: str,
    chart: SupportSeparatedNormalResidualChart,
    payload: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    _, carriers = _load_carriers(args.pool_root, class_name)
    normals, spacing, graphs = _normal_geometry(
        carriers,
        graph_neighbours=int(args.graph_neighbours),
        normal_neighbours=int(args.normal_neighbours),
    )
    styles = _style_bank(chart, payload, args.bank_root, class_name, device)
    fixed_code = np.asarray(styles["fixed_code"])
    residual_code = np.asarray(styles["residual_code"])
    fixed_mean, fixed_covariance = _gaussian_parameters(fixed_code)
    severity = tail_gap_severity(float(styles["normal_a90"]), float(styles["normal_a99"]))
    tail_ratio = tail_gap_severity(float(styles["normal_rho90"]), float(styles["normal_rho99"]))
    rng = np.random.default_rng(
        int(args.seed)
        + 1009 * CLASSES.index(class_name)
        + 100003 * max(int(args.heldout_carrier), 0)
    )
    specs = _main_specs(rng)
    geometry_cache: dict[tuple[int, int, int], tuple[np.ndarray, ...]] = {}
    for carrier_index in range(4):
        selected = [row for row in specs if int(row["carrier_index"]) == carrier_index]
        distances = np.asarray(
            dijkstra(
                graphs[carrier_index],
                directed=False,
                indices=[int(row["center_index"]) for row in selected],
            ),
            dtype=np.float64,
        )
        for row, distance in zip(selected, distances, strict=True):
            support_points = int(row["support_points"])
            geometry_cache[(carrier_index, int(row["center_index"]), support_points)] = (
                _event_geometry_from_distance(
                    carriers[carrier_index],
                    normals[carrier_index],
                    distance,
                    int(row["center_index"]),
                    support_points,
                )
            )

    clean_rows: list[np.ndarray] = []
    displacement_rows = {arm: [] for arm in TRAIN_ARMS}
    target_rows = {arm: [] for arm in TRAIN_ARMS}
    schedule_rows = []
    observable_rows = {"residual": [], "fixed": []}
    for spec in specs:
        sample_index = int(spec["sample_index"])
        carrier_index = int(spec["carrier_index"])
        support_points = int(spec["support_points"])
        center = int(spec["center_index"])
        sign = float(spec["sign"])
        clean = carriers[carrier_index]
        support, relative, normal_event, window = geometry_cache[
            (carrier_index, center, support_points)
        ]
        relative_tensor = torch.from_numpy(relative[None]).to(device)
        normal_tensor = torch.from_numpy(normal_event[None]).to(device)
        window_tensor = torch.from_numpy(window[None]).to(device)
        residual_basis = chart(relative_tensor, normal_tensor, window_tensor)["basis"]
        fixed_basis = fixed_smooth_basis(relative_tensor, 4)
        paired_fixed, paired_residual, interpolation = _paired_interpolation(
            fixed_code, residual_code, rng
        )
        low_profile, fixed_modes = _profile_from_code(
            chart, fixed_basis, paired_fixed, window_tensor
        )
        residual_profile, residual_modes = _profile_from_code(
            chart, residual_basis, paired_residual, window_tensor
        )
        fixed_sample = rng.multivariate_normal(fixed_mean, fixed_covariance).astype(np.float32)
        fixed_profile, _ = _profile_from_code(chart, fixed_basis, fixed_sample, window_tensor)
        manual_profile = _manual_profile(
            relative,
            window,
            2.0 * np.pi * sample_index / len(specs),
            0.50,
            0.30,
            device,
        )
        ratio_name = str(spec["severity_name"])
        combined = tail_contrast_profile(
            torch.from_numpy(low_profile[None]).to(device),
            torch.from_numpy(residual_profile[None]).to(device),
            window_tensor,
            float(tail_ratio[ratio_name]),
        )
        if sample_index < 16:
            curriculum_ratio = float(tail_ratio["medium"])
            curriculum = (
                tail_contrast_profile(
                    torch.from_numpy(low_profile[None]).to(device),
                    torch.from_numpy(residual_profile[None]).to(device),
                    window_tensor,
                    curriculum_ratio,
                )["profile"][0]
                .cpu()
                .numpy()
            )
        elif sample_index < 28:
            curriculum_ratio = float(tail_ratio["strong"])
            curriculum = (
                tail_contrast_profile(
                    torch.from_numpy(low_profile[None]).to(device),
                    torch.from_numpy(residual_profile[None]).to(device),
                    window_tensor,
                    curriculum_ratio,
                )["profile"][0]
                .cpu()
                .numpy()
            )
        else:
            curriculum_ratio = None
            curriculum = residual_profile
        profiles = {
            "fixed_gaussian": fixed_profile,
            "manual": manual_profile,
            "learned_residual_shape": residual_profile,
            "tail_contrast": combined["profile"][0].cpu().numpy(),
            "tail_contrast_curriculum": curriculum,
        }
        event_severity = float(severity[ratio_name])
        for arm, profile in profiles.items():
            _append_displacement(
                displacement_rows,
                target_rows,
                arm,
                clean,
                support,
                normals[carrier_index][support],
                spacing[carrier_index],
                sign * profile,
                event_severity,
            )
        clean_rows.append(clean)
        observable_rows["residual"].append(residual_modes)
        observable_rows["fixed"].append(fixed_modes)
        schedule_rows.append(
            {
                **spec,
                "severity": event_severity,
                "tail_ratio": float(tail_ratio[ratio_name]),
                "tail_gamma": float(combined["gamma"][0]),
                "tail_ratio_realized": float(combined["realized_ratio"][0]),
                "curriculum_tail_ratio": curriculum_ratio,
                "paired_interpolation": interpolation,
            }
        )

    challenge_schedule: list[dict[str, object]] = []
    challenge_arrays: dict[str, np.ndarray] = {}
    if int(args.heldout_carrier) >= 0:
        challenge = _challenge_rows(
            carriers,
            normals,
            spacing,
            graphs[int(args.heldout_carrier)],
            int(args.heldout_carrier),
            severity,
            rng,
            minimum_normal_cosine=float(args.minimum_normal_cosine),
            minimum_valid_weight_fraction=float(args.minimum_valid_weight_fraction),
            device=device,
        )
        challenge_schedule = challenge[3]
        challenge_arrays = {
            "challenge_clean_xyz": challenge[0],
            f"{CHALLENGE_ARM}_displacement": challenge[1],
            f"{CHALLENGE_ARM}_target": challenge[2],
        }
    class_root = args.output_root / class_name
    class_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        **challenge_arrays,
    }
    for arm in TRAIN_ARMS:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
    np.savez_compressed(class_root / "samples.npz", **arrays)
    manifest = {
        "format": "real3d12_tail_contrast_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "anomaly_labels_loaded": False,
        "heldout_carrier": (int(args.heldout_carrier) if int(args.heldout_carrier) >= 0 else None),
        "arms": list(TRAIN_ARMS),
        "challenge_arm": CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None,
        "severity": severity,
        "tail_ratio": tail_ratio,
        "style_train_events": int(styles["events"]),
        "samples": len(specs),
        "schedule": schedule_rows,
        "challenge_schedule": challenge_schedule,
        "residual_chart_dim": int(chart.config.chart_dim),
        "observable_modes": {
            name: {"median": float(np.median(value)), "minimum": int(np.min(value))}
            for name, value in observable_rows.items()
        },
    }
    _write_json(class_root / "manifest.json", manifest)
    print(
        f"[tail-contrast-panel] fold={args.heldout_carrier} class={class_name} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--residual-chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--heldout-carrier", type=int, choices=(-1, 0, 1, 2, 3), default=-1)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--minimum-normal-cosine", type=float, default=0.5)
    parser.add_argument("--minimum-valid-weight-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    chart, payload = _load_residual_chart(args.residual_chart_checkpoint, device)
    rows = [
        _materialize_class(args, class_name, chart, payload, device) for class_name in args.classes
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_tail_contrast_panel_collection_v1",
            "classes": list(args.classes),
            "arms": list(TRAIN_ARMS),
            "challenge_arm": CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None,
            "heldout_carrier": (
                int(args.heldout_carrier) if int(args.heldout_carrier) >= 0 else None
            ),
            "residual_chart_dim": int(chart.config.chart_dim),
            "samples": int(sum(int(row["samples"]) for row in rows)),
            "normal_only_generator_fit": True,
            "anomaly_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
