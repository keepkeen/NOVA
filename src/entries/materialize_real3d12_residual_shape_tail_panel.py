#!/usr/bin/env python3
"""Materialize residual replay/interpolation/shape-tail and curriculum arms."""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart import weighted_quantile  # noqa: E402
from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    SupportSeparatedNormalResidualChart,
    fixed_residual_shape_decomposition,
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
    _training_indices,
    _write_json,
)
from entries.materialize_real3d12_residual_tail_panel import (  # noqa: E402
    SEVERITY_SCHEDULE,
    SUPPORT_SCHEDULE,
    _main_specs,
    _normal_geometry,
    _profile_from_code,
)
from entries.materialize_real3d12_tail_contrast_panel import (  # noqa: E402
    _load_residual_chart,
)

TRAIN_ARMS = (
    "residual_replay",
    "residual_interpolation",
    "residual_shape_tail",
    "residual_broad_curriculum",
    "residual_dual_band",
)
CHALLENGE_ARM = "hard_heldout_residual"
BROAD_SEVERITY_SCHEDULE = ("subtle",) * 10 + ("medium",) * 16 + ("strong",) * 6
DUAL_TAIL_SCHEDULE = ("subtle",) * 8 + ("medium",) * 6 + ("strong",) * 2
DUAL_BROAD_SCHEDULE = ("subtle",) * 5 + ("medium",) * 8 + ("strong",) * 3
HARD_SEVERITY_FACTORS = (0.05, 0.10, 0.20)


def _robust_scale(code: np.ndarray) -> np.ndarray:
    median = np.median(code, axis=0)
    scale = 1.4826 * np.median(np.abs(code - median), axis=0)
    fallback = np.std(code, axis=0)
    return np.where(scale > 1.0e-5, scale, np.maximum(fallback, 1.0e-5)).astype(np.float32)


def _scaled_distance(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> float:
    return float(np.linalg.norm((left - right) / scale))


def _same_context_pairs(selected: np.ndarray, context: int) -> list[tuple[int, int, int]]:
    if len(selected) not in (2, 3):
        raise RuntimeError(f"context {context}: expected two or three training targets")
    return [
        (int(first), int(second), int(context))
        for first, second in combinations(selected.tolist(), 2)
    ]


@torch.inference_mode()
def _style_bank(
    chart: SupportSeparatedNormalResidualChart,
    payload: dict[str, object],
    bank_root: Path,
    class_name: str,
    device: torch.device,
) -> dict[str, object]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    classes = [str(value) for value in payload["diagnostics"]["classes"]]
    indices = _training_indices(events, payload, classes.index(class_name))
    code_rows, amplitude_rows = [], []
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
        code = weighted_ridge_code(
            basis,
            weight,
            decomposition["normalized_residual_shape"],
            ridge=chart.config.ridge,
        )
        code_rows.append(code.cpu().numpy())
        amplitude_rows.append(decomposition["full_amplitude"].cpu().numpy())
    code = np.concatenate(code_rows).astype(np.float32)
    amplitude = np.concatenate(amplitude_rows).astype(np.float32)
    context_id = events["context_id"][indices]
    pairs = []
    for context in np.unique(context_id).tolist():
        selected = np.flatnonzero(context_id == int(context))
        try:
            pairs.extend(_same_context_pairs(selected, int(context)))
        except RuntimeError as error:
            raise RuntimeError(f"{class_name} {error}") from error
    scale = _robust_scale(code)
    distance = np.asarray(
        [_scaled_distance(code[first], code[second], scale) for first, second, _ in pairs],
        dtype=np.float32,
    )
    d90, d99 = float(np.quantile(distance, 0.90)), float(np.quantile(distance, 0.99))
    return {
        "code": code,
        "pairs": pairs,
        "robust_scale": scale,
        "shape_severity": tail_gap_severity(d90, d99),
        "physical_severity": tail_gap_severity(
            float(np.quantile(amplitude, 0.90)),
            float(np.quantile(amplitude, 0.99)),
        ),
        "pair_distance": distance,
        "events": int(len(indices)),
    }


def _sample_codes(
    styles: dict[str, object],
    severity_name: str,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    code = np.asarray(styles["code"], dtype=np.float32)
    pairs = list(styles["pairs"])
    first, second, context = pairs[int(rng.integers(0, len(pairs)))]
    if bool(rng.integers(0, 2)):
        first, second = second, first
    fraction = float(rng.uniform(0.0, 1.0))
    replay = code[first]
    interpolation = (1.0 - fraction) * code[first] + fraction * code[second]
    pair_distance = _scaled_distance(code[first], code[second], np.asarray(styles["robust_scale"]))
    target_distance = float(styles["shape_severity"][severity_name])
    alpha = target_distance / max(pair_distance, 1.0e-8)
    extrapolation = code[first] + alpha * (code[first] - code[second])
    return (
        {
            "replay": np.asarray(replay, dtype=np.float32),
            "interpolation": np.asarray(interpolation, dtype=np.float32),
            "shape_tail": np.asarray(extrapolation, dtype=np.float32),
        },
        {
            "context_id": int(context),
            "first": int(first),
            "second": int(second),
            "fraction": fraction,
            "pair_distance": pair_distance,
            "shape_target_distance": target_distance,
            "shape_alpha": float(alpha),
        },
    )


def _broad_severity(physical: dict[str, float]) -> dict[str, float]:
    a99 = float(physical["a99"])
    return {
        "subtle": a99 + 0.5,
        "medium": a99 + 1.0,
        "strong": a99 + 1.5,
        "a90": float(physical["a90"]),
        "a99": a99,
    }


@torch.inference_mode()
def _hard_challenge(
    bank_root: Path,
    class_name: str,
    carriers: np.ndarray,
    normals: list[np.ndarray],
    spacing: np.ndarray,
    heldout_carrier: int,
    physical_severity: dict[str, float],
    *,
    ridge: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    indices = np.flatnonzero(events["source_index"] == int(heldout_carrier))
    relative = torch.from_numpy(events["relative_xyz_event"][indices]).to(device, torch.float32)
    window = torch.from_numpy(events["window"][indices]).to(device, torch.float32)
    target = torch.from_numpy(events["signed_normal_residual"][indices]).to(device, torch.float32)
    valid = torch.from_numpy(events["valid_correspondence"][indices]).to(device, torch.bool)
    weight = window * valid.to(window.dtype)
    decomposition = fixed_residual_shape_decomposition(
        relative,
        weight,
        target,
        ridge=float(ridge),
        dimension=4,
    )
    residual = decomposition["residual"]
    low = decomposition["reconstruction"]
    denominator = weight.sum(dim=1).clamp_min(1.0e-8)
    residual_energy = ((weight * residual.square()).sum(dim=1) / denominator).sqrt()
    low_energy = ((weight * low.square()).sum(dim=1) / denominator).sqrt()
    ratio = (residual_energy / low_energy.clamp_min(1.0e-8)).cpu().numpy()
    count = max(1, int(np.ceil(0.25 * len(indices))))
    selected_local = np.argsort(-ratio, kind="stable")[:count]
    clean_rows: list[np.ndarray] = []
    displacement_rows: dict[str, list[np.ndarray]] = {CHALLENGE_ARM: []}
    target_rows: dict[str, list[np.ndarray]] = {CHALLENGE_ARM: []}
    schedule = []
    normalized = decomposition["normalized_residual_shape"].cpu().numpy()
    for sample_index, local_index in enumerate(selected_local.tolist()):
        raw_index = int(indices[local_index])
        support = events["support_indices"][raw_index]
        emitted = events["window"][raw_index] * normalized[local_index]
        emitted_weight = events["window"][raw_index] * events["valid_correspondence"][
            raw_index
        ].astype(np.float32)
        scale = float(
            weighted_quantile(
                torch.from_numpy(np.abs(emitted)[None]).to(device),
                torch.from_numpy(emitted_weight[None]).to(device),
                0.95,
            )[0]
        )
        factor = float(HARD_SEVERITY_FACTORS[sample_index % len(HARD_SEVERITY_FACTORS)])
        severity = factor * float(physical_severity["subtle"])
        _append_displacement(
            displacement_rows,
            target_rows,
            CHALLENGE_ARM,
            carriers[heldout_carrier],
            support,
            normals[heldout_carrier][support],
            spacing[heldout_carrier],
            emitted / max(scale, 1.0e-8),
            severity,
        )
        clean_rows.append(carriers[heldout_carrier])
        schedule.append(
            {
                "sample_index": sample_index,
                "carrier_index": int(heldout_carrier),
                "target_index": int(events["target_index"][raw_index]),
                "context_id": int(events["context_id"][raw_index]),
                "center_index": int(events["center_index"][raw_index]),
                "support_points": int(len(support)),
                "residual_to_low_energy_ratio": float(ratio[local_index]),
                "severity_factor": factor,
                "severity": severity,
            }
        )
    return (
        np.asarray(clean_rows, dtype=np.float32),
        np.asarray(displacement_rows[CHALLENGE_ARM], dtype=np.float32),
        np.asarray(target_rows[CHALLENGE_ARM], dtype=np.float32),
        schedule,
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
    physical = dict(styles["physical_severity"])
    broad = _broad_severity(physical)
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
            for support_points in {int(row["support_points"]), 512}:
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
    for spec in specs:
        sample_index = int(spec["sample_index"])
        carrier_index = int(spec["carrier_index"])
        center = int(spec["center_index"])
        sign = float(spec["sign"])
        tail_name = str(SEVERITY_SCHEDULE[sample_index])
        codes, code_metadata = _sample_codes(styles, tail_name, rng)
        arm_contract = {
            "residual_replay": (
                codes["replay"],
                int(spec["support_points"]),
                float(physical[tail_name]),
            ),
            "residual_interpolation": (
                codes["interpolation"],
                int(spec["support_points"]),
                float(physical[tail_name]),
            ),
            "residual_shape_tail": (
                codes["shape_tail"],
                int(spec["support_points"]),
                float(physical[tail_name]),
            ),
            "residual_broad_curriculum": (
                codes["interpolation"],
                512,
                float(broad[BROAD_SEVERITY_SCHEDULE[sample_index]]),
            ),
        }
        if sample_index < 16:
            dual_name = DUAL_TAIL_SCHEDULE[sample_index]
            dual_support = int(SUPPORT_SCHEDULE[sample_index % len(SUPPORT_SCHEDULE)])
            dual_severity = float(physical[dual_name])
            dual_band = "tail"
        else:
            dual_name = DUAL_BROAD_SCHEDULE[sample_index - 16]
            dual_support = 512
            dual_severity = float(broad[dual_name])
            dual_band = "broad"
        arm_contract["residual_dual_band"] = (
            codes["interpolation"],
            dual_support,
            dual_severity,
        )
        arm_rows = {}
        for arm, (code, support_points, severity) in arm_contract.items():
            support, relative, normal_event, window = geometry_cache[
                (carrier_index, center, int(support_points))
            ]
            relative_tensor = torch.from_numpy(relative[None]).to(device)
            normal_tensor = torch.from_numpy(normal_event[None]).to(device)
            window_tensor = torch.from_numpy(window[None]).to(device)
            basis = chart(relative_tensor, normal_tensor, window_tensor)["basis"]
            profile, modes = _profile_from_code(chart, basis, code, window_tensor)
            _append_displacement(
                displacement_rows,
                target_rows,
                arm,
                carriers[carrier_index],
                support,
                normals[carrier_index][support],
                spacing[carrier_index],
                sign * profile,
                float(severity),
            )
            arm_rows[arm] = {
                "support_points": int(support_points),
                "severity": float(severity),
                "observable_modes": int(modes),
            }
        clean_rows.append(carriers[carrier_index])
        schedule_rows.append(
            {
                **spec,
                **code_metadata,
                "dual_band": dual_band,
                "arms": arm_rows,
            }
        )
    challenge_arrays: dict[str, np.ndarray] = {}
    challenge_schedule: list[dict[str, object]] = []
    if int(args.heldout_carrier) >= 0:
        challenge = _hard_challenge(
            args.bank_root,
            class_name,
            carriers,
            normals,
            spacing,
            int(args.heldout_carrier),
            physical,
            ridge=chart.config.ridge,
            device=device,
        )
        challenge_arrays = {
            "challenge_clean_xyz": challenge[0],
            f"{CHALLENGE_ARM}_displacement": challenge[1],
            f"{CHALLENGE_ARM}_target": challenge[2],
        }
        challenge_schedule = challenge[3]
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
        "format": "real3d12_residual_shape_tail_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "anomaly_labels_loaded": False,
        "heldout_carrier": (int(args.heldout_carrier) if int(args.heldout_carrier) >= 0 else None),
        "arms": list(TRAIN_ARMS),
        "challenge_arm": CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None,
        "physical_severity": physical,
        "broad_severity": broad,
        "shape_severity": styles["shape_severity"],
        "shape_pair_distance": {
            "median": float(np.median(styles["pair_distance"])),
            "p90": float(np.quantile(styles["pair_distance"], 0.90)),
            "p99": float(np.quantile(styles["pair_distance"], 0.99)),
        },
        "samples": len(specs),
        "schedule": schedule_rows,
        "challenge_schedule": challenge_schedule,
    }
    _write_json(class_root / "manifest.json", manifest)
    print(
        f"[residual-shape-tail-panel] fold={args.heldout_carrier} class={class_name} COMPLETE",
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
            "format": "real3d12_residual_shape_tail_panel_collection_v1",
            "classes": list(args.classes),
            "arms": list(TRAIN_ARMS),
            "challenge_arm": CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None,
            "heldout_carrier": (
                int(args.heldout_carrier) if int(args.heldout_carrier) >= 0 else None
            ),
            "samples": int(sum(int(row["samples"]) for row in rows)),
            "normal_only_generator_fit": True,
            "anomaly_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
