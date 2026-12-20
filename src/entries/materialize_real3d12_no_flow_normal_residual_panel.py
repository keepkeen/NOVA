#!/usr/bin/env python3
"""Materialize matched no-Flow learned, fixed and common-challenge panels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart import (  # noqa: E402
    build_surface_graph,
    estimate_oriented_normals,
    event_frame,
    graph_event_support_from_distance,
    weighted_quantile,
)
from core.phase1.normal_residual_chart_v2 import align_normals_to_reference  # noqa: E402
from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    SupportSeparatedChartConfig,
    SupportSeparatedNormalResidualChart,
    fixed_smooth_basis,
    weighted_ridge_code,
)
from entries.build_real3d12_normal_residual_bank import CLASSES  # noqa: E402

TRAIN_ARMS = (
    "learned_empirical",
    "learned_gaussian",
    "fixed_gaussian",
    "manual",
)
CURVE_FACTORS = {
    "curve_005": 0.05,
    "curve_010": 0.10,
    "curve_020": 0.20,
    "curve_035": 0.35,
    "curve_050": 0.50,
    "curve_075": 0.75,
    "curve_100": 1.00,
    "curve_125": 1.25,
    "curve_150": 1.50,
}
ARMS = (*TRAIN_ARMS, "challenge", *CURVE_FACTORS)
SEVERITY_SCHEDULE = ("subtle",) * 10 + ("medium",) * 16 + ("strong",) * 6


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_chart(
    path: Path, device: torch.device
) -> tuple[SupportSeparatedNormalResidualChart, dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "support_separated_normal_residual_chart_checkpoint_v3":
        raise RuntimeError("invalid support-separated chart checkpoint")
    config = SupportSeparatedChartConfig(**payload["config"])
    if config.pooled_context:
        raise RuntimeError("no-Flow panel requires the pointwise-only chart")
    model = SupportSeparatedNormalResidualChart(config)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval(), payload


def _event_geometry_from_distance(
    points: np.ndarray,
    normals: np.ndarray,
    distance: np.ndarray,
    center: int,
    support_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support, _, window = graph_event_support_from_distance(
        distance, support_points=int(support_points)
    )
    frame, radius = event_frame(points, normals, support, center)
    relative = (points[support] - points[center]) / float(radius)
    return (
        support,
        np.ascontiguousarray(relative @ frame.T, dtype=np.float32),
        np.ascontiguousarray(normals[support] @ frame.T, dtype=np.float32),
        np.asarray(window, dtype=np.float32),
    )


def _training_indices(
    events: dict[str, np.ndarray], payload: dict[str, object], class_index: int
) -> np.ndarray:
    split = payload["split"]
    selected = np.zeros(len(events["context_id"]), dtype=bool)
    for source in range(4):
        group = split["groups"][f"class{class_index}_source{source}"]
        contexts = np.asarray(group["train_contexts"], dtype=np.int64)
        selected |= (events["source_index"] == source) & np.isin(events["context_id"], contexts)
    heldout = split.get("carrier_holdout")
    if heldout is not None:
        selected &= events["source_index"] != int(heldout)
        selected &= events["target_index"] != int(heldout)
    return np.flatnonzero(selected)


@torch.inference_mode()
def _style_bank(
    chart: SupportSeparatedNormalResidualChart,
    payload: dict[str, object],
    bank_root: Path,
    class_name: str,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    classes = [str(value) for value in payload["diagnostics"]["classes"]]
    class_index = classes.index(class_name)
    indices = _training_indices(events, payload, class_index)
    learned_rows, fixed_rows, amplitude_rows = [], [], []
    for start in range(0, len(indices), 64):
        row = indices[start : start + 64]
        relative = torch.from_numpy(events["relative_xyz_event"][row]).to(device, torch.float32)
        normal = torch.from_numpy(events["normal_event"][row]).to(device, torch.float32)
        window = torch.from_numpy(events["window"][row]).to(device, torch.float32)
        target = torch.from_numpy(events["signed_normal_residual"][row]).to(device, torch.float32)
        valid = torch.from_numpy(events["valid_correspondence"][row]).to(device, torch.bool)
        weight = window * valid.to(window.dtype)
        amplitude = weighted_quantile(target.abs(), weight, 0.95).clamp_min(1.0e-8)
        normalized = target / amplitude[:, None]
        output = chart(relative, normal, window)
        learned = weighted_ridge_code(output["basis"], weight, normalized, ridge=chart.config.ridge)
        fixed_basis = fixed_smooth_basis(relative, chart.config.chart_dim)
        fixed = weighted_ridge_code(fixed_basis, weight, normalized, ridge=chart.config.ridge)
        learned_rows.append(learned.cpu().numpy())
        fixed_rows.append(fixed.cpu().numpy())
        amplitude_rows.append(amplitude.cpu().numpy())
    learned_code = np.concatenate(learned_rows).astype(np.float32)
    fixed_code = np.concatenate(fixed_rows).astype(np.float32)
    amplitude = np.concatenate(amplitude_rows).astype(np.float32)
    return {
        "learned_code": learned_code,
        "fixed_code": fixed_code,
        "normal_a99": float(np.quantile(amplitude, 0.99)),
        "events": int(len(indices)),
    }


def _gaussian_parameters(code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(code, axis=0).astype(np.float64)
    covariance = np.cov(code.astype(np.float64), rowvar=False)
    covariance = np.atleast_2d(covariance)
    scale = max(float(np.trace(covariance)) / max(len(mean), 1), 1.0e-6)
    covariance = covariance + 1.0e-4 * scale * np.eye(len(mean))
    return mean, covariance


def _normalized_numpy_profile(
    raw: np.ndarray, window: np.ndarray, device: torch.device
) -> np.ndarray:
    emitted = np.asarray(raw * window, dtype=np.float32)
    value = torch.from_numpy(np.abs(emitted)[None]).to(device)
    weight = torch.from_numpy(window[None]).to(device)
    scale = float(weighted_quantile(value, weight, 0.95)[0])
    return emitted / max(scale, 1.0e-8)


def _manual_profile(
    relative: np.ndarray,
    window: np.ndarray,
    angle: float,
    major_width: float,
    minor_width: float,
    device: torch.device,
) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    major = cosine * relative[:, 0] + sine * relative[:, 1]
    minor = -sine * relative[:, 0] + cosine * relative[:, 1]
    raw = np.exp(
        -0.5 * (np.square(major / float(major_width)) + np.square(minor / float(minor_width)))
    )
    return _normalized_numpy_profile(raw, window, device)


def _common_curve_profile(
    relative: np.ndarray, window: np.ndarray, angle: float, device: torch.device
) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    x = cosine * relative[:, 0] + sine * relative[:, 1]
    y = -sine * relative[:, 0] + cosine * relative[:, 1]
    raw = x * y + 0.45 * (np.square(x) - np.square(y)) + 0.15
    return _normalized_numpy_profile(raw, window, device)


def _challenge_profile(
    family: int,
    relative: np.ndarray,
    window: np.ndarray,
    angle: float,
    device: torch.device,
) -> tuple[np.ndarray, str]:
    if family == 0:
        return _common_curve_profile(relative, window, angle, device), "high_order"
    if family == 1:
        return (
            _manual_profile(relative, window, angle, 0.24, 0.14, device),
            "narrow_anisotropic",
        )
    radius = np.sqrt(np.square(relative[:, 0]) + np.square(relative[:, 1]))
    raw = (1.0 - np.square(radius / 0.42)) * np.exp(-0.5 * np.square(radius / 0.42))
    return _normalized_numpy_profile(raw, window, device), "mexican_hat"


def _append_displacement(
    rows: dict[str, list[np.ndarray]],
    targets: dict[str, list[np.ndarray]],
    arm: str,
    clean: np.ndarray,
    support: np.ndarray,
    support_normal: np.ndarray,
    spacing: np.ndarray,
    profile: np.ndarray,
    severity: float,
) -> float:
    height = float(severity) * spacing[support] * profile
    displacement = np.zeros_like(clean)
    displacement[support] = height[:, None] * support_normal
    rows[arm].append(displacement)
    magnitude = np.linalg.norm(displacement, axis=1) / np.maximum(spacing, 1.0e-8)
    targets[arm].append(np.log1p(magnitude).astype(np.float32))
    return float(np.max(np.linalg.norm(displacement, axis=1)))


@torch.inference_mode()
def _materialize_class(
    args: argparse.Namespace,
    class_name: str,
    chart: SupportSeparatedNormalResidualChart,
    chart_payload: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    reference_root = args.pool_root / class_name / "references"
    carriers = np.load(reference_root / "xyz.npy", allow_pickle=False).astype(
        np.float32, copy=False
    )
    raw_normals, spacing, graph = [], [], []
    for points in carriers:
        row_normal, row_spacing, _ = estimate_oriented_normals(
            points, neighbours=int(args.normal_neighbours)
        )
        row_graph, _ = build_surface_graph(points, neighbours=int(args.graph_neighbours))
        raw_normals.append(row_normal)
        spacing.append(row_spacing)
        graph.append(row_graph)
    normals = [raw_normals[0]] + [
        align_normals_to_reference(carriers[index], raw_normals[index], carriers[0], raw_normals[0])
        for index in range(1, 4)
    ]
    spacing_array = np.asarray(spacing, dtype=np.float32)
    styles = _style_bank(chart, chart_payload, args.bank_root, class_name, device)
    learned_code = np.asarray(styles["learned_code"])
    fixed_code = np.asarray(styles["fixed_code"])
    learned_mean, learned_covariance = _gaussian_parameters(learned_code)
    fixed_mean, fixed_covariance = _gaussian_parameters(fixed_code)
    normal_a99 = float(styles["normal_a99"])
    severity = {
        "subtle": normal_a99 + 0.5,
        "medium": normal_a99 + 1.0,
        "strong": normal_a99 + 1.5,
    }
    class_index = CLASSES.index(class_name)
    rng = np.random.default_rng(int(args.seed) + 1009 * class_index)
    specs = []
    for sample_index, severity_name in enumerate(SEVERITY_SCHEDULE):
        carrier_index = sample_index % 4
        specs.append(
            {
                "sample_index": sample_index,
                "carrier_index": carrier_index,
                "center_index": int(rng.integers(0, carriers.shape[1])),
                "severity_name": severity_name,
                "challenge_support": (256, 512, 768)[sample_index % 3],
                "challenge_family": sample_index % 3,
            }
        )
    geometry_cache = {}
    for carrier_index in range(4):
        centers = sorted(
            int(row["center_index"]) for row in specs if int(row["carrier_index"]) == carrier_index
        )
        distance_rows = np.asarray(
            dijkstra(graph[carrier_index], directed=False, indices=centers),
            dtype=np.float64,
        )
        for center, distance in zip(centers, distance_rows, strict=True):
            for support_points in (256, 512, 768):
                geometry_cache[(carrier_index, center, support_points)] = (
                    _event_geometry_from_distance(
                        carriers[carrier_index],
                        normals[carrier_index],
                        distance,
                        center,
                        support_points,
                    )
                )
    clean_rows = []
    support_rows = []
    displacement_rows = {arm: [] for arm in ARMS}
    target_rows = {arm: [] for arm in ARMS}
    maximum_rows = {arm: [] for arm in ARMS}
    schedule_rows = []
    for spec in specs:
        sample_index = int(spec["sample_index"])
        carrier_index = int(spec["carrier_index"])
        center = int(spec["center_index"])
        clean = carriers[carrier_index]
        support, relative, normal_event, window = geometry_cache[(carrier_index, center, 512)]
        relative_tensor = torch.from_numpy(relative[None]).to(device)
        normal_tensor = torch.from_numpy(normal_event[None]).to(device)
        window_tensor = torch.from_numpy(window[None]).to(device)
        learned_basis = chart(relative_tensor, normal_tensor, window_tensor)["basis"]
        fixed_basis = fixed_smooth_basis(relative_tensor, chart.config.chart_dim)
        empirical = torch.from_numpy(
            learned_code[int(rng.integers(0, len(learned_code)))][None]
        ).to(device)
        learned_gaussian = torch.from_numpy(
            rng.multivariate_normal(learned_mean, learned_covariance).astype(np.float32)[None]
        ).to(device)
        fixed_gaussian = torch.from_numpy(
            rng.multivariate_normal(fixed_mean, fixed_covariance).astype(np.float32)[None]
        ).to(device)
        main_severity = float(severity[str(spec["severity_name"])])
        for arm, basis, code in (
            ("learned_empirical", learned_basis, empirical),
            ("learned_gaussian", learned_basis, learned_gaussian),
            ("fixed_gaussian", fixed_basis, fixed_gaussian),
        ):
            profile = (
                chart.normalized_emitted_profile(basis, code, window_tensor)[0][0].cpu().numpy()
            )
            maximum_rows[arm].append(
                _append_displacement(
                    displacement_rows,
                    target_rows,
                    arm,
                    clean,
                    support,
                    normals[carrier_index][support],
                    spacing_array[carrier_index],
                    profile,
                    main_severity,
                )
            )
        angle = 2.0 * np.pi * sample_index / len(specs)
        sign = 1.0 if sample_index % 2 == 0 else -1.0
        manual_profile = sign * _manual_profile(relative, window, angle, 0.50, 0.30, device)
        maximum_rows["manual"].append(
            _append_displacement(
                displacement_rows,
                target_rows,
                "manual",
                clean,
                support,
                normals[carrier_index][support],
                spacing_array[carrier_index],
                manual_profile,
                main_severity,
            )
        )
        curve_profile = sign * _common_curve_profile(relative, window, angle, device)
        for arm, factor in CURVE_FACTORS.items():
            maximum_rows[arm].append(
                _append_displacement(
                    displacement_rows,
                    target_rows,
                    arm,
                    clean,
                    support,
                    normals[carrier_index][support],
                    spacing_array[carrier_index],
                    curve_profile,
                    float(factor) * severity["subtle"],
                )
            )
        challenge_support, challenge_relative, _, challenge_window = geometry_cache[
            (carrier_index, center, int(spec["challenge_support"]))
        ]
        challenge_profile, family_name = _challenge_profile(
            int(spec["challenge_family"]),
            challenge_relative,
            challenge_window,
            angle,
            device,
        )
        challenge_profile = sign * challenge_profile
        challenge_factor = (0.75, 1.0, 1.25)[sample_index % 3]
        maximum_rows["challenge"].append(
            _append_displacement(
                displacement_rows,
                target_rows,
                "challenge",
                clean,
                challenge_support,
                normals[carrier_index][challenge_support],
                spacing_array[carrier_index],
                challenge_profile,
                challenge_factor * severity["subtle"],
            )
        )
        clean_rows.append(clean)
        support_rows.append(support)
        schedule_rows.append(
            {
                **spec,
                "severity": main_severity,
                "challenge_family_name": family_name,
                "challenge_severity_factor": challenge_factor,
            }
        )
    class_root = args.output_root / class_name
    class_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        "support_indices": np.asarray(support_rows, dtype=np.uint16),
    }
    for arm in ARMS:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
    np.savez_compressed(class_root / "samples.npz", **arrays)
    manifest = {
        "format": "real3d12_no_flow_normal_residual_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "anomaly_labels_loaded": False,
        "arms": list(ARMS),
        "train_arms": list(TRAIN_ARMS),
        "curve_factors": CURVE_FACTORS,
        "normal_a99": normal_a99,
        "severity": severity,
        "style_train_events": int(styles["events"]),
        "samples": len(specs),
        "schedule": schedule_rows,
        "maximum_displacement": {arm: float(np.max(maximum_rows[arm])) for arm in ARMS},
    }
    _write_json(class_root / "manifest.json", manifest)
    print(f"[no-flow-panel] class={class_name} COMPLETE", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    chart, payload = _load_chart(args.chart_checkpoint, device)
    rows = [
        _materialize_class(args, class_name, chart, payload, device) for class_name in args.classes
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_no_flow_normal_residual_panel_collection_v1",
            "classes": list(args.classes),
            "arms": list(ARMS),
            "train_arms": list(TRAIN_ARMS),
            "samples": int(sum(int(row["samples"]) for row in rows)),
            "normal_only_generator_fit": True,
            "anomaly_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
