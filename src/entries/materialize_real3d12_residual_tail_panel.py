#!/usr/bin/env python3
"""Materialize matched residual-tail synthesis arms and a normal-only challenge."""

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

from core.phase1.normal_residual_chart import (  # noqa: E402
    build_surface_graph,
    estimate_oriented_normals,
    graph_event_support_from_distance,
    weighted_quantile,
)
from core.phase1.normal_residual_chart_v2 import (  # noqa: E402
    align_normals_to_reference,
    build_point_to_plane_event_from_support,
    signed_mutual_nearest_correspondence,
)
from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    SupportSeparatedNormalResidualChart,
    fixed_residual_decomposition,
    fixed_smooth_basis,
    observable_code_projection,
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

PRIMARY_ARMS = (
    "fixed_gaussian",
    "manual",
    "learned_full",
    "learned_residual",
    "learned_hybrid",
)
COMPLEMENT_ARMS = ("manual_plus_learned", "fixed_plus_learned")
TRAIN_ARMS = (*PRIMARY_ARMS, *COMPLEMENT_ARMS)
CHALLENGE_ARM = "heldout_residual"
SEVERITY_SCHEDULE = ("subtle",) * 16 + ("medium",) * 12 + ("strong",) * 4
SUPPORT_SCHEDULE = (256, 512, 768)


def _load_expected_chart(
    path: Path, expected_target: str, device: torch.device
) -> tuple[SupportSeparatedNormalResidualChart, dict[str, object]]:
    model, payload = _load_chart(path, device)
    target_mode = str(payload.get("target_mode", "full"))
    if target_mode != expected_target:
        raise RuntimeError(f"{path}: expected target_mode={expected_target}, found {target_mode}")
    return model, payload


@torch.inference_mode()
def _style_bank(
    full_chart: SupportSeparatedNormalResidualChart,
    full_payload: dict[str, object],
    residual_chart: SupportSeparatedNormalResidualChart,
    residual_payload: dict[str, object],
    bank_root: Path,
    class_name: str,
    device: torch.device,
) -> dict[str, np.ndarray | float | int]:
    with np.load(bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    classes = [str(value) for value in full_payload["diagnostics"]["classes"]]
    class_index = classes.index(class_name)
    full_indices = _training_indices(events, full_payload, class_index)
    residual_indices = _training_indices(events, residual_payload, class_index)
    if not np.array_equal(full_indices, residual_indices):
        raise RuntimeError(f"{class_name}: full and residual chart splits differ")
    full_rows: list[np.ndarray] = []
    residual_rows: list[np.ndarray] = []
    fixed_rows: list[np.ndarray] = []
    amplitude_rows: list[np.ndarray] = []
    for start in range(0, len(full_indices), 64):
        row = full_indices[start : start + 64]
        relative = torch.from_numpy(events["relative_xyz_event"][row]).to(device, torch.float32)
        normal = torch.from_numpy(events["normal_event"][row]).to(device, torch.float32)
        window = torch.from_numpy(events["window"][row]).to(device, torch.float32)
        target = torch.from_numpy(events["signed_normal_residual"][row]).to(device, torch.float32)
        valid = torch.from_numpy(events["valid_correspondence"][row]).to(device, torch.bool)
        weight = window * valid.to(window.dtype)
        amplitude = weighted_quantile(target.abs(), weight, 0.95).clamp_min(1.0e-8)
        normalized = target / amplitude[:, None]
        fixed = fixed_residual_decomposition(
            relative,
            weight,
            normalized,
            ridge=full_chart.config.ridge,
            dimension=4,
        )
        full_basis = full_chart(relative, normal, window)["basis"]
        residual_basis = residual_chart(relative, normal, window)["basis"]
        full_code = weighted_ridge_code(
            full_basis, weight, normalized, ridge=full_chart.config.ridge
        )
        residual_code = weighted_ridge_code(
            residual_basis,
            weight,
            fixed["residual"],
            ridge=residual_chart.config.ridge,
        )
        full_rows.append(full_code.cpu().numpy())
        residual_rows.append(residual_code.cpu().numpy())
        fixed_rows.append(fixed["code"].cpu().numpy())
        amplitude_rows.append(amplitude.cpu().numpy())
    amplitudes = np.concatenate(amplitude_rows).astype(np.float32)
    return {
        "full_code": np.concatenate(full_rows).astype(np.float32),
        "residual_code": np.concatenate(residual_rows).astype(np.float32),
        "fixed_code": np.concatenate(fixed_rows).astype(np.float32),
        "normal_a90": float(np.quantile(amplitudes, 0.90)),
        "normal_a99": float(np.quantile(amplitudes, 0.99)),
        "events": int(len(full_indices)),
    }


def _interpolated_code(code: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    first, second = rng.integers(0, len(code), size=2)
    fraction = float(rng.uniform(0.0, 1.0))
    return np.asarray(
        (1.0 - fraction) * code[int(first)] + fraction * code[int(second)],
        dtype=np.float32,
    )


@torch.inference_mode()
def _profile_from_code(
    chart: SupportSeparatedNormalResidualChart,
    basis: torch.Tensor,
    code: np.ndarray,
    window: torch.Tensor,
) -> tuple[np.ndarray, int]:
    code_tensor = torch.from_numpy(np.asarray(code, dtype=np.float32)[None]).to(basis.device)
    projection = observable_code_projection(
        basis,
        window,
        code_tensor,
        relative_eigenvalue_threshold=1.0e-3,
    )
    profile = chart.normalized_emitted_profile(basis, projection["code"], window)[0][0]
    return profile.cpu().numpy(), int(projection["observable_modes"].item())


def _normal_geometry(
    carriers: np.ndarray,
    *,
    graph_neighbours: int,
    normal_neighbours: int,
) -> tuple[list[np.ndarray], np.ndarray, list[object]]:
    raw_normals, spacings, graphs = [], [], []
    for points in carriers:
        normal, spacing, _ = estimate_oriented_normals(points, neighbours=int(normal_neighbours))
        graph, _ = build_surface_graph(points, neighbours=int(graph_neighbours))
        raw_normals.append(normal)
        spacings.append(spacing)
        graphs.append(graph)
    normals = [raw_normals[0]] + [
        align_normals_to_reference(carriers[index], raw_normals[index], carriers[0], raw_normals[0])
        for index in range(1, len(carriers))
    ]
    return normals, np.asarray(spacings, dtype=np.float32), graphs


def _main_specs(rng: np.random.Generator) -> list[dict[str, object]]:
    rows = []
    for sample_index, severity_name in enumerate(SEVERITY_SCHEDULE):
        rows.append(
            {
                "sample_index": sample_index,
                "carrier_index": (sample_index // 2) % 4,
                "center_index": int(rng.integers(0, 16384)),
                "support_points": SUPPORT_SCHEDULE[sample_index % 3],
                "severity_name": severity_name,
                "sign": 1.0 if sample_index % 2 == 0 else -1.0,
            }
        )
    return rows


def _challenge_rows(
    carriers: np.ndarray,
    normals: list[np.ndarray],
    spacing: np.ndarray,
    graph: object,
    heldout_carrier: int,
    severity: dict[str, float],
    rng: np.random.Generator,
    *,
    minimum_normal_cosine: float,
    minimum_valid_weight_fraction: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    source = int(heldout_carrier)
    targets = [index for index in range(4) if index != source]
    pair_data = {
        target: signed_mutual_nearest_correspondence(
            carriers[source],
            carriers[target],
            normals[source],
            normals[target],
            minimum_normal_cosine=float(minimum_normal_cosine),
        )[:2]
        for target in targets
    }
    candidates = rng.permutation(carriers.shape[1])
    clean_rows: list[np.ndarray] = []
    displacement_rows: dict[str, list[np.ndarray]] = {CHALLENGE_ARM: []}
    target_rows: dict[str, list[np.ndarray]] = {CHALLENGE_ARM: []}
    schedule: list[dict[str, object]] = []
    for start in range(0, len(candidates), 64):
        candidate_chunk = candidates[start : start + 64]
        distance_rows = np.asarray(
            dijkstra(graph, directed=False, indices=candidate_chunk),
            dtype=np.float64,
        )
        for center, distance in zip(candidate_chunk, distance_rows, strict=True):
            sample_index = len(schedule)
            if sample_index == len(SEVERITY_SCHEDULE):
                break
            target_index = targets[sample_index % len(targets)]
            support_points = SUPPORT_SCHEDULE[sample_index % len(SUPPORT_SCHEDULE)]
            support, _, window = graph_event_support_from_distance(
                distance, support_points=int(support_points)
            )
            correspondence, valid = pair_data[target_index]
            event = build_point_to_plane_event_from_support(
                carriers[source],
                carriers[target_index],
                normals[source],
                normals[target_index],
                spacing[source],
                correspondence,
                valid,
                support,
                window,
                center_index=int(center),
            )
            valid_weight = event.window * event.valid_correspondence.astype(np.float32)
            valid_fraction = float(valid_weight.sum() / max(float(event.window.sum()), 1.0e-8))
            if valid_fraction < float(minimum_valid_weight_fraction):
                continue
            raw = np.where(
                event.valid_correspondence,
                event.signed_normal_residual,
                0.0,
            ).astype(np.float32)
            emitted = event.window * raw
            scale = float(
                weighted_quantile(
                    torch.from_numpy(np.abs(emitted)[None]).to(device),
                    torch.from_numpy(valid_weight[None]).to(device),
                    0.95,
                )[0]
            )
            if not np.isfinite(scale) or scale <= 1.0e-8:
                continue
            profile = emitted / scale
            severity_name = SEVERITY_SCHEDULE[sample_index]
            _append_displacement(
                displacement_rows,
                target_rows,
                CHALLENGE_ARM,
                carriers[source],
                event.support_indices,
                normals[source][event.support_indices],
                spacing[source],
                profile,
                float(severity[severity_name]),
            )
            clean_rows.append(carriers[source])
            schedule.append(
                {
                    "sample_index": sample_index,
                    "carrier_index": source,
                    "target_index": int(target_index),
                    "center_index": int(center),
                    "support_points": int(support_points),
                    "severity_name": severity_name,
                    "severity": float(severity[severity_name]),
                    "valid_weight_fraction": valid_fraction,
                }
            )
        if len(schedule) == len(SEVERITY_SCHEDULE):
            break
    if len(schedule) != len(SEVERITY_SCHEDULE):
        raise RuntimeError(f"heldout carrier {source}: built {len(schedule)}/32 challenge events")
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
    full_chart: SupportSeparatedNormalResidualChart,
    full_payload: dict[str, object],
    residual_chart: SupportSeparatedNormalResidualChart,
    residual_payload: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    _, carriers = _load_carriers(args.pool_root, class_name)
    normals, spacing, graphs = _normal_geometry(
        carriers,
        graph_neighbours=int(args.graph_neighbours),
        normal_neighbours=int(args.normal_neighbours),
    )
    styles = _style_bank(
        full_chart,
        full_payload,
        residual_chart,
        residual_payload,
        args.bank_root,
        class_name,
        device,
    )
    full_code = np.asarray(styles["full_code"])
    residual_code = np.asarray(styles["residual_code"])
    fixed_code = np.asarray(styles["fixed_code"])
    fixed_mean, fixed_covariance = _gaussian_parameters(fixed_code)
    severity = tail_gap_severity(float(styles["normal_a90"]), float(styles["normal_a99"]))
    rng = np.random.default_rng(
        int(args.seed)
        + 1009 * CLASSES.index(class_name)
        + 100003 * max(int(args.heldout_carrier), 0)
    )
    specs = _main_specs(rng)
    geometry_cache: dict[tuple[int, int, int], tuple[np.ndarray, ...]] = {}
    for carrier_index in range(4):
        carrier_specs = [row for row in specs if int(row["carrier_index"]) == carrier_index]
        centers = [int(row["center_index"]) for row in carrier_specs]
        distances = np.asarray(
            dijkstra(graphs[carrier_index], directed=False, indices=centers),
            dtype=np.float64,
        )
        for row, distance in zip(carrier_specs, distances, strict=True):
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
    observable_rows = {"learned_full": [], "learned_residual": [], "fixed": []}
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
        full_basis = full_chart(relative_tensor, normal_tensor, window_tensor)["basis"]
        residual_basis = residual_chart(relative_tensor, normal_tensor, window_tensor)["basis"]
        fixed_basis = fixed_smooth_basis(relative_tensor, 4)
        full_profile, full_modes = _profile_from_code(
            full_chart,
            full_basis,
            _interpolated_code(full_code, rng),
            window_tensor,
        )
        residual_profile, residual_modes = _profile_from_code(
            residual_chart,
            residual_basis,
            _interpolated_code(residual_code, rng),
            window_tensor,
        )
        fixed_sample = rng.multivariate_normal(fixed_mean, fixed_covariance).astype(np.float32)
        fixed_profile, fixed_modes = _profile_from_code(
            full_chart, fixed_basis, fixed_sample, window_tensor
        )
        angle = 2.0 * np.pi * sample_index / len(specs)
        manual_profile = _manual_profile(relative, window, angle, 0.50, 0.30, device)
        profiles = {
            "fixed_gaussian": fixed_profile,
            "manual": manual_profile,
            "learned_full": full_profile,
            "learned_residual": residual_profile,
        }
        hybrid_profile = full_profile if (sample_index // 2) % 2 == 0 else residual_profile
        profiles["learned_hybrid"] = hybrid_profile
        choose_learned = (sample_index // 4) % 2 == 1
        profiles["manual_plus_learned"] = hybrid_profile if choose_learned else manual_profile
        profiles["fixed_plus_learned"] = hybrid_profile if choose_learned else fixed_profile
        event_severity = float(severity[str(spec["severity_name"])])
        for arm in TRAIN_ARMS:
            _append_displacement(
                displacement_rows,
                target_rows,
                arm,
                clean,
                support,
                normals[carrier_index][support],
                spacing[carrier_index],
                sign * profiles[arm],
                event_severity,
            )
        clean_rows.append(clean)
        observable_rows["learned_full"].append(full_modes)
        observable_rows["learned_residual"].append(residual_modes)
        observable_rows["fixed"].append(fixed_modes)
        schedule_rows.append({**spec, "severity": event_severity})
    challenge_schedule: list[dict[str, object]] = []
    challenge_arrays: dict[str, np.ndarray] = {}
    if int(args.heldout_carrier) >= 0:
        (
            challenge_clean,
            challenge_displacement,
            challenge_target,
            challenge_schedule,
        ) = _challenge_rows(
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
        challenge_arrays = {
            "challenge_clean_xyz": challenge_clean,
            f"{CHALLENGE_ARM}_displacement": challenge_displacement,
            f"{CHALLENGE_ARM}_target": challenge_target,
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
        "format": "real3d12_residual_tail_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "anomaly_labels_loaded": False,
        "heldout_carrier": (int(args.heldout_carrier) if int(args.heldout_carrier) >= 0 else None),
        "arms": list(TRAIN_ARMS),
        "challenge_arm": (CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None),
        "normal_a90": float(styles["normal_a90"]),
        "normal_a99": float(styles["normal_a99"]),
        "severity": severity,
        "style_train_events": int(styles["events"]),
        "samples": len(specs),
        "schedule": schedule_rows,
        "challenge_schedule": challenge_schedule,
        "observable_modes": {
            name: {
                "median": float(np.median(values)),
                "minimum": int(np.min(values)),
            }
            for name, values in observable_rows.items()
        },
    }
    _write_json(class_root / "manifest.json", manifest)
    print(
        f"[residual-tail-panel] fold={args.heldout_carrier} class={class_name} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--full-chart-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--heldout-carrier",
        type=int,
        choices=(-1, 0, 1, 2, 3),
        default=-1,
        help="carrier used only by the normal-residual challenge; -1 disables it",
    )
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--minimum-normal-cosine", type=float, default=0.5)
    parser.add_argument("--minimum-valid-weight-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    full_chart, full_payload = _load_expected_chart(args.full_chart_checkpoint, "full", device)
    residual_chart, residual_payload = _load_expected_chart(
        args.residual_chart_checkpoint, "fixed_residual", device
    )
    rows = [
        _materialize_class(
            args,
            class_name,
            full_chart,
            full_payload,
            residual_chart,
            residual_payload,
            device,
        )
        for class_name in args.classes
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_residual_tail_panel_collection_v1",
            "classes": list(args.classes),
            "arms": list(TRAIN_ARMS),
            "challenge_arm": (CHALLENGE_ARM if int(args.heldout_carrier) >= 0 else None),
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
