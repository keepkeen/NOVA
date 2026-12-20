#!/usr/bin/env python3
"""Materialize matched normal-residual chart synthesis arms on canonical carriers."""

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
    NormalResidualChart,
    NormalResidualChartConfig,
    build_surface_graph,
    estimate_oriented_normals,
    event_frame,
    graph_event_support_from_distance,
    weighted_quantile,
)
from core.phase2.conditional_style_flow import (  # noqa: E402
    ConditionalStyleFlow,
    ConditionalStyleFlowConfig,
)
from entries.build_real3d12_normal_residual_bank import CLASSES  # noqa: E402

ARMS = ("random", "empirical", "flow", "shuffled_flow", "manual")
SEVERITY_SCHEDULE = ("subtle",) * 10 + ("medium",) * 16 + ("strong",) * 6


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_chart(path: Path, device: torch.device) -> NormalResidualChart:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "normal_residual_chart_checkpoint_v1":
        raise RuntimeError("invalid Phase1 chart checkpoint")
    model = NormalResidualChart(NormalResidualChartConfig(**payload["config"]))
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval()


def _load_flow(path: Path, device: torch.device) -> ConditionalStyleFlow:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "conditional_style_flow_checkpoint_v1":
        raise RuntimeError("invalid Phase2 style-flow checkpoint")
    model = ConditionalStyleFlow(ConditionalStyleFlowConfig(**payload["config"]))
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval()


def _event_geometry_from_distance(
    points: np.ndarray,
    normals: np.ndarray,
    distance: np.ndarray,
    center: int,
    support_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support, _, window = graph_event_support_from_distance(distance, support_points=support_points)
    frame, radius = event_frame(points, normals, support, center)
    relative = (points[support] - points[center]) / float(radius)
    return (
        support,
        np.ascontiguousarray(relative @ frame.T, dtype=np.float32),
        np.ascontiguousarray(normals[support] @ frame.T, dtype=np.float32),
        window,
    )


def _unit(value: np.ndarray) -> np.ndarray:
    norm = max(float(np.linalg.norm(value)), 1.0e-8)
    return np.asarray(value / norm, dtype=np.float32)


@torch.inference_mode()
def _materialize_class(
    args: argparse.Namespace,
    class_name: str,
    chart: NormalResidualChart,
    flow: ConditionalStyleFlow,
    device: torch.device,
) -> dict[str, object]:
    reference_root = args.pool_root / class_name / "references"
    carrier = np.load(reference_root / "xyz.npy", allow_pickle=False).astype(np.float32, copy=False)
    if carrier.shape != (4, 16384, 3):
        raise RuntimeError(f"{class_name}: expected four canonical 16K carriers")
    normal, spacing, graph = [], [], []
    for points in carrier:
        row_normal, row_spacing, _ = estimate_oriented_normals(
            points, neighbours=int(args.normal_neighbours)
        )
        row_graph, _ = build_surface_graph(points, neighbours=int(args.graph_neighbours))
        normal.append(row_normal)
        spacing.append(row_spacing)
        graph.append(row_graph)

    with np.load(args.code_root / class_name / "codes.npz", allow_pickle=False) as archive:
        codes = {name: np.asarray(archive[name]) for name in archive.files}
    code_manifest = json.loads(
        (args.code_root / class_name / "manifest.json").read_text(encoding="utf-8")
    )
    observable_train = (codes["split"] == 0) & (codes["code_norm"] > 1.0e-8)
    if not bool(np.any(observable_train)):
        raise RuntimeError(f"{class_name}: no observable empirical styles")

    class_index = CLASSES.index(class_name)
    rng = np.random.default_rng(int(args.seed) + 1009 * class_index)
    event_specs = []
    for sample_index, severity_name in enumerate(SEVERITY_SCHEDULE):
        carrier_index = sample_index % 4
        center = int(rng.integers(0, carrier.shape[1]))
        noise = _unit(rng.normal(size=chart.config.chart_dim).astype(np.float32))
        shuffled_carrier = (carrier_index + 1) % 4
        shuffled_center = int(rng.integers(0, carrier.shape[1]))
        event_specs.append(
            (
                sample_index,
                severity_name,
                carrier_index,
                center,
                noise,
                shuffled_carrier,
                shuffled_center,
            )
        )
    geometry_cache = {}
    for carrier_index in range(4):
        selected_centers = set()
        for _, _, source, center, _, shuffled_source, shuffled_center in event_specs:
            if source == carrier_index:
                selected_centers.add(center)
            if shuffled_source == carrier_index:
                selected_centers.add(shuffled_center)
        centers = sorted(selected_centers)
        distance_rows = np.asarray(
            dijkstra(graph[carrier_index], directed=False, indices=centers),
            dtype=np.float64,
        )
        for center, distance in zip(centers, distance_rows, strict=True):
            geometry_cache[(carrier_index, center)] = _event_geometry_from_distance(
                carrier[carrier_index],
                normal[carrier_index],
                distance,
                center,
                int(args.support_points),
            )
    schedules = []
    clean_rows = []
    support_rows = []
    center_rows = []
    severity_rows = []
    displacement_rows: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    target_rows: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    realized_rows: dict[str, list[float]] = {arm: [] for arm in ARMS}
    maximum_displacement_rows: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for (
        sample_index,
        severity_name,
        carrier_index,
        center,
        noise,
        shuffled_carrier,
        shuffled_center,
    ) in event_specs:
        support, relative, normal_event, window = geometry_cache[(carrier_index, center)]
        geometry = torch.from_numpy(relative[None]).to(device)
        event_normal = torch.from_numpy(normal_event[None]).to(device)
        event_window = torch.from_numpy(window[None]).to(device)
        output = chart(geometry, event_normal, event_window)
        noise_tensor = torch.from_numpy(noise[None]).to(device)

        carrier_candidates = observable_train & (codes["source_index"] == carrier_index)
        candidate_index = np.flatnonzero(carrier_candidates)
        if candidate_index.size == 0:
            candidate_index = np.flatnonzero(observable_train)
        empirical_index = int(candidate_index[sample_index % candidate_index.size])
        empirical = torch.from_numpy(codes["direction"][empirical_index][None]).to(device)
        flow_direction = flow.sample(output["context"], noise_direction=noise_tensor)

        _, shuffled_relative, shuffled_normal_event, shuffled_window = geometry_cache[
            (shuffled_carrier, shuffled_center)
        ]
        shuffled_output = chart(
            torch.from_numpy(shuffled_relative[None]).to(device),
            torch.from_numpy(shuffled_normal_event[None]).to(device),
            torch.from_numpy(shuffled_window[None]).to(device),
        )
        shuffled_direction = flow.sample(shuffled_output["context"], noise_direction=noise_tensor)
        directions = {
            "random": noise_tensor,
            "empirical": empirical,
            "flow": flow_direction,
            "shuffled_flow": shuffled_direction,
        }
        severity = float(code_manifest["severity"][severity_name])
        support_spacing = torch.from_numpy(spacing[carrier_index][support][None]).to(device)
        support_normal = torch.from_numpy(normal[carrier_index][support][None]).to(device)
        severity_tensor = torch.tensor([severity], device=device)
        for arm, direction in directions.items():
            deformation = chart.deform_support(
                output["basis"],
                direction,
                event_window,
                support_spacing,
                support_normal,
                severity_tensor,
            )
            delta = np.zeros_like(carrier[carrier_index])
            delta[support] = deformation["displacement"][0].cpu().numpy()
            displacement_rows[arm].append(delta)
            realized_rows[arm].append(float(deformation["realized_severity"][0]))
            maximum_displacement_rows[arm].append(float(np.linalg.norm(delta, axis=1).max()))
            target_rows[arm].append(
                np.log1p(
                    np.linalg.norm(delta, axis=1) / np.maximum(spacing[carrier_index], 1.0e-8)
                ).astype(np.float32)
            )

        manual_angle = 2.0 * np.pi * float(sample_index) / float(len(SEVERITY_SCHEDULE))
        cosine, sine = np.cos(manual_angle), np.sin(manual_angle)
        major = cosine * relative[:, 0] + sine * relative[:, 1]
        minor = -sine * relative[:, 0] + cosine * relative[:, 1]
        manual_raw = window * np.exp(-0.5 * (np.square(major / 0.50) + np.square(minor / 0.30)))
        manual_raw_tensor = torch.from_numpy(manual_raw[None]).to(device)
        manual_scale = float(weighted_quantile(manual_raw_tensor, event_window, 0.95)[0])
        manual_profile = manual_raw / max(manual_scale, 1.0e-8)
        manual_sign = 1.0 if float(noise[0]) >= 0.0 else -1.0
        manual_height = manual_sign * severity * spacing[carrier_index][support] * manual_profile
        manual_delta = np.zeros_like(carrier[carrier_index])
        manual_delta[support] = manual_height[:, None] * normal[carrier_index][support]
        displacement_rows["manual"].append(manual_delta)
        manual_realized = float(
            weighted_quantile(
                torch.from_numpy(np.abs(manual_height)[None]).to(device) / support_spacing,
                event_window,
                0.95,
            )[0]
        )
        realized_rows["manual"].append(manual_realized)
        maximum_displacement_rows["manual"].append(
            float(np.linalg.norm(manual_delta, axis=1).max())
        )
        target_rows["manual"].append(
            np.log1p(
                np.linalg.norm(manual_delta, axis=1) / np.maximum(spacing[carrier_index], 1.0e-8)
            ).astype(np.float32)
        )
        clean_rows.append(carrier[carrier_index])
        support_rows.append(support)
        center_rows.append(center)
        severity_rows.append(severity)
        schedules.append(
            {
                "sample_index": sample_index,
                "carrier_index": carrier_index,
                "center_index": center,
                "severity_name": severity_name,
                "severity": severity,
                "empirical_code_index": empirical_index,
                "shuffled_carrier_index": shuffled_carrier,
                "shuffled_center_index": shuffled_center,
            }
        )

    class_root = args.output_root / class_name
    class_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        "support_indices": np.asarray(support_rows, dtype=np.uint16),
        "center_index": np.asarray(center_rows, dtype=np.uint16),
        "severity": np.asarray(severity_rows, dtype=np.float32),
    }
    for arm in ARMS:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
        arrays[f"{arm}_realized_severity"] = np.asarray(realized_rows[arm], dtype=np.float32)
    np.savez_compressed(class_root / "samples.npz", **arrays)
    manifest = {
        "format": "real3d12_normal_residual_flow_materialization_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "anomaly_labels_loaded": False,
        "canonical_points": 16384,
        "samples": len(SEVERITY_SCHEDULE),
        "severity_counts": {"subtle": 10, "medium": 16, "strong": 6},
        "arms": list(ARMS),
        "post_smoothing": False,
        "scale_sweep": False,
        "fps": False,
        "geometry_diagnostics": {
            arm: {
                "maximum_absolute_severity_error": float(
                    np.max(np.abs(np.asarray(realized_rows[arm]) - np.asarray(severity_rows)))
                ),
                "maximum_displacement": float(np.max(maximum_displacement_rows[arm])),
            }
            for arm in ARMS
        },
        "schedule": schedules,
    }
    _write_json(class_root / "manifest.json", manifest)
    print(f"[normal-residual-materialize] class={class_name} COMPLETE", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--support-points", type=int, default=512)
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    chart = _load_chart(args.chart_checkpoint, device)
    flow = _load_flow(args.flow_checkpoint, device)
    if chart.config.chart_dim != flow.config.style_dim:
        raise RuntimeError("Phase1/Phase2 style dimension mismatch")
    if chart.config.context_hidden != flow.config.condition_dim:
        raise RuntimeError("Phase1/Phase2 condition dimension mismatch")
    rows = [
        _materialize_class(args, class_name, chart, flow, device) for class_name in args.classes
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "real3d12_normal_residual_flow_materialization_collection_v1",
            "classes": list(args.classes),
            "samples": int(sum(int(row["samples"]) for row in rows)),
            "arms": list(ARMS),
            "normal_only_generator_fit": True,
            "anomaly_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
