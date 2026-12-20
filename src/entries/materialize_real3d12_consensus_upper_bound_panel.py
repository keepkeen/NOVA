#!/usr/bin/env python3
"""Materialize continuous normal-residual consensus and matched Broad controls."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase1.normal_residual_chart_v3 import (  # noqa: E402
    fixed_residual_shape_decomposition,
    weighted_ridge_code,
)
from entries.analyze_real3d12_residual_support_identifiability import (  # noqa: E402
    _rank_score,
)
from entries.build_real3d12_normal_residual_bank import (  # noqa: E402
    CLASSES,
    _load_carriers,
)
from entries.materialize_real3d12_no_flow_normal_residual_panel import (  # noqa: E402
    _append_displacement,
    _normalized_numpy_profile,
    _write_json,
)
from entries.materialize_real3d12_residual_shape_tail_panel import (  # noqa: E402
    BROAD_SEVERITY_SCHEDULE,
    HARD_SEVERITY_FACTORS,
    _broad_severity,
    _style_bank,
)
from entries.materialize_real3d12_residual_tail_panel import (  # noqa: E402
    _normal_geometry,
    _profile_from_code,
)
from entries.materialize_real3d12_tail_contrast_panel import (  # noqa: E402
    _load_residual_chart,
)

ARMS = (
    "single_target_broad",
    "soft_consensus_broad",
    "chart_replay_broad",
    "chart_interpolation_broad",
)
CHALLENGE_ARM = "heldout_residual_tail"


def _context_rows(
    events: dict[str, np.ndarray], context_id: int, heldout_carrier: int
) -> np.ndarray:
    index = np.flatnonzero(events["context_id"] == int(context_id))
    source = int(events["source_index"][index[0]])
    if source != int(heldout_carrier):
        index = index[events["target_index"][index] != int(heldout_carrier)]
    if len(index) < 2:
        raise RuntimeError(f"context {context_id}: fewer than two eligible targets")
    return index


def _selected_contexts(
    events: dict[str, np.ndarray], class_index: int, heldout_carrier: int, seed: int
) -> list[int]:
    rows = []
    for source in range(4):
        context = np.unique(
            events["context_id"][(events["source_index"] == source) & (events["center_rank"] < 24)]
        )
        rng = np.random.default_rng(
            int(seed)
            + 1009 * int(class_index)
            + 97 * source
            + 100003 * max(int(heldout_carrier), 0)
        )
        selected = np.sort(rng.choice(context, size=8, replace=False))
        rows.extend(int(value) for value in selected.tolist())
    return rows


@torch.inference_mode()
def _class_profiles(
    chart,
    events: dict[str, np.ndarray],
    selected: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    relative = torch.from_numpy(events["relative_xyz_event"][selected]).to(device, torch.float32)
    normal = torch.from_numpy(events["normal_event"][selected]).to(device, torch.float32)
    window = torch.from_numpy(events["window"][selected]).to(device, torch.float32)
    target = torch.from_numpy(events["signed_normal_residual"][selected]).to(device, torch.float32)
    valid = torch.from_numpy(events["valid_correspondence"][selected]).to(device, torch.bool)
    weight = window * valid.to(window.dtype)
    decomposition = fixed_residual_shape_decomposition(
        relative,
        weight,
        target,
        ridge=chart.config.ridge,
        dimension=4,
    )
    normalized = decomposition["normalized_residual_shape"]
    basis = chart(relative, normal, window)["basis"]
    code = weighted_ridge_code(
        basis,
        weight,
        normalized,
        ridge=chart.config.ridge,
    )
    return (
        {
            "normalized": normalized.cpu().numpy(),
            "basis": basis,
            "code": code.cpu().numpy(),
        },
        {
            "full_amplitude": decomposition["full_amplitude"].cpu().numpy(),
            "residual_amplitude": decomposition["residual_amplitude"].cpu().numpy(),
        },
    )


def _soft_consensus(
    normalized: np.ndarray,
    window: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    common = np.all(valid, axis=0) & (window[0] > 0.0)
    ranks = np.stack(
        [
            _rank_score(np.abs(window[row] * normalized[row]), common)
            for row in range(len(normalized))
        ]
    )
    signed = np.sign(np.sum(np.where(valid, normalized, 0.0), axis=0))
    return np.asarray(signed * np.mean(ranks, axis=0), dtype=np.float32)


@torch.inference_mode()
def _materialize_class(
    args: argparse.Namespace,
    class_name: str,
    chart,
    payload: dict[str, object],
    device: torch.device,
) -> dict[str, object]:
    _, carriers = _load_carriers(args.pool_root, class_name)
    normals, spacing, _ = _normal_geometry(
        carriers,
        graph_neighbours=int(args.graph_neighbours),
        normal_neighbours=int(args.normal_neighbours),
    )
    with np.load(args.bank_root / class_name / "events.npz", allow_pickle=False) as archive:
        events = {name: np.asarray(archive[name]) for name in archive.files}
    class_index = CLASSES.index(class_name)
    styles = _style_bank(chart, payload, args.bank_root, class_name, device)
    physical = dict(styles["physical_severity"])
    broad = _broad_severity(physical)
    context_ids = _selected_contexts(events, class_index, int(args.heldout_carrier), int(args.seed))
    clean_rows: list[np.ndarray] = []
    displacement_rows = {arm: [] for arm in ARMS}
    target_rows = {arm: [] for arm in ARMS}
    schedule = []
    for sample_index, context_id in enumerate(context_ids):
        index = _context_rows(events, context_id, int(args.heldout_carrier))
        profiles, diagnostics = _class_profiles(chart, events, index, device)
        normalized = np.asarray(profiles["normalized"], dtype=np.float32)
        source = int(events["source_index"][index[0]])
        support = events["support_indices"][index[0]]
        window = events["window"][index]
        valid = events["valid_correspondence"][index]
        single_local = sample_index % len(index)
        single_profile = _normalized_numpy_profile(
            np.where(valid[single_local], normalized[single_local], 0.0),
            window[single_local],
            device,
        )
        consensus_profile = _normalized_numpy_profile(
            _soft_consensus(normalized, window, valid), window[0], device
        )
        basis = profiles["basis"]
        single_code = np.asarray(profiles["code"][single_local], dtype=np.float32)
        chart_replay, replay_modes = _profile_from_code(
            chart,
            basis[single_local : single_local + 1],
            single_code,
            torch.from_numpy(window[single_local : single_local + 1]).to(device),
        )
        second_local = (single_local + 1) % len(index)
        interpolated_code = 0.5 * (
            np.asarray(profiles["code"][single_local], dtype=np.float32)
            + np.asarray(profiles["code"][second_local], dtype=np.float32)
        )
        chart_interpolation, interpolation_modes = _profile_from_code(
            chart,
            basis[single_local : single_local + 1],
            interpolated_code,
            torch.from_numpy(window[single_local : single_local + 1]).to(device),
        )
        arm_profiles = {
            "single_target_broad": single_profile,
            "soft_consensus_broad": consensus_profile,
            "chart_replay_broad": chart_replay,
            "chart_interpolation_broad": chart_interpolation,
        }
        severity_name = str(BROAD_SEVERITY_SCHEDULE[sample_index])
        severity = float(broad[severity_name])
        external_sign = 1.0 if sample_index % 2 == 0 else -1.0
        for arm, profile in arm_profiles.items():
            _append_displacement(
                displacement_rows,
                target_rows,
                arm,
                carriers[source],
                support,
                normals[source][support],
                spacing[source],
                external_sign * profile,
                severity,
            )
        clean_rows.append(carriers[source])
        schedule.append(
            {
                "sample_index": sample_index,
                "carrier_index": source,
                "context_id": int(context_id),
                "center_index": int(events["center_index"][index[0]]),
                "target_indices": [int(value) for value in events["target_index"][index]],
                "single_target_index": int(events["target_index"][index[single_local]]),
                "severity_name": severity_name,
                "severity": severity,
                "support_points": int(len(support)),
                "chart_replay_modes": int(replay_modes),
                "chart_interpolation_modes": int(interpolation_modes),
                "full_amplitude_median": float(np.median(diagnostics["full_amplitude"])),
            }
        )
    challenge_clean, challenge_displacement, challenge_target = [], [], []
    challenge_schedule = []
    validation_contexts = np.unique(
        events["context_id"][
            (events["source_index"] == int(args.heldout_carrier)) & (events["center_rank"] >= 24)
        ]
    )
    challenge_index = 0
    for context_id in validation_contexts.tolist():
        index = np.flatnonzero(events["context_id"] == int(context_id))
        profiles, _ = _class_profiles(chart, events, index, device)
        normalized = np.asarray(profiles["normalized"], dtype=np.float32)
        for local, raw_index in enumerate(index.tolist()):
            profile = _normalized_numpy_profile(
                np.where(
                    events["valid_correspondence"][raw_index],
                    normalized[local],
                    0.0,
                ),
                events["window"][raw_index],
                device,
            )
            factor = float(HARD_SEVERITY_FACTORS[challenge_index % 3])
            severity = factor * float(physical["subtle"])
            rows = {CHALLENGE_ARM: []}
            targets = {CHALLENGE_ARM: []}
            support = events["support_indices"][raw_index]
            _append_displacement(
                rows,
                targets,
                CHALLENGE_ARM,
                carriers[int(args.heldout_carrier)],
                support,
                normals[int(args.heldout_carrier)][support],
                spacing[int(args.heldout_carrier)],
                profile,
                severity,
            )
            challenge_clean.append(carriers[int(args.heldout_carrier)])
            challenge_displacement.append(rows[CHALLENGE_ARM][0])
            challenge_target.append(targets[CHALLENGE_ARM][0])
            challenge_schedule.append(
                {
                    "sample_index": challenge_index,
                    "carrier_index": int(args.heldout_carrier),
                    "context_id": int(context_id),
                    "target_index": int(events["target_index"][raw_index]),
                    "severity_factor": factor,
                    "severity": severity,
                }
            )
            challenge_index += 1
    class_root = args.output_root / class_name
    class_root.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        "challenge_clean_xyz": np.asarray(challenge_clean, dtype=np.float32),
        f"{CHALLENGE_ARM}_displacement": np.asarray(challenge_displacement, dtype=np.float32),
        f"{CHALLENGE_ARM}_target": np.asarray(challenge_target, dtype=np.float32),
    }
    for arm in ARMS:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
    np.savez_compressed(class_root / "samples.npz", **arrays)
    manifest = {
        "format": "real3d12_consensus_upper_bound_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "official_labels_loaded": False,
        "heldout_carrier": int(args.heldout_carrier),
        "arms": list(ARMS),
        "challenge_arm": CHALLENGE_ARM,
        "physical_severity": physical,
        "broad_severity": broad,
        "samples": len(schedule),
        "challenge_samples": len(challenge_schedule),
        "schedule": schedule,
        "challenge_schedule": challenge_schedule,
    }
    _write_json(class_root / "manifest.json", manifest)
    print(
        f"[consensus-panel] fold={args.heldout_carrier} class={class_name} COMPLETE",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--residual-chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--heldout-carrier", type=int, choices=(-1, 0, 1, 2, 3), required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260820)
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
            "format": "real3d12_consensus_upper_bound_panel_collection_v1",
            "classes": list(args.classes),
            "arms": list(ARMS),
            "challenge_arm": CHALLENGE_ARM,
            "heldout_carrier": int(args.heldout_carrier),
            "samples": int(sum(int(row["samples"]) for row in rows)),
            "challenge_samples": int(sum(int(row["challenge_samples"]) for row in rows)),
            "normal_only_generator_fit": True,
            "official_labels_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
