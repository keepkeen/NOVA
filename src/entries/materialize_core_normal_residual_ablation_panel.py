#!/usr/bin/env python3
"""Materialize the shared core-ablation panel from current normal residuals."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from entries.build_real3d12_normal_residual_bank import _load_carriers  # noqa: E402
from entries.materialize_real3d12_consensus_upper_bound_panel import (  # noqa: E402
    _class_profiles,
    _context_rows,
    _soft_consensus,
)
from entries.materialize_real3d12_no_flow_normal_residual_panel import (  # noqa: E402
    _append_displacement,
    _manual_profile,
    _normalized_numpy_profile,
    _write_json,
)
from entries.materialize_real3d12_residual_shape_tail_panel import (  # noqa: E402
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

SAMPLES = 64
ARMS = (
    "single_broad",
    "soft_broad",
    "single_medium",
    "soft_medium",
    "chart_broad",
    "manual_broad",
)
_RATIOS = {"subtle": 10.0 / 32.0, "medium": 16.0 / 32.0, "strong": 6.0 / 32.0}


def balanced_severity_schedule(samples: int) -> tuple[str, ...]:
    """Interleave the fixed 10/16/6 curriculum so nested prefixes stay mixed."""

    used = {name: 0 for name in _RATIOS}
    result = []
    for step in range(1, int(samples) + 1):
        name = max(
            _RATIOS,
            key=lambda value: (_RATIOS[value] * step - used[value], _RATIOS[value]),
        )
        used[name] += 1
        result.append(name)
    return tuple(result)


def _selected_contexts(events: dict[str, np.ndarray], class_index: int, seed: int) -> list[int]:
    sources = sorted(int(value) for value in np.unique(events["source_index"]))
    rng = np.random.default_rng(int(seed) + 1009 * int(class_index))
    source_order = [int(value) for value in rng.permutation(sources)]
    by_source: dict[int, list[int]] = {}
    for source in sources:
        context = np.unique(
            events["context_id"][(events["source_index"] == source) & (events["split"] == 0)]
        )
        if not len(context):
            raise RuntimeError(f"source {source} has no training contexts")
        source_rng = np.random.default_rng(int(seed) + 1009 * int(class_index) + 97 * source)
        by_source[source] = [int(value) for value in source_rng.permutation(context)]
    selected = []
    source_use = {source: 0 for source in sources}
    for sample_index in range(SAMPLES):
        source = source_order[sample_index % len(source_order)]
        rows = by_source[source]
        selected.append(rows[source_use[source] % len(rows)])
        source_use[source] += 1
    return selected


@torch.inference_mode()
def _materialize_class(
    args: argparse.Namespace,
    class_name: str,
    class_index: int,
    chart,
    chart_payload: dict[str, object],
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
    styles = _style_bank(chart, chart_payload, args.bank_root, class_name, device)
    physical = dict(styles["physical_severity"])
    broad = _broad_severity(physical)
    context_ids = _selected_contexts(events, class_index, int(args.seed))
    severity_schedule = balanced_severity_schedule(SAMPLES)

    clean_rows = []
    support_rows = []
    displacement_rows = {arm: [] for arm in ARMS}
    target_rows = {arm: [] for arm in ARMS}
    schedule = []
    for sample_index, context_id in enumerate(context_ids):
        index = _context_rows(events, context_id, -1)
        profiles, _ = _class_profiles(chart, events, index, device)
        normalized = np.asarray(profiles["normalized"], dtype=np.float32)
        source = int(events["source_index"][index[0]])
        support = np.asarray(events["support_indices"][index[0]], dtype=np.int64)
        window = np.asarray(events["window"][index], dtype=np.float32)
        valid = np.asarray(events["valid_correspondence"][index], dtype=bool)
        local = sample_index % len(index)
        second = (local + 1) % len(index)

        single = _normalized_numpy_profile(
            np.where(valid[local], normalized[local], 0.0), window[local], device
        )
        soft = _normalized_numpy_profile(
            _soft_consensus(normalized, window, valid), window[0], device
        )
        interpolated_code = 0.5 * (
            np.asarray(profiles["code"][local], dtype=np.float32)
            + np.asarray(profiles["code"][second], dtype=np.float32)
        )
        chart_profile, chart_modes = _profile_from_code(
            chart,
            profiles["basis"][local : local + 1],
            interpolated_code,
            torch.from_numpy(window[local : local + 1]).to(device),
        )
        angle = 2.0 * np.pi * sample_index / SAMPLES
        manual = _manual_profile(
            events["relative_xyz_event"][index[local]],
            window[local],
            angle,
            0.50,
            0.30,
            device,
        )
        sign = 1.0 if sample_index % 2 == 0 else -1.0
        severity_name = severity_schedule[sample_index]
        broad_value = float(broad[severity_name])
        medium_value = float(broad["medium"])
        rows = {
            "single_broad": (single, broad_value),
            "soft_broad": (soft, broad_value),
            "single_medium": (single, medium_value),
            "soft_medium": (soft, medium_value),
            "chart_broad": (chart_profile, broad_value),
            "manual_broad": (manual, broad_value),
        }
        for arm, (profile, severity) in rows.items():
            _append_displacement(
                displacement_rows,
                target_rows,
                arm,
                carriers[source],
                support,
                normals[source][support],
                spacing[source],
                sign * np.asarray(profile, dtype=np.float32),
                severity,
            )
        clean_rows.append(carriers[source])
        support_rows.append(support)
        schedule.append(
            {
                "sample_index": sample_index,
                "carrier_index": source,
                "context_id": int(context_id),
                "center_index": int(events["center_index"][index[0]]),
                "target_indices": [int(value) for value in events["target_index"][index]],
                "single_target_index": int(events["target_index"][index[local]]),
                "broad_severity_name": severity_name,
                "broad_severity": broad_value,
                "medium_severity": medium_value,
                "support_points": int(len(support)),
                "chart_interpolation_modes": int(chart_modes),
            }
        )

    output = args.output_root / class_name
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        "support_indices": np.asarray(support_rows, dtype=np.uint16),
    }
    for arm in ARMS:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
    np.savez_compressed(output / "samples.npz", **arrays)
    manifest = {
        "format": "core_normal_residual_ablation_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "old_synthetic_anomaly_loaded": False,
        "official_labels_loaded": False,
        "arms": list(ARMS),
        "samples": SAMPLES,
        "reference_count": int(len(carriers)),
        "reference_contract": "all_current_train_normals_used_to_fit_bank",
        "selected_carrier_count": int(len({int(row["carrier_index"]) for row in schedule})),
        "physical_severity": physical,
        "broad_severity": broad,
        "broad_schedule": list(severity_schedule),
        "schedule": schedule,
    }
    _write_json(output / "manifest.json", manifest)
    print(f"[core-ablation-panel] class={class_name} COMPLETE", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--chart-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--graph-neighbours", type=int, default=16)
    parser.add_argument("--normal-neighbours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else json.loads((args.bank_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    device = torch.device(args.device)
    chart, payload = _load_residual_chart(args.chart_checkpoint, device)
    rows = [
        _materialize_class(args, class_name, class_index, chart, payload, device)
        for class_index, class_name in enumerate(classes)
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "core_normal_residual_ablation_panel_collection_v1",
            "classes": classes,
            "arms": list(ARMS),
            "samples_per_class": SAMPLES,
            "normal_only_generator_fit": True,
            "old_derived_training_assets_loaded": False,
            "class_manifests": rows,
        },
    )


if __name__ == "__main__":
    main()
