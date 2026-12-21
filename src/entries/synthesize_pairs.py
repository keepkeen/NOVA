#!/usr/bin/env python3
"""Materialize the shared core-ablation panel from current normal residuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nova.protocol import class_streams
from core.geometry.support_residual_chart import (
    fixed_residual_shape_decomposition,
    spatially_disjoint_context_split,
    tail_gap_severity,
)
from core.synthesis.carriers import CLASSES, _load_carriers
from core.synthesis.chart_loading import (
    _load_residual_chart,
)
from core.synthesis.consensus import (
    _class_profiles,
    _context_rows,
    _soft_consensus,
)
from core.synthesis.displacement import (
    _append_displacement,
    _manual_profile,
    _normalized_numpy_profile,
    _write_json,
)
from core.synthesis.profiles import (
    _normal_geometry,
    _profile_from_code,
)
from core.synthesis.severity import (
    _broad_severity,
    _style_bank,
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


def _real_main_schedule(events, class_name, seed):
    """Select eight centers per carrier, then reproduce the nested count ordering."""
    contexts = []
    for source in range(4):
        mask = (events["source_index"] == source) & (events["center_rank"] < 24)
        candidates = np.unique(events["context_id"][mask])
        rng = np.random.default_rng(seed + 1009 * CLASSES.index(class_name) + 97 * source)
        contexts.extend(np.sort(rng.choice(candidates, size=8, replace=False)).tolist())
    severity = ["subtle"] * 10 + ["medium"] * 16 + ["strong"] * 6
    # Preserve the signs of the generated samples when interleaving carriers.
    prefix = [0, 8, 16, 24, 1, 10, 17, 26, 2, 11, 18, 27, 3, 12, 19, 28]
    order = prefix + [i for i in range(32) if i not in prefix]
    return [contexts[i] for i in order], [severity[i] for i in order], order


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


def _fixed_profiles(events, indices, device):
    """Use the fixed decomposition that precedes any learned chart projection."""

    def tensor(key):
        return torch.from_numpy(events[key][indices]).to(device, torch.float32)

    return fixed_residual_shape_decomposition(
        tensor("relative_xyz_event"),
        tensor("window") * tensor("valid_correspondence"),
        tensor("signed_normal_residual"),
        ridge=1e-3,
        dimension=4,
    )


def _physical_severity(events, device):
    train, _, _ = spatially_disjoint_context_split(
        class_index=np.zeros_like(events["context_id"]),
        source_index=events["source_index"],
        context_id=events["context_id"],
        support_indices=events["support_indices"],
    )
    if len(train) == 0:
        raise ValueError("no training contexts available for amplitude calibration")
    amplitude = np.concatenate(
        [
            _fixed_profiles(events, train[j : j + 64], device)["full_amplitude"].cpu().numpy()
            for j in range(0, len(train), 64)
        ]
    )
    return tail_gap_severity(
        float(np.quantile(amplitude, 0.90)), float(np.quantile(amplitude, 0.99))
    )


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
    arms = ("soft_broad",) if chart is None else ARMS
    if chart is None:
        physical = _physical_severity(events, device)
    else:
        styles = _style_bank(chart, chart_payload, args.bank_root, class_name, device)
        physical = dict(styles["physical_severity"])
    broad = _broad_severity(physical)
    if chart is None and class_name in CLASSES:
        context_ids, severity_schedule, original_order = _real_main_schedule(
            events, class_name, int(args.seed)
        )
    else:
        context_ids = _selected_contexts(events, class_index, int(args.seed))
        severity_schedule = balanced_severity_schedule(SAMPLES)
        original_order = range(SAMPLES)

    clean_rows = []
    support_rows = []
    displacement_rows = {arm: [] for arm in arms}
    target_rows = {arm: [] for arm in arms}
    schedule = []
    for sample_index, context_id in enumerate(context_ids):
        index = _context_rows(events, context_id, -1)
        if chart is None:
            fixed = _fixed_profiles(events, index, device)
            normalized = fixed["normalized_residual_shape"].cpu().numpy()
        else:
            profiles, _ = _class_profiles(chart, events, index, device)
            normalized = np.asarray(profiles["normalized"], dtype=np.float32)
        source = int(events["source_index"][index[0]])
        support = np.asarray(events["support_indices"][index[0]], dtype=np.int64)
        window = np.asarray(events["window"][index], dtype=np.float32)
        valid = np.asarray(events["valid_correspondence"][index], dtype=bool)
        local = sample_index % len(index)
        soft = _normalized_numpy_profile(
            _soft_consensus(normalized, window, valid), window[0], device
        )
        sign = 1.0 if original_order[sample_index] % 2 == 0 else -1.0
        severity_name = severity_schedule[sample_index]
        broad_value = float(broad[severity_name])
        medium_value = float(broad["medium"])
        if chart is None:
            rows = {"soft_broad": (soft, broad_value)}
        else:
            second = (local + 1) % len(index)

            single = _normalized_numpy_profile(
                np.where(valid[local], normalized[local], 0.0), window[local], device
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
                **({"chart_interpolation_modes": int(chart_modes)} if chart is not None else {}),
            }
        )

    output = args.output_root / class_name
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        "clean_xyz": np.asarray(clean_rows, dtype=np.float32),
        "support_indices": np.asarray(support_rows, dtype=np.uint16),
    }
    for arm in arms:
        arrays[f"{arm}_displacement"] = np.asarray(displacement_rows[arm], dtype=np.float32)
        arrays[f"{arm}_target"] = np.asarray(target_rows[arm], dtype=np.float32)
    np.savez_compressed(output / "samples.npz", **arrays)
    manifest = {
        "format": "core_normal_residual_ablation_panel_v1",
        "class_name": class_name,
        "normal_only_generator_fit": True,
        "old_synthetic_anomaly_loaded": False,
        "official_labels_loaded": False,
        "arms": list(arms),
        "samples": len(schedule),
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--chart-checkpoint", type=Path)
    mode.add_argument(
        "--main-only", action="store_true", help="Generate soft_broad without chart ablations"
    )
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
    if args.main_only:
        chart, payload, arms = None, {}, ("soft_broad",)
    else:
        chart, payload = _load_residual_chart(args.chart_checkpoint, device)
        arms = ARMS
    rows = [
        _materialize_class(args, class_name, class_index, chart, payload, device)
        for class_index, class_name in zip(class_streams(classes), classes, strict=True)
    ]
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "core_normal_residual_ablation_panel_collection_v1",
            "classes": classes,
            "arms": list(arms),
            "samples_per_class": rows[0]["samples"],
            "normal_only_generator_fit": True,
            "old_derived_training_assets_loaded": False,
            "class_manifests": rows,
        },
    )


if __name__ == "__main__":
    main()
