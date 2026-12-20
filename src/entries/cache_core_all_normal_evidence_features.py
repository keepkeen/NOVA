#!/usr/bin/env python3
"""Cache raw and rich evidence features against every class normal reference."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.anomaly_evidence_branch import (  # noqa: E402
    raw_all_reference_distance_feature,
    rich_all_reference_feature,
)
from entries import build_real3d12_flow_archive_ecrmf_cache as graph_cache  # noqa: E402
from entries.run_real3d12_protected_repair_detector import (  # noqa: E402
    ClassData,
    _load_base,
)


def _finite_float16(value: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(value).all()):
        raise RuntimeError("non-finite frozen evidence feature before quantization")
    limit = torch.finfo(torch.float16).max
    return value.clamp(min=-limit, max=limit).to(torch.float16)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@torch.inference_mode()
def _features(base, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = base.forward_evidence_features(**batch)
    return {
        "raw": _finite_float16(raw_all_reference_distance_feature(output)[0]).cpu(),
        "rich": _finite_float16(rich_all_reference_feature(output)[0]).cpu(),
    }


def _single_query_batch(
    cell: ClassData,
    *,
    query: np.ndarray,
    query_local: np.ndarray,
    cross: np.ndarray,
    excluded_reference: int | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    valid = np.ones((1, 1, cell.reference_count), dtype=bool)
    if excluded_reference is not None:
        valid[0, 0, int(excluded_reference)] = False
    return {
        "query_roles": torch.from_numpy(np.asarray(query)[None, None]).to(device, torch.float32),
        "references": torch.from_numpy(np.asarray(cell.references)[None]).to(device, torch.float32),
        "reference_valid": torch.from_numpy(valid).to(device),
        "query_local_index": torch.from_numpy(
            np.asarray(query_local, dtype=np.int64)[None, None]
        ).to(device, torch.long),
        "reference_local_index": torch.from_numpy(
            np.asarray(cell.reference_local, dtype=np.int64)[None]
        ).to(device, torch.long),
        "cross_reference_index": torch.from_numpy(np.asarray(cross, dtype=np.int64)[None, None]).to(
            device, torch.long
        ),
    }


def _cache_arm(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output: Path,
    device: torch.device,
) -> None:
    feature_rows: dict[str, list[torch.Tensor]] = {"raw": [], "rich": []}
    target_rows = []
    class_rows = []
    carrier_rows = []
    sample_rows = []
    reference_counts = []
    for class_index, class_name in enumerate(classes):
        cell = ClassData(pool_root, panel_root, class_name, arm)
        reference_counts.append(cell.reference_count)
        for sample_index in range(len(cell.anomaly)):
            batch, target = cell.batch(
                sample_index,
                scan_index=sample_index + 1900,
                device=device,
            )
            features = _features(base, batch)
            for name, value in features.items():
                feature_rows[name].append(value)
            target_rows.append(torch.expm1(target[0]).to(torch.float32).cpu())
            class_rows.append(class_index)
            carrier_rows.append(int(cell.carrier_index[sample_index]))
            sample_rows.append(sample_index)
        print(
            f"[all-normal-evidence-cache] arm={arm} class={class_name} COMPLETE",
            flush=True,
        )
        del cell
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "core_all_normal_evidence_feature_cache_v1",
            "status": "COMPLETE",
            "arm": arm,
            "classes": classes,
            "feature": {name: torch.stack(rows) for name, rows in feature_rows.items()},
            "target": torch.stack(target_rows),
            "class_index": torch.as_tensor(class_rows, dtype=torch.long),
            "carrier_index": torch.as_tensor(carrier_rows, dtype=torch.long),
            "sample_index": torch.as_tensor(sample_rows, dtype=torch.long),
            "reference_counts": reference_counts,
            "reference_contract": "all_current_train_normals",
            "scan_contract": "one_of_64_fresh_scan_hard_per_event_offset1900",
        },
        output,
    )


def _reference_cross(cell: ClassData, query: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            np.asarray(
                tree.query(
                    query,
                    k=graph_cache.REFERENCE_NEIGHBOURS,
                    workers=-1,
                )[1],
                dtype=np.uint16,
            )
            for tree in cell._reference_trees
        ]
    )


def _cache_calibration(
    base,
    *,
    pool_root: Path,
    panel_root: Path,
    classes: list[str],
    arm: str,
    output: Path,
    device: torch.device,
) -> None:
    class_rows: dict[str, dict[str, torch.Tensor]] = {}
    counts = {}
    for class_name in classes:
        cell = ClassData(pool_root, panel_root, class_name, arm)
        rows: dict[str, list[torch.Tensor]] = {"raw": [], "rich": []}
        for query_index, query in enumerate(cell.references):
            batch = _single_query_batch(
                cell,
                query=query,
                query_local=cell.reference_local[query_index],
                cross=_reference_cross(cell, query),
                excluded_reference=query_index,
                device=device,
            )
            for name, value in _features(base, batch).items():
                rows[name].append(value[0])
        for scan_index, query in enumerate(cell.scan):
            batch = _single_query_batch(
                cell,
                query=query,
                query_local=cell.scan_local[scan_index],
                cross=cell.scan_cross[scan_index],
                excluded_reference=None,
                device=device,
            )
            for name, value in _features(base, batch).items():
                rows[name].append(value[0])
        class_rows[class_name] = {name: torch.stack(values) for name, values in rows.items()}
        counts[class_name] = {
            "normal": cell.reference_count,
            "scan_hard": len(cell.scan),
        }
        print(
            f"[all-normal-evidence-calibration] class={class_name} COMPLETE",
            flush=True,
        )
        del cell
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "core_all_normal_evidence_calibration_cache_v1",
            "status": "COMPLETE",
            "classes": classes,
            "feature": class_rows,
            "counts": counts,
            "reference_contract": "all_current_train_normals_leave_one_out",
            "scan_contract": "64_fresh_current_normal_scan_hard",
        },
        output,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--calibration-arm")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else json.loads((args.panel_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    device = torch.device(args.device)
    base, _ = _load_base(args.base_checkpoint, device)
    for arm in args.arms:
        _cache_arm(
            base,
            pool_root=args.pool_root,
            panel_root=args.panel_root,
            classes=classes,
            arm=str(arm),
            output=args.output_root / f"{arm}.pt",
            device=device,
        )
    calibration_path = args.output_root / "normal_scan_calibration.pt"
    if args.skip_calibration:
        if not calibration_path.is_file():
            raise FileNotFoundError(
                f"--skip-calibration requires an existing cache: {calibration_path}"
            )
    else:
        calibration_arm = str(args.calibration_arm or args.arms[0])
        _cache_calibration(
            base,
            pool_root=args.pool_root,
            panel_root=args.panel_root,
            classes=classes,
            arm=calibration_arm,
            output=calibration_path,
            device=device,
        )
    _write_json(
        args.output_root / "manifest.json",
        {
            "format": "core_all_normal_evidence_feature_cache_collection_v1",
            "status": "COMPLETE",
            "classes": classes,
            "arms": [str(value) for value in args.arms],
            "reference_contract": "all_current_train_normals",
            "old_derived_training_assets_loaded": False,
        },
    )


if __name__ == "__main__":
    main()
