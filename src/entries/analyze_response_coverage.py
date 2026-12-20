#!/usr/bin/env python3
from __future__ import annotations

"""Audit whether existing Phase3 anomalies cover real-defect response space."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


CHANNELS = 12
EPS = 1.0e-8


@dataclass
class VectorRow:
    key: str
    dataset: str
    class_name: str
    family: str
    defect_type: str
    vector: np.ndarray
    norm: float
    core_fraction: float
    moved_fraction: float | None
    support_core_ratio: float | None
    local_raw_ratio: float
    relative_excess_ratio: float
    source_index: int | None


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real3d-cache-root", type=Path, required=True)
    parser.add_argument("--asn-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _summary(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if not array.size:
        return {
            "n": 0,
            "mean": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
        }
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def _ks_distance(left: Sequence[float], right: Sequence[float]) -> float | None:
    a = np.sort(np.asarray(left, dtype=np.float64))
    b = np.sort(np.asarray(right, dtype=np.float64))
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not a.size or not b.size:
        return None
    support = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, support, side="right") / a.size
    cdf_b = np.searchsorted(b, support, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _source_id(case_id: str) -> str:
    token = str(case_id)
    if "__seed" not in token:
        raise ValueError(f"cannot parse source prototype: {token}")
    return token.split("__seed", 1)[0]


def _synthetic_family(op_type: str) -> str:
    value = str(op_type).strip().lower()
    if value in {"bulge", "outward", "protrusion"}:
        return "outward"
    if value in {"dent", "sink", "concavity", "inward"}:
        return "inward"
    return "other"


def _official_family(dataset: str, defect_type: str) -> str:
    value = str(defect_type).strip().lower()
    if value == "bulge":
        return "outward"
    if value in {"sink", "sinks", "concavity"}:
        return "inward"
    if value in {"good", "normal"}:
        return "normal"
    return "other"


def _profile(vector: np.ndarray) -> tuple[float, float]:
    value = np.asarray(vector, dtype=np.float64).reshape(CHANNELS)
    raw = np.linalg.norm(value[0:3]) + np.linalg.norm(value[6:9])
    local = np.linalg.norm(value[3:6]) + np.linalg.norm(value[9:12])
    excess = np.linalg.norm(value[0:6])
    relative = np.linalg.norm(value[6:12])
    return float(local / max(raw, EPS)), float(relative / max(excess, EPS))


def _preliminary_select(features: torch.Tensor, allowed: Sequence[int]) -> torch.Tensor:
    selected = features[list(allowed)].float()
    reference = torch.argmin(selected.mean(dim=-1), dim=0)
    row = torch.arange(selected.shape[1])
    return selected[reference, row]


def _select_with_scale(
    features: torch.Tensor,
    scale: torch.Tensor,
    allowed: Sequence[int],
    *,
    selector_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.clamp(features[list(allowed)].float() / scale[None, None, :], 0.0, 40.0)
    selector_source = features if selector_features is None else selector_features
    selector = torch.clamp(
        selector_source[list(allowed)].float() / scale[None, None, :],
        0.0,
        40.0,
    )
    reference = torch.argmin(selector.mean(dim=-1), dim=0)
    row = torch.arange(values.shape[1])
    return values[reference, row], reference


def _class_scale(payload: Mapping[str, Any]) -> torch.Tensor:
    synthetic = payload["synthetic"]
    rows = synthetic["rows"]
    features = synthetic["feature_stacks"]
    reference_ids = [str(row["target"]) for row in payload["calibration_rows"]]
    by_case: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(rows):
        by_case[str(row.get("case_id", row.get("stem", index)))][
            str(row.get("role", "unknown"))
        ] = index
    q95_rows: list[torch.Tensor] = []
    for case_id, roles in sorted(by_case.items()):
        if "clean" not in roles:
            continue
        source_index = reference_ids.index(_source_id(case_id))
        allowed = [index for index in range(len(reference_ids)) if index != source_index]
        selected = _preliminary_select(features[roles["clean"]], allowed)
        q95_rows.append(torch.quantile(selected, 0.95, dim=0))
    if not q95_rows:
        raise RuntimeError("no paired-clean q95 rows")
    return torch.stack(q95_rows).median(dim=0).values.clamp_min(1.0e-3)


def _load_class(
    path: Path,
) -> tuple[list[VectorRow], list[VectorRow], dict[str, Any]] | None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    dataset = str(payload["dataset"])
    class_name = str(payload["class_name"])
    key = f"{dataset}::{class_name}"
    synthetic = payload["synthetic"]
    official = payload["official"]
    if "feature_stacks" not in synthetic or "feature_stacks" not in official:
        return None
    if int(synthetic["feature_stacks"].shape[-1]) != CHANNELS:
        raise RuntimeError(f"{key}: expected 12 channels")
    scale = _class_scale(payload)
    reference_ids = [str(row["target"]) for row in payload["calibration_rows"]]

    synthetic_rows: list[VectorRow] = []
    rows = synthetic["rows"]
    by_case: dict[str, dict[str, int]] = defaultdict(dict)
    for index, row in enumerate(rows):
        by_case[str(row.get("case_id", row.get("stem", index)))][
            str(row.get("role", "unknown"))
        ] = index
    for case_id, roles in sorted(by_case.items()):
        if "anomaly" not in roles or "clean" not in roles:
            continue
        anomaly_index, clean_index = roles["anomaly"], roles["clean"]
        source_index = reference_ids.index(_source_id(case_id))
        allowed = [index for index in range(len(reference_ids)) if index != source_index]
        clean_selected, reference = _select_with_scale(
            synthetic["feature_stacks"][clean_index], scale, allowed
        )
        anomaly_values = torch.clamp(
            synthetic["feature_stacks"][anomaly_index][allowed].float() / scale[None, None, :],
            0.0,
            40.0,
        )
        row_index = torch.arange(anomaly_values.shape[1])
        anomaly_selected = anomaly_values[reference, row_index]
        delta = anomaly_selected - clean_selected
        zones = synthetic["zones"][anomaly_index].to(torch.uint8)
        core = zones == 2
        support = zones == 1
        if not torch.any(core):
            continue
        core_vector = delta[core].mean(dim=0)
        support_vector = (
            delta[support].mean(dim=0) if torch.any(support) else torch.zeros_like(core_vector)
        )
        vector = (core_vector + 0.25 * support_vector).numpy()
        norm = float(np.linalg.norm(vector))
        local_raw, relative_excess = _profile(vector)
        core_norm = float(torch.linalg.vector_norm(core_vector))
        support_norm = float(torch.linalg.vector_norm(support_vector))
        metadata = rows[anomaly_index]
        synthetic_rows.append(
            VectorRow(
                key=key,
                dataset=dataset,
                class_name=class_name,
                family=_synthetic_family(str(metadata.get("op_type", ""))),
                defect_type=str(metadata.get("defect_type", metadata.get("op_type", "unknown"))),
                vector=np.asarray(vector, dtype=np.float32),
                norm=norm,
                core_fraction=float(core.float().mean()),
                moved_fraction=float((zones > 0).float().mean()),
                support_core_ratio=float(support_norm / max(core_norm, EPS)),
                local_raw_ratio=local_raw,
                relative_excess_ratio=relative_excess,
                source_index=int(source_index),
            )
        )

    official_rows: list[VectorRow] = []
    labels = official["labels"].to(torch.uint8)
    for index, metadata in enumerate(official["rows"]):
        if int(metadata.get("object_label", 0)) <= 0:
            continue
        core = labels[index] > 0
        background = ~core
        if not torch.any(core) or not torch.any(background):
            continue
        selected, _ = _select_with_scale(
            official["feature_stacks"][index],
            scale,
            list(range(len(reference_ids))),
        )
        background_center = torch.median(selected[background], dim=0).values
        vector = (selected[core].mean(dim=0) - background_center).numpy()
        norm = float(np.linalg.norm(vector))
        local_raw, relative_excess = _profile(vector)
        defect = str(metadata.get("defect_type", "unknown"))
        official_rows.append(
            VectorRow(
                key=key,
                dataset=dataset,
                class_name=class_name,
                family=_official_family(dataset, defect),
                defect_type=defect,
                vector=np.asarray(vector, dtype=np.float32),
                norm=norm,
                core_fraction=float(core.float().mean()),
                moved_fraction=None,
                support_core_ratio=None,
                local_raw_ratio=local_raw,
                relative_excess_ratio=relative_excess,
                source_index=None,
            )
        )
    return (
        synthetic_rows,
        official_rows,
        {
            "channel_scale": scale.numpy(),
            "reference_ids": reference_ids,
        },
    )


def _unit_matrix(rows: Sequence[VectorRow]) -> np.ndarray:
    if not rows:
        return np.zeros((0, CHANNELS), dtype=np.float64)
    matrix = np.stack([row.vector for row in rows], axis=0).astype(np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    valid = norms[:, 0] > EPS
    return matrix[valid] / norms[valid]


def _spectrum(rows: Sequence[VectorRow]) -> dict[str, Any]:
    matrix = _unit_matrix(rows)
    if matrix.shape[0] == 0:
        return {"count": 0}
    singular = np.linalg.svd(matrix, compute_uv=False)
    eigen = singular**2
    total = float(eigen.sum())
    effective_rank = float(total**2 / max(float(np.square(eigen).sum()), EPS))
    gram = matrix @ matrix.T
    if matrix.shape[0] > 1:
        mask = ~np.eye(matrix.shape[0], dtype=bool)
        pairwise = gram[mask]
        cosine = _summary(pairwise.tolist())
    else:
        cosine = _summary([])
    return {
        "count": int(matrix.shape[0]),
        "effective_rank": effective_rank,
        "top1_energy": float(eigen[0] / total),
        "top2_energy": float(eigen[: min(2, eigen.size)].sum() / total),
        "singular_values": singular.tolist(),
        "pairwise_cosine": cosine,
    }


def _basis(rows: Sequence[VectorRow]) -> tuple[np.ndarray, np.ndarray]:
    matrix = _unit_matrix(rows)
    if matrix.shape[0] == 0:
        return np.zeros((0, CHANNELS)), matrix
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(singular > max(float(singular[0]) * 1.0e-6, 1.0e-8)))
    return vt[:rank], matrix


def _coverage(
    synthetic: Sequence[VectorRow],
    official: Sequence[VectorRow],
) -> dict[str, Any]:
    basis, synthetic_unit = _basis(synthetic)
    official_unit = _unit_matrix(official)
    if basis.shape[0] == 0 or official_unit.shape[0] == 0:
        return {"synthetic_rank": int(basis.shape[0]), "official_count": 0}
    projection: dict[str, Any] = {}
    for requested in (1, 2, 4):
        k = min(int(requested), basis.shape[0])
        values = np.square(official_unit @ basis[:k].T).sum(axis=1)
        projection[str(requested)] = _summary(values.tolist())
    full = np.square(official_unit @ basis.T).sum(axis=1)
    nearest = np.max(official_unit @ synthetic_unit.T, axis=1)
    return {
        "synthetic_rank": int(basis.shape[0]),
        "official_count": int(official_unit.shape[0]),
        "projection_energy": {**projection, "full": _summary(full.tolist())},
        "nearest_synthetic_cosine": _summary(nearest.tolist()),
    }


def _row_summaries(rows: Sequence[VectorRow]) -> dict[str, Any]:
    return {
        "count": int(len(rows)),
        "spectrum": _spectrum(rows),
        "norm": _summary(row.norm for row in rows),
        "core_fraction": _summary(row.core_fraction for row in rows),
        "moved_fraction": _summary(
            row.moved_fraction for row in rows if row.moved_fraction is not None
        ),
        "support_core_ratio": _summary(
            row.support_core_ratio for row in rows if row.support_core_ratio is not None
        ),
        "local_raw_ratio": _summary(row.local_raw_ratio for row in rows),
        "relative_excess_ratio": _summary(row.relative_excess_ratio for row in rows),
    }


def _class_report(
    synthetic: Sequence[VectorRow],
    official: Sequence[VectorRow],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    families = sorted({row.family for row in [*synthetic, *official] if row.family != "normal"})
    family_report: dict[str, Any] = {}
    for family in families:
        syn = [row for row in synthetic if row.family == family]
        off = [row for row in official if row.family == family]
        family_report[family] = {
            "synthetic": _row_summaries(syn),
            "official": _row_summaries(off),
            "coverage": _coverage(syn, off),
            "norm_ks": _ks_distance([row.norm for row in syn], [row.norm for row in off]),
            "area_ks": _ks_distance(
                [row.core_fraction for row in syn],
                [row.core_fraction for row in off],
            ),
        }
    surface_official = [row for row in official if row.family in {"outward", "inward"}]
    return {
        "synthetic": _row_summaries(synthetic),
        "official": _row_summaries(official),
        "surface_official": _row_summaries(surface_official),
        "coverage_all": _coverage(synthetic, official),
        "coverage_surface": _coverage(synthetic, surface_official),
        "norm_ks_surface": _ks_distance(
            [row.norm for row in synthetic],
            [row.norm for row in surface_official],
        ),
        "area_ks_surface": _ks_distance(
            [row.core_fraction for row in synthetic],
            [row.core_fraction for row in surface_official],
        ),
        "families": family_report,
        "metadata": metadata,
    }


def _mean_path(rows: Mapping[str, Mapping[str, Any]], path: Sequence[str]) -> float | None:
    values: list[float] = []
    for row in rows.values():
        value: Any = row
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                value = None
                break
            value = value[key]
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return float(np.mean(values)) if values else None


def _dataset_macro(per_class: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for dataset in ("real3d", "asn"):
        rows = {key: row for key, row in per_class.items() if key.startswith(dataset + "::")}
        output[dataset] = {
            "classes": int(len(rows)),
            "synthetic_effective_rank": _mean_path(
                rows, ("synthetic", "spectrum", "effective_rank")
            ),
            "official_effective_rank": _mean_path(rows, ("official", "spectrum", "effective_rank")),
            "surface_official_effective_rank": _mean_path(
                rows, ("surface_official", "spectrum", "effective_rank")
            ),
            "surface_projection_full": _mean_path(
                rows,
                ("coverage_surface", "projection_energy", "full", "mean"),
            ),
            "surface_projection_top1": _mean_path(
                rows,
                ("coverage_surface", "projection_energy", "1", "mean"),
            ),
            "surface_nearest_cosine": _mean_path(
                rows,
                ("coverage_surface", "nearest_synthetic_cosine", "mean"),
            ),
            "norm_ks_surface": _mean_path(rows, ("norm_ks_surface",)),
            "area_ks_surface": _mean_path(rows, ("area_ks_surface",)),
        }
    return output


def run(args: argparse.Namespace) -> Path:
    per_class: dict[str, Any] = {}
    vector_rows: dict[str, dict[str, list[VectorRow]]] = {}
    for root in (Path(args.real3d_cache_root), Path(args.asn_cache_root)):
        for path in sorted(root.glob("*.pt")):
            loaded = _load_class(path)
            if loaded is None:
                print(f"[stage8f] skip {path.stem}: no feature stack", flush=True)
                continue
            synthetic, official, metadata = loaded
            if not synthetic:
                continue
            key = synthetic[0].key
            per_class[key] = _class_report(synthetic, official, metadata)
            vector_rows[key] = {"synthetic": synthetic, "official": official}
            print(
                f"[stage8f] {key} synthetic={len(synthetic)} official={len(official)}",
                flush=True,
            )
    if not per_class:
        raise RuntimeError("no Stage8 feature-stack caches were found")

    dataset_macro = _dataset_macro(per_class)
    flags: dict[str, Any] = {}
    for dataset, row in dataset_macro.items():
        projection = row.get("surface_projection_full")
        syn_rank = row.get("synthetic_effective_rank")
        off_rank = row.get("surface_official_effective_rank")
        norm_ks = row.get("norm_ks_surface")
        area_ks = row.get("area_ks_surface")
        flags[dataset] = {
            "directionally_low_rank": bool(
                projection is not None
                and (
                    float(projection) < 0.80
                    or (
                        syn_rank is not None
                        and off_rank is not None
                        and float(off_rank) > float(syn_rank) + 1.0
                    )
                )
            ),
            "strong_norm_mismatch": bool(norm_ks is not None and float(norm_ks) >= 0.50),
            "strong_area_mismatch": bool(area_ks is not None and float(area_ks) >= 0.50),
        }

    report = {
        "format": "stage8f_existing_synthetic_response_space_coverage_v1",
        "official_labels_used_for_diagnosis": True,
        "official_labels_used_for_training_or_selection": False,
        "class_count": int(len(per_class)),
        "classes": sorted(per_class),
        "dataset_macro": dataset_macro,
        "diagnostic_flags": flags,
        "per_class": per_class,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_sanitize(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def main(argv: Sequence[str] | None = None) -> None:
    print(run(_parse_args(argv)))


if __name__ == "__main__":
    main()
