# ruff: noqa: E402, I001, UP035, UP038, UP045
#!/usr/bin/env python3
"""Evaluate frozen F-COR checkpoints once after the official freeze audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.flow_canonical_offset_repair import (  # noqa: E402
    FCORModelConfig,
    FlowCanonicalOffsetRepair,
    top_fraction_mean,
)
from core.phase5_ad.metrics import safe_ap, safe_auc  # noqa: E402
from entries import analyze_stage9f_archive_count_scaling as stage9f  # noqa: E402
from entries.cache_ncrf_flow_canonical_offset_repair import (  # noqa: E402
    DEFAULT_CLASSES,
    _reference_context,
)
from entries.run_ncrf_flow_canonical_offset_repair import (  # noqa: E402
    CHECKPOINT_FORMAT,
    SEEDS,
)

FORMAT = "fcor_raw_spatial_exploratory_official_result_v1"
ARMS = ("N-only", "P-paper", "F-main", "F-shuffled-pair")


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-runs-root", type=Path, required=True)
    parser.add_argument("--preflight-result", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--stage9-feature-cache-root", type=Path, required=True)
    parser.add_argument("--synthetic-panel-root", type=Path, required=True)
    parser.add_argument("--upstream-code-root", type=Path, required=True)
    parser.add_argument("--aligned-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--neighbours", type=int, default=16)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _sanitize(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_sanitize(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _metric(labels: np.ndarray, scores: np.ndarray) -> dict[str, Optional[float]]:
    return {
        "auroc": safe_auc(labels.astype(np.uint8), scores.astype(np.float64)),
        "ap": safe_ap(labels.astype(np.uint8), scores.astype(np.float64)),
    }


def _formal_path(root: Path, seed: int, arm: str) -> Path:
    return Path(root) / f"seed_{int(seed)}" / str(arm) / "final.pt"


def freeze_checkpoints(args: argparse.Namespace, device: torch.device):
    preflight = json.loads(Path(args.preflight_result).read_text(encoding="utf-8"))
    if preflight.get("formal_authorized") is not True:
        raise RuntimeError("official evaluation forbidden: preflight did not authorize formal run")
    if preflight.get("official_labels_loaded") is not False:
        raise RuntimeError("preflight isolation flag drift")
    models: dict[int, dict[str, FlowCanonicalOffsetRepair]] = {}
    audit: dict[str, Any] = {}
    for seed in SEEDS:
        models[seed] = {}
        audit[str(seed)] = {}
        for arm in ARMS:
            path = _formal_path(Path(args.formal_runs_root), seed, arm)
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if str(payload.get("format", "")) != CHECKPOINT_FORMAT:
                raise ValueError(f"{path}: unexpected checkpoint format")
            if str(payload.get("arm", "")) != arm or int(payload.get("seed", -1)) != seed:
                raise ValueError(f"{path}: checkpoint identity drift")
            if int(payload.get("epoch", -1)) != 8:
                raise ValueError(f"{path}: checkpoint is not fixed epoch 8")
            if int(payload.get("input_channels", -1)) != 3:
                raise ValueError(f"{path}: raw XYZ input width drift")
            if int(payload.get("handcrafted_geometry_input_channels", -1)) != 0:
                raise ValueError(f"{path}: handcrafted input detected")
            for key in (
                "official_path_argument_present",
                "official_split_opened",
                "official_labels_loaded",
                "official_used_for_training_or_selection",
            ):
                if bool(payload.get(key, True)):
                    raise ValueError(f"{path}: forbidden checkpoint flag {key}")
            model = FlowCanonicalOffsetRepair(
                FCORModelConfig.from_mapping(payload["model_config"])
            ).to(device)
            model.load_state_dict(payload["model_state"], strict=True)
            models[seed][arm] = model.eval()
            audit[str(seed)][arm] = {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
                "epoch": int(payload["epoch"]),
                "input_channels": int(payload["input_channels"]),
                "handcrafted_geometry_input_channels": int(
                    payload["handcrafted_geometry_input_channels"]
                ),
                "cache_hash_count": int(len(payload.get("cache_hashes", {}))),
            }
    freeze_path = Path(args.output_dir) / "checkpoint_freeze_audit.json"
    _write_json(
        freeze_path,
        {
            "format": "fcor_checkpoint_freeze_audit_v1",
            "preflight_result": str(Path(args.preflight_result).resolve()),
            "preflight_result_sha256": _sha256(Path(args.preflight_result)),
            "checkpoints": audit,
            "all_checkpoints_frozen_before_official_open": True,
            "official_path_opened": False,
            "official_labels_loaded": False,
        },
    )
    return models, freeze_path


def _knn_index(points: np.ndarray, neighbours: int) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    count = min(max(int(neighbours), 1), int(xyz.shape[0]))
    _, index = cKDTree(xyz).query(xyz, k=count, workers=1)
    return np.asarray(index, dtype=np.int64).reshape(xyz.shape[0], count)


def _reference_matches(query: np.ndarray, references: np.ndarray) -> np.ndarray:
    xyz = np.asarray(query, dtype=np.float32).reshape(-1, 3)
    refs = np.asarray(references, dtype=np.float32)
    rows = []
    for reference in refs:
        _, index = cKDTree(reference).query(xyz, k=1, workers=1)
        rows.append(np.asarray(index, dtype=np.int64).reshape(-1))
    return np.stack(rows).astype(np.int64)


@torch.inference_mode()
def dense_scores(
    model: FlowCanonicalOffsetRepair,
    query_points: np.ndarray,
    reference_points: np.ndarray,
    *,
    device: torch.device,
    neighbours: int = 16,
) -> np.ndarray:
    query = np.asarray(query_points, dtype=np.float32).reshape(-1, 3)
    references = np.asarray(reference_points, dtype=np.float32)
    if references.shape != (4, query.shape[0], 3):
        raise ValueError(
            f"full query/reference shapes must align: {query.shape}/{references.shape}"
        )
    query_neighbour = _knn_index(query, neighbours)
    reference_neighbour = np.stack([_knn_index(reference, neighbours) for reference in references])
    set_neighbour = np.concatenate([query_neighbour[None], reference_neighbour], axis=0)[None]
    match = _reference_matches(query, references)[None, None]
    query_tensor = torch.from_numpy(query[None, None]).to(device)
    reference_tensor = torch.from_numpy(references[None]).to(device)
    neighbour_tensor = torch.from_numpy(set_neighbour).to(device)
    match_tensor = torch.from_numpy(match).to(device)
    valid = torch.ones((1, 1, 4), device=device, dtype=torch.bool)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        output = model(
            query_tensor,
            reference_tensor,
            reference_valid=valid,
            set_neighbour_index=neighbour_tensor,
            reference_match_index=match_tensor,
        )
    score = output["point_score"][0, 0].float().cpu().numpy()
    if score.shape != (query.shape[0],) or not np.all(np.isfinite(score)):
        raise RuntimeError("F-COR dense score is invalid")
    return score.astype(np.float32, copy=False)


def _reference_for_class(args: argparse.Namespace, class_name: str):
    helper = SimpleNamespace(
        class_name=str(class_name),
        checkpoint=Path(args.checkpoint),
        aligned_root=Path(args.aligned_root),
        upstream_code_root=Path(args.upstream_code_root),
        feature_contract_document=Path(args.preregistration),
    )
    (_, _, reference_ids, reference_points, _, _, _, frame) = _reference_context(helper)
    local = np.stack([frame.transform_points(row) for row in reference_points]).astype(np.float32)
    return tuple(reference_ids), local, frame


def _official_item(args: argparse.Namespace, class_name: str):
    helper = SimpleNamespace(
        class_name=str(class_name),
        official_root=Path(args.official_root),
        stage9_feature_cache=(Path(args.stage9_feature_cache_root) / f"{class_name}.pt"),
        synthetic_panel_root=Path(args.synthetic_panel_root),
        upstream_code_root=Path(args.upstream_code_root),
    )
    return stage9f._official_item(helper)


def _evaluate_class(
    args: argparse.Namespace,
    class_name: str,
    models: Mapping[int, Mapping[str, FlowCanonicalOffsetRepair]],
    device: torch.device,
) -> dict[str, Any]:
    reference_ids, references_local, frame = _reference_for_class(args, class_name)
    item = _official_item(args, class_name)
    if tuple(str(value) for value in item.reference_ids) != tuple(reference_ids):
        raise RuntimeError(f"{class_name}: official/reference ID order drift")
    point_labels: list[np.ndarray] = []
    object_labels: list[int] = []
    point_scores: dict[int, dict[str, list[np.ndarray]]] = {
        seed: {arm: [] for arm in ARMS} for seed in SEEDS
    }
    object_scores: dict[int, dict[str, list[float]]] = {
        seed: {arm: [] for arm in ARMS} for seed in SEEDS
    }
    if len(item.official_points) != len(item.official_labels):
        raise RuntimeError(f"{class_name}: official point/label object count drift")
    for object_index, (points, labels) in enumerate(
        zip(item.official_points, item.official_labels)
    ):
        query_local = frame.transform_points(np.asarray(points, dtype=np.float32))
        label = np.asarray(labels, dtype=np.uint8).reshape(-1)
        if query_local.shape[0] != references_local.shape[1] or label.size != query_local.shape[0]:
            raise RuntimeError(f"{class_name}: official point-count drift")
        point_labels.append(label)
        metadata = item.official_rows[object_index]
        object_labels.append(int(metadata.get("object_label", int(np.any(label)))))
        for seed in SEEDS:
            for arm in ARMS:
                score = dense_scores(
                    models[seed][arm],
                    query_local,
                    references_local,
                    device=device,
                    neighbours=int(args.neighbours),
                )
                point_scores[seed][arm].append(score)
                object_scores[seed][arm].append(
                    float(top_fraction_mean(torch.from_numpy(score), 0.01))
                )
        print(
            f"[fcor-official] class={class_name} object={object_index + 1}/"
            f"{len(item.official_points)} complete",
            flush=True,
        )
    labels_point = np.concatenate(point_labels)
    labels_object = np.asarray(object_labels, dtype=np.uint8)
    output: dict[str, Any] = {}
    for seed in SEEDS:
        output[str(seed)] = {}
        for arm in ARMS:
            output[str(seed)][arm] = {
                "point": _metric(labels_point, np.concatenate(point_scores[seed][arm])),
                "object": _metric(
                    labels_object,
                    np.asarray(object_scores[seed][arm], dtype=np.float64),
                ),
                "objects": int(labels_object.size),
                "points": int(labels_point.size),
            }
    return output


def _macro(per_class: Mapping[str, Any], seed: int, arm: str) -> dict[str, float]:
    rows = [per_class[class_name][str(seed)][arm] for class_name in DEFAULT_CLASSES]
    return {
        "point_auroc": float(np.mean([row["point"]["auroc"] for row in rows])),
        "point_ap": float(np.mean([row["point"]["ap"] for row in rows])),
        "object_auroc": float(np.mean([row["object"]["auroc"] for row in rows])),
        "object_ap": float(np.mean([row["object"]["ap"] for row in rows])),
    }


def _summary(per_seed: Mapping[str, Any]) -> dict[str, Any]:
    mean = {
        arm: {
            key: float(np.mean([per_seed[str(seed)]["arms"][arm]["macro"][key] for seed in SEEDS]))
            for key in ("point_auroc", "point_ap", "object_auroc", "object_ap")
        }
        for arm in ARMS
    }
    main, paper, normal, shuffled = (
        mean["F-main"],
        mean["P-paper"],
        mean["N-only"],
        mean["F-shuffled-pair"],
    )
    class_deltas = []
    wins_or_ties = 0
    for class_name in DEFAULT_CLASSES:
        f_value = float(
            np.mean(
                [
                    per_seed[str(seed)]["arms"]["F-main"]["per_class"][class_name]["object"][
                        "auroc"
                    ]
                    for seed in SEEDS
                ]
            )
        )
        p_value = float(
            np.mean(
                [
                    per_seed[str(seed)]["arms"]["P-paper"]["per_class"][class_name]["object"][
                        "auroc"
                    ]
                    for seed in SEEDS
                ]
            )
        )
        delta = f_value - p_value
        class_deltas.append(delta)
        wins_or_ties += int(delta >= 0.0)
    checks = {
        "both_seed_F_object_strict_gt_090": all(
            per_seed[str(seed)]["arms"]["F-main"]["macro"]["object_auroc"] > 0.90 for seed in SEEDS
        ),
        "both_seed_F_point_ge_090": all(
            per_seed[str(seed)]["arms"]["F-main"]["macro"]["point_auroc"] >= 0.90 for seed in SEEDS
        ),
        "F_minus_P_object_auroc_ge_0005": main["object_auroc"] - paper["object_auroc"] >= 0.005,
        "F_minus_P_object_ap_ge_001": main["object_ap"] - paper["object_ap"] >= 0.010,
        "F_wins_or_ties_8_classes": wins_or_ties >= 8,
        "F_worst_class_delta_ge_minus_001": min(class_deltas) >= -0.01,
        "F_minus_N_object_ge_001": main["object_auroc"] - normal["object_auroc"] >= 0.01,
        "F_minus_shuffled_object_ge_0005": main["object_auroc"] - shuffled["object_auroc"] >= 0.005,
    }
    return {
        "two_seed_mean": mean,
        "checks": checks,
        "wins_or_ties_vs_P": wins_or_ties,
        "worst_class_object_auroc_delta_vs_P": float(min(class_deltas)),
    }


def run(args: argparse.Namespace) -> Path:
    if int(args.neighbours) != 16:
        raise ValueError("F-COR dense graph is frozen to K=16")
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    models, freeze_path = freeze_checkpoints(args, device)
    launch_manifest = output_dir / "official_evaluation_launch_manifest.json"
    _write_json(
        launch_manifest,
        {
            "format": "fcor_official_evaluation_launch_v1",
            "checkpoint_freeze_audit": str(freeze_path.resolve()),
            "checkpoint_freeze_audit_sha256": _sha256(freeze_path),
            "preflight_result": str(Path(args.preflight_result).resolve()),
            "official_evaluation_opened_only_after_all_checkpoints_frozen": True,
            "official_labels_used_for_training_or_checkpoint_selection": False,
            "official_labels_used_for_threshold_or_formula_selection": False,
        },
    )
    per_class = {
        class_name: _evaluate_class(args, class_name, models, device)
        for class_name in DEFAULT_CLASSES
    }
    per_seed: dict[str, Any] = {}
    for seed in SEEDS:
        per_seed[str(seed)] = {"arms": {}}
        for arm in ARMS:
            per_seed[str(seed)]["arms"][arm] = {
                "macro": _macro(per_class, seed, arm),
                "per_class": {
                    class_name: per_class[class_name][str(seed)][arm]
                    for class_name in DEFAULT_CLASSES
                },
            }
    summary = _summary(per_seed)
    result = {
        "format": FORMAT,
        "status": "COMPLETE / EXPLORATORY",
        "promotion_allowed": False,
        "post_official_retuning_permitted": False,
        "exploratory_followup_to_opened_official_result": True,
        "selected_method": "F-main fixed before execution",
        "arms": list(ARMS),
        "classes": list(DEFAULT_CLASSES),
        "seeds": list(SEEDS),
        "per_seed": per_seed,
        "summary": summary,
        "checkpoint_freeze_audit": {
            "path": str(freeze_path.resolve()),
            "sha256": _sha256(freeze_path),
        },
        "official_evaluation_launch_manifest": {
            "path": str(launch_manifest.resolve()),
            "sha256": _sha256(launch_manifest),
        },
        "official_evaluation_opened_only_after_all_checkpoints_frozen": True,
        "official_labels_used_for_training_or_checkpoint_selection": False,
        "official_labels_used_for_threshold_or_formula_selection": False,
    }
    result_path = output_dir / "result.json"
    _write_json(result_path, result)
    _write_json(
        output_dir / "official_result_audit.json",
        {
            "format": "fcor_official_result_audit_v1",
            "result": str(result_path.resolve()),
            "result_sha256": _sha256(result_path),
            "status": result["status"],
            "promotion_allowed": False,
            "post_official_retuning_permitted": False,
        },
    )
    print(result_path, flush=True)
    return result_path


if __name__ == "__main__":
    run(_parse_args())
