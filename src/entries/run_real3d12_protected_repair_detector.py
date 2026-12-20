#!/usr/bin/env python3
"""Train a protected residual-magnitude head over a frozen Real3D-12 LCO model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
    calibrated_tail_z,
)
from core.phase5_ad.e3_lco_spatial_conditional_tail import (  # noqa: E402
    spatial_point_map,
)
from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from core.phase5_ad.protected_repair_head import (  # noqa: E402
    ProtectedRepairHead,
    ProtectedRepairHeadConfig,
    balanced_repair_huber_loss,
    calibrate_q99,
    posterior_weighted_point_context,
)
from entries import build_real3d12_flow_archive_ecrmf_cache as graph_cache  # noqa: E402
from entries.build_real3d12_normal_residual_bank import CLASSES  # noqa: E402
from entries.materialize_real3d12_normal_residual_flow import ARMS  # noqa: E402


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_score_selection(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    point_candidate = payload.get("point_candidate")
    if not isinstance(point_candidate, str) or not point_candidate:
        raise RuntimeError("score selection is missing a spatial point candidate")
    return {"point_candidate": point_candidate}


def _load_base(
    path: Path, device: torch.device
) -> tuple[LeaveCenterOutEquivariantCovarianceField, dict[str, object]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError("base LCO checkpoint must be a mapping")
    for key in ("model_config", "baseline_sigma", "model_state"):
        if key not in payload:
            raise RuntimeError(f"base LCO checkpoint is missing {key}")
    if payload.get("official_labels_loaded") is not False:
        raise RuntimeError("protected repair requires an official-label-free normal base")
    if payload.get("anomaly_members_loaded") is True:
        raise RuntimeError("protected repair base must not have loaded anomaly members")
    if payload.get("arm") not in (None, "normal", "M"):
        raise RuntimeError("protected repair requires a normal-only LCO base arm")
    config = LeaveCenterOutCovarianceConfig.from_mapping(payload["model_config"])
    model = LeaveCenterOutEquivariantCovarianceField(
        config, baseline_sigma=float(payload["baseline_sigma"])
    ).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, payload


class ClassData:
    def __init__(
        self,
        pool_root: Path,
        materialized_root: Path,
        class_name: str,
        arm: str,
    ) -> None:
        self.class_name = class_name
        root = pool_root / class_name
        reference_root = root / "references"
        self.references = np.load(reference_root / "xyz.npy", allow_pickle=False)
        self.reference_local = np.load(reference_root / "local.npy", allow_pickle=False)
        self.reference_count = int(len(self.references))
        if self.reference_count < 2 or len(self.reference_local) != self.reference_count:
            raise RuntimeError(f"{class_name}: invalid all-normal reference bank")
        self._reference_trees = tuple(cKDTree(row) for row in self.references)
        with np.load(materialized_root / class_name / "samples.npz", allow_pickle=False) as archive:
            clean = np.asarray(archive["clean_xyz"], dtype=np.float32)
            displacement = np.asarray(archive[f"{arm}_displacement"], dtype=np.float32)
            self.target = np.asarray(archive[f"{arm}_target"], dtype=np.float32)
        self.clean = clean
        self.anomaly = clean + displacement
        manifest = json.loads(
            (materialized_root / class_name / "manifest.json").read_text(encoding="utf-8")
        )
        self.carrier_index = np.asarray(
            [int(row["carrier_index"]) for row in manifest["schedule"]],
            dtype=np.int64,
        )
        rows = json.loads((root / "rows.json").read_text(encoding="utf-8"))["rows"]
        scans = sorted(
            (
                row
                for row in rows
                if row.get("pair_role") == "negative" and bool(row.get("active_for_training", True))
            ),
            key=lambda row: int(row.get("scan_rank", row["index"])),
        )
        if not scans:
            raise RuntimeError(f"{class_name}: protected repair requires scan-hard rows")
        scan_indices = np.asarray([int(row["index"]) for row in scans], dtype=np.int64)
        self.scan = np.asarray(
            np.load(root / "xyz.npy", mmap_mode="r", allow_pickle=False)[scan_indices]
        )
        self.scan_local = np.asarray(
            np.load(root / "local.npy", mmap_mode="r", allow_pickle=False)[scan_indices]
        )
        self.scan_cross = np.asarray(
            np.load(root / "cross.npy", mmap_mode="r", allow_pickle=False)[scan_indices]
        )
        self._query_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _graphs(self, kind: str, index: int) -> tuple[np.ndarray, np.ndarray]:
        carrier_index = int(self.carrier_index[index])
        key = (kind, carrier_index if kind == "clean" else int(index))
        if key not in self._query_cache:
            query = self.anomaly[index] if kind == "anomaly" else self.references[carrier_index]
            local = graph_cache._tree_index(query, query, graph_cache.FULL_NEIGHBOURS)
            cross = np.stack(
                [
                    np.asarray(
                        tree.query(
                            query,
                            k=graph_cache.REFERENCE_NEIGHBOURS,
                            workers=-1,
                        )[1],
                        dtype=np.uint16,
                    )
                    for tree in self._reference_trees
                ]
            )
            self._query_cache[key] = local, cross
        return self._query_cache[key]

    def batch(
        self, sample_index: int, scan_index: int, device: torch.device
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        anomaly_local, anomaly_cross = self._graphs("anomaly", sample_index)
        clean_local, clean_cross = self._graphs("clean", sample_index)
        scan_row = int(scan_index % len(self.scan))
        roles = np.stack(
            [self.anomaly[sample_index], self.clean[sample_index], self.scan[scan_row]]
        )
        local = np.stack([anomaly_local, clean_local, self.scan_local[scan_row]])
        cross = np.stack([anomaly_cross, clean_cross, self.scan_cross[scan_row]])
        reference_valid = np.ones((1, 3, self.reference_count), dtype=bool)
        carrier = int(self.carrier_index[sample_index])
        reference_valid[0, :2, carrier] = False
        batch = {
            "query_roles": torch.from_numpy(roles[None]).to(device, torch.float32),
            "references": torch.from_numpy(self.references[None]).to(device, torch.float32),
            "reference_valid": torch.from_numpy(reference_valid).to(device),
            "query_local_index": torch.from_numpy(local[None]).to(device, torch.long),
            "reference_local_index": torch.from_numpy(np.asarray(self.reference_local)[None]).to(
                device, torch.long
            ),
            "cross_reference_index": torch.from_numpy(cross[None]).to(device, torch.long),
        }
        target = torch.from_numpy(self.target[sample_index][None]).to(device, torch.float32)
        return batch, target

    def loo_batch(self, device: torch.device) -> dict[str, torch.Tensor]:
        local = np.asarray(self.reference_local)
        cross = np.stack(
            [
                np.stack(
                    [
                        np.asarray(
                            tree.query(
                                query,
                                k=graph_cache.REFERENCE_NEIGHBOURS,
                                workers=-1,
                            )[1],
                            dtype=np.uint16,
                        )
                        for tree in self._reference_trees
                    ]
                )
                for query in self.references
            ]
        )
        reference_valid = np.ones((1, self.reference_count, self.reference_count), dtype=bool)
        reference_valid[0, np.arange(self.reference_count), np.arange(self.reference_count)] = False
        return {
            "query_roles": torch.from_numpy(self.references[None]).to(device, torch.float32),
            "references": torch.from_numpy(self.references[None]).to(device, torch.float32),
            "reference_valid": torch.from_numpy(reference_valid).to(device),
            "query_local_index": torch.from_numpy(local[None]).to(device, torch.long),
            "reference_local_index": torch.from_numpy(local[None]).to(device, torch.long),
            "cross_reference_index": torch.from_numpy(cross[None]).to(device, torch.long),
        }


def _frozen_output(
    model: LeaveCenterOutEquivariantCovarianceField,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    # no_grad keeps the frozen base outside autograd while returning ordinary
    # tensors that a trainable downstream Linear layer may save for weight grads.
    with torch.no_grad():
        return model(**batch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--materialized-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--score-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "normal"), required=True)
    parser.add_argument("--classes", nargs="+", choices=CLASSES, default=list(CLASSES))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.arm == "normal" and int(args.epochs) != 0:
        parser.error("normal arm requires --epochs 0")
    if args.arm != "normal" and int(args.epochs) <= 0:
        parser.error("synthetic repair arms require positive epochs")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    base, base_payload = _load_base(args.base_checkpoint, device)
    score_selection = _load_score_selection(args.score_selection)
    config = ProtectedRepairHeadConfig(feature_dim=base.config.hidden_dim)
    head = ProtectedRepairHead(config).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    cells = [
        ClassData(
            args.pool_root,
            args.materialized_root,
            class_name,
            "flow" if args.arm == "normal" else args.arm,
        )
        for class_name in args.classes
    ]
    schedule = [
        (class_index, sample_index)
        for class_index, cell in enumerate(cells)
        for sample_index in range(len(cell.anomaly))
    ]
    history = []
    total_clipped = 0
    for epoch in range(1, int(args.epochs) + 1):
        head.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(schedule))
        totals = {"loss": 0.0, "moved_huber": 0.0, "normal_huber": 0.0}
        max_gradient = 0.0
        clipped = 0
        for offset in order:
            class_index, sample_index = schedule[int(offset)]
            batch, target = cells[class_index].batch(
                sample_index,
                scan_index=sample_index + 17 * epoch,
                device=device,
            )
            output = _frozen_output(base, batch)
            context = posterior_weighted_point_context(output).detach()
            prediction = head(context)
            loss, parts = balanced_repair_huber_loss(
                prediction[:, 0], target, prediction[:, 1:].reshape(1, -1)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), float(args.gradient_clip))
            gradient_value = float(gradient.detach().cpu())
            max_gradient = max(max_gradient, gradient_value)
            if gradient_value > float(args.gradient_clip):
                clipped += 1
            optimizer.step()
            totals["loss"] += float(loss.detach().cpu())
            totals["moved_huber"] += float(parts["moved_huber"].cpu())
            totals["normal_huber"] += float(parts["normal_huber"].cpu())
        total_clipped += clipped
        row = {
            "epoch": epoch,
            **{key: value / len(order) for key, value in totals.items()},
            "max_gradient_norm_before_clip": max_gradient,
            "clipped_updates": clipped,
            "updates": int(len(order)),
        }
        history.append(row)
        print(json.dumps(row), flush=True)

    head.eval()
    raw_normal_tail = []
    repair_scores = []
    loo_local = []
    with torch.inference_mode():
        for cell in cells:
            loo_batch = cell.loo_batch(device)
            output = base(**loo_batch)
            context = posterior_weighted_point_context(output)
            repair_scores.append(head(context).reshape(-1).cpu())
            raw_normal_tail.append(
                best_reference_tail_energy(
                    output["mahalanobis"],
                    output["reference_valid"],
                    reference_dim=2,
                ).cpu()
            )
            loo_local.append(loo_batch["query_local_index"].cpu())
    flat_tail = torch.cat([row.reshape(-1) for row in raw_normal_tail])
    raw_q90 = float(torch.quantile(flat_tail, 0.90))
    raw_q99 = float(torch.quantile(flat_tail, 0.99))
    if raw_q99 <= raw_q90:
        raise RuntimeError("four-carrier LOO tail calibration has no positive scale")
    tail_calibration = LCOConditionalTailCalibration(q90=raw_q90, q99=raw_q99)
    normal_scores = [
        spatial_point_map(
            calibrated_tail_z(row, tail_calibration),
            local,
            score_selection["point_candidate"],
        ).reshape(-1)
        for row, local in zip(raw_normal_tail, loo_local, strict=True)
    ]
    normal_q99 = float(calibrate_q99(torch.cat(normal_scores)))
    repair_q99 = float(calibrate_q99(torch.cat(repair_scores)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "real3d12_protected_repair_head_checkpoint_v1",
            "status": "COMPLETE",
            "arm": args.arm,
            "classes": list(args.classes),
            "config": config.as_dict(),
            "model_state": head.state_dict(),
            "base_checkpoint": str(args.base_checkpoint),
            "base_format": base_payload.get("format"),
            "base_model_config": base.config.as_dict(),
            "base_baseline_sigma": float(base.baseline_sigma.detach().cpu()),
            "base_model_state": {
                name: value.detach().cpu() for name, value in base.state_dict().items()
            },
            "score_selection": score_selection,
            "normal_tail_calibration": tail_calibration.as_dict(),
            "normal_score": "selected_spatial_conditional_tail",
            "normal_q99": normal_q99,
            "repair_q99": repair_q99,
            "calibration": "four_current_normal_carriers_leave_one_out",
            "scan_hard_zero_target": True,
            "normal_model_frozen": True,
            "epochs": int(args.epochs),
            "updates": int(len(schedule) * int(args.epochs)),
            "gradient_clipped_updates": total_clipped,
            "seed": int(args.seed),
            "history": history,
        },
        args.output,
    )
    _write_json(
        args.output.with_suffix(".manifest.json"),
        {
            "format": "real3d12_protected_repair_head_training_v1",
            "status": "COMPLETE",
            "arm": args.arm,
            "classes": list(args.classes),
            "normal_model_frozen": True,
            "scan_hard_zero_target": True,
            "calibration": "four_current_normal_carriers_leave_one_out",
            "score_selection": score_selection,
            "normal_tail_calibration": tail_calibration.as_dict(),
            "normal_q99": normal_q99,
            "repair_q99": repair_q99,
            "epochs": int(args.epochs),
            "updates": int(len(schedule) * int(args.epochs)),
            "gradient_clipped_updates": total_clipped,
        },
    )


if __name__ == "__main__":
    main()
