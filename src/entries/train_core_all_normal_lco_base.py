#!/usr/bin/env python3
"""Train one dataset normal-only LCO base from every normal and fresh scan row."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.phase5_ad.e3_lco_conditional_tail import (  # noqa: E402
    LCOConditionalTailCalibration,
    best_reference_tail_energy,
)
from core.phase5_ad.e3_leave_center_out_covariance_field import (  # noqa: E402
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class NormalCell:
    def __init__(self, root: Path, class_name: str) -> None:
        self.class_name = class_name
        class_root = root / class_name
        reference_root = class_root / "references"
        self.references = np.load(reference_root / "xyz.npy", mmap_mode="r", allow_pickle=False)
        self.reference_local = np.load(
            reference_root / "local.npy", mmap_mode="r", allow_pickle=False
        )
        self.reference_cross = np.load(
            reference_root / "cross.npy", mmap_mode="r", allow_pickle=False
        )
        self.scan = np.load(class_root / "xyz.npy", mmap_mode="r", allow_pickle=False)
        self.scan_local = np.load(class_root / "local.npy", mmap_mode="r", allow_pickle=False)
        self.scan_cross = np.load(class_root / "cross.npy", mmap_mode="r", allow_pickle=False)
        references, points = self.references.shape[:2]
        if self.references.shape != (references, points, 3) or references < 2:
            raise RuntimeError(f"{class_name}: invalid reference geometry")
        if self.reference_local.shape[:2] != (references, points):
            raise RuntimeError(f"{class_name}: invalid reference local graph")
        if self.reference_cross.shape != (references, references, points, 4):
            raise RuntimeError(f"{class_name}: incomplete all-reference cross cache")
        if self.scan.shape[1:] != (points, 3) or len(self.scan) != 64:
            raise RuntimeError(f"{class_name}: expected 64 fresh scan-hard rows")

    @property
    def reference_count(self) -> int:
        return int(len(self.references))

    def batch(
        self,
        normal_index: int,
        scan_index: int,
        device: torch.device,
        *,
        include_scan_hard: bool = True,
    ) -> dict[str, torch.Tensor]:
        normal_index = int(normal_index)
        scan_index = int(scan_index) % len(self.scan)
        if include_scan_hard:
            queries = np.stack([self.references[normal_index], self.scan[scan_index]])
            local = np.stack([self.reference_local[normal_index], self.scan_local[scan_index]])
            cross = np.stack([self.reference_cross[normal_index], self.scan_cross[scan_index]])
        else:
            queries = np.asarray(self.references[normal_index])[None]
            local = np.asarray(self.reference_local[normal_index])[None]
            cross = np.asarray(self.reference_cross[normal_index])[None]
        valid = np.ones((1, len(queries), self.reference_count), dtype=bool)
        valid[0, 0, normal_index] = False
        return {
            "query_roles": torch.from_numpy(queries[None]).to(device, torch.float32),
            "references": torch.from_numpy(np.asarray(self.references)[None]).to(
                device, torch.float32
            ),
            "reference_valid": torch.from_numpy(valid).to(device),
            "query_local_index": torch.from_numpy(local[None].astype(np.int64)).to(device),
            "reference_local_index": torch.from_numpy(
                np.asarray(self.reference_local, dtype=np.int64)[None]
            ).to(device),
            "cross_reference_index": torch.from_numpy(cross[None].astype(np.int64)).to(device),
        }

    def calibration_batch(
        self, kind: str, index: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        if kind == "normal":
            normal_index = int(index)
            query = self.references[normal_index]
            local = self.reference_local[normal_index]
            cross = self.reference_cross[normal_index]
            valid = np.ones((1, 1, self.reference_count), dtype=bool)
            valid[0, 0, normal_index] = False
        elif kind == "scan":
            query = self.scan[int(index)]
            local = self.scan_local[int(index)]
            cross = self.scan_cross[int(index)]
            valid = np.ones((1, 1, self.reference_count), dtype=bool)
        else:
            raise ValueError(f"unknown calibration kind: {kind}")
        return {
            "query_roles": torch.from_numpy(np.asarray(query)[None, None]).to(
                device, torch.float32
            ),
            "references": torch.from_numpy(np.asarray(self.references)[None]).to(
                device, torch.float32
            ),
            "reference_valid": torch.from_numpy(valid).to(device),
            "query_local_index": torch.from_numpy(np.asarray(local, dtype=np.int64)[None, None]).to(
                device
            ),
            "reference_local_index": torch.from_numpy(
                np.asarray(self.reference_local, dtype=np.int64)[None]
            ).to(device),
            "cross_reference_index": torch.from_numpy(
                np.asarray(cross, dtype=np.int64)[None, None]
            ).to(device),
        }


def _fresh_model(path: Path, device: torch.device) -> LeaveCenterOutEquivariantCovarianceField:
    payload = (
        json.loads(path.read_text())
        if path.suffix == ".json"
        else torch.load(path, map_location="cpu", weights_only=False)
    )
    config = LeaveCenterOutCovarianceConfig.from_mapping(payload["model_config"])
    return LeaveCenterOutEquivariantCovarianceField(
        config, baseline_sigma=float(payload["baseline_sigma"])
    ).to(device)


def _schedule(
    cells: list[NormalCell], epoch: int, updates: int, seed: int
) -> list[tuple[int, int, int]]:
    rng = np.random.default_rng(int(seed) + 1009 * int(epoch))
    class_ids = np.resize(np.arange(len(cells), dtype=np.int64), int(updates))
    rng.shuffle(class_ids)
    occurrences = np.bincount(class_ids, minlength=len(cells))
    normal_rows: dict[int, list[int]] = {}
    scan_rows: dict[int, list[int]] = {}
    for class_index, count in enumerate(occurrences):
        normal = np.resize(np.arange(cells[class_index].reference_count), int(count))
        scan = np.resize(np.arange(64), int(count))
        class_rng = np.random.default_rng(int(seed) + 7919 * class_index + 1009 * int(epoch))
        class_rng.shuffle(normal)
        class_rng.shuffle(scan)
        normal_rows[class_index] = normal.tolist()
        scan_rows[class_index] = scan.tolist()
    cursors = defaultdict(int)
    result = []
    for raw_class in class_ids:
        class_index = int(raw_class)
        cursor = cursors[class_index]
        result.append(
            (
                class_index,
                normal_rows[class_index][cursor],
                scan_rows[class_index][cursor],
            )
        )
        cursors[class_index] += 1
    return result


def _split_query_roles(
    batch: dict[str, torch.Tensor],
) -> list[dict[str, torch.Tensor]]:
    query_keys = {
        "query_roles",
        "reference_valid",
        "query_local_index",
        "cross_reference_index",
    }
    roles = int(batch["query_roles"].shape[1])
    return [
        {
            name: value[:, role : role + 1] if name in query_keys else value
            for name, value in batch.items()
        }
        for role in range(roles)
    ]


@torch.inference_mode()
def _calibrate(
    model: LeaveCenterOutEquivariantCovarianceField,
    cells: list[NormalCell],
    device: torch.device,
    point_stride: int,
    *,
    include_scan_hard: bool = True,
) -> tuple[LCOConditionalTailCalibration, dict[str, dict[str, int]]]:
    values = []
    counts = {}
    model.eval()
    for cell in cells:
        counts[cell.class_name] = {
            "normal": cell.reference_count,
            "scan_hard": len(cell.scan) if include_scan_hard else 0,
        }
        calibration_rows = [("normal", cell.reference_count)]
        if include_scan_hard:
            calibration_rows.append(("scan", len(cell.scan)))
        for kind, rows in calibration_rows:
            for index in range(rows):
                output = model.forward_training_score(**cell.calibration_batch(kind, index, device))
                raw = best_reference_tail_energy(
                    output["mahalanobis"],
                    output["reference_valid"],
                    reference_dim=2,
                )
                values.append(raw[..., :: int(point_stride)].cpu().numpy().reshape(-1))
    joined = np.concatenate(values).astype(np.float64)
    return (
        LCOConditionalTailCalibration(
            q90=float(np.quantile(joined, 0.90)),
            q99=float(np.quantile(joined, 0.99)),
        ),
        counts,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--model-contract-checkpoint", type=Path)
    parser.add_argument(
        "--model-config",
        type=Path,
        help="JSON architecture and fixed normal scale; no pretrained weights",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--updates-per-epoch", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--calibration-point-stride", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--exclude-scan-hard", action="store_true")
    parser.add_argument("--sequential-query-roles", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if args.model_config is not None and args.model_contract_checkpoint is not None:
        parser.error("use either --model-config or --model-contract-checkpoint")
    if args.model_config is not None:
        args.model_contract_checkpoint = args.model_config
    if args.model_contract_checkpoint is None:
        from importlib.resources import files

        args.model_contract_checkpoint = Path(
            str(files("nova").joinpath("resources/normal_model.json"))
        )
    if min(args.epochs, args.updates_per_epoch, args.calibration_point_stride) <= 0:
        parser.error("epoch, update and calibration counts must be positive")
    classes = (
        [str(value) for value in args.classes]
        if args.classes
        else json.loads((args.pool_root / "manifest.json").read_text(encoding="utf-8"))["classes"]
    )
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("all-normal LCO training requires CUDA")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cells = [NormalCell(args.pool_root, class_name) for class_name in classes]
    model = _fresh_model(args.model_contract_checkpoint, device)
    model.local.gradient_checkpointing = bool(args.gradient_checkpointing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    total_updates = int(args.epochs) * int(args.updates_per_epoch)
    include_scan_hard = not bool(args.exclude_scan_hard)
    if int(args.smoke_updates) > 0:
        total_updates = min(total_updates, int(args.smoke_updates))
    history = []
    update = 0
    started = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        losses = []
        gains = []
        clipped = 0
        model.train()
        for class_index, normal_index, scan_index in _schedule(
            cells, epoch, int(args.updates_per_epoch), int(args.seed)
        ):
            if update >= total_updates:
                break
            batch = cells[class_index].batch(
                normal_index,
                scan_index,
                device,
                include_scan_hard=include_scan_hard,
            )
            role_batches = (
                _split_query_roles(batch) if bool(args.sequential_query_roles) else [batch]
            )
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            gain_value = 0.0
            for role_batch in role_batches:
                output = model.forward_training_score(**role_batch)
                role_loss = output["conditional_nll"].mean()
                if not bool(torch.isfinite(role_loss)):
                    raise RuntimeError("non-finite all-normal LCO loss")
                (role_loss / len(role_batches)).backward()
                loss_value += float(role_loss.detach().cpu()) / len(role_batches)
                gain_value += float(output["mixture_gain"].mean().detach().cpu()) / len(
                    role_batches
                )
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.gradient_clip))
            clipped += int(float(gradient.detach().cpu()) > float(args.gradient_clip))
            learning_rate = (
                float(args.learning_rate)
                * 0.5
                * (1.0 + math.cos(math.pi * update / max(total_updates, 1)))
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            update += 1
            losses.append(loss_value)
            gains.append(gain_value)
        row = {
            "epoch": epoch,
            "updates": len(losses),
            "mean_normal_scan_nll": float(np.mean(losses)),
            "mean_mixture_gain": float(np.mean(gains)),
            "clip_fraction": clipped / max(len(losses), 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if update >= total_updates:
            break
    if int(args.smoke_updates) > 0:
        _write_json(
            args.output_root / "smoke.json",
            {
                "status": "COMPLETE",
                "classes": classes,
                "updates": update,
                "scan_contract": (
                    "64_fresh_current_normal_scan_hard" if include_scan_hard else "excluded"
                ),
                "sequential_query_roles": bool(args.sequential_query_roles),
                "history": history,
            },
        )
        return
    calibration, calibration_counts = _calibrate(
        model,
        cells,
        device,
        int(args.calibration_point_stride),
        include_scan_hard=include_scan_hard,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    final_path = args.output_root / "final.pt"
    torch.save(
        {
            "format": "core_all_normal_lco_base_v1",
            "status": "COMPLETE",
            "arm": "normal",
            "model_config": model.config.as_dict(),
            "model_state": model.state_dict(),
            "baseline_sigma": float(model.baseline_sigma),
            "calibration": calibration.as_dict(),
            "calibration_counts": calibration_counts,
            "classes": classes,
            "epochs": int(args.epochs),
            "updates": update,
            "history": history,
            "reference_contract": "all_current_train_normals_leave_one_out",
            "scan_contract": (
                "64_fresh_current_normal_scan_hard" if include_scan_hard else "excluded"
            ),
            "official_labels_loaded": False,
            "anomaly_members_loaded": False,
            "learned_checkpoint_weights_loaded": False,
            "sequential_query_roles": bool(args.sequential_query_roles),
            "gradient_checkpointing": bool(args.gradient_checkpointing),
        },
        final_path,
    )
    _write_json(
        args.output_root / "training_manifest.json",
        {
            "format": "core_all_normal_lco_base_training_v1",
            "status": "COMPLETE",
            "checkpoint": str(final_path),
            "classes": classes,
            "epochs": int(args.epochs),
            "updates": update,
            "elapsed_seconds": time.time() - started,
            "history": history,
            "calibration_counts": calibration_counts,
            "scan_contract": (
                "64_fresh_current_normal_scan_hard" if include_scan_hard else "excluded"
            ),
            "sequential_query_roles": bool(args.sequential_query_roles),
            "gradient_checkpointing": bool(args.gradient_checkpointing),
        },
    )


if __name__ == "__main__":
    main()
