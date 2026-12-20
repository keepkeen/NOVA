"""Normal checkpoint for training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from core.detection.leave_center_out_covariance import (
    LeaveCenterOutCovarianceConfig,
    LeaveCenterOutEquivariantCovarianceField,
)
from core.geometry import neighbors as graph_cache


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
