from __future__ import annotations

"""Physically realizable local-surface repair fields for Stage-9 candidates."""

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from core.phase5_ad.topology_generator_b import local_frame


STAGE9_DIM = 27
LOCAL_XYZ_DIM = 3
LOCAL_NORMAL_DIM = 3
INPUT_DIM = STAGE9_DIM + LOCAL_XYZ_DIM + LOCAL_NORMAL_DIM
XYZ_SLICE = slice(STAGE9_DIM, STAGE9_DIM + LOCAL_XYZ_DIM)
NORMAL_SLICE = slice(STAGE9_DIM + LOCAL_XYZ_DIM, INPUT_DIM)


def _normalize_rows(array: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, float(eps))


def oriented_patch_frame(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    center_index: int,
    patch_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    """Return outward-oriented local PCA frame and patch radius."""

    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    normal = _normalize_rows(np.asarray(normals, dtype=np.float32).reshape(-1, 3))
    indices = np.asarray(patch_indices, dtype=np.int64).reshape(-1)
    center = int(center_index)
    if indices.size < 4 or not np.any(indices == center):
        raise ValueError("physical patch must contain its centre and at least four points")
    origin = xyz[center]
    distance = np.linalg.norm(xyz[indices] - origin[None, :], axis=1)
    farthest = int(indices[int(np.argmax(distance))])
    preferred = xyz[farthest] - origin
    frame_origin, frame = local_frame(
        xyz,
        center,
        knn=max(16, int(indices.size)),
        preferred_tangent=preferred,
    )
    if float(np.dot(frame[:, 2], normal[center])) < 0.0:
        frame[:, 1] *= -1.0
        frame[:, 2] *= -1.0
    determinant = float(np.linalg.det(frame.astype(np.float64)))
    if determinant < 0.0:
        frame[:, 1] *= -1.0
        determinant = float(np.linalg.det(frame.astype(np.float64)))
    gram = frame.T.astype(np.float64) @ frame.astype(np.float64)
    orthonormal_error = float(np.max(np.abs(gram - np.eye(3))))
    radius = max(float(np.quantile(distance, 0.95)), 1.0e-6)
    audit = {
        "radius": radius,
        "determinant": determinant,
        "orthonormal_error": orthonormal_error,
        "center_normal_alignment": float(np.dot(frame[:, 2], normal[center])),
    }
    if orthonormal_error > 1.0e-5 or determinant < 0.999:
        raise RuntimeError(f"invalid local physical frame: {audit}")
    return frame_origin.astype(np.float32), frame.astype(np.float32), radius, audit


def physical_patch_tensor(
    stage9_patch: torch.Tensor,
    points: np.ndarray,
    normals: np.ndarray,
    *,
    center_index: int,
    patch_indices: Sequence[int],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Append canonical query XYZ and normals to a frozen Stage-9 patch."""

    patch = torch.as_tensor(stage9_patch, dtype=torch.float32)
    indices = np.asarray(patch_indices, dtype=np.int64).reshape(-1)
    if patch.ndim != 2 or tuple(patch.shape) != (indices.size, STAGE9_DIM):
        raise ValueError(
            f"stage9 patch/index shape mismatch: {tuple(patch.shape)} / {indices.size}"
        )
    origin, frame, radius, audit = oriented_patch_frame(
        points,
        normals,
        center_index=int(center_index),
        patch_indices=indices,
    )
    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    normal = _normalize_rows(np.asarray(normals, dtype=np.float32).reshape(-1, 3))
    local_xyz = ((xyz[indices] - origin[None, :]) @ frame) / radius
    local_normal = _normalize_rows(normal[indices] @ frame)
    output = torch.cat(
        [
            patch,
            torch.from_numpy(local_xyz.astype(np.float32)),
            torch.from_numpy(local_normal.astype(np.float32)),
        ],
        dim=1,
    )
    if tuple(output.shape) != (indices.size, INPUT_DIM):
        raise RuntimeError(f"invalid physical patch shape: {tuple(output.shape)}")
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("physical patch contains non-finite values")
    metadata = {
        **audit,
        "origin": origin,
        "frame": frame,
        "center_index": int(center_index),
        "patch_indices": indices,
    }
    return output.half().contiguous(), metadata


def physical_repair_target(
    anomaly_points: np.ndarray,
    clean_points: np.ndarray,
    metadata: Mapping[str, Any],
) -> torch.Tensor:
    """Exact clean-minus-anomaly displacement in the anomaly query frame."""

    anomaly = np.asarray(anomaly_points, dtype=np.float32).reshape(-1, 3)
    clean = np.asarray(clean_points, dtype=np.float32).reshape(-1, 3)
    if anomaly.shape != clean.shape:
        raise ValueError("anomaly/clean point shape mismatch")
    indices = np.asarray(metadata["patch_indices"], dtype=np.int64).reshape(-1)
    frame = np.asarray(metadata["frame"], dtype=np.float32).reshape(3, 3)
    radius = max(float(metadata["radius"]), 1.0e-6)
    repair = ((clean[indices] - anomaly[indices]) @ frame) / radius
    if not np.all(np.isfinite(repair)):
        raise RuntimeError("physical repair target contains non-finite values")
    return torch.from_numpy(repair.astype(np.float32)).half().contiguous()


@dataclass(frozen=True)
class PhysicalRepairContract:
    input_center: np.ndarray
    input_scale: np.ndarray
    repair_scale: np.ndarray
    input_clip: float = 8.0
    repair_clip: float = 8.0

    def __post_init__(self) -> None:
        center = np.asarray(self.input_center, dtype=np.float32).reshape(-1)
        scale = np.asarray(self.input_scale, dtype=np.float32).reshape(-1)
        repair = np.asarray(self.repair_scale, dtype=np.float32).reshape(-1)
        if center.shape != (INPUT_DIM,) or scale.shape != (INPUT_DIM,):
            raise ValueError("invalid physical input contract")
        if repair.shape != (3,):
            raise ValueError("invalid physical repair scale")
        if not np.all(np.isfinite(center)) or not np.all(np.isfinite(scale)):
            raise ValueError("physical input contract contains non-finite values")
        if not np.all(np.isfinite(repair)):
            raise ValueError("physical repair scale contains non-finite values")
        if np.any(scale <= 0.0) or np.any(repair <= 0.0):
            raise ValueError("physical contract scales must be positive")

    def transform(self, patch: torch.Tensor) -> torch.Tensor:
        if patch.ndim != 3 or int(patch.shape[-1]) != INPUT_DIM:
            raise ValueError(f"expected BxKx{INPUT_DIM}, got {tuple(patch.shape)}")
        center = torch.as_tensor(self.input_center, device=patch.device, dtype=patch.dtype)
        scale = torch.as_tensor(self.input_scale, device=patch.device, dtype=patch.dtype)
        return torch.clamp(
            (patch - center[None, None, :]) / scale[None, None, :],
            -float(self.input_clip),
            float(self.input_clip),
        )

    def normalize_repair(self, repair: torch.Tensor) -> torch.Tensor:
        if int(repair.shape[-1]) != 3:
            raise ValueError("invalid physical repair target")
        scale = torch.as_tensor(self.repair_scale, device=repair.device, dtype=repair.dtype)
        return torch.clamp(
            repair / scale,
            -float(self.repair_clip),
            float(self.repair_clip),
        )

    def denormalize_repair(self, repair: torch.Tensor) -> torch.Tensor:
        scale = torch.as_tensor(self.repair_scale, device=repair.device, dtype=repair.dtype)
        return repair * scale

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_center": np.asarray(self.input_center).tolist(),
            "input_scale": np.asarray(self.input_scale).tolist(),
            "repair_scale": np.asarray(self.repair_scale).tolist(),
            "input_clip": float(self.input_clip),
            "repair_clip": float(self.repair_clip),
            "input_dim": INPUT_DIM,
        }

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "PhysicalRepairContract":
        return cls(
            input_center=np.asarray(row["input_center"], dtype=np.float32),
            input_scale=np.asarray(row["input_scale"], dtype=np.float32),
            repair_scale=np.asarray(row["repair_scale"], dtype=np.float32),
            input_clip=float(row.get("input_clip", 8.0)),
            repair_clip=float(row.get("repair_clip", 8.0)),
        )


def fit_physical_repair_contract(
    positive: torch.Tensor,
    exact_clean: torch.Tensor,
    hard_normal: torch.Tensor,
    repair_target: torch.Tensor,
    *,
    input_scale_floor: float = 0.05,
    repair_scale_floor: float = 0.01,
    repair_quantile: float = 0.95,
) -> PhysicalRepairContract:
    for name, tensor in (
        ("positive", positive),
        ("exact_clean", exact_clean),
        ("hard_normal", hard_normal),
    ):
        if tensor.ndim != 3 or int(tensor.shape[-1]) != INPUT_DIM:
            raise ValueError(f"invalid {name} physical patch tensor")
        if not bool(torch.isfinite(tensor.float()).all()):
            raise ValueError(f"{name} contains non-finite values")
    if positive.shape != exact_clean.shape:
        raise ValueError("positive/exact physical patch mismatch")
    if tuple(repair_target.shape) != (*positive.shape[:2], 3):
        raise ValueError("physical repair target shape mismatch")
    normal = torch.cat([exact_clean.float(), hard_normal.float()], dim=0)
    values = normal.reshape(-1, INPUT_DIM).cpu().numpy().astype(np.float32)
    center = np.median(values, axis=0).astype(np.float32)
    mad = np.median(np.abs(values - center[None, :]), axis=0)
    scale = np.maximum(1.4826 * mad, float(input_scale_floor)).astype(np.float32)
    repair_scale = (
        torch.quantile(repair_target.float().abs().reshape(-1, 3), float(repair_quantile), dim=0)
        .cpu()
        .numpy()
    )
    repair_scale = np.maximum(repair_scale, float(repair_scale_floor)).astype(np.float32)
    return PhysicalRepairContract(
        input_center=center,
        input_scale=scale,
        repair_scale=repair_scale,
    )


class PhysicalPatchRepairField(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        hidden = int(width)
        self.point_mlp = nn.Sequential(
            nn.Linear(INPUT_DIM + 1, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.context_mlp = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 3),
        )
        final = self.fuse[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, normalized_patch: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        if normalized_patch.ndim != 3 or int(normalized_patch.shape[-1]) != INPUT_DIM:
            raise ValueError("invalid physical repair input")
        batch, points, _ = normalized_patch.shape
        t = torch.as_tensor(time, device=normalized_patch.device, dtype=normalized_patch.dtype)
        if t.ndim == 0:
            t = t.expand(batch)
        t = t.reshape(batch, 1, 1).expand(batch, points, 1)
        point = self.point_mlp(torch.cat([normalized_patch, t], dim=-1))
        pooled = torch.cat(
            [
                point.mean(dim=1),
                point.amax(dim=1),
                point.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        context = self.context_mlp(pooled).unsqueeze(1).expand(-1, points, -1)
        return 8.0 * torch.tanh(self.fuse(torch.cat([point, context], dim=-1)))


def advance_physical_patch(
    patch: torch.Tensor,
    normalized_repair: torch.Tensor,
    contract: PhysicalRepairContract,
    *,
    fraction: float,
) -> torch.Tensor:
    output = patch.clone()
    output[..., XYZ_SLICE] = output[..., XYZ_SLICE] + float(fraction) * contract.denormalize_repair(
        normalized_repair
    )
    return output


@torch.inference_mode()
def integrated_physical_repair_work(
    model: PhysicalPatchRepairField,
    patch: torch.Tensor,
    contract: PhysicalRepairContract,
    *,
    steps: int = 4,
    fraction: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    current = patch.float().clone()
    batch = int(current.shape[0])
    time = torch.zeros((batch,), device=current.device, dtype=current.dtype)
    work = torch.zeros(current.shape[:2], device=current.device, dtype=current.dtype)
    first: torch.Tensor | None = None
    for _ in range(int(steps)):
        repair = model(contract.transform(current), time)
        if first is None:
            first = repair
        work = work + float(fraction) * repair.square().sum(dim=-1)
        current = advance_physical_patch(current, repair, contract, fraction=float(fraction))
        time = time + float(fraction) * (1.0 - time)
    assert first is not None
    return work, current, first
