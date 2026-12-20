"""Dense paired counterfactual data description for Real3D-AD."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

REFERENCE_COUNT = 4
NORMAL_RELATIVE_DIM = 12
INPUT_DIM = 27
EMBEDDING_DIM = 32
DEFAULT_NEIGHBOURS = 96
FEATURE_CONTRACT = "stage9a_all_point_overlap_mean_k96_v1"
SCORE_CONTRACT = "squared_class_center_distance_top1pct_mean_v1"


def _feature_stack(value: np.ndarray | torch.Tensor) -> np.ndarray:
    array = value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != REFERENCE_COUNT:
        raise ValueError(f"expected [4,N,{NORMAL_RELATIVE_DIM}] feature stack, got {array.shape}")
    if array.shape[-1] != NORMAL_RELATIVE_DIM or array.shape[1] <= 0:
        raise ValueError(f"invalid normal-relative feature stack: {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("normal-relative feature stack contains non-finite values")
    return np.ascontiguousarray(array)


def _allowed_references(source_index: int | None) -> np.ndarray:
    if source_index is None:
        return np.arange(REFERENCE_COUNT, dtype=np.int64)
    source = int(source_index)
    if not 0 <= source < REFERENCE_COUNT:
        raise ValueError(f"source reference out of range: {source}")
    return np.asarray(
        [index for index in range(REFERENCE_COUNT) if index != source], dtype=np.int64
    )


def _pointwise_selected(features: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    values = features[allowed]
    selected = np.argmin(values.mean(axis=-1), axis=0)
    points = np.arange(values.shape[1], dtype=np.int64)
    return values[selected, points]


@dataclass(frozen=True)
class NormalFeatureContract:
    """Training-normal channel scale and empirical point-score distribution."""

    scale: np.ndarray
    sorted_clean_scores: np.ndarray

    def __post_init__(self) -> None:
        scale = np.asarray(self.scale, dtype=np.float32).reshape(-1)
        scores = np.asarray(self.sorted_clean_scores, dtype=np.float32).reshape(-1)
        if scale.shape != (NORMAL_RELATIVE_DIM,):
            raise ValueError(f"normal feature scale must have 12 values, got {scale.shape}")
        if scores.size == 0:
            raise ValueError("normal score distribution must not be empty")
        if not np.all(np.isfinite(scale)) or not np.all(np.isfinite(scores)):
            raise ValueError("normal feature contract contains non-finite values")
        if np.any(scale <= 0.0):
            raise ValueError("normal feature scale must be strictly positive")
        if np.any(scores[1:] < scores[:-1]):
            raise ValueError("normal score distribution must be sorted")
        object.__setattr__(self, "scale", np.ascontiguousarray(scale))
        object.__setattr__(self, "sorted_clean_scores", np.ascontiguousarray(scores))


def fit_training_normal_contract(
    feature_stacks: Sequence[np.ndarray | torch.Tensor],
    source_indices: Sequence[int],
    *,
    scale_floor: float = 1.0e-3,
) -> NormalFeatureContract:
    """Fit the fixed class contract from the four training-normal prototypes."""

    if len(feature_stacks) != REFERENCE_COUNT or len(source_indices) != REFERENCE_COUNT:
        raise ValueError("normal contract requires exactly four prototype feature stacks")
    stacks = [_feature_stack(value) for value in feature_stacks]
    sources = [int(value) for value in source_indices]
    if sorted(sources) != list(range(REFERENCE_COUNT)):
        raise ValueError(f"prototype source indices must be a permutation of 0..3, got {sources}")

    q95_rows: list[np.ndarray] = []
    for features, source in zip(stacks, sources, strict=True):
        selected = _pointwise_selected(features, _allowed_references(source))
        q95_rows.append(np.quantile(selected, 0.95, axis=0).astype(np.float32))
    scale = np.median(np.stack(q95_rows, axis=0), axis=0).astype(np.float32)
    scale = np.maximum(scale, float(scale_floor)).astype(np.float32)

    clean_scores: list[np.ndarray] = []
    for features, source in zip(stacks, sources, strict=True):
        allowed = _allowed_references(source)
        normalized = np.clip(features[allowed] / scale[None, None, :], 0.0, 40.0).astype(np.float32)
        clean_scores.append(normalized.mean(axis=-1).min(axis=0).astype(np.float32))
    sorted_scores = np.sort(np.concatenate(clean_scores).astype(np.float32, copy=False))
    return NormalFeatureContract(scale=scale, sorted_clean_scores=sorted_scores)


def normalised_object_contract(
    feature_stack: np.ndarray | torch.Tensor,
    contract: NormalFeatureContract,
    *,
    source_index: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized stack, point percentile, reference score, and allowed refs."""

    features = _feature_stack(feature_stack)
    allowed = _allowed_references(source_index)
    normalized = np.clip(features / contract.scale[None, None, :], 0.0, 40.0).astype(np.float32)
    reference_score = normalized[allowed].mean(axis=-1).astype(np.float32)
    raw = reference_score.min(axis=0)
    ranks = np.searchsorted(contract.sorted_clean_scores, raw.astype(np.float64), side="right")
    percentile = ((ranks + 1.0) / float(contract.sorted_clean_scores.size + 1)).astype(np.float32)
    return normalized, percentile, reference_score, allowed


@dataclass(frozen=True)
class DenseNeighbourhoodCover:
    """All-point KNN cover shared by exact anomaly/clean pairs."""

    indices: np.ndarray
    normalised_distances: np.ndarray
    ranks: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.indices, dtype=np.int64)
        distances = np.asarray(self.normalised_distances, dtype=np.float32)
        ranks = np.asarray(self.ranks, dtype=np.float32).reshape(-1)
        if indices.ndim != 2 or indices.shape != distances.shape:
            raise ValueError("cover indices and distances must have matching [N,K] shape")
        if indices.shape[0] <= 0 or indices.shape[1] <= 0:
            raise ValueError("dense neighbourhood cover must not be empty")
        if ranks.shape != (indices.shape[1],):
            raise ValueError("cover ranks must contain exactly K values")
        if np.any(indices < 0) or np.any(indices >= indices.shape[0]):
            raise ValueError("cover contains out-of-range point indices")
        if not np.all(np.isfinite(distances)) or not np.all(np.isfinite(ranks)):
            raise ValueError("cover contains non-finite values")
        if np.any(distances < 0.0) or np.any(distances > 1.0 + 1.0e-6):
            raise ValueError("cover distances must be normalized to [0,1]")
        object.__setattr__(self, "indices", np.ascontiguousarray(indices))
        object.__setattr__(self, "normalised_distances", np.ascontiguousarray(distances))
        object.__setattr__(self, "ranks", np.ascontiguousarray(ranks))


def build_dense_neighbourhood_cover(
    points: np.ndarray,
    *,
    neighbours: int = DEFAULT_NEIGHBOURS,
) -> DenseNeighbourhoodCover:
    """Build a deterministic all-point Euclidean KNN cover."""

    xyz = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if xyz.shape[0] <= 0 or not np.all(np.isfinite(xyz)):
        raise ValueError("points must be a finite non-empty [N,3] array")
    count = xyz.shape[0]
    k = min(max(int(neighbours), 1), count)
    distance, indices = cKDTree(xyz).query(xyz, k=k, workers=1)
    distance = np.asarray(distance, dtype=np.float64).reshape(count, k)
    indices = np.asarray(indices, dtype=np.int64).reshape(count, k)

    # cKDTree is deterministic for non-ties. Explicit index ordering makes
    # duplicate-coordinate ties deterministic and guarantees self membership.
    for center in range(count):
        if not np.any(indices[center] == center):
            indices[center, -1] = center
            distance[center, -1] = 0.0
    order = np.lexsort((indices, distance), axis=1)
    indices = np.take_along_axis(indices, order, axis=1)
    distance = np.take_along_axis(distance, order, axis=1)
    denominator = np.maximum(distance.max(axis=1, keepdims=True), 1.0e-6)
    normalised = (distance / denominator).astype(np.float32)
    ranks = np.linspace(0.0, 1.0, num=k, dtype=np.float32)
    return DenseNeighbourhoodCover(
        indices=indices,
        normalised_distances=normalised,
        ranks=ranks,
    )


def build_dense_stage9_features(
    feature_stack: np.ndarray | torch.Tensor,
    points: np.ndarray,
    contract: NormalFeatureContract,
    *,
    source_index: int | None,
    cover: DenseNeighbourhoodCover | None = None,
    neighbours: int = DEFAULT_NEIGHBOURS,
    chunk_size: int = 256,
) -> np.ndarray:
    """Convert a full 12-D reference stack into one unique 27-D row per point."""

    normalized, percentile, reference_score, allowed = normalised_object_contract(
        feature_stack, contract, source_index=source_index
    )
    point_count = normalized.shape[1]
    neighbourhood = cover or build_dense_neighbourhood_cover(points, neighbours=neighbours)
    if neighbourhood.indices.shape[0] != point_count:
        raise ValueError(
            f"feature/cover point mismatch: {point_count} != {neighbourhood.indices.shape[0]}"
        )
    size = max(int(chunk_size), 1)
    accumulator = np.zeros((point_count, INPUT_DIM), dtype=np.float64)
    overlap = np.zeros(point_count, dtype=np.int64)

    for start in range(0, point_count, size):
        stop = min(start + size, point_count)
        patch_indices = neighbourhood.indices[start:stop]
        # [allowed, centres, neighbours] -> one Stage-9A reference per centre.
        patch_reference_score = reference_score[:, patch_indices].mean(axis=2)
        chosen_local = np.argmin(patch_reference_score, axis=0)
        chosen_global = allowed[chosen_local]
        selected = normalized[chosen_global[:, None], patch_indices]
        centred = selected - selected.mean(axis=1, keepdims=True)
        base = percentile[patch_indices, None]
        radius = neighbourhood.normalised_distances[start:stop, :, None]
        rank = np.broadcast_to(
            neighbourhood.ranks[None, :, None],
            (stop - start, neighbourhood.ranks.size, 1),
        )
        patch = np.concatenate([selected, centred, base, radius, rank], axis=2)
        if patch.shape[-1] != INPUT_DIM or not np.all(np.isfinite(patch)):
            raise RuntimeError(f"invalid dense Stage-9 patch chunk: {patch.shape}")
        flat_indices = patch_indices.reshape(-1)
        flat_patch = patch.reshape(-1, INPUT_DIM)
        for channel in range(INPUT_DIM):
            accumulator[:, channel] += np.bincount(
                flat_indices,
                weights=flat_patch[:, channel],
                minlength=point_count,
            )
        overlap += np.bincount(flat_indices, minlength=point_count)

    if np.any(overlap <= 0):
        missing = np.flatnonzero(overlap <= 0)
        raise RuntimeError(f"dense cover left points without representation: {missing[:16]}")
    dense = (accumulator / overlap[:, None]).astype(np.float32)
    if dense.shape != (point_count, INPUT_DIM) or not np.all(np.isfinite(dense)):
        raise RuntimeError(f"invalid dense Stage-9 feature tensor: {dense.shape}")
    return np.ascontiguousarray(dense)


def build_dense_stage9_feature_batch(
    feature_stacks: Sequence[np.ndarray | torch.Tensor],
    points: np.ndarray,
    contract: NormalFeatureContract,
    *,
    source_index: int | None,
    cover: DenseNeighbourhoodCover | None = None,
    neighbours: int = DEFAULT_NEIGHBOURS,
    chunk_size: int = 256,
) -> np.ndarray:
    """Build several dense tensors with one shared geometric cover pass.

    Every object is normalized and selects its Stage-9A reference independently.
    The optimization only combines the identical overlap-accumulation schedule
    used by :func:`build_dense_stage9_features`.
    """

    if not feature_stacks:
        raise ValueError("dense Stage-9 feature batch must not be empty")
    rows = [
        normalised_object_contract(value, contract, source_index=source_index)
        for value in feature_stacks
    ]
    normalized = np.stack([row[0] for row in rows], axis=0)
    percentile = np.stack([row[1] for row in rows], axis=0)
    reference_score = np.stack([row[2] for row in rows], axis=0)
    allowed = rows[0][3]
    if any(not np.array_equal(row[3], allowed) for row in rows[1:]):
        raise RuntimeError("dense feature batch allowed-reference drift")

    batch = int(normalized.shape[0])
    point_count = int(normalized.shape[2])
    neighbourhood = cover or build_dense_neighbourhood_cover(points, neighbours=neighbours)
    if neighbourhood.indices.shape[0] != point_count:
        raise ValueError(
            f"feature/cover point mismatch: {point_count} != {neighbourhood.indices.shape[0]}"
        )

    size = max(int(chunk_size), 1)
    accumulator = np.zeros((batch, point_count, INPUT_DIM), dtype=np.float64)
    overlap = np.zeros(point_count, dtype=np.int64)
    batch_offsets = np.arange(batch, dtype=np.int64) * point_count

    for start in range(0, point_count, size):
        stop = min(start + size, point_count)
        patch_indices = neighbourhood.indices[start:stop]
        # [B, allowed, centres, neighbours] -> one reference per object/centre.
        patch_reference_score = np.take(reference_score, patch_indices, axis=2).mean(axis=3)
        chosen_local = np.argmin(patch_reference_score, axis=1)
        chosen_global = allowed[chosen_local]
        selected = normalized[
            np.arange(batch, dtype=np.int64)[:, None, None],
            chosen_global[:, :, None],
            patch_indices[None, :, :],
            :,
        ]
        centred = selected - selected.mean(axis=2, keepdims=True)
        base = np.take(percentile, patch_indices, axis=1)[..., None]
        radius = np.broadcast_to(
            neighbourhood.normalised_distances[None, start:stop, :, None],
            (batch, stop - start, patch_indices.shape[1], 1),
        )
        rank = np.broadcast_to(
            neighbourhood.ranks[None, None, :, None],
            (batch, stop - start, neighbourhood.ranks.size, 1),
        )
        patch = np.concatenate([selected, centred, base, radius, rank], axis=3)
        if patch.shape[-1] != INPUT_DIM or not np.all(np.isfinite(patch)):
            raise RuntimeError(f"invalid dense Stage-9 batch chunk: {patch.shape}")

        flat_indices = patch_indices.reshape(-1)
        combined_indices = (flat_indices[None, :] + batch_offsets[:, None]).reshape(-1)
        flat_patch = patch.reshape(-1, INPUT_DIM)
        for channel in range(INPUT_DIM):
            accumulator[:, :, channel] += np.bincount(
                combined_indices,
                weights=flat_patch[:, channel],
                minlength=batch * point_count,
            ).reshape(batch, point_count)
        overlap += np.bincount(flat_indices, minlength=point_count)

    if np.any(overlap <= 0):
        missing = np.flatnonzero(overlap <= 0)
        raise RuntimeError(f"dense cover left points without representation: {missing[:16]}")
    dense = (accumulator / overlap[None, :, None]).astype(np.float32)
    expected = (batch, point_count, INPUT_DIM)
    if dense.shape != expected or not np.all(np.isfinite(dense)):
        raise RuntimeError(f"invalid dense Stage-9 feature batch: {dense.shape}")
    return np.ascontiguousarray(dense)


def build_dense_exact_pair(
    anomaly_stack: np.ndarray | torch.Tensor,
    clean_stack: np.ndarray | torch.Tensor,
    clean_points: np.ndarray,
    contract: NormalFeatureContract,
    *,
    source_index: int,
    neighbours: int = DEFAULT_NEIGHBOURS,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, DenseNeighbourhoodCover]:
    """Build aligned anomaly/clean dense features with one clean-geometry cover."""

    cover = build_dense_neighbourhood_cover(clean_points, neighbours=neighbours)
    anomaly = build_dense_stage9_features(
        anomaly_stack,
        clean_points,
        contract,
        source_index=source_index,
        cover=cover,
        chunk_size=chunk_size,
    )
    clean = build_dense_stage9_features(
        clean_stack,
        clean_points,
        contract,
        source_index=source_index,
        cover=cover,
        chunk_size=chunk_size,
    )
    return anomaly, clean, cover


def changed_point_mask(
    anomaly_points: np.ndarray,
    clean_points: np.ndarray,
    *,
    threshold: float = 1.0e-8,
) -> np.ndarray:
    anomaly = np.asarray(anomaly_points, dtype=np.float32).reshape(-1, 3)
    clean = np.asarray(clean_points, dtype=np.float32).reshape(-1, 3)
    if anomaly.shape != clean.shape or not np.all(np.isfinite(anomaly)):
        raise ValueError("anomaly/clean point correspondence is invalid")
    if not np.all(np.isfinite(clean)):
        raise ValueError("clean points contain non-finite values")
    return np.linalg.norm(anomaly - clean, axis=1) > float(threshold)


class PointDataDescriptionEncoder(nn.Module):
    """One shared bias-free point encoder for every class and detector arm."""

    def __init__(
        self,
        *,
        width: int = 64,
        embedding_dim: int = EMBEDDING_DIM,
    ) -> None:
        super().__init__()
        if int(width) <= 0 or int(embedding_dim) <= 0:
            raise ValueError("encoder dimensions must be positive")
        self.embedding_dim = int(embedding_dim)
        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, int(width), bias=False),
            nn.SiLU(),
            nn.Linear(int(width), int(width), bias=False),
            nn.SiLU(),
            nn.Linear(int(width), self.embedding_dim, bias=False),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2 or int(features.shape[-1]) != INPUT_DIM:
            raise ValueError(
                f"expected [...,{INPUT_DIM}] point features, got {tuple(features.shape)}"
            )
        if not bool(torch.isfinite(features).all()):
            raise ValueError("point features contain non-finite values")
        return self.network(features)


def clamp_center_components(center: torch.Tensor, *, minimum_abs: float = 0.1) -> torch.Tensor:
    values = torch.as_tensor(center)
    if values.ndim != 1 or not bool(torch.isfinite(values).all()):
        raise ValueError("normal center must be a finite vector")
    floor = float(minimum_abs)
    if floor <= 0.0:
        raise ValueError("minimum center magnitude must be positive")
    sign = torch.where(values < 0.0, -torch.ones_like(values), torch.ones_like(values))
    return torch.where(values.abs() < floor, sign * floor, values)


@torch.inference_mode()
def initialise_frozen_normal_center(
    encoder: PointDataDescriptionEncoder,
    feature_batches: torch.Tensor | Iterable[torch.Tensor],
    *,
    minimum_abs: float = 0.1,
    batch_size: int = 8192,
) -> torch.Tensor:
    """Compute one frozen center from initial-encoder training-normal embeddings."""

    batches: Iterable[torch.Tensor]
    batches = (feature_batches,) if torch.is_tensor(feature_batches) else feature_batches
    parameter = next(encoder.parameters())
    device = parameter.device
    total = torch.zeros(encoder.embedding_dim, dtype=torch.float64, device=device)
    count = 0
    for batch in batches:
        values = torch.as_tensor(batch, dtype=parameter.dtype, device=device)
        if values.ndim < 2 or int(values.shape[-1]) != INPUT_DIM:
            raise ValueError(f"invalid normal feature batch: {tuple(values.shape)}")
        flat = values.reshape(-1, INPUT_DIM)
        for start in range(0, flat.shape[0], max(int(batch_size), 1)):
            embedding = encoder(flat[start : start + max(int(batch_size), 1)])
            total += embedding.to(torch.float64).sum(dim=0)
            count += int(embedding.shape[0])
    if count <= 0:
        raise ValueError("cannot initialize a center from zero normal points")
    center = (total / float(count)).to(dtype=parameter.dtype)
    return clamp_center_components(center, minimum_abs=minimum_abs).detach()


def squared_center_energy(embedding: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    if embedding.ndim < 2:
        raise ValueError("embedding must include a point dimension")
    center_value = torch.as_tensor(center, device=embedding.device, dtype=embedding.dtype)
    if center_value.shape != (embedding.shape[-1],):
        raise ValueError(
            f"center/embedding mismatch: {tuple(center_value.shape)} / {embedding.shape[-1]}"
        )
    return (embedding - center_value).square().sum(dim=-1)


def point_energy(
    encoder: PointDataDescriptionEncoder,
    features: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    return squared_center_energy(encoder(features), center)


@dataclass(frozen=True)
class DataDescriptionLossConfig:
    rho: float = 1.0
    delta: float = 0.5
    abnormal_weight: float = 1.0
    pair_weight: float = 1.0

    def __post_init__(self) -> None:
        if float(self.rho) <= 0.0 or float(self.delta) < 0.0:
            raise ValueError("data-description margins are invalid")
        if float(self.abnormal_weight) < 0.0 or float(self.pair_weight) < 0.0:
            raise ValueError("data-description loss weights must be non-negative")


def normal_compactness_loss(*energy_rows: torch.Tensor) -> torch.Tensor:
    """Mean finite energy over one or more normal-only point collections."""

    if not energy_rows:
        raise ValueError("normal compactness requires at least one energy tensor")
    reference = torch.as_tensor(energy_rows[0])
    total = torch.zeros((), device=reference.device, dtype=reference.dtype)
    count = 0
    for row in energy_rows:
        values = torch.as_tensor(row, device=reference.device, dtype=reference.dtype)
        if values.numel() <= 0:
            raise ValueError("normal compactness energy rows must not be empty")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("normal compactness energies contain non-finite values")
        total = total + values.reshape(-1).sum()
        count += int(values.numel())
    return total / float(count)


def data_description_loss_from_energies(
    normal_energy: torch.Tensor,
    anomaly_energy: torch.Tensor,
    clean_energy: torch.Tensor,
    changed_mask: torch.Tensor,
    *,
    config: DataDescriptionLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Normal compactness, changed-point exclusion, and exact-pair ranking."""

    cfg = config or DataDescriptionLossConfig()
    normal = torch.as_tensor(normal_energy)
    anomaly = torch.as_tensor(anomaly_energy, device=normal.device, dtype=normal.dtype)
    clean = torch.as_tensor(clean_energy, device=normal.device, dtype=normal.dtype)
    changed = torch.as_tensor(changed_mask, device=normal.device, dtype=torch.bool)
    if anomaly.shape != clean.shape or anomaly.shape != changed.shape:
        raise ValueError(
            f"paired energy/mask shape mismatch: {anomaly.shape}/{clean.shape}/{changed.shape}"
        )
    if anomaly.ndim != 2:
        raise ValueError("paired energies must have [B,N] shape")
    if normal.numel() <= 0:
        raise ValueError("normal energy must not be empty")
    if not all(bool(torch.isfinite(value).all()) for value in (normal, anomaly, clean)):
        raise ValueError("data-description energies contain non-finite values")
    if not bool(changed.any()):
        raise ValueError("paired batch has no changed points")
    if not bool(changed.any(dim=1).all()):
        raise ValueError("every exact pair must contain at least one changed point")

    unchanged_anomaly = anomaly[~changed]
    normal_sum = normal.reshape(-1).sum() + clean.reshape(-1).sum()
    normal_count = int(normal.numel() + clean.numel())
    if unchanged_anomaly.numel() > 0:
        normal_sum = normal_sum + unchanged_anomaly.sum()
        normal_count += int(unchanged_anomaly.numel())
    normal_loss = normal_sum / float(normal_count)

    abnormal_loss = F.relu(float(cfg.rho) - anomaly[changed]).mean()
    pair_rows: list[torch.Tensor] = []
    for row in range(anomaly.shape[0]):
        mask = changed[row]
        pair_rows.append(
            F.relu(float(cfg.delta) + clean[row, mask].mean() - anomaly[row, mask].mean())
        )
    pair_loss = torch.stack(pair_rows).mean()
    total = (
        normal_loss
        + float(cfg.abnormal_weight) * abnormal_loss
        + float(cfg.pair_weight) * pair_loss
    )
    components = {
        "normal": normal_loss,
        "abnormal": abnormal_loss,
        "pair": pair_loss,
        "total": total,
    }
    return total, components


def sampled_data_description_loss_from_energies(
    normal_energy: torch.Tensor,
    clean_normal_energy: torch.Tensor,
    anomaly_unchanged_energy: torch.Tensor,
    anomaly_changed_energy: torch.Tensor,
    pair_clean_changed_energy: torch.Tensor,
    *,
    config: DataDescriptionLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """PCDD loss for independently sampled changed and unchanged point rows.

    The exact-pair clean row may come from a deterministic within-stratum
    permutation, so its changed-point width is intentionally allowed to differ
    from the anomaly row. Pair ranking is therefore defined from per-record
    means rather than same-width elementwise tensors.
    """

    cfg = config or DataDescriptionLossConfig()
    normal = torch.as_tensor(normal_energy)
    device, dtype = normal.device, normal.dtype
    clean_normal = torch.as_tensor(clean_normal_energy, device=device, dtype=dtype)
    anomaly_unchanged = torch.as_tensor(anomaly_unchanged_energy, device=device, dtype=dtype)
    anomaly_changed = torch.as_tensor(anomaly_changed_energy, device=device, dtype=dtype)
    pair_clean_changed = torch.as_tensor(pair_clean_changed_energy, device=device, dtype=dtype)
    values = (
        normal,
        clean_normal,
        anomaly_unchanged,
        anomaly_changed,
        pair_clean_changed,
    )
    if any(value.numel() <= 0 for value in values):
        raise ValueError("sampled data-description energy rows must not be empty")
    if not all(bool(torch.isfinite(value).all()) for value in values):
        raise ValueError("sampled data-description energies contain non-finite values")

    normal_loss = normal_compactness_loss(
        normal,
        clean_normal,
        anomaly_unchanged,
    )
    abnormal_loss = F.relu(float(cfg.rho) - anomaly_changed.reshape(-1)).mean()

    anomaly_rows = (
        anomaly_changed.reshape(1, -1)
        if anomaly_changed.ndim == 1
        else anomaly_changed.reshape(anomaly_changed.shape[0], -1)
    )
    clean_rows = (
        pair_clean_changed.reshape(1, -1)
        if pair_clean_changed.ndim == 1
        else pair_clean_changed.reshape(pair_clean_changed.shape[0], -1)
    )
    if anomaly_rows.shape[0] != clean_rows.shape[0]:
        raise ValueError(
            "sampled pair ranking requires the same batch row count: "
            f"{anomaly_rows.shape[0]} != {clean_rows.shape[0]}"
        )
    pair_loss = F.relu(float(cfg.delta) + clean_rows.mean(dim=1) - anomaly_rows.mean(dim=1)).mean()
    total = (
        normal_loss
        + float(cfg.abnormal_weight) * abnormal_loss
        + float(cfg.pair_weight) * pair_loss
    )
    return total, {
        "normal": normal_loss,
        "abnormal": abnormal_loss,
        "pair": pair_loss,
        "total": total,
    }


def sampled_data_description_loss(
    encoder: PointDataDescriptionEncoder,
    normal_features: torch.Tensor,
    clean_normal_features: torch.Tensor,
    anomaly_unchanged_features: torch.Tensor,
    anomaly_changed_features: torch.Tensor,
    pair_clean_changed_features: torch.Tensor,
    center: torch.Tensor,
    *,
    config: DataDescriptionLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply the sampled formal-cache PCDD objective to point features."""

    return sampled_data_description_loss_from_energies(
        point_energy(encoder, normal_features, center),
        point_energy(encoder, clean_normal_features, center),
        point_energy(encoder, anomaly_unchanged_features, center),
        point_energy(encoder, anomaly_changed_features, center),
        point_energy(encoder, pair_clean_changed_features, center),
        config=config,
    )


def data_description_loss(
    encoder: PointDataDescriptionEncoder,
    normal_features: torch.Tensor,
    anomaly_features: torch.Tensor,
    clean_features: torch.Tensor,
    changed_mask: torch.Tensor,
    center: torch.Tensor,
    *,
    config: DataDescriptionLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    normal_energy = point_energy(encoder, normal_features, center)
    anomaly_energy = point_energy(encoder, anomaly_features, center)
    clean_energy = point_energy(encoder, clean_features, center)
    return data_description_loss_from_energies(
        normal_energy,
        anomaly_energy,
        clean_energy,
        changed_mask,
        config=config,
    )


def top_fraction_mean(
    energy: torch.Tensor,
    *,
    fraction: float = 0.01,
    dim: int = -1,
) -> torch.Tensor:
    values = torch.as_tensor(energy)
    if values.ndim == 0 or values.shape[dim] <= 0:
        raise ValueError("energy must contain a non-empty point dimension")
    ratio = float(fraction)
    if not 0.0 < ratio <= 1.0:
        raise ValueError("top fraction must lie in (0,1]")
    count = min(values.shape[dim], max(1, int(math.ceil(values.shape[dim] * ratio))))
    return torch.topk(values, k=count, dim=dim, largest=True, sorted=False).values.mean(dim=dim)
