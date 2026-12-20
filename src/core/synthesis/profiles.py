"""Profiles for synthesis."""

from __future__ import annotations

import numpy as np
import torch

from core.geometry.masked_residual_chart import (
    align_normals_to_reference,
)
from core.geometry.normal_residual_chart import (
    build_surface_graph,
    estimate_oriented_normals,
)
from core.geometry.support_residual_chart import (
    SupportSeparatedNormalResidualChart,
    observable_code_projection,
)


@torch.inference_mode()
def _profile_from_code(
    chart: SupportSeparatedNormalResidualChart,
    basis: torch.Tensor,
    code: np.ndarray,
    window: torch.Tensor,
) -> tuple[np.ndarray, int]:
    code_tensor = torch.from_numpy(np.asarray(code, dtype=np.float32)[None]).to(basis.device)
    projection = observable_code_projection(
        basis,
        window,
        code_tensor,
        relative_eigenvalue_threshold=1.0e-3,
    )
    profile = chart.normalized_emitted_profile(basis, projection["code"], window)[0][0]
    return profile.cpu().numpy(), int(projection["observable_modes"].item())


def _normal_geometry(
    carriers: np.ndarray,
    *,
    graph_neighbours: int,
    normal_neighbours: int,
) -> tuple[list[np.ndarray], np.ndarray, list[object]]:
    raw_normals, spacings, graphs = [], [], []
    for points in carriers:
        normal, spacing, _ = estimate_oriented_normals(points, neighbours=int(normal_neighbours))
        graph, _ = build_surface_graph(points, neighbours=int(graph_neighbours))
        raw_normals.append(normal)
        spacings.append(spacing)
        graphs.append(graph)
    normals = [raw_normals[0]] + [
        align_normals_to_reference(carriers[index], raw_normals[index], carriers[0], raw_normals[0])
        for index in range(1, len(carriers))
    ]
    return normals, np.asarray(spacings, dtype=np.float32), graphs
