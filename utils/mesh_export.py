from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from skimage import measure

from model.state import get_path, set_path


PredictBatch = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def export_occupancy_mesh_obj(
    *,
    predict_batch: PredictBatch,
    batch: Mapping[str, Any],
    output_path: str | Path,
    query_input_path: str = "batch.pts_uniform",
    logits_path: str = "pred.uniform_logits",
    mirror_query_paths: tuple[str, ...] = ("batch.pts_nearSurface",),
    bounds: tuple[float, float] = (-1.0, 1.0),
    resolution: int = 128,
    chunk_size: int = 65536,
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    vertices, faces = occupancy_logits_to_mesh(
        predict_batch=predict_batch,
        batch=batch,
        query_input_path=query_input_path,
        logits_path=logits_path,
        mirror_query_paths=mirror_query_paths,
        bounds=bounds,
        resolution=resolution,
        chunk_size=chunk_size,
        threshold=threshold,
    )
    write_obj_mesh(vertices, faces, output_path)
    return vertices, faces


def occupancy_logits_to_mesh(
    *,
    predict_batch: PredictBatch,
    batch: Mapping[str, Any],
    query_input_path: str = "batch.pts_uniform",
    logits_path: str = "pred.uniform_logits",
    mirror_query_paths: tuple[str, ...] = ("batch.pts_nearSurface",),
    bounds: tuple[float, float] = (-1.0, 1.0),
    resolution: int = 128,
    chunk_size: int = 65536,
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    resolution = int(resolution)
    chunk_size = int(chunk_size)
    if resolution < 2:
        raise ValueError(f"resolution must be >= 2, got {resolution}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    low, high = float(bounds[0]), float(bounds[1])
    if not low < high:
        raise ValueError(f"bounds must be increasing, got {bounds!r}.")
    _require_single_sample_batch(batch)

    grid_points = make_query_grid(bounds=(low, high), resolution=resolution)
    logits_chunks: list[torch.Tensor] = []
    for start in range(0, len(grid_points), chunk_size):
        points = grid_points[start : start + chunk_size].unsqueeze(0)
        chunk_batch = _batch_with_query_points(
            batch,
            query_input_path=query_input_path,
            points=points,
            mirror_query_paths=mirror_query_paths,
        )
        state = predict_batch(chunk_batch)
        logits = get_path(state, logits_path)
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits_path {logits_path!r} must resolve to a torch.Tensor, got {type(logits)!r}.")
        logits_chunks.append(logits.detach().cpu().reshape(-1))

    values = torch.cat(logits_chunks, dim=0).numpy()
    expected_values = resolution**3
    if values.shape[0] != expected_values:
        raise ValueError(f"expected {expected_values} logits, got {values.shape[0]}.")
    volume = values.reshape(resolution, resolution, resolution)
    return marching_cubes_volume_to_mesh(volume, bounds=(low, high), threshold=threshold)


def make_query_grid(*, bounds: tuple[float, float], resolution: int) -> torch.Tensor:
    low, high = float(bounds[0]), float(bounds[1])
    coords = torch.linspace(low, high, int(resolution), dtype=torch.float32)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing="ij")
    return torch.stack((xx, yy, zz), dim=-1).reshape(-1, 3)


def marching_cubes_volume_to_mesh(
    volume: np.ndarray,
    *,
    bounds: tuple[float, float],
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"volume must have shape [R, R, R], got {volume.shape}.")
    min_value = float(np.min(volume))
    max_value = float(np.max(volume))
    threshold = float(threshold)
    if not min_value <= threshold <= max_value:
        raise ValueError(
            f"threshold {threshold} is outside occupancy volume range [{min_value}, {max_value}]."
        )

    low, high = float(bounds[0]), float(bounds[1])
    spacing = (high - low) / float(volume.shape[0] - 1)
    vertices, faces, _normals, _values = measure.marching_cubes(
        volume,
        level=threshold,
        spacing=(spacing, spacing, spacing),
    )
    vertices = np.asarray(vertices, dtype=np.float32) + np.asarray([low, low, low], dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    return vertices, faces


def write_obj_mesh(vertices: np.ndarray, faces: np.ndarray, output_path: str | Path) -> None:
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"OBJ vertices must have shape [N, 3], got {vertices.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"OBJ faces must have shape [F, 3], got {faces.shape}.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for x, y, z in vertices:
            file.write(f"v {float(x)} {float(y)} {float(z)}\n")
        for i, j, k in faces:
            file.write(f"f {int(i) + 1} {int(j) + 1} {int(k) + 1}\n")


def _batch_with_query_points(
    batch: Mapping[str, Any],
    *,
    query_input_path: str,
    points: torch.Tensor,
    mirror_query_paths: tuple[str, ...],
) -> Mapping[str, Any]:
    wrapped: dict[str, Any] = {"batch": copy.copy(dict(batch))}
    set_path(wrapped, query_input_path, points)
    for mirror_path in mirror_query_paths:
        set_path(wrapped, mirror_path, points)
    return wrapped["batch"]


def _require_single_sample_batch(batch: Mapping[str, Any]) -> None:
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            if int(value.shape[0]) != 1:
                raise ValueError("occupancy mesh export expects a single-sample batch.")
            return
