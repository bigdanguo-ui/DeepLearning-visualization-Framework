from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from plyfile import PlyData
except ImportError:  # pragma: no cover - covered by environments without plyfile installed.
    PlyData = None  # type: ignore[assignment]


_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class L1ChamferEvalConfig:
    pred_root: Path
    pred_filename: str
    gt_root: Path
    gt_patterns: tuple[str, ...]
    output_csv: Path
    summary_json: Path
    sample_points: int = 10000
    seed: int = 0
    resample_pred: bool = False
    resample_gt: bool = False
    fail_fast: bool = False
    distance_chunk_size: int = 1024


@dataclass(frozen=True, slots=True)
class GeometryMetricRow:
    sample_key: str
    pred_path: str
    gt_path: str
    l1_cd: float | None
    pred_points: int | None
    gt_points: int | None
    error: str = ""


@dataclass(frozen=True, slots=True)
class GeometryMetricSummary:
    metric: str
    num_samples: int
    num_success: int
    num_failed: int
    mean_l1_cd: float | None
    median_l1_cd: float | None
    sample_points: int
    seed: int
    resample_pred: bool
    resample_gt: bool
    failures: tuple[dict[str, str], ...]


def evaluate_l1_chamfer(sample_keys: Iterable[str], config: L1ChamferEvalConfig) -> GeometryMetricSummary:
    _validate_config(config)
    rows: list[GeometryMetricRow] = []

    for sample_key in sample_keys:
        sample_key = str(sample_key)
        pred_path = prediction_path(config.pred_root, sample_key, config.pred_filename)
        try:
            gt_path = resolve_gt_path(config.gt_root, config.gt_patterns, sample_key)
            seed = stable_sample_seed(config.seed, sample_key)
            pred_points = load_geometry_points(
                pred_path,
                sample_points=config.sample_points,
                seed=seed,
                resample=config.resample_pred,
            )
            gt_points = load_geometry_points(
                gt_path,
                sample_points=config.sample_points,
                seed=seed,
                resample=config.resample_gt,
            )
            l1_cd = l1_chamfer_distance(
                pred_points,
                gt_points,
                chunk_size=config.distance_chunk_size,
            )
            rows.append(
                GeometryMetricRow(
                    sample_key=sample_key,
                    pred_path=str(pred_path),
                    gt_path=str(gt_path),
                    l1_cd=l1_cd,
                    pred_points=int(len(pred_points)),
                    gt_points=int(len(gt_points)),
                )
            )
        except Exception as exc:
            if config.fail_fast:
                raise
            rows.append(
                GeometryMetricRow(
                    sample_key=sample_key,
                    pred_path=str(pred_path),
                    gt_path="",
                    l1_cd=None,
                    pred_points=None,
                    gt_points=None,
                    error=str(exc),
                )
            )

    summary = summarize_l1_rows(rows, config)
    write_l1_outputs(rows, summary, config)
    return summary


def load_geometry_points(
    path: str | Path,
    *,
    sample_points: int,
    seed: int,
    resample: bool = False,
) -> np.ndarray:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        vertices, faces = read_obj_mesh(path)
        return sample_mesh_surface(vertices, faces, sample_points=sample_points, seed=seed)
    if suffix == ".ply":
        points = read_ply_points(path)
        if resample:
            return resample_points(points, sample_points=sample_points, seed=seed)
        return points
    raise ValueError(f"unsupported geometry format {suffix!r}; expected '.obj' or '.ply'.")


def read_obj_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                continue
            if parts[0] == "f" and len(parts) >= 4:
                face = [_parse_obj_index(token, len(vertices)) for token in parts[1:]]
                for index in range(1, len(face) - 1):
                    faces.append([face[0], face[index], face[index + 1]])

    vertices_array = _require_points(np.asarray(vertices, dtype=np.float32), f"OBJ vertices in {path}")
    faces_array = np.asarray(faces, dtype=np.int64)
    if faces_array.ndim != 2 or faces_array.shape[1] != 3 or len(faces_array) == 0:
        raise ValueError(f"OBJ mesh must contain triangular faces, got {faces_array.shape} in {path}.")
    if faces_array.min() < 0 or faces_array.max() >= len(vertices_array):
        raise ValueError(f"OBJ face index out of range in {path}.")
    return vertices_array, faces_array


def read_ply_points(path: str | Path) -> np.ndarray:
    path = Path(path)
    if PlyData is None:
        return _read_ascii_ply_points(path)

    ply = PlyData.read(path)
    try:
        vertex = ply["vertex"].data
    except Exception as exc:
        raise ValueError(f"PLY point cloud must contain a vertex element: {path}") from exc
    names = set(vertex.dtype.names or ())
    missing = {"x", "y", "z"} - names
    if missing:
        raise ValueError(f"PLY vertex element missing coordinates {sorted(missing)}: {path}")
    points = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32, copy=False)
    return _require_points(points, f"PLY points in {path}")


def sample_mesh_surface(vertices: np.ndarray, faces: np.ndarray, *, sample_points: int, seed: int) -> np.ndarray:
    vertices = _require_points(np.asarray(vertices, dtype=np.float32), "mesh vertices")
    faces = np.asarray(faces, dtype=np.int64)
    if sample_points <= 0:
        raise ValueError(f"sample_points must be positive, got {sample_points}.")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"mesh faces must have shape [F, 3], got {faces.shape}.")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("mesh faces contain indices outside the vertex array.")

    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    valid = areas > 0.0
    if not np.any(valid):
        raise ValueError("mesh has no positive-area faces.")

    triangles = triangles[valid]
    areas = areas[valid]
    probabilities = areas / areas.sum()
    rng = np.random.default_rng(int(seed))
    selected = rng.choice(len(triangles), size=int(sample_points), replace=True, p=probabilities)
    chosen = triangles[selected]

    r1 = rng.random(int(sample_points), dtype=np.float32)
    r2 = rng.random(int(sample_points), dtype=np.float32)
    sqrt_r1 = np.sqrt(r1)
    weights_a = 1.0 - sqrt_r1
    weights_b = sqrt_r1 * (1.0 - r2)
    weights_c = sqrt_r1 * r2
    points = (
        weights_a[:, None] * chosen[:, 0]
        + weights_b[:, None] * chosen[:, 1]
        + weights_c[:, None] * chosen[:, 2]
    )
    return points.astype(np.float32, copy=False)


def resample_points(points: np.ndarray, *, sample_points: int, seed: int) -> np.ndarray:
    points = _require_points(np.asarray(points, dtype=np.float32), "point cloud")
    if sample_points <= 0:
        raise ValueError(f"sample_points must be positive, got {sample_points}.")
    replace = len(points) < int(sample_points)
    rng = np.random.default_rng(int(seed))
    indices = rng.choice(len(points), size=int(sample_points), replace=replace)
    return points[indices].astype(np.float32, copy=False)


def l1_chamfer_distance(pred: np.ndarray, target: np.ndarray, *, chunk_size: int = 1024) -> float:
    pred = _require_points(np.asarray(pred, dtype=np.float32), "pred point cloud")
    target = _require_points(np.asarray(target, dtype=np.float32), "target point cloud")
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    pred_to_target = _mean_min_l1(pred, target, chunk_size=chunk_size)
    target_to_pred = _mean_min_l1(target, pred, chunk_size=chunk_size)
    return float(pred_to_target + target_to_pred)


def prediction_path(pred_root: str | Path, sample_key: str, pred_filename: str) -> Path:
    return Path(pred_root).joinpath(*safe_sample_parts(sample_key), str(pred_filename))


def resolve_gt_path(gt_root: str | Path, gt_patterns: tuple[str, ...], sample_key: str) -> Path:
    root = Path(gt_root)
    candidates = [root / pattern.format(sample_key=sample_key) for pattern in gt_patterns]
    for path in candidates:
        if path.is_file():
            return path
    rendered = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"GT geometry file not found for sample_key {sample_key!r}; tried: {rendered}")


def stable_sample_seed(seed: int, sample_key: str) -> int:
    key = f"{int(seed)}:{sample_key}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**32)


def summarize_l1_rows(
    rows: list[GeometryMetricRow],
    config: L1ChamferEvalConfig,
) -> GeometryMetricSummary:
    values = [row.l1_cd for row in rows if row.l1_cd is not None]
    failures = tuple(
        {
            "sample_key": row.sample_key,
            "pred_path": row.pred_path,
            "gt_path": row.gt_path,
            "error": row.error,
        }
        for row in rows
        if row.error
    )
    return GeometryMetricSummary(
        metric="l1_cd",
        num_samples=len(rows),
        num_success=len(values),
        num_failed=len(failures),
        mean_l1_cd=float(np.mean(values)) if values else None,
        median_l1_cd=float(np.median(values)) if values else None,
        sample_points=int(config.sample_points),
        seed=int(config.seed),
        resample_pred=bool(config.resample_pred),
        resample_gt=bool(config.resample_gt),
        failures=failures,
    )


def write_l1_outputs(
    rows: list[GeometryMetricRow],
    summary: GeometryMetricSummary,
    config: L1ChamferEvalConfig,
) -> None:
    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with config.output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("sample_key", "pred_path", "gt_path", "l1_cd", "pred_points", "gt_points", "error"),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    config.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with config.summary_json.open("w", encoding="utf-8") as file:
        json.dump(asdict(summary), file, ensure_ascii=False, indent=2)
        file.write("\n")


def safe_sample_parts(sample_key: str) -> list[str]:
    parts = [part for part in str(sample_key).replace("\\", "/").split("/") if part not in ("", ".", "..")]
    return [_safe_filename(part) for part in parts] or ["sample"]


def _mean_min_l1(source: np.ndarray, target: np.ndarray, *, chunk_size: int) -> float:
    mins: list[np.ndarray] = []
    for start in range(0, len(source), chunk_size):
        chunk = source[start : start + chunk_size]
        dist = np.abs(chunk[:, None, :] - target[None, :, :]).sum(axis=2)
        mins.append(dist.min(axis=1))
    return float(np.concatenate(mins).mean(dtype=np.float64))


def _require_points(points: np.ndarray, name: str) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{name} must have shape [N, 3] and contain at least one point, got {points.shape}.")
    return points


def _read_ascii_ply_points(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as file:
        first = file.readline().strip()
        if first != "ply":
            raise ValueError(f"PLY file must start with 'ply': {path}")

        vertex_count: int | None = None
        vertex_properties: list[str] = []
        current_element: str | None = None
        is_ascii = False

        for raw_line in file:
            line = raw_line.strip()
            if line == "end_header":
                break
            if not line:
                continue
            parts = line.split()
            if parts[:2] == ["format", "ascii"]:
                is_ascii = True
                continue
            if parts[:1] == ["element"] and len(parts) >= 3:
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
                    vertex_properties = []
                continue
            if parts[:1] == ["property"] and current_element == "vertex" and len(parts) >= 3:
                vertex_properties.append(parts[-1])

        if not is_ascii:
            raise ImportError(f"install plyfile to read non-ASCII PLY files: {path}")
        if vertex_count is None:
            raise ValueError(f"PLY point cloud must contain a vertex element: {path}")

        missing = {"x", "y", "z"} - set(vertex_properties)
        if missing:
            raise ValueError(f"PLY vertex element missing coordinates {sorted(missing)}: {path}")
        x_index = vertex_properties.index("x")
        y_index = vertex_properties.index("y")
        z_index = vertex_properties.index("z")

        points = np.empty((vertex_count, 3), dtype=np.float32)
        for index in range(vertex_count):
            parts = file.readline().split()
            if len(parts) < len(vertex_properties):
                raise ValueError(f"PLY vertex row {index} is shorter than declared properties: {path}")
            points[index] = [float(parts[x_index]), float(parts[y_index]), float(parts[z_index])]

    return _require_points(points, f"PLY points in {path}")


def _parse_obj_index(token: str, vertex_count: int) -> int:
    raw = token.split("/", 1)[0]
    if raw == "":
        raise ValueError(f"OBJ face token missing vertex index: {token!r}.")
    index = int(raw)
    if index > 0:
        return index - 1
    if index < 0:
        return vertex_count + index
    raise ValueError("OBJ indices are 1-based; index 0 is invalid.")


def _safe_filename(value: str) -> str:
    safe = _SAFE_NAME_PATTERN.sub("_", str(value)).strip("._")
    return safe or "value"


def _validate_config(config: L1ChamferEvalConfig) -> None:
    if int(config.sample_points) <= 0:
        raise ValueError(f"sample_points must be positive, got {config.sample_points}.")
    if int(config.distance_chunk_size) <= 0:
        raise ValueError(f"distance_chunk_size must be positive, got {config.distance_chunk_size}.")
    if not config.gt_patterns:
        raise ValueError("gt_patterns must contain at least one template.")
