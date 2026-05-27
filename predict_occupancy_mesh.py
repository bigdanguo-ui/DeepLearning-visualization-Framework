from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from tqdm import tqdm

from Predict import PredictionResult, Predictor, load_predictor
from utils.mesh_export import export_occupancy_mesh_obj


CONFIG_PATH: str | Path = "configs/vae_3d_occ.yaml"
_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class OccMeshPredictConfig:
    query_input_path: str = "batch.pts_uniform"
    logits_path: str = "pred.uniform_logits"
    mirror_query_paths: tuple[str, ...] = ("batch.pts_nearSurface",)
    output_name: str = "pred.mesh"
    bounds: tuple[float, float] = (-1.0, 1.0)
    resolution: int = 128
    chunk_size: int = 65536
    threshold: float = 0.0


def run_predict_occupancy_mesh(config_path: str | Path | None = None) -> list[Path]:
    selected_config = config_path if config_path is not None else CONFIG_PATH
    if selected_config in (None, ""):
        raise ValueError(
            "Set predict_occupancy_mesh.CONFIG_PATH or pass config_path before running occupancy mesh inference."
        )

    predictor = load_predictor(selected_config)
    mesh_cfg = _load_occ_mesh_config(predictor.cfg)

    written: list[Path] = []
    for result in tqdm(_iter_prediction_results(predictor), desc="predict_occ_mesh"):
        _require_single_sample_result(result)
        written.extend(predictor.export_result(result))
        mesh_path = _mesh_output_path(predictor.output_dir, result, mesh_cfg.output_name)
        export_occupancy_mesh_obj(
            predict_batch=predictor.predict_batch,
            batch=result.batch,
            output_path=mesh_path,
            query_input_path=mesh_cfg.query_input_path,
            logits_path=mesh_cfg.logits_path,
            mirror_query_paths=mesh_cfg.mirror_query_paths,
            bounds=mesh_cfg.bounds,
            resolution=mesh_cfg.resolution,
            chunk_size=mesh_cfg.chunk_size,
            threshold=mesh_cfg.threshold,
        )
        written.append(mesh_path)
    return written


def main() -> None:
    run_predict_occupancy_mesh()


def _iter_prediction_results(predictor: Predictor) -> Iterator[PredictionResult]:
    limit = _cfg_select(predictor.cfg, "predict.limit", None)
    input_path = _cfg_select(predictor.cfg, "predict.input", None)
    if input_path not in (None, ""):
        yield from predictor.iter_npz_input(input_path, limit=limit)
        return

    split = str(_cfg_select(predictor.cfg, "predict.split", "val"))
    yield from predictor.iter_datamodule(split=split, limit=limit)


def _load_occ_mesh_config(cfg: DictConfig) -> OccMeshPredictConfig:
    raw = _cfg_select(cfg, "predict.occ_mesh", None)
    if raw in (None, ""):
        raise KeyError("config must define predict.occ_mesh for occupancy mesh inference.")
    if isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, Mapping):
        raise TypeError(f"predict.occ_mesh must be a mapping, got {type(raw)!r}.")

    defaults = OccMeshPredictConfig()
    return OccMeshPredictConfig(
        query_input_path=str(raw.get("query_input_path", defaults.query_input_path)),
        logits_path=str(raw.get("logits_path", defaults.logits_path)),
        mirror_query_paths=_string_tuple(raw.get("mirror_query_paths", defaults.mirror_query_paths)),
        output_name=str(raw.get("output_name", defaults.output_name)),
        bounds=_bounds_tuple(raw.get("bounds", defaults.bounds)),
        resolution=int(raw.get("resolution", defaults.resolution)),
        chunk_size=int(raw.get("chunk_size", defaults.chunk_size)),
        threshold=float(raw.get("threshold", defaults.threshold)),
    )


def _require_single_sample_result(result: PredictionResult) -> None:
    batch_size = _infer_batch_size(result.batch)
    if len(result.sample_keys) > 1:
        batch_size = max(batch_size, len(result.sample_keys))
    if batch_size != 1:
        raise ValueError(
            "occupancy mesh inference expects batch size 1; set datamodule loader.batch_size to 1 or use one NPZ input."
        )


def _mesh_output_path(output_dir: str | Path, result: PredictionResult, output_name: str) -> Path:
    sample_key = result.sample_keys[0] if result.sample_keys else f"sample_{result.index:06d}"
    filename = _safe_filename(_strip_obj_suffix(output_name))
    return Path(output_dir).joinpath(*_safe_sample_parts(sample_key), f"{filename}.obj")


def _strip_obj_suffix(value: str) -> str:
    text = str(value)
    return text[:-4] if text.lower().endswith(".obj") else text


def _infer_batch_size(batch: Mapping[str, Any]) -> int:
    key_size: int | None = None
    sample_key = batch.get("sample_key")
    if isinstance(sample_key, str):
        key_size = 1
    elif isinstance(sample_key, Sequence) and not isinstance(sample_key, str | bytes | bytearray):
        key_size = max(1, len(sample_key))
    batch_size = _find_batch_size(batch)
    if key_size is not None and batch_size is not None:
        return max(key_size, batch_size)
    if key_size is not None:
        return key_size
    return batch_size if batch_size is not None else 1


def _find_batch_size(value: Any) -> int | None:
    if isinstance(value, torch.Tensor) and value.ndim > 0:
        return int(value.shape[0])
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return int(value.shape[0])
    if isinstance(value, Mapping):
        for item in value.values():
            batch_size = _find_batch_size(item)
            if batch_size is not None:
                return batch_size
    if isinstance(value, tuple | list):
        for item in value:
            batch_size = _find_batch_size(item)
            if batch_size is not None:
                return batch_size
    return None


def _string_tuple(value: Any) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, ListConfig):
        value = list(value)
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    raise TypeError(f"mirror_query_paths must be a sequence of strings, got {type(value)!r}.")


def _bounds_tuple(value: Any) -> tuple[float, float]:
    if isinstance(value, ListConfig):
        value = list(value)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError(f"bounds must be a two-item sequence, got {type(value)!r}.")
    if len(value) != 2:
        raise ValueError(f"bounds must contain exactly two numbers, got {value!r}.")
    return float(value[0]), float(value[1])


def _safe_sample_parts(sample_key: str) -> list[str]:
    parts = [part for part in str(sample_key).replace("\\", "/").split("/") if part not in ("", ".", "..")]
    return [_safe_filename(part) for part in parts] or ["sample"]


def _safe_filename(value: str) -> str:
    safe = _SAFE_NAME_PATTERN.sub("_", str(value)).strip("._")
    return safe or "value"


def _cfg_select(cfg: Any, dotted_path: str, default: Any = None) -> Any:
    if isinstance(cfg, DictConfig):
        return OmegaConf.select(cfg, dotted_path, default=default)
    current = cfg
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


if __name__ == "__main__":
    main()
