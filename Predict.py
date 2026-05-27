from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from tqdm import tqdm

from model.state import get_path


CONFIG_PATH: str | Path = "configs/EDM_predcit.yaml"
EXPORTS: dict[str, str] = {}
SUPPORTED_EXPORT_FORMATS = {"ply", "obj", "npz", "npy", "pt"}
_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(slots=True)
class PredictionResult:
    index: int
    sample_keys: list[str]
    batch: Mapping[str, Any]
    state: Mapping[str, Any]


class Predictor:
    def __init__(
        self,
        cfg: DictConfig,
        task: torch.nn.Module,
        *,
        device: torch.device,
        exports: Mapping[str, str] | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.task = task.to(device)
        self.task.eval()
        self.device = device
        self.exports = dict(exports or {})
        self.output_dir = Path(output_dir or _cfg_get(cfg, "predict.output_dir", "outputs/predict"))

    def predict_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        device_batch = _move_to_device(batch, self.device)
        with torch.inference_mode():
            state = self.task(device_batch)
        if not isinstance(state, Mapping):
            raise TypeError(f"task.forward must return a mapping, got {type(state)!r}.")
        return dict(state)

    def iter_datamodule(self, *, split: str = "val", limit: int | None = None) -> Iterator[PredictionResult]:
        datamodule = _build_datamodule(self.cfg)
        loader = _datamodule_loader(datamodule, split=split)
        for index, batch in enumerate(loader):
            if limit is not None and index >= limit:
                break
            if not isinstance(batch, Mapping):
                raise TypeError(f"datamodule batch must be a mapping, got {type(batch)!r}.")
            state = self.predict_batch(batch)
            yield PredictionResult(
                index=index,
                sample_keys=_sample_keys(batch, default_start=index),
                batch=batch,
                state=state,
            )

    def iter_npz_input(self, input_path: str | Path, *, limit: int | None = None) -> Iterator[PredictionResult]:
        for index, path in enumerate(_iter_npz_paths(input_path)):
            if limit is not None and index >= limit:
                break
            batch = _load_npz_batch(path)
            state = self.predict_batch(batch)
            yield PredictionResult(
                index=index,
                sample_keys=[path.stem],
                batch=batch,
                state=state,
            )

    def export_result(
        self,
        result: PredictionResult,
        *,
        output_dir: str | Path | None = None,
        exports: Mapping[str, str] | None = None,
    ) -> list[Path]:
        export_map = dict(exports or self.exports)
        if not export_map:
            return []

        root = Path(output_dir or self.output_dir)
        state = result.state
        batch_size = _infer_batch_size(result.batch)
        written: list[Path] = []

        for sample_index in range(batch_size):
            sample_key = _result_sample_key(result, sample_index)
            sample_dir = root.joinpath(*_safe_sample_parts(sample_key))
            sample_dir.mkdir(parents=True, exist_ok=True)

            for state_path, export_format in export_map.items():
                fmt = _normalize_export_format(export_format)
                value = _slice_sample(get_path(state, state_path), sample_index, batch_size)
                out_path = sample_dir / f"{_safe_filename(state_path)}.{fmt}"
                _write_export(value, out_path, fmt)
                written.append(out_path)

        return written


def load_predictor(
    config_path: str | Path,
) -> Predictor:
    cfg = load_config(config_path)
    _require_component_init_checkpoint(cfg)

    task_cfg = OmegaConf.create(OmegaConf.to_container(cfg.task, resolve=True))
    task = instantiate(task_cfg)
    if not isinstance(task, torch.nn.Module):
        raise TypeError(f"cfg.task must instantiate a torch.nn.Module, got {type(task)!r}.")

    predict_device = _resolve_device(_cfg_get(cfg, "predict.device", "auto"))
    export_map = _normalize_exports(_cfg_get(cfg, "predict.exports", EXPORTS))
    return Predictor(
        cfg,
        task,
        device=predict_device,
        exports=export_map,
    )


def load_config(config_path: str | Path) -> DictConfig:
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")

    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(path.parent)):
            cfg = compose(config_name=path.stem)
    except Exception:
        cfg = OmegaConf.load(path)

    if not isinstance(cfg, DictConfig):
        raise TypeError(f"config must be a mapping-like YAML file, got {type(cfg)!r}.")
    OmegaConf.resolve(cfg)
    return cfg


def run_predict(config_path: str | Path | None = None) -> list[Path]:
    selected_config = config_path if config_path is not None else CONFIG_PATH
    if selected_config in (None, ""):
        raise ValueError("Set Predict.CONFIG_PATH to the model config path before running Predict.py.")

    predictor = load_predictor(selected_config)
    exports = predictor.exports
    if not exports:
        raise ValueError("No exports configured. Set predict.exports in the model config or edit Predict.EXPORTS.")

    limit = _cfg_get(predictor.cfg, "predict.limit", None)
    input_path = _cfg_get(predictor.cfg, "predict.input", None)
    if input_path not in (None, ""):
        iterator = predictor.iter_npz_input(input_path, limit=limit)
    else:
        split = str(_cfg_get(predictor.cfg, "predict.split", "val"))
        iterator = predictor.iter_datamodule(split=split, limit=limit)

    written: list[Path] = []
    for result in tqdm(iterator, desc="predict"):
        written.extend(predictor.export_result(result))
    return written


def main() -> None:
    run_predict()


def _build_datamodule(cfg: DictConfig) -> Any:
    if "datamodule" not in cfg:
        raise KeyError("config must define datamodule when predict.input is empty.")
    return instantiate(cfg.datamodule)


def _datamodule_loader(datamodule: Any, *, split: str) -> Any:
    split = str(split)
    if split == "val":
        datamodule.setup("validate")
        return datamodule.val_dataloader()
    if split == "test":
        datamodule.setup("test")
        test_loader = getattr(datamodule, "test_dataloader", None)
        if not callable(test_loader):
            raise AttributeError(f"{type(datamodule).__name__} does not provide test_dataloader().")
        return test_loader()
    raise ValueError(f"unsupported split {split!r}; expected 'val' or 'test'.")


def _iter_npz_paths(input_path: str | Path) -> Iterator[Path]:
    path = Path(input_path).expanduser()
    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(f"external input file must be .npz, got: {path}")
        yield path
        return
    if path.is_dir():
        files = sorted(path.glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"no '*.npz' found in {path}")
        yield from files
        return
    raise FileNotFoundError(f"external input not found: {path}")


def _load_npz_batch(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as pack:
        batch: dict[str, Any] = {}
        for key in pack.files:
            array = np.asarray(pack[key])
            tensor = torch.as_tensor(array)
            if tensor.dtype.is_floating_point:
                tensor = tensor.float()
            batch[str(key)] = _add_batch_dim(tensor)
    batch["sample_key"] = [path.stem]
    return batch


def _require_component_init_checkpoint(cfg: DictConfig) -> None:
    init_components = _cfg_get(cfg, "task.init_components", {})
    if init_components in (None, ""):
        init_components = {}
    if not isinstance(init_components, (Mapping, DictConfig)):
        raise TypeError(f"task.init_components must be a mapping, got {type(init_components)!r}.")

    for raw_init_cfg in init_components.values():
        if raw_init_cfg is None:
            continue
        if not isinstance(raw_init_cfg, (Mapping, DictConfig)):
            raise TypeError(f"task.init_components entries must be mappings, got {type(raw_init_cfg)!r}.")
        checkpoint = raw_init_cfg.get("checkpoint")
        if checkpoint not in (None, ""):
            return
    raise KeyError("config must define at least one task.init_components.<component>.checkpoint for inference.")


def _add_batch_dim(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 0:
        return value.reshape(1)
    return value.unsqueeze(0)


def _resolve_device(value: str | torch.device) -> torch.device:
    if isinstance(value, torch.device):
        return value
    if str(value) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(str(value))


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _normalize_exports(value: Any) -> dict[str, str]:
    if value in (None, ""):
        return {}
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, ListConfig):
        value = list(value)
    if isinstance(value, Mapping):
        return {str(path): _normalize_export_format(fmt) for path, fmt in value.items()}
    if isinstance(value, list | tuple):
        result: dict[str, str] = {}
        for item in value:
            if isinstance(item, str):
                path, sep, fmt = item.partition("=")
                if not sep:
                    raise ValueError(f"export item must be 'path=format', got {item!r}.")
                result[str(path)] = _normalize_export_format(fmt)
                continue
            if isinstance(item, Mapping):
                path = item.get("path")
                fmt = item.get("format")
                if path in (None, "") or fmt in (None, ""):
                    raise ValueError(f"export mapping must contain path and format, got {item!r}.")
                result[str(path)] = _normalize_export_format(str(fmt))
                continue
            raise TypeError(f"unsupported export item {type(item)!r}.")
        return result
    raise TypeError(f"predict.exports must be a mapping or list, got {type(value)!r}.")


def _normalize_export_format(value: Any) -> str:
    fmt = str(value).lower().lstrip(".")
    if fmt not in SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"unsupported export format {fmt!r}; expected one of {sorted(SUPPORTED_EXPORT_FORMATS)}")
    return fmt


def _write_export(value: Any, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "ply":
        _write_point_cloud_ply(_as_points(value), path)
        return
    if fmt == "obj":
        vertices, faces = _as_mesh(value)
        _write_obj_mesh(vertices, faces, path)
        return
    if fmt == "npz":
        _write_npz(value, path)
        return
    if fmt == "npy":
        np.save(path, _to_numpy(value))
        return
    if fmt == "pt":
        torch.save(_to_cpu(value), path)
        return
    raise ValueError(f"unsupported export format {fmt!r}.")


def _write_point_cloud_ply(points: np.ndarray, path: Path) -> None:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"PLY point cloud must have shape [N, 3], got {points.shape}.")
    with path.open("w", encoding="utf-8") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("end_header\n")
        for x, y, z in points:
            file.write(f"{float(x)} {float(y)} {float(z)}\n")


def _write_obj_mesh(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"OBJ vertices must have shape [N, 3], got {vertices.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"OBJ faces must have shape [F, 3], got {faces.shape}.")
    with path.open("w", encoding="utf-8") as file:
        for x, y, z in vertices:
            file.write(f"v {float(x)} {float(y)} {float(z)}\n")
        for i, j, k in faces:
            file.write(f"f {int(i) + 1} {int(j) + 1} {int(k) + 1}\n")


def _write_npz(value: Any, path: Path) -> None:
    value = _to_cpu(value)
    if isinstance(value, Mapping):
        arrays = {str(key): _to_numpy(item) for key, item in value.items()}
    else:
        arrays = {"value": _to_numpy(value)}
    np.savez_compressed(path, **arrays)


def _as_points(value: Any) -> np.ndarray:
    points = _to_numpy(value)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"point export expects [N, 3], got {points.shape}.")
    return points.astype(np.float32, copy=False)


def _as_mesh(value: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(value, Mapping):
        if "vertices" not in value or "faces" not in value:
            raise ValueError("OBJ export expects a mesh mapping with 'vertices' and 'faces'.")
        return _to_numpy(value["vertices"]), _to_numpy(value["faces"])
    if isinstance(value, tuple | list) and len(value) == 2:
        return _to_numpy(value[0]), _to_numpy(value[1])
    vertices = getattr(value, "vertices", None)
    faces = getattr(value, "faces", None)
    if vertices is not None and faces is not None:
        return _to_numpy(vertices), _to_numpy(faces)
    raise ValueError("OBJ export expects a real mesh with vertices and faces.")


def _to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _to_numpy(value: Any) -> np.ndarray:
    value = _to_cpu(value)
    if isinstance(value, torch.Tensor):
        return value.numpy()
    return np.asarray(value)


def _slice_sample(value: Any, sample_index: int, batch_size: int) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[sample_index]
        return value
    if isinstance(value, np.ndarray):
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[sample_index]
        return value
    if isinstance(value, Mapping):
        return {key: _slice_sample(item, sample_index, batch_size) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_sample(item, sample_index, batch_size) for item in value)
    if isinstance(value, list):
        if len(value) == batch_size:
            return value[sample_index]
        return [_slice_sample(item, sample_index, batch_size) for item in value]
    return value


def _infer_batch_size(batch: Mapping[str, Any]) -> int:
    sample_key = batch.get("sample_key")
    if isinstance(sample_key, list | tuple):
        return max(1, len(sample_key))
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return int(value.shape[0])
        if isinstance(value, np.ndarray) and value.ndim > 0:
            return int(value.shape[0])
    return 1


def _sample_keys(batch: Mapping[str, Any], *, default_start: int) -> list[str]:
    batch_size = _infer_batch_size(batch)
    sample_key = batch.get("sample_key")
    if isinstance(sample_key, str):
        return [sample_key]
    if isinstance(sample_key, list | tuple):
        return [str(item) for item in sample_key]
    return [f"sample_{default_start + index:06d}" for index in range(batch_size)]


def _result_sample_key(result: PredictionResult, sample_index: int) -> str:
    if sample_index < len(result.sample_keys):
        return result.sample_keys[sample_index]
    return f"sample_{result.index:06d}_{sample_index:03d}"


def _safe_sample_parts(sample_key: str) -> list[str]:
    parts = [part for part in str(sample_key).replace("\\", "/").split("/") if part not in ("", ".", "..")]
    return [_safe_filename(part) for part in parts] or ["sample"]


def _safe_filename(value: str) -> str:
    safe = _SAFE_NAME_PATTERN.sub("_", str(value)).strip("._")
    return safe or "value"


def _cfg_get(cfg: Any, dotted_path: str, default: Any = None) -> Any:
    current = cfg
    for part in dotted_path.split("."):
        if isinstance(current, DictConfig):
            if part not in current:
                return default
            current = current[part]
            continue
        if isinstance(current, Mapping):
            if part not in current:
                return default
            current = current[part]
            continue
        return default
    return current


if __name__ == "__main__":
    main()
