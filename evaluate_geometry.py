from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from Predict import load_config
from utils.geometry_eval import L1ChamferEvalConfig, evaluate_l1_chamfer


CONFIG_PATH: str | Path = "configs/vae_3d_occ.yaml"


def run_evaluate_geometry(config_path: str | Path | None = None) -> list[Path]:
    selected_config = config_path if config_path is not None else CONFIG_PATH
    if selected_config in (None, ""):
        raise ValueError("Set evaluate_geometry.CONFIG_PATH or pass config_path before running geometry evaluation.")

    cfg = load_config(selected_config)
    raw_metric_cfg = _metric_config(cfg)
    metric_cfg = _l1_chamfer_config(cfg, raw_metric_cfg)
    sample_keys = list(_iter_sample_keys(cfg, raw_metric_cfg))
    evaluate_l1_chamfer(sample_keys, metric_cfg)
    return [metric_cfg.output_csv, metric_cfg.summary_json]


def main() -> None:
    run_evaluate_geometry()


def _metric_config(cfg: DictConfig) -> dict[str, Any]:
    raw = OmegaConf.select(cfg, "predict.geometry_metrics.l1_chamfer", default=None)
    if raw in (None, ""):
        raise KeyError("config must define predict.geometry_metrics.l1_chamfer for geometry evaluation.")
    if isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, Mapping):
        raise TypeError(f"predict.geometry_metrics.l1_chamfer must be a mapping, got {type(raw)!r}.")
    return dict(raw)


def _l1_chamfer_config(cfg: DictConfig, raw: Mapping[str, Any]) -> L1ChamferEvalConfig:
    pred_root = Path(raw.get("pred_root") or _cfg_select(cfg, "predict.output_dir", "outputs/predict"))
    pred_filename = str(raw.get("pred_filename", "pred.mesh.obj"))

    gt_root_value = raw.get("gt_root")
    if gt_root_value in (None, ""):
        raise KeyError("predict.geometry_metrics.l1_chamfer.gt_root is required.")
    gt_root = Path(str(gt_root_value))

    gt_patterns = _gt_patterns(raw)
    output_dir = Path(raw.get("output_dir") or pred_root / "geometry_metrics")
    output_csv = Path(raw.get("output_csv") or output_dir / "l1_chamfer.csv")
    summary_json = Path(raw.get("summary_json") or output_dir / "l1_chamfer_summary.json")

    return L1ChamferEvalConfig(
        pred_root=pred_root,
        pred_filename=pred_filename,
        gt_root=gt_root,
        gt_patterns=gt_patterns,
        output_csv=output_csv,
        summary_json=summary_json,
        sample_points=int(raw.get("sample_points", 10000)),
        seed=int(raw.get("seed", 0)),
        resample_pred=bool(raw.get("resample_pred", False)),
        resample_gt=bool(raw.get("resample_gt", False)),
        fail_fast=bool(raw.get("fail_fast", False)),
        distance_chunk_size=int(raw.get("distance_chunk_size", 1024)),
    )


def _gt_patterns(raw: Mapping[str, Any]) -> tuple[str, ...]:
    candidates = raw.get("gt_candidates")
    if candidates not in (None, ""):
        return _string_tuple(candidates, field_name="gt_candidates")
    pattern = raw.get("gt_pattern")
    if pattern in (None, ""):
        raise KeyError("set gt_pattern or gt_candidates under predict.geometry_metrics.l1_chamfer.")
    return (str(pattern),)


def _iter_sample_keys(cfg: DictConfig, raw_metric_cfg: Mapping[str, Any]) -> Iterator[str]:
    configured = raw_metric_cfg.get("sample_keys")
    if configured not in (None, ""):
        yield from _string_tuple(configured, field_name="sample_keys")
        return

    limit = _cfg_select(cfg, "predict.limit", None)
    input_path = _cfg_select(cfg, "predict.input", None)
    if input_path not in (None, ""):
        yield from _iter_npz_sample_keys(input_path, limit=limit)
        return

    yield from _iter_datamodule_sample_keys(cfg, limit=limit)


def _iter_npz_sample_keys(input_path: str | Path, *, limit: int | None = None) -> Iterator[str]:
    for index, path in enumerate(_iter_npz_paths(input_path)):
        if limit is not None and index >= int(limit):
            break
        yield path.stem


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


def _iter_datamodule_sample_keys(cfg: DictConfig, *, limit: int | None = None) -> Iterator[str]:
    if "datamodule" not in cfg:
        raise KeyError("config must define datamodule when predict.input is empty.")
    datamodule = instantiate(cfg.datamodule)
    split = str(_cfg_select(cfg, "predict.split", "val"))
    loader = _datamodule_loader(datamodule, split=split)
    for batch_index, batch in enumerate(loader):
        if limit is not None and batch_index >= int(limit):
            break
        if not isinstance(batch, Mapping):
            raise TypeError(f"datamodule batch must be a mapping, got {type(batch)!r}.")
        yield from _sample_keys(batch, default_start=batch_index)


def _datamodule_loader(datamodule: Any, *, split: str) -> Any:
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


def _sample_keys(batch: Mapping[str, Any], *, default_start: int) -> list[str]:
    batch_size = _infer_batch_size(batch)
    sample_key = batch.get("sample_key")
    if isinstance(sample_key, str):
        return [sample_key]
    if isinstance(sample_key, Sequence) and not isinstance(sample_key, str | bytes | bytearray):
        return [str(item) for item in sample_key]
    return [f"sample_{default_start + index:06d}" for index in range(batch_size)]


def _infer_batch_size(value: Any) -> int:
    if isinstance(value, Mapping):
        sample_key = value.get("sample_key")
        if isinstance(sample_key, Sequence) and not isinstance(sample_key, str | bytes | bytearray):
            return max(1, len(sample_key))
        for item in value.values():
            batch_size = _find_batch_size(item)
            if batch_size is not None:
                return batch_size
    return 1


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


def _string_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
    if isinstance(value, ListConfig):
        value = list(value)
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        result = tuple(str(item) for item in value)
        if result:
            return result
    raise TypeError(f"{field_name} must be a non-empty string or sequence of strings, got {type(value)!r}.")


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
