from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

import lightning as L
from hydra.utils import instantiate, to_absolute_path
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf


def prepare_dir(cfg: DictConfig) -> tuple[Path, Path, Path]:
    experiment_cfg = cfg.experiment

    if experiment_cfg.get("env"):
        for key, value in experiment_cfg.env.items():
            os.environ[str(key)] = str(value)

    if experiment_cfg.get("seed") is not None:
        L.seed_everything(int(experiment_cfg.seed), workers=True)

    root_dir = (
        Path(to_absolute_path(str(experiment_cfg.result_dir)))
        / str(experiment_cfg.project)
        / str(experiment_cfg.name)
    )

    log_dir = root_dir / "log"
    ckpt_dir = root_dir / "checkpoint"

    for path in (log_dir, ckpt_dir):
        path.mkdir(parents=True, exist_ok=True)

    (root_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )

    return root_dir, log_dir, ckpt_dir


def build_trainer(cfg: DictConfig) -> L.Trainer:
    root_dir, log_dir, ckpt_dir = prepare_dir(cfg)

    trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    if not isinstance(trainer_cfg, dict):
        raise TypeError("cfg.trainer must be a mapping-like config.")

    steps_cfg = OmegaConf.to_container(cfg.run.steps, resolve=True)
    if not isinstance(steps_cfg, dict):
        raise TypeError("cfg.run.steps must be a mapping-like config.")

    logging_cfg = OmegaConf.to_container(cfg.experiment.get("logging", {}), resolve=True)
    if logging_cfg is None:
        logging_cfg = {}
    if not isinstance(logging_cfg, dict):
        raise TypeError("cfg.experiment.logging must be a mapping-like config.")

    logger = WandbLogger(
        project=str(cfg.experiment.project),
        name=str(cfg.experiment.name),
        save_dir=str(log_dir),
        offline=bool(logging_cfg.get("offline", False)),
        log_model=False,
    )
    logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="step{step:07d}",
            auto_insert_metric_name=False,
            save_top_k=-1,
            save_last=True,
            every_n_train_steps=int(steps_cfg["checkpoint"]),
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    devices = trainer_cfg.get("devices", "auto")
    accelerator = trainer_cfg.get("accelerator", "auto")

    if "strategy" not in trainer_cfg:
        if isinstance(devices, (list, tuple)) and len(devices) > 1:
            if accelerator in ("auto", "gpu", "cuda"):
                trainer_cfg["strategy"] = "ddp_find_unused_parameters_true"

    return L.Trainer(
        profiler="simple",
        default_root_dir=str(root_dir),
        logger=logger,
        callbacks=callbacks,
        max_steps=int(steps_cfg["total"]),
        max_epochs=-1,
        log_every_n_steps=int(steps_cfg["log"]),
        val_check_interval=int(steps_cfg["evaluation"]),
        check_val_every_n_epoch=None,
        **trainer_cfg,
    )


def build_datamodule(cfg: DictConfig) -> L.LightningDataModule:
    if "datamodule" not in cfg:
        raise KeyError("config must define 'datamodule'.")

    datamodule = instantiate(cfg.datamodule)
    if not isinstance(datamodule, L.LightningDataModule):
        raise TypeError(f"cfg.datamodule must instantiate a LightningDataModule, got {type(datamodule)!r}.")
    return datamodule


def build_task(cfg: DictConfig) -> L.LightningModule:
    if "model" in cfg:
        raise KeyError("config must define 'task', not legacy 'model'.")
    if "task" not in cfg:
        raise KeyError("config must define 'task'.")

    task = instantiate(cfg.task)
    if not isinstance(task, L.LightningModule):
        raise TypeError(f"cfg.task must instantiate a LightningModule, got {type(task)!r}.")
    return task


def build_fit_kwargs(trainer: L.Trainer, cfg: DictConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}

    ckpt_path = cfg.run.get("resume_from_checkpoint")
    if ckpt_path not in (None, ""):
        kwargs["ckpt_path"] = _resolve_checkpoint_path(str(ckpt_path))

    weights_only = cfg.run.get("checkpoint_weights_only", None)
    if weights_only is None:
        return kwargs

    supports_weights_only = _trainer_fit_accepts(trainer, "weights_only")
    if supports_weights_only:
        kwargs["weights_only"] = bool(weights_only)
    elif bool(weights_only):
        raise TypeError(
            "The installed Lightning Trainer.fit does not support 'weights_only'. "
            "Set run.checkpoint_weights_only to null or false."
        )

    return kwargs


def _resolve_checkpoint_path(value: str) -> str:
    special_values = {"best", "last", "hpc"}
    if value.lower() in special_values:
        return value

    path = Path(to_absolute_path(value))
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return str(path)


def _trainer_fit_accepts(trainer: L.Trainer, name: str) -> bool:
    parameters = inspect.signature(trainer.fit).parameters
    return name in parameters or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
