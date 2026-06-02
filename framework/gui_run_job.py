from __future__ import annotations

import json
import re
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True, slots=True)
class PreparedGuiJob:
    job_id: str
    page_id: str
    job_type: str
    source_config_path: Path
    config_path: Path
    output_dir: Path
    metadata_path: Path
    run_name: str
    started_at: str


_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
EventEmitter = Callable[[dict[str, Any]], None]
Clock = Callable[[], datetime]
TrainRunner = Callable[[Path, EventEmitter], None]
PredictRunner = Callable[[Path, EventEmitter], list[Path] | None]


def prepare_gui_job_config(
    *,
    source_config_path: str | Path,
    job_type: str,
    job_id: str,
    page_id: str,
    output_root: str | Path,
    now: datetime | None = None,
) -> PreparedGuiJob:
    if job_type not in {"train", "predict"}:
        raise ValueError(f"unsupported GUI job type {job_type!r}; expected 'train' or 'predict'.")

    source_path = Path(source_config_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"GUI job source config not found: {source_path}")

    timestamp = _timestamp(now)
    cfg = _load_yaml_config(source_path)
    project = _safe_name(str(_cfg_get(cfg, "experiment.project", "gui_jobs")))
    source_name = _safe_name(str(_cfg_get(cfg, "experiment.name", source_path.stem)))
    short_job_id = _job_suffix(job_id)
    run_name = f"{source_name}_{timestamp}_{short_job_id}"

    output_dir = Path(output_root).expanduser().resolve() / project / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    config_path = output_dir / "config.yaml"
    metadata_path = output_dir / "gui-job.json"

    if job_type == "train":
        _set_cfg(cfg, "experiment.result_dir", str(Path(output_root).expanduser().resolve()))
        _set_cfg(cfg, "experiment.project", project)
        _set_cfg(cfg, "experiment.name", run_name)
    else:
        _set_cfg(cfg, "predict.output_dir", str(output_dir / "predict"))

    OmegaConf.save(config=cfg, f=config_path)

    started_at = _iso_timestamp(now)
    metadata = {
        "schema_version": "gui.job.v1",
        "job_id": str(job_id),
        "page_id": str(page_id),
        "job_type": job_type,
        "source_config_path": str(source_path),
        "config_path": str(config_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "run_name": run_name,
        "started_at": started_at,
        "ended_at": None,
        "status": "prepared",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return PreparedGuiJob(
        job_id=str(job_id),
        page_id=str(page_id),
        job_type=job_type,
        source_config_path=source_path,
        config_path=config_path,
        output_dir=output_dir,
        metadata_path=metadata_path,
        run_name=run_name,
        started_at=started_at,
    )


def make_gui_job_event(
    *,
    event_type: str,
    job_id: str,
    page_id: str,
    job_type: str | None = None,
    now: datetime | None = None,
    **fields: Any,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": event_type,
        "job_id": str(job_id),
        "page_id": str(page_id),
    }
    if job_type is not None:
        event["job_type"] = str(job_type)
    event["timestamp"] = _iso_timestamp(now)
    for key, value in fields.items():
        if value is not None:
            event[key] = value
    return event


def make_metric_event(
    *,
    job_id: str,
    page_id: str,
    metric: str,
    value: float | int,
    stage: str,
    step: int | None = None,
    epoch: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    return make_gui_job_event(
        event_type="metric_updated",
        job_id=job_id,
        page_id=page_id,
        metric=str(metric),
        value=float(value),
        stage=str(stage),
        step=step,
        epoch=epoch,
        now=now,
    )


def run_gui_job(
    *,
    job_type: str,
    job_id: str,
    page_id: str,
    config_path: str | Path,
    output_dir: str | Path,
    emit: EventEmitter,
    train_runner: TrainRunner | None = None,
    predict_runner: PredictRunner | None = None,
    now: Clock | None = None,
) -> int:
    active_clock = now or (lambda: datetime.now(UTC))
    resolved_config_path = Path(config_path).expanduser().resolve()
    resolved_output_dir = Path(output_dir).expanduser().resolve()

    try:
        if job_type not in {"train", "predict"}:
            raise ValueError(f"unsupported GUI job type {job_type!r}; expected 'train' or 'predict'.")
        if not resolved_config_path.is_file():
            raise FileNotFoundError(f"GUI job config not found: {resolved_config_path}")

        emit(
            make_gui_job_event(
                event_type="job_started",
                job_id=job_id,
                page_id=page_id,
                job_type=job_type,
                config_path=str(resolved_config_path),
                output_dir=str(resolved_output_dir),
                now=active_clock(),
            )
        )

        if job_type == "train":
            if train_runner is None:
                _run_train_job(resolved_config_path, emit, job_id=job_id, page_id=page_id, now=active_clock)
            else:
                train_runner(resolved_config_path, emit)
        else:
            written = (predict_runner or _run_predict_job)(resolved_config_path, emit) or []
            for artifact_path in written:
                emit(
                    make_gui_job_event(
                        event_type="artifact_exported",
                        job_id=job_id,
                        page_id=page_id,
                        job_type=job_type,
                        artifact_type="predict",
                        path=str(Path(artifact_path).resolve()),
                        now=active_clock(),
                    )
                )

        emit(
            make_gui_job_event(
                event_type="job_completed",
                job_id=job_id,
                page_id=page_id,
                job_type=job_type,
                config_path=str(resolved_config_path),
                output_dir=str(resolved_output_dir),
                now=active_clock(),
            )
        )
        _update_job_metadata(resolved_output_dir, status="completed", ended_at=active_clock())
        return 0
    except KeyboardInterrupt:
        emit(
            make_gui_job_event(
                event_type="job_cancelled",
                job_id=job_id,
                page_id=page_id,
                job_type=job_type,
                message="GUI job was cancelled.",
                now=active_clock(),
            )
        )
        _update_job_metadata(resolved_output_dir, status="cancelled", ended_at=active_clock())
        return 130
    except Exception as error:
        emit(
            make_gui_job_event(
                event_type="job_failed",
                job_id=job_id,
                page_id=page_id,
                job_type=job_type,
                message=str(error),
                traceback=traceback.format_exc(),
                now=active_clock(),
            )
        )
        _update_job_metadata(resolved_output_dir, status="failed", ended_at=active_clock(), message=str(error))
        return 1


def list_gui_job_outputs(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir).expanduser().resolve()
    files = {
        "config": _existing_files(root / "config.yaml"),
        "metadata": _existing_files(root / "gui-job.json"),
        "checkpoints": _glob_files(root / "checkpoint", "*.ckpt"),
        "predict": _glob_files(root / "predict", "**/*"),
        "logs": _glob_files(root / "log", "*"),
    }
    return {
        "schema_version": "gui.job_outputs.v1",
        "output_dir": str(root),
        "files": files,
    }


def _load_yaml_config(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"GUI job config must be a mapping YAML file, got {type(cfg)!r}.")
    return cfg


def _cfg_get(cfg: Any, dotted_path: str, default: Any = None) -> Any:
    current = cfg
    for part in dotted_path.split("."):
        if part not in current:
            return default
        current = current[part]
    return current


def _set_cfg(cfg: DictConfig, dotted_path: str, value: Any) -> None:
    current = cfg
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        if part not in current or current[part] is None:
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def _timestamp(value: datetime | None) -> str:
    active = value or datetime.now(UTC)
    if active.tzinfo is not None:
        active = active.astimezone(UTC)
    return active.strftime("%Y%m%dT%H%M%SZ")


def _iso_timestamp(value: datetime | None) -> str:
    active = value or datetime.now(UTC)
    if active.tzinfo is None:
        active = active.replace(tzinfo=UTC)
    return active.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _safe_name(value: str) -> str:
    safe = _SAFE_NAME_PATTERN.sub("_", value).strip("._-")
    return safe or "job"


def _job_suffix(job_id: str) -> str:
    value = str(job_id)
    if value.startswith("job_"):
        value = value[len("job_") :]
    return _safe_name(value)[:8] or "job"


def _run_train_job(
    config_path: Path,
    emit: EventEmitter,
    *,
    job_id: str,
    page_id: str,
    now: Clock,
) -> None:
    from framework.experiment import build_datamodule, build_fit_kwargs, build_task, build_trainer

    cfg = _load_yaml_config(config_path)
    trainer = build_trainer(cfg)
    trainer.callbacks.append(_make_gui_metric_callback(job_id=job_id, page_id=page_id, emit=emit, now=now))
    datamodule = build_datamodule(cfg)
    task = build_task(cfg)
    trainer.fit(model=task, datamodule=datamodule, **build_fit_kwargs(trainer, cfg))


def _run_predict_job(config_path: Path, emit: EventEmitter) -> list[Path]:
    del emit
    from Predict import run_predict

    return list(run_predict(config_path))


def _update_job_metadata(output_dir: Path, *, status: str, ended_at: datetime, message: str | None = None) -> None:
    metadata_path = output_dir / "gui-job.json"
    if not metadata_path.is_file():
        return
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    if not isinstance(metadata, dict):
        return
    metadata["status"] = status
    metadata["ended_at"] = _iso_timestamp(ended_at)
    if message:
        metadata["message"] = message
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _existing_files(*paths: Path) -> list[str]:
    return [str(path.resolve()) for path in paths if path.is_file()]


def _glob_files(root: Path, pattern: str) -> list[str]:
    if not root.is_dir():
        return []
    return [str(path.resolve()) for path in sorted(root.glob(pattern)) if path.is_file()]


class _GuiMetricCallback:
    def __init__(self, *, job_id: str, page_id: str, emit: EventEmitter, now: Clock) -> None:
        self.job_id = job_id
        self.page_id = page_id
        self.emit = emit
        self.now = now

    def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int) -> None:
        del pl_module, outputs, batch, batch_idx
        self._emit_metrics(trainer, default_stage="train")

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        del pl_module
        self._emit_metrics(trainer, default_stage="val")

    def _emit_metrics(self, trainer: Any, *, default_stage: str) -> None:
        metrics = getattr(trainer, "callback_metrics", {})
        step = _optional_int(getattr(trainer, "global_step", None))
        epoch = _optional_int(getattr(trainer, "current_epoch", None))
        if not isinstance(metrics, dict):
            return
        for raw_name, raw_value in metrics.items():
            scalar = _scalar_metric_value(raw_value)
            if scalar is None:
                continue
            stage, metric = _split_metric_name(str(raw_name), default_stage)
            self.emit(
                make_metric_event(
                    job_id=self.job_id,
                    page_id=self.page_id,
                    metric=metric,
                    value=scalar,
                    stage=stage,
                    step=step,
                    epoch=epoch,
                    now=self.now(),
                )
            )


def _make_gui_metric_callback(*, job_id: str, page_id: str, emit: EventEmitter, now: Clock) -> Any:
    try:
        from lightning.pytorch.callbacks import Callback
    except Exception:
        return _GuiMetricCallback(job_id=job_id, page_id=page_id, emit=emit, now=now)

    class _LightningGuiMetricCallback(_GuiMetricCallback, Callback):
        pass

    return _LightningGuiMetricCallback(job_id=job_id, page_id=page_id, emit=emit, now=now)


def _split_metric_name(name: str, default_stage: str) -> tuple[str, str]:
    if "/" in name:
        stage, metric = name.split("/", 1)
        return stage or default_stage, metric or name
    return default_stage, name


def _scalar_metric_value(value: Any) -> float | None:
    item = value
    detach = getattr(item, "detach", None)
    if callable(detach):
        item = detach()
    cpu = getattr(item, "cpu", None)
    if callable(cpu):
        item = cpu()
    numel = getattr(item, "numel", None)
    if callable(numel) and int(numel()) != 1:
        return None
    scalar_item = getattr(item, "item", None)
    if callable(scalar_item):
        item = scalar_item()
    if isinstance(item, bool):
        return None
    if isinstance(item, int | float):
        return float(item)
    return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
