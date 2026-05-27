from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


GUI_SESSION_SCHEMA_VERSION = "gui.session.v1"
_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
_COMPONENT_FRAMEWORK_KEYS = {"_target_", "inputs", "outputs", "enabled", "template", "prefix", "overrides"}
_TASK_COMPOSER_KEYS = {"loss", "components", "freeze", "init_components"}


@dataclass(frozen=True, slots=True)
class ImportResult:
    session: dict[str, Any]
    diagnostics: list[dict[str, Any]]


def import_gui_config(
    *,
    config_path: str | Path,
    project_root: str | Path | None = None,
) -> ImportResult:
    config_path = Path(config_path)
    project_root = Path(project_root) if project_root is not None else Path.cwd()

    cfg = OmegaConf.load(config_path)
    cfg_plain = _plain_mapping(cfg)
    experiment_name = _slug(config_path.stem)

    session = {
        "schema_version": GUI_SESSION_SCHEMA_VERSION,
        "metadata": {
            "project_root": str(project_root),
            "experiment_name": experiment_name,
            "base_config_path": _base_config_path(cfg_plain),
            "source_config_path": str(config_path),
        },
        "experiment": _session_experiment(cfg_plain, experiment_name),
        "raw_overrides": _raw_overrides(cfg_plain),
        "components": _session_components(cfg_plain.get("components", {})),
    }
    datamodule = _session_node(cfg_plain.get("datamodule"))
    if datamodule is not None:
        session["datamodule"] = datamodule
    loss = _session_loss(cfg_plain)
    if loss is not None:
        session["loss"] = loss
    task = _session_task(cfg_plain)
    if task:
        session["task"] = task

    return ImportResult(session=session, diagnostics=[])


def _base_config_path(cfg: Mapping[str, Any]) -> str | None:
    defaults = cfg.get("defaults")
    if not isinstance(defaults, list):
        return None
    for item in defaults:
        if isinstance(item, str) and item != "_self_":
            return f"configs/{item}.yaml"
    return None


def _session_experiment(cfg: Mapping[str, Any], experiment_name: str) -> dict[str, Any]:
    experiment = _plain_mapping(cfg.get("experiment", {}))
    result = {"name": str(experiment.get("name") or experiment_name)}
    if "display_name" in experiment:
        result["display_name"] = experiment["display_name"]
    return result


def _session_node(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    cfg = _plain_mapping(value)
    target = cfg.get("_target_")
    if target is None:
        return None
    return {
        "target": str(target),
        "params": {str(key): item for key, item in cfg.items() if str(key) != "_target_"},
    }


def _session_loss(cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    task = cfg.get("task")
    if task is None:
        return None
    task_cfg = _plain_mapping(task)
    return _session_node(task_cfg.get("loss"))


def _session_task(cfg: Mapping[str, Any]) -> dict[str, Any]:
    task = cfg.get("task")
    if task is None:
        return {}
    task_cfg = _plain_mapping(task)
    result: dict[str, Any] = {}
    if "freeze" in task_cfg:
        result["freeze"] = _plain_mapping(task_cfg.get("freeze", {}))
    if "init_components" in task_cfg:
        result["init_components"] = _plain_mapping(task_cfg.get("init_components", {}))
    return result


def _session_components(value: Any) -> list[dict[str, Any]]:
    components = _plain_mapping(value)
    result: list[dict[str, Any]] = []
    for order, (name, raw_component) in enumerate(components.items()):
        component_cfg = _plain_mapping(raw_component)
        item: dict[str, Any] = {
            "name": str(name),
            "target": str(component_cfg.get("_target_", "")),
            "order": order,
            "inputs": _plain_mapping(component_cfg.get("inputs", {})),
            "outputs": _plain_mapping(component_cfg.get("outputs", {})),
            "params": {
                str(key): value
                for key, value in component_cfg.items()
                if str(key) not in _COMPONENT_FRAMEWORK_KEYS
            },
        }
        if isinstance(component_cfg.get("enabled"), bool):
            item["enabled"] = bool(component_cfg["enabled"])
        if "template" in component_cfg:
            item["template"] = component_cfg["template"]
        result.append(item)
    return result


def _raw_overrides(cfg: Mapping[str, Any]) -> dict[str, Any]:
    raw = {
        str(key): value
        for key, value in cfg.items()
        if str(key) not in {"defaults", "experiment", "datamodule", "components", "component_templates"}
    }
    task = raw.get("task")
    if isinstance(task, Mapping):
        task_raw = dict(task)
        for key in _TASK_COMPOSER_KEYS:
            task_raw.pop(key, None)
        if task_raw:
            raw["task"] = task_raw
        else:
            raw.pop("task", None)
    return raw


def _plain_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=False)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping, got {type(value)!r}.")
    return dict(value)


def _slug(value: str) -> str:
    slug = _SLUG_PATTERN.sub("_", value).strip("._-")
    return slug or "imported_config"
