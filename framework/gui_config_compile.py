from __future__ import annotations

import importlib
import json
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from framework.gui_export import build_graph_document, has_error_diagnostics
from framework.gui_config_import import GUI_SESSION_SCHEMA_VERSION

DEFAULT_BASE_CONFIG_PATH = "configs/base_train.yaml"

_EXPERIMENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_COMPONENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_PATH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_RESERVED_WRITE_NAMESPACES = {"batch", "task", "loss", "metadata"}
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


@dataclass(frozen=True, slots=True)
class CompileResult:
    exit_code: int
    config_path: Path
    diagnostics: list[dict[str, Any]]


def compile_gui_config(
    *,
    session: Mapping[str, Any] | None = None,
    session_path: str | Path | None = None,
    out_path: str | Path,
    project_root: str | Path | None = None,
) -> CompileResult:
    if session is None:
        if session_path is None:
            raise ValueError("compile_gui_config requires session or session_path.")
        session = _load_session(Path(session_path))

    out_path = Path(out_path)
    project_root = Path(project_root) if project_root is not None else Path.cwd()

    session_doc = dict(session)
    session_diagnostics = _diagnose_session(session_doc)
    if session_diagnostics:
        return CompileResult(exit_code=1, config_path=out_path, diagnostics=session_diagnostics)

    compiled = _compile_session_to_config(session_doc)
    diagnostics = _diagnose_compiled_config(compiled, config_path=out_path, project_root=project_root)
    if has_error_diagnostics({"diagnostics": diagnostics}):
        return CompileResult(exit_code=1, config_path=out_path, diagnostics=diagnostics)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=OmegaConf.create(compiled), f=out_path)
    return CompileResult(exit_code=0, config_path=out_path, diagnostics=diagnostics)


def _load_session(session_path: Path) -> dict[str, Any]:
    with session_path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, Mapping):
        raise TypeError(f"GUI session must be a JSON object, got {type(value)!r}.")
    return dict(value)


def _compile_session_to_config(session: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _mapping(session.get("metadata", {}), "metadata")
    experiment = _mapping(session.get("experiment", {}), "experiment")
    experiment_name = str(experiment.get("name") or metadata.get("experiment_name") or "")
    session_task = _mapping(session.get("task", {}), "task") if session.get("task") is not None else {}

    compiled: dict[str, Any] = (
        deepcopy(_mapping(session.get("raw_overrides", {}), "raw_overrides"))
        if session.get("raw_overrides") is not None
        else {}
    )
    base_config_path = metadata.get("base_config_path", DEFAULT_BASE_CONFIG_PATH)
    if base_config_path:
        compiled["defaults"] = [_config_stem(str(base_config_path)), "_self_"]

    compiled["experiment"] = {"name": experiment_name}
    if "display_name" in experiment:
        compiled["experiment"]["display_name"] = experiment["display_name"]

    if session.get("datamodule") is not None:
        compiled["datamodule"] = _session_node_to_config(session.get("datamodule"), "datamodule")

    components: dict[str, Any] = {}
    for component in _topological_components(_components(session.get("components", []))):
        name = str(component["name"])
        component_cfg: dict[str, Any] = {"_target_": str(component["target"])}
        if isinstance(component.get("enabled"), bool):
            component_cfg["enabled"] = bool(component["enabled"])
        if component.get("inputs") is not None:
            component_cfg["inputs"] = dict(_mapping(component.get("inputs"), f"components.{name}.inputs"))
        if component.get("outputs") is not None:
            component_cfg["outputs"] = dict(_mapping(component.get("outputs"), f"components.{name}.outputs"))
        for key, value in _mapping(component.get("params", {}), f"components.{name}.params").items():
            component_cfg[str(key)] = value
        components[name] = component_cfg
    compiled["components"] = components

    if session.get("loss") is not None or session_task:
        task_cfg = _mapping(compiled.get("task", {}), "task")
        task_cfg.setdefault("_target_", "framework.component_task.ComponentTask")
        task_cfg.setdefault("_recursive_", False)
        task_cfg["components"] = "${components}"
        if session.get("loss") is not None:
            task_cfg["loss"] = _session_node_to_config(session.get("loss"), "loss")
        task_cfg.setdefault("optimizer", {"lr": 1.0e-4, "weight_decay": 0.0})
        if "freeze" in session_task:
            task_cfg["freeze"] = _freeze_config(session_task.get("freeze"))
        else:
            task_cfg.setdefault("freeze", {"default": False, "modules": [], "trainable_modules": []})
        if "init_components" in session_task:
            task_cfg["init_components"] = _init_components_config(session_task.get("init_components"))
        else:
            task_cfg.setdefault("init_components", {})
        compiled["task"] = task_cfg
    return compiled


def _diagnose_compiled_config(
    compiled: Mapping[str, Any],
    *,
    config_path: Path,
    project_root: Path,
) -> list[dict[str, Any]]:
    task_cfg = _mapping(compiled.get("task", {}), "task")
    try:
        graph = build_graph_document(
            _mapping(compiled.get("components", {}), "components"),
            datamodule_cfg=_optional_mapping(compiled.get("datamodule")),
            loss_cfg=_optional_mapping(task_cfg.get("loss")),
            task_cfg=task_cfg,
            component_templates={},
            config_path=str(config_path),
            project_root=str(project_root),
            generated_at="compile-time-validation",
        )
    except (AttributeError, ImportError, ModuleNotFoundError, TypeError, ValueError) as error:
        return [_target_error_diagnostic(compiled, error)]
    return list(graph.get("diagnostics", []))


def _diagnose_session(session: Mapping[str, Any]) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    schema_version = str(session.get("schema_version", ""))
    if schema_version != GUI_SESSION_SCHEMA_VERSION:
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics),
                "severity": "error",
                "code": "UnsupportedGuiSessionSchema",
                "message": f"Unsupported GUI session schema_version {schema_version!r}.",
                "component": None,
                "port": None,
                "path": "schema_version",
                "expected": GUI_SESSION_SCHEMA_VERSION,
                "actual": schema_version,
            }
        )

    metadata = _mapping(session.get("metadata", {}), "metadata")
    experiment_name = str(metadata.get("experiment_name", ""))
    if not _valid_experiment_name(experiment_name):
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics),
                "severity": "error",
                "code": "InvalidExperimentName",
                "message": (
                    "metadata.experiment_name must be a filesystem-safe slug using only "
                    "A-Z, a-z, 0-9, '_', '-' and '.'."
                ),
                "component": None,
                "port": None,
                "path": "metadata.experiment_name",
                "expected": {"pattern": "^[A-Za-z0-9_.-]+$"},
                "actual": experiment_name,
            }
        )

    diagnostics.extend(_diagnose_component_params(session, start_index=len(diagnostics) + 1))
    diagnostics.extend(_diagnose_required_training_nodes(session, start_index=len(diagnostics) + 1))
    diagnostics.extend(_diagnose_component_names_and_paths(session, start_index=len(diagnostics) + 1))
    diagnostics.extend(_diagnose_task_controls(session, start_index=len(diagnostics) + 1))
    diagnostics.extend(_diagnose_raw_override_conflicts(session, start_index=len(diagnostics) + 1))
    diagnostics.extend(_diagnose_dependency_cycles(session, start_index=len(diagnostics) + 1))
    return diagnostics


def _diagnose_required_training_nodes(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    if session.get("datamodule") is None:
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics, start_index=start_index),
                "severity": "error",
                "code": "MissingDataModule",
                "message": "GUI export must include one datamodule node for the training config.",
                "component": "datamodule",
                "port": None,
                "path": "datamodule",
                "expected": "one datamodule node",
                "actual": None,
            }
        )
    if session.get("loss") is None:
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics, start_index=start_index),
                "severity": "error",
                "code": "MissingTaskLoss",
                "message": "GUI export must include one task.loss node for the training config.",
                "component": "task.loss",
                "port": None,
                "path": "loss",
                "expected": "one loss node compiled to task.loss",
                "actual": None,
            }
        )
    return diagnostics


def _valid_experiment_name(value: str) -> bool:
    if value in {"", ".", ".."}:
        return False
    if _EXPERIMENT_NAME_PATTERN.fullmatch(value) is None:
        return False
    reserved_candidate = value.split(".", 1)[0].upper()
    return reserved_candidate not in _WINDOWS_RESERVED_NAMES


def _diagnose_component_names_and_paths(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    seen: set[str] = set()
    for component in _components(session.get("components", [])):
        component_name = str(component.get("name", ""))
        if not _valid_component_name(component_name):
            diagnostics.append(
                {
                    "id": _diagnostic_id(diagnostics, start_index=start_index),
                    "severity": "error",
                    "code": "InvalidComponentName",
                    "message": f"Component name {component_name!r} is not a valid safe component id.",
                    "component": component_name,
                    "port": None,
                    "path": f"components.{component_name}.name",
                    "expected": {"pattern": "^[A-Za-z0-9_.-]+$", "no_empty_segments": True},
                    "actual": component_name,
                }
            )
        if component_name in seen:
            diagnostics.append(
                {
                    "id": _diagnostic_id(diagnostics, start_index=start_index),
                    "severity": "error",
                    "code": "DuplicateComponentName",
                    "message": f"Component name {component_name!r} is duplicated in GUI session.",
                    "component": component_name,
                    "port": None,
                    "path": f"components.{component_name}.name",
                    "expected": "unique component names",
                    "actual": component_name,
                }
            )
        seen.add(component_name)

        for direction in ("inputs", "outputs"):
            mapping = _mapping(component.get(direction, {}), f"components.{component_name}.{direction}")
            for local_name, path_value in mapping.items():
                path = str(path_value)
                if not _valid_component_path(path):
                    diagnostics.append(
                        {
                            "id": _diagnostic_id(diagnostics, start_index=start_index),
                            "severity": "error",
                            "code": "InvalidComponentPath",
                            "message": f"Component path {path!r} is not a valid dot path.",
                            "component": component_name,
                            "port": str(local_name),
                            "path": f"components.{component_name}.{direction}.{local_name}",
                            "expected": "dot path with ASCII alnum, '_' or '-' segments",
                            "actual": path,
                        }
                    )
                    continue
                namespace = path.split(".", 1)[0]
                if direction == "outputs" and namespace in _RESERVED_WRITE_NAMESPACES:
                    diagnostics.append(
                        {
                            "id": _diagnostic_id(diagnostics, start_index=start_index),
                            "severity": "error",
                            "code": "ReservedComponentPath",
                            "message": f"Component '{component_name}' cannot write reserved namespace '{namespace}'.",
                            "component": component_name,
                            "port": str(local_name),
                            "path": f"components.{component_name}.{direction}.{local_name}",
                            "expected": f"non-reserved namespace outside {sorted(_RESERVED_WRITE_NAMESPACES)}",
                            "actual": path,
                        }
                    )
                if direction == "inputs" and namespace in {"task", "loss", "metadata"}:
                    diagnostics.append(
                        {
                            "id": _diagnostic_id(diagnostics, start_index=start_index),
                            "severity": "error",
                            "code": "ReservedComponentPath",
                            "message": f"Component '{component_name}' cannot read framework-reserved namespace '{namespace}'.",
                            "component": component_name,
                            "port": str(local_name),
                            "path": f"components.{component_name}.{direction}.{local_name}",
                            "expected": "component state path",
                            "actual": path,
                        }
                    )
    return diagnostics


def _diagnose_raw_override_conflicts(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    raw_overrides = session.get("raw_overrides")
    if raw_overrides is None:
        return diagnostics
    raw = _mapping(raw_overrides, "raw_overrides")
    conflict_paths: list[str] = []
    for key in ("experiment", "components"):
        if key in raw:
            conflict_paths.append(key)
    if session.get("datamodule") is not None and "datamodule" in raw:
        conflict_paths.append("datamodule")
    task = raw.get("task")
    if isinstance(task, Mapping):
        if session.get("loss") is not None and "loss" in task:
            conflict_paths.append("task.loss")
        if "components" in task:
            conflict_paths.append("task.components")
        if "freeze" in task:
            conflict_paths.append("task.freeze")
        if "init_components" in task:
            conflict_paths.append("task.init_components")
    for path in conflict_paths:
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics, start_index=start_index),
                "severity": "error",
                "code": "RawOverrideConflict",
                "message": f"raw_overrides.{path} conflicts with fields controlled by the visual composer.",
                "component": None,
                "port": None,
                "path": f"raw_overrides.{path}",
                "expected": "raw_overrides must not contain composer-controlled fields",
                "actual": path,
            }
        )
    return diagnostics


def _diagnose_task_controls(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    task = session.get("task")
    if task is None:
        return diagnostics

    task_cfg = _mapping(task, "task")
    component_names = {str(component.get("name", "")) for component in _components(session.get("components", []))}
    valid_names = component_names | {"all"}

    if "freeze" in task_cfg:
        freeze_cfg = _mapping(task_cfg.get("freeze"), "task.freeze")
        modules = _name_list_or_diagnostic(
            freeze_cfg.get("modules", []),
            "task.freeze.modules",
            diagnostics,
            start_index=start_index,
        )
        trainable_modules = _name_list_or_diagnostic(
            freeze_cfg.get("trainable_modules", []),
            "task.freeze.trainable_modules",
            diagnostics,
            start_index=start_index,
        )
        for field_name, names in (("modules", modules), ("trainable_modules", trainable_modules)):
            unknown = sorted(name for name in names if name not in valid_names)
            if unknown:
                diagnostics.append(
                    {
                        "id": _diagnostic_id(diagnostics, start_index=start_index),
                        "severity": "error",
                        "code": "UnknownFreezeComponent",
                        "message": f"task.freeze.{field_name} references unknown components: {unknown}.",
                        "component": None,
                        "port": None,
                        "path": f"task.freeze.{field_name}",
                        "expected": sorted(valid_names),
                        "actual": unknown,
                    }
                )
        overlap = sorted(set(modules) & set(trainable_modules))
        if overlap:
            diagnostics.append(
                {
                    "id": _diagnostic_id(diagnostics, start_index=start_index),
                    "severity": "error",
                    "code": "ConflictingFreezeComponent",
                    "message": f"Components cannot be both frozen and trainable: {overlap}.",
                    "component": None,
                    "port": None,
                    "path": "task.freeze",
                    "expected": "disjoint modules and trainable_modules",
                    "actual": overlap,
                }
            )

    if "init_components" in task_cfg:
        init_components = _mapping(task_cfg.get("init_components"), "task.init_components")
        for component_name, raw_init_cfg in init_components.items():
            name = str(component_name)
            if name not in component_names:
                diagnostics.append(
                    {
                        "id": _diagnostic_id(diagnostics, start_index=start_index),
                        "severity": "error",
                        "code": "UnknownInitComponent",
                        "message": f"task.init_components references unknown component {name!r}.",
                        "component": name,
                        "port": None,
                        "path": f"task.init_components.{name}",
                        "expected": sorted(component_names),
                        "actual": name,
                    }
                )
            init_cfg = _mapping(raw_init_cfg, f"task.init_components.{name}")
            checkpoint = init_cfg.get("checkpoint")
            if checkpoint is not None and not isinstance(checkpoint, str):
                diagnostics.append(
                    {
                        "id": _diagnostic_id(diagnostics, start_index=start_index),
                        "severity": "error",
                        "code": "InvalidInitCheckpoint",
                        "message": f"task.init_components.{name}.checkpoint must be a string path.",
                        "component": name,
                        "port": None,
                        "path": f"task.init_components.{name}.checkpoint",
                        "expected": "checkpoint path string",
                        "actual": type(checkpoint).__name__,
                    }
                )
            source_component = init_cfg.get("source_component")
            if source_component is not None and not isinstance(source_component, str):
                diagnostics.append(
                    {
                        "id": _diagnostic_id(diagnostics, start_index=start_index),
                        "severity": "error",
                        "code": "InvalidInitSourceComponent",
                        "message": f"task.init_components.{name}.source_component must be a string component name.",
                        "component": name,
                        "port": None,
                        "path": f"task.init_components.{name}.source_component",
                        "expected": "checkpoint source component name string",
                        "actual": type(source_component).__name__,
                    }
                )
    return diagnostics


def _name_list_or_diagnostic(
    value: Any,
    field_name: str,
    diagnostics: list[dict[str, Any]],
    *,
    start_index: int,
) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, list):
        diagnostics.append(
            {
                "id": _diagnostic_id(diagnostics, start_index=start_index),
                "severity": "error",
                "code": "InvalidFreezeList",
                "message": f"{field_name} must be a list of component names.",
                "component": None,
                "port": None,
                "path": field_name,
                "expected": "list[str]",
                "actual": type(value).__name__,
            }
        )
        return []
    return [str(item) for item in value]


def _diagnose_dependency_cycles(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    try:
        _topological_components(_components(session.get("components", [])))
    except ValueError as error:
        return [
            {
                "id": f"diag-{start_index:04d}",
                "severity": "error",
                "code": "ComponentDependencyCycle",
                "message": str(error),
                "component": None,
                "port": None,
                "path": "components",
                "expected": "acyclic component dependencies",
                "actual": "cycle",
            }
        ]
    return []


def _valid_component_name(value: str) -> bool:
    if value in {"", ".", ".."}:
        return False
    if _COMPONENT_NAME_PATTERN.fullmatch(value) is None:
        return False
    return not (value.startswith(".") or value.endswith(".") or ".." in value)


def _valid_component_path(value: str) -> bool:
    if value in {"", ".", ".."}:
        return False
    parts = value.split(".")
    return all(part and _PATH_SEGMENT_PATTERN.fullmatch(part) is not None for part in parts)


def _diagnose_component_params(session: Mapping[str, Any], *, start_index: int) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for component in _components(session.get("components", [])):
        component_name = str(component.get("name", ""))
        target = str(component.get("target", ""))
        try:
            component_cls = _load_component_class(target)
        except (AttributeError, ImportError, ModuleNotFoundError, ValueError) as error:
            diagnostics.append(
                {
                    "id": _diagnostic_id(diagnostics, start_index=start_index),
                    "severity": "error",
                    "code": "UnknownComponentTarget",
                    "message": f"Could not load component target {target!r}: {error}",
                    "component": component_name,
                    "port": None,
                    "path": f"components.{component_name}.target",
                    "expected": "importable component target with ComponentInterface",
                    "actual": target,
                }
            )
            continue

        allowed_params = _structure_param_names(component_cls)
        if not allowed_params:
            continue
        for param_name in _mapping(component.get("params", {}), f"components.{component_name}.params"):
            if str(param_name) in allowed_params:
                continue
            diagnostics.append(
                {
                    "id": _diagnostic_id(diagnostics, start_index=start_index),
                    "severity": "error",
                    "code": "UnknownComponentParam",
                    "message": f"Component '{component_name}' does not expose editable param '{param_name}'.",
                    "component": component_name,
                    "port": None,
                    "path": f"components.{component_name}.params.{param_name}",
                    "expected": sorted(allowed_params),
                    "actual": str(param_name),
                }
            )
    return diagnostics


def _load_component_class(target: str) -> type[Any]:
    module_name, _, attr_name = target.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid component target {target!r}.")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _structure_param_names(component_cls: type[Any]) -> set[str]:
    structure = getattr(component_cls, "structure", None)
    sections = getattr(structure, "sections", ())
    params: set[str] = set()
    for section in sections:
        params.update(str(param) for param in getattr(section, "params", ()))
    return params


def _components(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"components must be a list, got {type(value)!r}.")
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        result.append(_mapping(item, f"components[{index}]"))
    return result


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value)!r}.")
    return dict(value)


def _optional_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    return _mapping(value, "optional_mapping")


def _config_stem(path: str) -> str:
    return Path(path).stem


def _diagnostic_id(diagnostics: list[dict[str, Any]], *, start_index: int = 1) -> str:
    return f"diag-{start_index + len(diagnostics):04d}"


def _target_error_diagnostic(config: Mapping[str, Any], error: Exception) -> dict[str, Any]:
    component = _first_component(config)
    component_name = str(component.get("name", "")) if component is not None else None
    target = str(component.get("target", "")) if component is not None else None
    return {
        "id": "diag-0001",
        "severity": "error",
        "code": "UnknownComponentTarget",
        "message": f"Could not load component target {target!r}: {error}",
        "component": component_name,
        "port": None,
        "path": "components.target",
        "expected": "importable component target with ComponentInterface",
        "actual": target,
    }


def _first_component(config: Mapping[str, Any]) -> dict[str, Any] | None:
    components = config.get("components", [])
    if isinstance(components, list) and components:
        item = components[0]
        if isinstance(item, Mapping):
            return dict(item)
    if isinstance(components, Mapping) and components:
        name, item = next(iter(components.items()))
        if isinstance(item, Mapping):
            return {"name": name, "target": item.get("_target_", "")}
    return None


def _session_node_to_config(value: Any, name: str) -> dict[str, Any]:
    node = _mapping(value, name)
    target = str(node.get("target", ""))
    cfg: dict[str, Any] = {"_target_": target}
    if isinstance(node.get("enabled"), bool):
        cfg["enabled"] = bool(node["enabled"])
    for key, item in _mapping(node.get("params", {}), f"{name}.params").items():
        cfg[str(key)] = item
    return cfg


def _freeze_config(value: Any) -> dict[str, Any]:
    cfg = _mapping(value, "task.freeze")
    return {
        "default": bool(cfg.get("default", False)),
        "modules": _string_list(cfg.get("modules", [])),
        "trainable_modules": _string_list(cfg.get("trainable_modules", [])),
    }


def _init_components_config(value: Any) -> dict[str, Any]:
    cfg = _mapping(value, "task.init_components")
    result: dict[str, Any] = {}
    for component_name, raw_component_cfg in cfg.items():
        component_cfg = _mapping(raw_component_cfg, f"task.init_components.{component_name}")
        checkpoint = component_cfg.get("checkpoint")
        if checkpoint in (None, ""):
            continue
        item: dict[str, Any] = {"checkpoint": str(checkpoint)}
        if "strict_load" in component_cfg:
            item["strict_load"] = bool(component_cfg["strict_load"])
        source_component = component_cfg.get("source_component")
        if source_component not in (None, ""):
            item["source_component"] = str(source_component)
        result[str(component_name)] = item
    return result


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, list):
        raise TypeError(f"expected list[str], got {type(value)!r}.")
    return [str(item) for item in value]


def _topological_components(components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(enumerate(components), key=lambda pair: int(pair[1].get("order", pair[0])))
    name_to_index: dict[str, int] = {}
    name_to_component: dict[str, dict[str, Any]] = {}
    for original_index, component in ordered:
        name = str(component.get("name", ""))
        if name not in name_to_component:
            name_to_index[name] = original_index
            name_to_component[name] = component

    producer_by_path: dict[str, str] = {}
    for _, component in ordered:
        name = str(component.get("name", ""))
        for path in _mapping(component.get("outputs", {}), f"components.{name}.outputs").values():
            producer_by_path[str(path)] = name

    dependencies: dict[str, set[str]] = {name: set() for name in name_to_component}
    dependents: dict[str, set[str]] = {name: set() for name in name_to_component}
    for _, component in ordered:
        name = str(component.get("name", ""))
        for path in _mapping(component.get("inputs", {}), f"components.{name}.inputs").values():
            producer = producer_by_path.get(str(path))
            if producer is None or producer == name or producer not in dependencies:
                continue
            dependencies[name].add(producer)
            dependents[producer].add(name)

    ready = sorted((name for name, deps in dependencies.items() if not deps), key=lambda item: name_to_index[item])
    result_names: list[str] = []
    while ready:
        name = ready.pop(0)
        result_names.append(name)
        for dependent in sorted(dependents[name], key=lambda item: name_to_index[item]):
            dependencies[dependent].discard(name)
            if not dependencies[dependent] and dependent not in result_names and dependent not in ready:
                ready.append(dependent)
        ready.sort(key=lambda item: name_to_index[item])

    if len(result_names) != len(name_to_component):
        remaining = sorted((name for name, deps in dependencies.items() if deps), key=lambda item: name_to_index[item])
        raise ValueError(f"Component dependency cycle detected among: {remaining}")
    return [name_to_component[name] for name in result_names]
