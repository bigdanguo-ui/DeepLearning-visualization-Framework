from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from omegaconf import DictConfig, OmegaConf

from model.components.interface import BatchInterface, ComponentInterface, ComponentStructure, LossInterface, TensorSpec


GRAPH_SCHEMA_VERSION = "gui.graph.v1"
_COMPONENT_FRAMEWORK_KEYS = {"_target_", "inputs", "outputs", "enabled", "template", "prefix", "overrides"}
_COMPONENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_PATH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_RESERVED_WRITE_NAMESPACES = {"batch", "task", "loss", "metadata"}


def build_graph_document(
    components_cfg: Mapping[str, Any],
    *,
    datamodule_cfg: Mapping[str, Any] | None = None,
    loss_cfg: Mapping[str, Any] | None = None,
    task_cfg: Mapping[str, Any] | None = None,
    component_templates: Mapping[str, Any] | None = None,
    config_path: str,
    project_root: str,
    generated_at: str,
) -> dict[str, Any]:
    components, groups, template_meta = _expand_components(components_cfg, component_templates)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    path_sources: dict[str, dict[str, Any]] = {}
    batch_interface = _batch_interface_from_config(datamodule_cfg, diagnostics)
    datamodule_node = _datamodule_node_from_config(datamodule_cfg, batch_interface)
    if datamodule_node is not None:
        nodes.append(datamodule_node)
        for port in datamodule_node["outputs"]:
            path_sources[str(port["path"])] = {
                "source": {
                    "component": "datamodule",
                    "port": str(port["name"]),
                    "path": str(port["path"]),
                },
                "spec": batch_interface.outputs[str(port["name"])] if batch_interface is not None else None,
            }

    _diagnose_component_names(diagnostics, components)

    for order, (name, raw_cfg) in enumerate(components.items()):
        if raw_cfg is None:
            continue
        cfg = _plain_mapping(raw_cfg)
        if not bool(cfg.get("enabled", True)):
            continue

        target = str(cfg["_target_"])
        component_cls = _load_component_class(target)
        interface = _component_interface(component_cls, target)
        structure = _component_structure(component_cls, target)
        input_mapping = _string_mapping(cfg.get("inputs", {}))
        output_mapping = _string_mapping(cfg.get("outputs", {}))
        params = _component_params(cfg)

        node = {
            "id": str(name),
            "name": str(name),
            "order": order,
            "target": target,
            "enabled": True,
            "training": _component_training_state(str(name), task_cfg),
            "params": params,
            "inputs": [
                _port_document(local_name, path, interface.inputs.get(local_name))
                for local_name, path in input_mapping.items()
            ],
            "outputs": [
                _port_document(local_name, path, interface.outputs.get(local_name))
                for local_name, path in output_mapping.items()
            ],
        }
        if str(name) in template_meta:
            node["template"] = template_meta[str(name)]
        if structure is not None:
            node["structure"] = structure.to_json()
        nodes.append(node)

        _diagnose_unknown_ports(
            diagnostics,
            component_name=str(name),
            input_mapping=input_mapping,
            output_mapping=output_mapping,
            interface=interface,
        )
        _diagnose_path_mapping(
            diagnostics,
            component_name=str(name),
            input_mapping=input_mapping,
            output_mapping=output_mapping,
        )

        for local_name, path in input_mapping.items():
            source_record = _resolve_path_source(
                path,
                path_sources=path_sources,
                batch_interface=batch_interface,
                diagnostics=diagnostics,
                component_name=str(name),
                port=str(local_name),
                expected_spec=interface.inputs.get(local_name),
            )
            source = source_record["source"] if source_record is not None else None
            diagnostic_ids: list[str] = list(source_record.get("diagnostic_ids", [])) if source_record is not None else []
            if source_record is None:
                diagnostic = _diagnostic(
                    diagnostics,
                    code="MissingInputSource",
                    message=f"Input path '{path}' has no source before component '{name}'.",
                    component=str(name),
                    port=str(local_name),
                    path=path,
                    expected_spec=interface.inputs.get(local_name),
                    actual=None,
                )
                diagnostic_ids.append(str(diagnostic["id"]))
            else:
                diagnostic_ids.extend(
                    _diagnose_port_compatibility(
                        diagnostics,
                        component_name=str(name),
                        port=str(local_name),
                        path=path,
                        expected=interface.inputs.get(local_name),
                        actual=source_record.get("spec"),
                    )
                )
            edges.append(
                {
                    "id": f"edge:{path}->{name}.{local_name}",
                    "source": source or {"component": None, "port": None, "path": path},
                    "target": {"component": str(name), "port": str(local_name), "path": path},
                    "status": "ok" if source is not None and not diagnostic_ids else "error",
                    "diagnostic_ids": diagnostic_ids,
                }
            )

        for local_name, path in output_mapping.items():
            previous_record = path_sources.get(path)
            if previous_record is not None:
                _diagnostic(
                    diagnostics,
                    code="DuplicateOutputPath",
                    message=f"Output path '{path}' is written by multiple components.",
                    component=str(name),
                    port=str(local_name),
                    path=path,
                    expected_spec=interface.outputs.get(local_name),
                    actual=previous_record["source"],
                )
            path_sources[path] = {
                "source": {"component": str(name), "port": str(local_name), "path": path},
                "spec": interface.outputs.get(local_name),
            }

    loss_interface = _loss_interface_from_config(loss_cfg, diagnostics)
    loss_node = _loss_node_from_config(loss_cfg, loss_interface, order=len(nodes))
    if loss_node is not None:
        nodes.append(loss_node)

    _diagnose_loss_inputs(
        diagnostics,
        loss_interface=loss_interface,
        path_sources=path_sources,
        batch_interface=batch_interface,
        edges=edges,
    )

    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "metadata": {
            "project_root": project_root,
            "config_path": config_path,
            "generated_at": generated_at,
            "generator": "framework.gui_export",
            "resolved": True,
        },
        "groups": groups,
        "nodes": nodes,
        "edges": edges,
        "diagnostics": diagnostics,
    }


def export_graph_json(
    *,
    config_path: str | Path,
    out_dir: str | Path,
    template_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    generated_at: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    config_path = Path(config_path)
    out_dir = Path(out_dir)
    project_root = Path(project_root) if project_root is not None else Path.cwd()
    cfg = OmegaConf.load(config_path)
    components_cfg = cfg.get("components", {})
    datamodule_cfg = cfg.get("datamodule", None)
    task_cfg = cfg.get("task", {})
    loss_cfg = task_cfg.get("loss", None) if hasattr(task_cfg, "get") else None
    component_templates = cfg.get("component_templates", None)
    if template_dir is None:
        template_dir = project_root / "configs" / "component_templates"
    if template_dir is not None:
        loaded_templates = load_component_templates(template_dir)
        if component_templates is not None:
            loaded_templates.update(_plain_mapping(component_templates))
        component_templates = loaded_templates
    graph = build_graph_document(
        components_cfg,
        datamodule_cfg=datamodule_cfg,
        loss_cfg=loss_cfg,
        task_cfg=task_cfg if isinstance(task_cfg, Mapping) else None,
        component_templates=component_templates,
        config_path=str(config_path),
        project_root=str(project_root),
        generated_at=generated_at or datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_path = out_dir / "graph.json"
    graph_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph_path, graph


def load_component_templates(template_dir: str | Path) -> dict[str, Any]:
    template_dir = Path(template_dir)
    if not template_dir.is_dir():
        return {}
    templates: dict[str, Any] = {}
    for template_path in sorted(template_dir.glob("*.yaml")):
        templates[template_path.stem] = OmegaConf.load(template_path)
    return templates


def has_error_diagnostics(graph: Mapping[str, Any]) -> bool:
    return any(
        diagnostic.get("severity") == "error"
        for diagnostic in graph.get("diagnostics", [])
        if isinstance(diagnostic, Mapping)
    )


def _expand_components(
    components_cfg: Mapping[str, Any],
    component_templates: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, str]]]:
    raw_components = _plain_mapping(components_cfg)
    templates = _plain_mapping(component_templates or {})
    expanded: dict[str, Any] = {}
    groups: list[dict[str, Any]] = []
    template_meta: dict[str, dict[str, str]] = {}

    for name, raw_cfg in raw_components.items():
        if raw_cfg is None:
            continue
        cfg = _plain_mapping(raw_cfg)
        template_name = cfg.get("template")
        if template_name is None:
            expanded[str(name)] = cfg
            continue

        template_name = str(template_name)
        prefix = str(cfg.get("prefix", name))
        template_cfg = _plain_mapping(templates[template_name])
        stage_components = _plain_mapping(template_cfg.get("components", {}))
        overrides = _string_mapping(cfg.get("overrides", {}))
        node_ids: list[str] = []

        for stage_name, raw_stage_cfg in stage_components.items():
            stage_name = str(stage_name)
            node_id = f"{prefix}.{stage_name}"
            stage_cfg = _plain_mapping(raw_stage_cfg)
            _apply_stage_overrides(stage_cfg, stage_name, overrides)
            expanded[node_id] = stage_cfg
            template_meta[node_id] = {"name": template_name, "prefix": prefix, "stage": stage_name}
            node_ids.append(node_id)

        groups.append(
            {
                "id": prefix,
                "kind": "component_template",
                "template": template_name,
                "prefix": prefix,
                "node_ids": node_ids,
            }
        )

    return expanded, groups, template_meta


def _apply_stage_overrides(stage_cfg: dict[str, Any], stage_name: str, overrides: Mapping[str, str]) -> None:
    prefix = f"{stage_name}."
    for raw_path, value in overrides.items():
        if not raw_path.startswith(prefix):
            continue
        path = raw_path[len(prefix) :]
        parts = path.split(".")
        current = stage_cfg
        for part in parts[:-1]:
            next_value = current.setdefault(part, {})
            if not isinstance(next_value, dict):
                raise TypeError(f"Cannot apply override {raw_path!r} under non-mapping field {part!r}.")
            current = next_value
        current[parts[-1]] = value


def _load_component_class(target: str) -> type:
    module_name, _, attr_name = target.rpartition(".")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid component target: {target!r}")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _load_component_interface(target: str) -> ComponentInterface:
    component_cls = _load_component_class(target)
    return _component_interface(component_cls, target)


def _batch_interface_from_config(
    datamodule_cfg: Mapping[str, Any] | None,
    diagnostics: list[dict[str, Any]],
) -> BatchInterface | None:
    if datamodule_cfg is None:
        return None
    cfg = _plain_mapping(datamodule_cfg)
    target = str(cfg.get("_target_", ""))
    try:
        datamodule_cls = _load_component_class(target)
    except (AttributeError, ImportError, ModuleNotFoundError, ValueError) as error:
        _diagnostic(
            diagnostics,
            code="MissingBatchInterface",
            message=f"Could not load DataModule target {target!r}: {error}",
            component="datamodule",
            port=None,
            path="datamodule._target_",
            expected_spec=None,
            actual=target,
        )
        return None
    batch_interface = getattr(datamodule_cls, "batch_interface", None)
    if not callable(batch_interface):
        _diagnostic(
            diagnostics,
            code="MissingBatchInterface",
            message=f"DataModule target {target!r} does not provide batch_interface(config).",
            component="datamodule",
            port=None,
            path="datamodule",
            expected_spec=None,
            actual=target,
        )
        return None
    value = batch_interface(cfg)
    if not isinstance(value, BatchInterface):
        raise TypeError(f"{target}.batch_interface(config) must return BatchInterface, got {type(value)!r}.")
    return value


def _loss_interface_from_config(
    loss_cfg: Mapping[str, Any] | None,
    diagnostics: list[dict[str, Any]],
) -> LossInterface | None:
    if loss_cfg is None:
        return None
    cfg = _plain_mapping(loss_cfg)
    target = str(cfg.get("_target_", ""))
    try:
        loss_cls = _load_component_class(target)
    except (AttributeError, ImportError, ModuleNotFoundError, ValueError) as error:
        _diagnostic(
            diagnostics,
            code="MissingLossInterface",
            message=f"Could not load loss target {target!r}: {error}",
            component="task.loss",
            port=None,
            path="task.loss._target_",
            expected_spec=None,
            actual=target,
        )
        return None
    loss_interface = getattr(loss_cls, "loss_interface", None)
    if not callable(loss_interface):
        _diagnostic(
            diagnostics,
            code="MissingLossInterface",
            message=f"Loss target {target!r} does not provide loss_interface(config).",
            component="task.loss",
            port=None,
            path="task.loss",
            expected_spec=None,
            actual=target,
        )
        return None
    value = loss_interface(cfg)
    if not isinstance(value, LossInterface):
        raise TypeError(f"{target}.loss_interface(config) must return LossInterface, got {type(value)!r}.")
    return value


def _datamodule_node_from_config(
    datamodule_cfg: Mapping[str, Any] | None,
    batch_interface: BatchInterface | None,
) -> dict[str, Any] | None:
    if datamodule_cfg is None:
        return None
    cfg = _plain_mapping(datamodule_cfg)
    target = str(cfg.get("_target_", ""))
    outputs = []
    if batch_interface is not None:
        outputs = [
            _port_document(local_name, f"batch.{local_name}", spec)
            for local_name, spec in batch_interface.outputs.items()
        ]
    return {
        "id": "datamodule",
        "name": "datamodule",
        "order": -1000,
        "target": target,
        "enabled": True,
        "params": _special_node_params(cfg),
        "inputs": [],
        "outputs": outputs,
    }


def _loss_node_from_config(
    loss_cfg: Mapping[str, Any] | None,
    loss_interface: LossInterface | None,
    *,
    order: int,
) -> dict[str, Any] | None:
    if loss_cfg is None:
        return None
    cfg = _plain_mapping(loss_cfg)
    target = str(cfg.get("_target_", ""))
    inputs = []
    if loss_interface is not None:
        inputs = [
            _port_document(path, path, spec)
            for path, spec in loss_interface.inputs.items()
        ]
    return {
        "id": "task.loss",
        "name": "task.loss",
        "order": order,
        "target": target,
        "enabled": True,
        "params": _special_node_params(cfg),
        "inputs": inputs,
        "outputs": [],
    }


def _component_interface(component_cls: type, target: str) -> ComponentInterface:
    interface = getattr(component_cls, "interface", None)
    if interface is None:
        return ComponentInterface()
    if not isinstance(interface, ComponentInterface):
        raise TypeError(f"{target}.interface must be a ComponentInterface, got {type(interface)!r}.")
    return interface


def _component_structure(component_cls: type, target: str) -> ComponentStructure | None:
    structure = getattr(component_cls, "structure", None)
    if structure is None:
        return None
    if not isinstance(structure, ComponentStructure):
        raise TypeError(f"{target}.structure must be a ComponentStructure, got {type(structure)!r}.")
    return structure


def _port_document(local_name: str, path: str, spec: TensorSpec | None) -> dict[str, Any]:
    if spec is None:
        spec = TensorSpec(role="unknown", shape=(), dtype="unknown")
    return {
        "name": str(local_name),
        "path": str(path),
        "required": bool(spec.required),
        "spec": spec.to_json(),
    }


def _diagnostic(
    diagnostics: list[dict[str, Any]],
    *,
    code: str,
    message: str,
    component: str,
    port: str,
    path: str,
    expected_spec: TensorSpec | None,
    actual: Any,
) -> dict[str, Any]:
    diagnostic = {
        "id": f"diag-{len(diagnostics) + 1:04d}",
        "severity": "error",
        "code": code,
        "message": message,
        "component": component,
        "port": port,
        "path": path,
        "expected": expected_spec.to_json() if expected_spec is not None else None,
        "actual": actual,
    }
    diagnostics.append(diagnostic)
    return diagnostic


def _diagnose_unknown_ports(
    diagnostics: list[dict[str, Any]],
    *,
    component_name: str,
    input_mapping: Mapping[str, str],
    output_mapping: Mapping[str, str],
    interface: ComponentInterface,
) -> None:
    if interface.inputs:
        for local_name, spec in interface.inputs.items():
            if spec.required and local_name not in input_mapping:
                _diagnostic(
                    diagnostics,
                    code="MissingRequiredInput",
                    message=f"Component '{component_name}' requires input port '{local_name}'.",
                    component=component_name,
                    port=str(local_name),
                    path=None,
                    expected_spec=spec,
                    actual=None,
                )
        for local_name, path in input_mapping.items():
            if local_name not in interface.inputs:
                _diagnostic(
                    diagnostics,
                    code="UnknownInputPort",
                    message=f"Component '{component_name}' has no input port '{local_name}'.",
                    component=component_name,
                    port=str(local_name),
                    path=path,
                    expected_spec=None,
                    actual=None,
                )
    if interface.outputs:
        for local_name, spec in interface.outputs.items():
            if spec.required and local_name not in output_mapping:
                _diagnostic(
                    diagnostics,
                    code="MissingRequiredOutput",
                    message=f"Component '{component_name}' requires output port '{local_name}'.",
                    component=component_name,
                    port=str(local_name),
                    path=None,
                    expected_spec=spec,
                    actual=None,
                )
        for local_name, path in output_mapping.items():
            if local_name not in interface.outputs:
                _diagnostic(
                    diagnostics,
                    code="UnknownOutputPort",
                    message=f"Component '{component_name}' has no output port '{local_name}'.",
                    component=component_name,
                    port=str(local_name),
                    path=path,
                    expected_spec=None,
                    actual=None,
                )


def _diagnose_component_names(diagnostics: list[dict[str, Any]], components: Mapping[str, Any]) -> None:
    for component_name in components:
        if _valid_component_name(str(component_name)):
            continue
        _diagnostic(
            diagnostics,
            code="InvalidComponentName",
            message=f"Component name {component_name!r} is not a valid safe component id.",
            component=str(component_name),
            port=None,
            path=f"components.{component_name}",
            expected_spec=None,
            actual=str(component_name),
        )


def _diagnose_path_mapping(
    diagnostics: list[dict[str, Any]],
    *,
    component_name: str,
    input_mapping: Mapping[str, str],
    output_mapping: Mapping[str, str],
) -> None:
    for local_name, path in input_mapping.items():
        _diagnose_component_path(
            diagnostics,
            code="InvalidComponentPath",
            component_name=component_name,
            port=str(local_name),
            path=path,
            is_output=False,
        )
    for local_name, path in output_mapping.items():
        _diagnose_component_path(
            diagnostics,
            code="InvalidComponentPath",
            component_name=component_name,
            port=str(local_name),
            path=path,
            is_output=True,
        )


def _diagnose_component_path(
    diagnostics: list[dict[str, Any]],
    *,
    code: str,
    component_name: str,
    port: str,
    path: str,
    is_output: bool,
) -> None:
    if not _valid_component_path(path):
        _diagnostic(
            diagnostics,
            code=code,
            message=f"Component path {path!r} is not a valid dot path.",
            component=component_name,
            port=port,
            path=path,
            expected_spec=None,
            actual=path,
        )
        return
    namespace = path.split(".", 1)[0]
    if is_output and namespace in _RESERVED_WRITE_NAMESPACES:
        _diagnostic(
            diagnostics,
            code="ReservedComponentPath",
            message=f"Component '{component_name}' cannot write reserved path namespace '{namespace}'.",
            component=component_name,
            port=port,
            path=path,
            expected_spec=None,
            actual=path,
        )
    if not is_output and namespace in {"task", "loss", "metadata"}:
        _diagnostic(
            diagnostics,
            code="ReservedComponentPath",
            message=f"Component '{component_name}' cannot read framework-reserved path namespace '{namespace}'.",
            component=component_name,
            port=port,
            path=path,
            expected_spec=None,
            actual=path,
        )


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


def _resolve_path_source(
    path: str,
    *,
    path_sources: Mapping[str, dict[str, Any]],
    batch_interface: BatchInterface | None,
    diagnostics: list[dict[str, Any]],
    component_name: str,
    port: str,
    expected_spec: TensorSpec | None,
) -> dict[str, Any] | None:
    source_record = path_sources.get(path)
    if source_record is not None:
        return source_record
    if not path.startswith("batch."):
        return None

    batch_field = path.split(".", 1)[1]
    if batch_interface is None:
        diagnostic = _diagnostic(
            diagnostics,
            code="MissingBatchInterface",
            message=f"Cannot validate batch path '{path}' because current DataModule has no batch interface.",
            component=component_name,
            port=port,
            path=path,
            expected_spec=expected_spec,
            actual=None,
        )
        return {
            "source": {"component": None, "port": batch_field, "path": path},
            "spec": None,
            "diagnostic_ids": [diagnostic["id"]],
        }

    batch_spec = batch_interface.outputs.get(batch_field)
    if batch_spec is None:
        diagnostic = _diagnostic(
            diagnostics,
            code="UnknownBatchField",
            message=f"Batch path '{path}' is not declared by the current DataModule batch interface.",
            component=component_name,
            port=port,
            path=path,
            expected_spec=expected_spec,
            actual=sorted(batch_interface.outputs),
        )
        return {
            "source": {"component": None, "port": batch_field, "path": path},
            "spec": None,
            "diagnostic_ids": [diagnostic["id"]],
        }
    return {
        "source": {"component": None, "port": batch_field, "path": path},
        "spec": batch_spec,
        "diagnostic_ids": [],
    }


def _diagnose_loss_inputs(
    diagnostics: list[dict[str, Any]],
    *,
    loss_interface: LossInterface | None,
    path_sources: Mapping[str, dict[str, Any]],
    batch_interface: BatchInterface | None,
    edges: list[dict[str, Any]],
) -> None:
    if loss_interface is None:
        return
    for path, expected in loss_interface.inputs.items():
        source_record = _resolve_path_source(
            path,
            path_sources=path_sources,
            batch_interface=batch_interface,
            diagnostics=diagnostics,
            component_name="task.loss",
            port=path,
            expected_spec=expected,
        )
        diagnostic_ids: list[str] = list(source_record.get("diagnostic_ids", [])) if source_record is not None else []
        if source_record is None:
            if expected.required:
                diagnostic = _diagnostic(
                    diagnostics,
                    code="UnknownLossInput",
                    message=f"Loss input path '{path}' has no source.",
                    component="task.loss",
                    port=path,
                    path=path,
                    expected_spec=expected,
                    actual=None,
                )
                diagnostic_ids.append(str(diagnostic["id"]))
        elif source_record.get("spec") is not None:
            diagnostic_ids.extend(
                _diagnose_port_compatibility(
                    diagnostics,
                    component_name="task.loss",
                    port=path,
                    path=path,
                    expected=expected,
                    actual=source_record.get("spec"),
                )
            )
        source = source_record["source"] if source_record is not None else None
        edges.append(
            {
                "id": f"edge:{path}->task.loss.{path}",
                "source": source or {"component": None, "port": None, "path": path},
                "target": {"component": "task.loss", "port": path, "path": path},
                "status": "ok" if source is not None and not diagnostic_ids else "error",
                "diagnostic_ids": diagnostic_ids,
            }
        )


def _diagnose_port_compatibility(
    diagnostics: list[dict[str, Any]],
    *,
    component_name: str,
    port: str,
    path: str,
    expected: TensorSpec | None,
    actual: TensorSpec | None,
) -> list[str]:
    if expected is None or actual is None:
        return []
    diagnostic_ids: list[str] = []
    if expected.role != actual.role:
        diagnostic = _diagnostic(
            diagnostics,
            code="IncompatibleRole",
            message=(
                f"Input path '{path}' role '{actual.role}' is incompatible with "
                f"component '{component_name}' port '{port}' role '{expected.role}'."
            ),
            component=component_name,
            port=port,
            path=path,
            expected_spec=expected,
            actual=actual.to_json(),
        )
        diagnostic_ids.append(str(diagnostic["id"]))
    if expected.dtype != actual.dtype:
        diagnostic = _diagnostic(
            diagnostics,
            code="IncompatibleDType",
            message=(
                f"Input path '{path}' dtype '{actual.dtype}' is incompatible with "
                f"component '{component_name}' port '{port}' dtype '{expected.dtype}'."
            ),
            component=component_name,
            port=port,
            path=path,
            expected_spec=expected,
            actual=actual.to_json(),
        )
        diagnostic_ids.append(str(diagnostic["id"]))
    if _shape_incompatible(expected.shape, actual.shape):
        diagnostic = _diagnostic(
            diagnostics,
            code="IncompatibleShape",
            message=(
                f"Input path '{path}' shape {list(actual.shape)!r} is incompatible with "
                f"component '{component_name}' port '{port}' shape {list(expected.shape)!r}."
            ),
            component=component_name,
            port=port,
            path=path,
            expected_spec=expected,
            actual=actual.to_json(),
        )
        diagnostic_ids.append(str(diagnostic["id"]))
    return diagnostic_ids


def _shape_incompatible(expected: tuple[str | int, ...], actual: tuple[str | int, ...]) -> bool:
    if len(expected) != len(actual):
        return True
    for expected_dim, actual_dim in zip(expected, actual):
        if isinstance(expected_dim, int) and isinstance(actual_dim, int) and expected_dim != actual_dim:
            return True
    return False


def _plain_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=False)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping, got {type(value)!r}.")
    return dict(value)


def _string_mapping(value: Any) -> dict[str, str]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected mapping, got {type(value)!r}.")
    return {str(key): str(item) for key, item in value.items()}


def _component_params(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): value for key, value in cfg.items() if str(key) not in _COMPONENT_FRAMEWORK_KEYS}


def _special_node_params(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): value for key, value in cfg.items() if str(key) not in {"_target_", "enabled"}}


def _component_training_state(component_name: str, task_cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    task = _plain_mapping(task_cfg) if task_cfg is not None else {}
    raw_freeze = task.get("freeze", {})
    freeze = _plain_mapping(raw_freeze) if isinstance(raw_freeze, (Mapping, DictConfig)) else {}
    modules = _string_list(freeze.get("modules", []))
    trainable_modules = _string_list(freeze.get("trainable_modules", []))
    frozen = bool(freeze.get("default", False))
    if "all" in modules or component_name in modules:
        frozen = True
    if "all" in trainable_modules or component_name in trainable_modules:
        frozen = False

    raw_init_components = task.get("init_components", {})
    init_components = _plain_mapping(raw_init_components) if isinstance(raw_init_components, (Mapping, DictConfig)) else {}
    raw_init_cfg = init_components.get(component_name, {})
    init_cfg = _plain_mapping(raw_init_cfg) if isinstance(raw_init_cfg, (Mapping, DictConfig)) else {}
    checkpoint = init_cfg.get("checkpoint")
    return {
        "frozen": frozen,
        "init_checkpoint": str(checkpoint) if checkpoint not in (None, "") else None,
        "strict_load": bool(init_cfg.get("strict_load", True)),
    }


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, list):
        return []
    return [str(item) for item in value]
