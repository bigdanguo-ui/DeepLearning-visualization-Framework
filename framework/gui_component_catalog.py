from __future__ import annotations

import importlib
import inspect
import json
import copy
from collections.abc import Mapping
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from model.components.base import ModelComponent
from model.components.interface import BatchInterface, ComponentInterface, ComponentStructure, LossInterface, TensorSpec


CATALOG_SCHEMA_VERSION = "gui.component_catalog.v1"
IGNORED_DATAMODULE_PARAM_NAMES = {"split"}
DEFAULT_COMPONENT_MODULES = (
    "datamodule.npz",
    "datamodule.npz_2d",
    "model.components.vae_2d",
    "model.components.vae_3d",
    "model.components.edm",
    "model.losses",
)


def build_component_catalog(
    *,
    module_names: tuple[str, ...] = DEFAULT_COMPONENT_MODULES,
    generated_at: str | None = None,
) -> dict[str, Any]:
    datamodules: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    losses: list[dict[str, Any]] = []
    for module_name in module_names:
        module = importlib.import_module(module_name)
        for name, value in inspect.getmembers(module, inspect.isclass):
            if _is_catalog_datamodule(value):
                target = f"{value.__module__}.{name}"
                default_params = _datamodule_default_params(value)
                batch_interface = value.batch_interface(default_params)
                datamodules.append(
                    {
                        "name": name,
                        "module": value.__module__,
                        "target": target,
                        "doc": inspect.getdoc(value) or "",
                        "batch_interface": _batch_interface_json(batch_interface),
                        "default_params": default_params,
                    }
                )
                continue
            if _is_catalog_component(value):
                target = f"{value.__module__}.{name}"
                interface = getattr(value, "interface")
                structure = getattr(value, "structure", None)
                components.append(
                    {
                        "name": name,
                        "module": value.__module__,
                        "target": target,
                        "doc": inspect.getdoc(value) or "",
                        "interface": _interface_json(interface),
                        "structure": structure.to_json() if isinstance(structure, ComponentStructure) else None,
                        "default_params": _component_default_params(value, structure),
                    }
                )
                continue
            if _is_catalog_loss(value):
                target = f"{value.__module__}.{name}"
                default_params = _constructor_default_params(value)
                loss_interface = value.loss_interface(default_params)
                losses.append(
                    {
                        "name": name,
                        "module": value.__module__,
                        "target": target,
                        "doc": inspect.getdoc(value) or "",
                        "loss_interface": _loss_interface_json(loss_interface),
                        "path_params": _loss_path_params(default_params, loss_interface),
                        "default_params": default_params,
                    }
                )

    datamodules.sort(key=lambda item: str(item["target"]))
    components.sort(key=lambda item: str(item["target"]))
    losses.sort(key=lambda item: str(item["target"]))
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "metadata": {
            "generated_at": generated_at or datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
            "modules": list(module_names),
            "generator": "framework.gui_component_catalog",
        },
        "datamodules": datamodules,
        "components": components,
        "losses": losses,
    }


def catalog_to_json(catalog: dict[str, Any]) -> str:
    return json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"


def _is_catalog_component(value: type[Any]) -> bool:
    return (
        issubclass(value, ModelComponent)
        and value is not ModelComponent
        and hasattr(value, "interface")
        and isinstance(getattr(value, "interface"), ComponentInterface)
    )


def _is_catalog_datamodule(value: type[Any]) -> bool:
    batch_interface = getattr(value, "batch_interface", None)
    if not callable(batch_interface):
        return False
    try:
        return isinstance(batch_interface({}), BatchInterface)
    except Exception:
        return False


def _is_catalog_loss(value: type[Any]) -> bool:
    loss_interface = getattr(value, "loss_interface", None)
    if not callable(loss_interface):
        return False
    try:
        return isinstance(loss_interface({}), LossInterface)
    except Exception:
        return False


def _interface_json(interface: ComponentInterface) -> dict[str, Any]:
    return {
        "inputs": {name: _tensor_spec_json(spec) for name, spec in interface.inputs.items()},
        "outputs": {name: _tensor_spec_json(spec) for name, spec in interface.outputs.items()},
    }


def _batch_interface_json(interface: BatchInterface) -> dict[str, Any]:
    return {
        "outputs": {name: _tensor_spec_json(spec) for name, spec in interface.outputs.items()},
    }


def _loss_interface_json(interface: LossInterface) -> dict[str, Any]:
    return {
        "inputs": {name: _tensor_spec_json(spec) for name, spec in interface.inputs.items()},
    }


def _tensor_spec_json(spec: TensorSpec) -> dict[str, Any]:
    value = spec.to_json()
    value["required"] = bool(spec.required)
    value["description"] = spec.description
    return value


def _component_default_params(component_cls: type[Any], structure: object) -> dict[str, Any]:
    allowed = _structure_param_names(structure)
    if not allowed:
        return {}

    signature = inspect.signature(component_cls.__init__)
    result: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name == "self" or name not in allowed or parameter.default is inspect.Parameter.empty:
            continue
        if _json_safe(parameter.default):
            result[name] = parameter.default
    return result


def _datamodule_default_params(datamodule_cls: type[Any]) -> dict[str, Any]:
    declared = getattr(datamodule_cls, "gui_default_params", None)
    if callable(declared):
        params = declared()
    elif isinstance(declared, Mapping):
        params = declared
    else:
        params = _constructor_default_params(datamodule_cls, include_required=True)
    return _drop_ignored_datamodule_params(copy.deepcopy(dict(params or {})))


def _constructor_default_params(component_cls: type[Any], *, include_required: bool = False) -> dict[str, Any]:
    signature = inspect.signature(component_cls.__init__)
    result: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name == "self" or parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.default is inspect.Parameter.empty:
            if include_required:
                result[name] = _required_param_placeholder(parameter)
            continue
        if _json_safe(parameter.default):
            result[name] = parameter.default
    return result


def _required_param_placeholder(parameter: inspect.Parameter) -> Any:
    annotation = parameter.annotation
    annotation_text = "" if annotation is inspect.Parameter.empty else str(annotation)
    if "dict" in annotation_text or "Mapping" in annotation_text:
        return {}
    if "bool" in annotation_text:
        return False
    if "int" in annotation_text:
        return 0
    if "float" in annotation_text:
        return 0.0
    return ""


def _drop_ignored_datamodule_params(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _drop_ignored_datamodule_params(item)
            for key, item in value.items()
            if str(key) not in IGNORED_DATAMODULE_PARAM_NAMES
        }
    if isinstance(value, list):
        return [_drop_ignored_datamodule_params(item) for item in value]
    return value


def _loss_path_params(default_params: Mapping[str, Any], interface: LossInterface) -> dict[str, str]:
    inputs = set(interface.inputs)
    result: dict[str, str] = {}
    for param_name, value in default_params.items():
        if isinstance(value, str) and value in inputs:
            result[value] = str(param_name)
    return result


def _structure_param_names(structure: object) -> set[str]:
    if not isinstance(structure, ComponentStructure):
        return set()
    result: set[str] = set()
    for section in structure.sections:
        result.update(str(param) for param in section.params)
    return result


def _json_safe(value: object) -> bool:
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True
