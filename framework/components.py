from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from model.state import build_initial_state, get_path, set_path


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    name: str
    component: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    inputs: Mapping[str, str]
    outputs: Mapping[str, str]


def build_component_specs(components_cfg: Mapping[str, Any]) -> list[ComponentSpec]:
    specs: list[ComponentSpec] = []
    for name, raw_cfg in components_cfg.items():
        if raw_cfg is None:
            continue
        cfg = _plain_mapping(raw_cfg, f"components.{name}")
        if not bool(cfg.pop("enabled", True)):
            continue
        inputs = _string_mapping(cfg.pop("inputs", {}), f"components.{name}.inputs")
        outputs = _string_mapping(cfg.pop("outputs", {}), f"components.{name}.outputs")
        if "_target_" not in cfg:
            raise KeyError(f"components.{name} must define '_target_'.")
        component = instantiate(cfg)
        if not callable(component):
            raise TypeError(f"components.{name} target must be callable, got {type(component)!r}.")
        specs.append(ComponentSpec(name=name, component=component, inputs=inputs, outputs=outputs))
    return specs


def run_component(spec: ComponentSpec, state: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    local_state = {
        local_name: get_path(state, source_path)
        for local_name, source_path in spec.inputs.items()
    }
    local_outputs = spec.component(local_state)
    if not isinstance(local_outputs, Mapping):
        raise TypeError(f"component '{spec.name}' must return a mapping, got {type(local_outputs)!r}.")

    for local_name, target_path in spec.outputs.items():
        if local_name not in local_outputs:
            raise KeyError(f"component '{spec.name}' did not return output '{local_name}'.")
        set_path(state, target_path, local_outputs[local_name])
    return state


def run_components(specs: list[ComponentSpec], batch: Mapping[str, Any]) -> dict[str, Any]:
    state = build_initial_state(batch)
    for spec in specs:
        run_component(spec, state)
    return state


def _plain_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value)!r}.")
    return dict(value)


def _string_mapping(value: Any, field_name: str) -> dict[str, str]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, ListConfig):
        value = list(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value)!r}.")
    return {str(key): str(item) for key, item in value.items()}
