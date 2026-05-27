from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch.nn as nn


def apply_freeze_config(
    root: nn.Module,
    modules: Mapping[str, nn.Module],
    freeze: Mapping[str, Any] | None,
) -> None:
    cfg = {} if freeze is None else dict(freeze)
    default_frozen = bool(cfg.get("default", False))
    frozen_names = _name_list(cfg.get("modules", []), "freeze.modules")
    trainable_names = _name_list(cfg.get("trainable_modules", []), "freeze.trainable_modules")

    overlap = set(frozen_names) & set(trainable_names)
    if overlap:
        raise ValueError(f"freeze modules cannot also be trainable: {sorted(overlap)}")

    registry = {"all": root, **dict(modules)}
    _validate_names(frozen_names, registry, "freeze.modules")
    _validate_names(trainable_names, registry, "freeze.trainable_modules")

    _set_requires_grad(root, not default_frozen)
    for name in frozen_names:
        _set_requires_grad(registry[name], False)
    for name in trainable_names:
        _set_requires_grad(registry[name], True)


def _set_requires_grad(module: nn.Module, flag: bool) -> None:
    for param in module.parameters():
        param.requires_grad = flag


def _name_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raise TypeError(f"{field_name} must be a list of module names, not a string.")
    if not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a list of module names.")
    return [str(item) for item in value]


def _validate_names(names: list[str], registry: Mapping[str, nn.Module], field_name: str) -> None:
    unknown = [name for name in names if name not in registry]
    if unknown:
        known = sorted(registry)
        raise ValueError(f"unknown {field_name}: {unknown}; valid names are {known}")
