from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any


def build_initial_state(batch: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(batch, Mapping):
        raise TypeError(f"batch must be a mapping, got {type(batch)!r}.")
    return {"batch": dict(batch)}


def get_path(state: Mapping[str, Any], path: str) -> Any:
    parts = _split_path(path)
    current: Any = state
    for index, part in enumerate(parts):
        if not isinstance(current, Mapping):
            traversed = ".".join(parts[:index])
            raise TypeError(f"path '{path}' reached non-mapping value at '{traversed}'.")
        if part not in current:
            raise KeyError(f"path '{path}' is missing '{part}'.")
        current = current[part]
    return current


def set_path(state: MutableMapping[str, Any], path: str, value: Any) -> None:
    parts = _split_path(path)
    current: MutableMapping[str, Any] = state
    for part in parts[:-1]:
        next_value = current.get(part)
        if next_value is None:
            next_value = {}
            current[part] = next_value
        if not isinstance(next_value, MutableMapping):
            raise TypeError(f"path '{path}' cannot create child under non-mapping '{part}'.")
        current = next_value
    current[parts[-1]] = value


def _split_path(path: str) -> list[str]:
    if not isinstance(path, str):
        raise TypeError(f"component path must be a string, got {type(path)!r}.")
    parts = path.split(".")
    if len(parts) < 2 or any(part == "" for part in parts):
        raise ValueError(f"component path must be a dotted namespace path, got {path!r}.")
    return parts
