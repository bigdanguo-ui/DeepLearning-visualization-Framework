from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import lightning as L
except Exception:
    import pytorch_lightning as L  # type: ignore

import torch
import torch.nn as nn
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf

from framework.components import ComponentSpec, build_component_specs, run_components
from framework.freeze import apply_freeze_config


class ComponentTask(L.LightningModule):
    """通用组件训练任务：运行 components，然后把完整 state 交给 loss。"""

    def __init__(
        self,
        components: Mapping[str, Any],
        loss: Mapping[str, Any],
        optimizer: Mapping[str, Any],
        freeze: Mapping[str, Any] | None = None,
        init_components: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        raw_specs = build_component_specs(components)
        self.component_modules = nn.ModuleDict()
        for spec in raw_specs:
            if not isinstance(spec.component, nn.Module):
                raise TypeError(f"component '{spec.name}' must be an nn.Module, got {type(spec.component)!r}.")
            self.component_modules[spec.name] = spec.component

        self.component_specs = [
            ComponentSpec(
                name=spec.name,
                component=self.component_modules[spec.name],
                inputs=spec.inputs,
                outputs=spec.outputs,
            )
            for spec in raw_specs
        ]

        self.loss_fn = instantiate(loss)
        if not callable(self.loss_fn):
            raise TypeError(f"task.loss must instantiate a callable, got {type(self.loss_fn)!r}.")

        self.lr = float(optimizer["lr"])
        self.weight_decay = float(optimizer.get("weight_decay", 0.0))
        self._load_component_initial_weights(init_components)
        self.freeze_cfg = dict(freeze or {})
        self._apply_freeze()

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        return run_components(self.component_specs, batch)

    def configure_optimizers(self):
        params = [param for param in self.parameters() if param.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters found. Check task.freeze config.")
        return torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)

    def training_step(self, batch: Mapping[str, Any], batch_idx: int):
        del batch_idx
        metrics = self.compute_metrics(batch)
        self._log_metrics("train", metrics, on_step=True, batch_size=_infer_batch_size(batch))
        return metrics["loss"]

    def validation_step(self, batch: Mapping[str, Any], batch_idx: int) -> None:
        del batch_idx
        metrics = self.compute_metrics(batch)
        self._log_metrics("val", metrics, on_step=False, batch_size=_infer_batch_size(batch))

    def compute_metrics(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        state = self.forward(batch)
        metrics = self.loss_fn(state)
        if not isinstance(metrics, Mapping):
            raise TypeError(f"task.loss must return a mapping, got {type(metrics)!r}.")
        if "loss" not in metrics:
            raise KeyError("task.loss must return a 'loss' metric.")
        return _tensor_metrics(metrics)

    def _apply_freeze(self) -> None:
        apply_freeze_config(
            root=self.component_modules,
            modules=self.component_modules,
            freeze=self.freeze_cfg,
        )

    def _load_component_initial_weights(self, init_components: Mapping[str, Any] | None) -> None:
        if init_components in (None, ""):
            return

        cfg = _plain_mapping(init_components, "task.init_components")
        for component_name, raw_component_cfg in cfg.items():
            if raw_component_cfg is None:
                continue
            component_cfg = _plain_mapping(raw_component_cfg, f"task.init_components.{component_name}")
            if component_name not in self.component_modules:
                valid_names = sorted(self.component_modules.keys())
                raise ValueError(
                    f"task.init_components.{component_name} does not match any registered component. "
                    f"Valid components are {valid_names}."
                )
            checkpoint = component_cfg.get("checkpoint")
            if checkpoint in (None, ""):
                continue
            strict_load = bool(component_cfg.get("strict_load", False))
            source_component = component_cfg.get("source_component", component_name)
            self._load_module_initial_weights(
                self.component_modules[str(component_name)],
                ckpt_path=str(checkpoint),
                strict=strict_load,
                component_name=str(component_name),
                source_component=str(source_component),
            )

    def _load_module_initial_weights(
        self,
        module: nn.Module,
        ckpt_path: str,
        strict: bool,
        component_name: str,
        source_component: str,
    ) -> None:
        state_dict = _checkpoint_state_dict(ckpt_path)
        own_state = module.state_dict()
        component_prefixes = [f"component_modules.{component_name}.", f"{component_name}."]
        if source_component != component_name:
            component_prefixes.extend([f"component_modules.{source_component}.", f"{source_component}."])
        normalized = _normalize_state_dict(
            state_dict,
            own_state,
            lambda key: self._component_key_candidates(key, component_prefixes),
        )
        if not normalized:
            sample_keys = list(state_dict.keys())[:5]
            raise RuntimeError(
                f"checkpoint {ckpt_path!r} did not contain any tensors matching component "
                f"{component_name!r}. Sample checkpoint keys: {sample_keys}"
            )
        module.load_state_dict(normalized, strict=strict)

    @staticmethod
    def _component_key_candidates(key: str, component_prefixes: list[str]) -> list[str]:
        candidates = [key]
        prefixes = (
            "module.",
            "net.",
            *component_prefixes,
        )
        for candidate in candidates:
            for prefix in prefixes:
                if candidate.startswith(prefix):
                    stripped = candidate[len(prefix) :]
                    if stripped not in candidates:
                        candidates.append(stripped)
        return list(dict.fromkeys(candidates))

    def _log_metrics(
        self,
        stage: str,
        metrics: Mapping[str, torch.Tensor],
        on_step: bool,
        batch_size: int | None,
    ) -> None:
        log_kwargs = {}
        if batch_size is not None:
            log_kwargs["batch_size"] = batch_size
        for name, value in metrics.items():
            self.log(
                f"{stage}/{name}",
                value,
                prog_bar=name in {"loss", "occ_iou"},
                on_step=on_step,
                on_epoch=True,
                sync_dist=True,
                **log_kwargs,
            )


def _tensor_metrics(metrics: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    tensor_metrics: dict[str, torch.Tensor] = {}
    for name, value in metrics.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"metric '{name}' must be a torch.Tensor, got {type(value)!r}.")
        tensor_metrics[str(name)] = value
    return tensor_metrics


def _infer_batch_size(batch: Any) -> int | None:
    if isinstance(batch, torch.Tensor):
        if batch.ndim == 0:
            return None
        return int(batch.shape[0])
    if isinstance(batch, Mapping):
        for value in batch.values():
            batch_size = _infer_batch_size(value)
            if batch_size is not None:
                return batch_size
    return None


def _checkpoint_state_dict(ckpt_path: str) -> Mapping[str, Any]:
    path = Path(to_absolute_path(ckpt_path))
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint else checkpoint
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"checkpoint must contain a state_dict mapping, got {type(state_dict)!r}.")
    return state_dict


def _normalize_state_dict(
    state_dict: Mapping[str, Any],
    own_state: Mapping[str, Any],
    key_candidates: Any,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in state_dict.items():
        for candidate_key in key_candidates(str(key)):
            if candidate_key in own_state and getattr(value, "shape", None) == own_state[candidate_key].shape:
                normalized[candidate_key] = value
                break
    return normalized


def _plain_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value)!r}.")
    return dict(value)
