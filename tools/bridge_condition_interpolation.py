from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from Predict import load_config
from framework.component_task import ComponentTask
from framework.components import ComponentSpec
from model.components.edm import LatentEDMSampler, _edm_sigma_schedule
from model.state import get_path, set_path
from utils.mesh_export import make_query_grid, marching_cubes_volume_to_mesh, write_obj_mesh


_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class InterpolationRecord:
    alpha: float
    sample_key_a: str
    sample_key_b: str
    condition_path: str
    latent_path: str
    logits_path: str
    mesh_path: str | None
    condition_l2_from_a: float
    condition_l2_from_b: float
    pred_latent_l2_from_prev: float | None
    logits_l1_from_prev: float | None
    logits_l2_from_prev: float | None
    mesh_vertices: int | None
    mesh_faces: int | None
    mesh_error: str | None


@dataclass(frozen=True, slots=True)
class InterpolationConfig:
    bridge_config: str = "configs/Brdige.yaml"
    occ_config: str = "configs/vae_3d_occ.yaml"
    point_encoder: str = "surface_vae_encoder3_d"
    bridge_component: str = "latent_edm_decoder"
    occ_decoder: str = "vae_decoder"
    condition_output: str = "mean"
    point_encoder_checkpoint: str | None = None
    point_encoder_source_component: str | None = None
    bridge_checkpoint: str | None = None
    bridge_source_component: str | None = None
    occ_decoder_checkpoint: str | None = None
    occ_decoder_source_component: str | None = None
    input_a: str | None = None
    input_b: str | None = None
    split: str = "val"
    index_a: int = 0
    index_b: int = 1
    steps: int = 9
    seed: int = 0
    device: str = "auto"
    output_dir: str = "outputs/bridge_condition_interpolation"
    resolution: int = 64
    chunk_size: int = 65536
    threshold: float = 0.0
    bounds: tuple[float, float] = (-1.0, 1.0)
    num_steps: int | None = None
    rho: float | None = None
    logits_key: str = "uniform_logits"
    allow_random_weights: bool = False
    progress: bool = True


def main() -> None:
    config = _parse_args()
    records = run_bridge_condition_interpolation(config)
    print(f"wrote {len(records)} interpolation steps to {Path(config.output_dir).resolve()}")


def run_bridge_condition_interpolation(config: InterpolationConfig) -> list[InterpolationRecord]:
    bridge_cfg = load_config(config.bridge_config)
    occ_cfg = load_config(config.occ_config)
    device = _resolve_device(config.device)

    task = _build_pipeline_task(
        bridge_cfg=bridge_cfg,
        occ_cfg=occ_cfg,
        point_encoder_name=config.point_encoder,
        bridge_name=config.bridge_component,
        occ_decoder_name=config.occ_decoder,
        point_encoder_checkpoint=config.point_encoder_checkpoint,
        point_encoder_source_component=config.point_encoder_source_component,
        bridge_checkpoint=config.bridge_checkpoint,
        bridge_source_component=config.bridge_source_component,
        occ_decoder_checkpoint=config.occ_decoder_checkpoint,
        occ_decoder_source_component=config.occ_decoder_source_component,
        num_steps=config.num_steps,
        rho=config.rho,
        allow_random_weights=config.allow_random_weights,
    )
    task = task.to(device)
    task.eval()

    point_spec = _component_spec(task, config.point_encoder)
    bridge_sampler = _component_module(task, config.bridge_component, LatentEDMSampler)
    occ_decoder = _component_module(task, config.occ_decoder, torch.nn.Module)

    batch_a, batch_b = _load_sample_pair(
        cfg=bridge_cfg,
        split=config.split,
        index_a=config.index_a,
        index_b=config.index_b,
        input_a=config.input_a,
        input_b=config.input_b,
    )
    batch_a = _move_to_device(batch_a, device)
    batch_b = _move_to_device(batch_b, device)

    with torch.inference_mode():
        state_a = _run_single_component(point_spec, batch_a)
        state_b = _run_single_component(point_spec, batch_b)
        condition_a = _select_component_output(state_a, point_spec, config.condition_output)
        condition_b = _select_component_output(state_b, point_spec, config.condition_output)

        if condition_a.shape != condition_b.shape:
            raise ValueError(
                f"condition endpoints must have the same shape, got {tuple(condition_a.shape)} and {tuple(condition_b.shape)}"
            )
        if int(condition_a.shape[0]) != 1:
            raise ValueError("condition interpolation expects single-sample endpoints; use batch size 1 or NPZ inputs.")

        output_dir = Path(config.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_endpoint_exports(output_dir, batch_a, batch_b, condition_a, condition_b)

        alphas = _linspace_alphas(config.steps)
        initial_noise = _fixed_initial_noise(
            sampler=bridge_sampler,
            batch_size=1,
            device=device,
            seed=config.seed,
        )
        grid_points = make_query_grid(bounds=(config.bounds[0], config.bounds[1]), resolution=config.resolution).to(device)

        records: list[InterpolationRecord] = []
        prev_latent: torch.Tensor | None = None
        prev_logits: torch.Tensor | None = None
        iterator = tqdm(alphas, desc="bridge_interp") if config.progress else alphas
        for step_index, alpha in enumerate(iterator):
            condition = _interpolate_conditions(condition_a, condition_b, alpha)
            pred_latent = _sample_with_fixed_initial_noise(bridge_sampler, condition, initial_noise)
            logits = _decode_grid_logits(
                decoder=occ_decoder,
                latent=pred_latent,
                grid_points=grid_points,
                chunk_size=config.chunk_size,
                logits_key=config.logits_key,
            )

            step_dir = output_dir / f"alpha_{step_index:03d}_{_safe_float(alpha)}"
            step_dir.mkdir(parents=True, exist_ok=True)
            condition_path = step_dir / "condition.pt"
            latent_path = step_dir / "pred_occ_latent.pt"
            logits_path = step_dir / "occ_logits.npy"
            torch.save(condition.detach().cpu(), condition_path)
            torch.save(pred_latent.detach().cpu(), latent_path)
            np.save(logits_path, logits.detach().cpu().numpy())

            mesh_path: Path | None = step_dir / "mesh.obj"
            mesh_vertices: int | None = None
            mesh_faces: int | None = None
            mesh_error: str | None = None
            try:
                vertices, faces = marching_cubes_volume_to_mesh(
                    logits.detach().cpu().numpy().reshape(config.resolution, config.resolution, config.resolution),
                    bounds=(config.bounds[0], config.bounds[1]),
                    threshold=config.threshold,
                )
                write_obj_mesh(vertices, faces, mesh_path)
                mesh_vertices = int(len(vertices))
                mesh_faces = int(len(faces))
            except Exception as exc:
                mesh_error = str(exc)
                mesh_path = None

            records.append(
                InterpolationRecord(
                    alpha=float(alpha),
                    sample_key_a=_sample_key(batch_a),
                    sample_key_b=_sample_key(batch_b),
                    condition_path=str(condition_path),
                    latent_path=str(latent_path),
                    logits_path=str(logits_path),
                    mesh_path=None if mesh_path is None else str(mesh_path),
                    condition_l2_from_a=_tensor_l2(condition - condition_a),
                    condition_l2_from_b=_tensor_l2(condition - condition_b),
                    pred_latent_l2_from_prev=None if prev_latent is None else _tensor_l2(pred_latent - prev_latent),
                    logits_l1_from_prev=None if prev_logits is None else _tensor_l1(logits - prev_logits),
                    logits_l2_from_prev=None if prev_logits is None else _tensor_l2(logits - prev_logits),
                    mesh_vertices=mesh_vertices,
                    mesh_faces=mesh_faces,
                    mesh_error=mesh_error,
                )
            )
            prev_latent = pred_latent.detach()
            prev_logits = logits.detach()

    _write_records(output_dir, records, config)
    return records


def _parse_args() -> InterpolationConfig:
    parser = argparse.ArgumentParser(
        description="Export condition interpolation through a diffusion bridge and occupancy decoder.",
    )
    parser.add_argument("--config", default="configs/bridge_condition_interpolation.yaml")
    parser.add_argument("--bridge-config", default=None)
    parser.add_argument("--occ-config", default=None)
    parser.add_argument("--point-encoder", default=None)
    parser.add_argument("--bridge-component", default=None)
    parser.add_argument("--occ-decoder", default=None)
    parser.add_argument("--condition-output", default=None)
    parser.add_argument("--point-encoder-checkpoint", default=None)
    parser.add_argument("--point-encoder-source-component", default=None)
    parser.add_argument("--bridge-checkpoint", default=None)
    parser.add_argument("--bridge-source-component", default=None)
    parser.add_argument("--occ-decoder-checkpoint", default=None)
    parser.add_argument("--occ-decoder-source-component", default=None)
    parser.add_argument("--input-a", default=None)
    parser.add_argument("--input-b", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--index-a", type=int, default=None)
    parser.add_argument("--index-b", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--bounds", type=float, nargs=2, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--logits-key", default=None)
    parser.add_argument("--allow-random-weights", action="store_true", default=None)
    parser.add_argument("--progress", dest="progress", action="store_true", default=None)
    parser.add_argument("--no-progress", dest="progress", action="store_false", default=None)
    cli_args = parser.parse_args()
    return _merge_cli_overrides(_load_interpolation_config(cli_args.config), cli_args)


def _load_interpolation_config(config_path: str | Path) -> InterpolationConfig:
    raw_cfg = load_config(config_path)
    raw_section = OmegaConf.select(raw_cfg, "bridge_condition_interpolation", default=None)
    if raw_section is None:
        raise KeyError("config must define a bridge_condition_interpolation section.")
    if isinstance(raw_section, DictConfig):
        raw_section = OmegaConf.to_container(raw_section, resolve=True)
    return _interpolation_config_from_mapping(raw_section)


def _merge_cli_overrides(config: InterpolationConfig, cli_args: argparse.Namespace) -> InterpolationConfig:
    data = asdict(config)
    for field in fields(InterpolationConfig):
        value = getattr(cli_args, field.name, None)
        if value is not None:
            data[field.name] = value
    return _interpolation_config_from_mapping(data)


def _interpolation_config_from_mapping(value: Any) -> InterpolationConfig:
    data = _plain_mapping(value, "bridge_condition_interpolation")
    valid_fields = {field.name for field in fields(InterpolationConfig)}
    unknown_fields = sorted(set(data) - valid_fields)
    if unknown_fields:
        raise KeyError(f"unknown bridge_condition_interpolation fields: {unknown_fields}")

    defaults = InterpolationConfig()
    merged = {field.name: data.get(field.name, getattr(defaults, field.name)) for field in fields(InterpolationConfig)}
    merged["bounds"] = _bounds_tuple(merged["bounds"])
    merged["index_a"] = int(merged["index_a"])
    merged["index_b"] = int(merged["index_b"])
    merged["steps"] = int(merged["steps"])
    merged["seed"] = int(merged["seed"])
    merged["resolution"] = int(merged["resolution"])
    merged["chunk_size"] = int(merged["chunk_size"])
    merged["threshold"] = float(merged["threshold"])
    merged["num_steps"] = None if merged["num_steps"] in (None, "") else int(merged["num_steps"])
    merged["rho"] = None if merged["rho"] in (None, "") else float(merged["rho"])
    merged["allow_random_weights"] = bool(merged["allow_random_weights"])
    merged["progress"] = bool(merged["progress"])
    return InterpolationConfig(**merged)


def _build_pipeline_task(
    *,
    bridge_cfg: DictConfig,
    occ_cfg: DictConfig,
    point_encoder_name: str,
    bridge_name: str,
    occ_decoder_name: str,
    point_encoder_checkpoint: str | None,
    point_encoder_source_component: str | None,
    bridge_checkpoint: str | None,
    bridge_source_component: str | None,
    occ_decoder_checkpoint: str | None,
    occ_decoder_source_component: str | None,
    num_steps: int | None,
    rho: float | None,
    allow_random_weights: bool,
) -> ComponentTask:
    bridge_components = _plain_mapping(bridge_cfg.components, "bridge config components")
    occ_components = _plain_mapping(occ_cfg.components, "occ config components")
    point_component = _require_component_cfg(bridge_components, point_encoder_name)
    bridge_component = _sampler_component_cfg(_require_component_cfg(bridge_components, bridge_name), num_steps, rho)
    occ_decoder_component = _require_component_cfg(occ_components, occ_decoder_name)

    components = {
        point_encoder_name: point_component,
        bridge_name: bridge_component,
        occ_decoder_name: occ_decoder_component,
    }
    init_components: dict[str, Any] = {}
    init_components.update(_selected_init_cfg(bridge_cfg, point_encoder_name))
    init_components.update(_selected_init_cfg(bridge_cfg, bridge_name))
    init_components.update(_selected_init_cfg(occ_cfg, occ_decoder_name))

    _set_init_checkpoint(
        init_components,
        component_name=point_encoder_name,
        checkpoint=point_encoder_checkpoint,
        source_component=point_encoder_source_component,
    )
    _set_init_checkpoint(
        init_components,
        component_name=bridge_name,
        checkpoint=bridge_checkpoint,
        source_component=bridge_source_component,
    )
    _set_init_checkpoint(
        init_components,
        component_name=occ_decoder_name,
        checkpoint=occ_decoder_checkpoint,
        source_component=occ_decoder_source_component,
    )
    if not allow_random_weights:
        missing = [
            name
            for name in (point_encoder_name, bridge_name, occ_decoder_name)
            if not _init_has_checkpoint(init_components.get(name))
        ]
        if missing:
            raise ValueError(
                "missing checkpoint for components "
                f"{missing}. Add task.init_components entries, pass --bridge-checkpoint / "
                "--occ-decoder-checkpoint where applicable, or use --allow-random-weights for a smoke test."
            )

    task_cfg = OmegaConf.create(
        {
            "_target_": "framework.component_task.ComponentTask",
            "_recursive_": False,
            "components": components,
            "loss": {
                "_target_": "model.losses.StateValueLoss",
                "loss_path": f"{bridge_name}.unused_loss",
            },
            "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
            "freeze": {"default": False, "modules": [], "trainable_modules": []},
            "init_components": init_components,
        }
    )
    task = instantiate(task_cfg)
    if not isinstance(task, ComponentTask):
        raise TypeError(f"expected ComponentTask, got {type(task)!r}")
    return task


def _sampler_component_cfg(component_cfg: Mapping[str, Any], num_steps: int | None, rho: float | None) -> dict[str, Any]:
    cfg = dict(component_cfg)
    target = str(cfg.get("_target_", ""))
    if target == "model.components.edm.LatentEDMDecoder":
        cfg["_target_"] = "model.components.edm.LatentEDMSampler"
        inputs = dict(cfg.get("inputs") or {})
        inputs.pop("target_latent", None)
        cfg["inputs"] = inputs
        outputs = dict(cfg.get("outputs") or {})
        if "pred_latent" not in outputs:
            outputs["pred_latent"] = "pred.latent"
        cfg["outputs"] = {"pred_latent": outputs["pred_latent"]}
    elif target != "model.components.edm.LatentEDMSampler":
        raise ValueError(
            "diffusion interpolation expects model.components.edm.LatentEDMDecoder "
            f"or LatentEDMSampler, got {target!r}."
        )
    if num_steps is not None:
        cfg["num_steps"] = int(num_steps)
    if rho is not None:
        cfg["rho"] = float(rho)
    return cfg


def _selected_init_cfg(cfg: DictConfig, component_name: str) -> dict[str, Any]:
    init_components = OmegaConf.select(cfg, "task.init_components", default={})
    if isinstance(init_components, DictConfig):
        init_components = OmegaConf.to_container(init_components, resolve=True)
    if not isinstance(init_components, Mapping):
        return {}
    raw = init_components.get(component_name)
    if raw in (None, ""):
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"task.init_components.{component_name} must be a mapping, got {type(raw)!r}")
    return {component_name: dict(raw)}


def _set_init_checkpoint(
    init_components: dict[str, Any],
    *,
    component_name: str,
    checkpoint: str | None,
    source_component: str | None,
) -> None:
    if checkpoint in (None, ""):
        return
    current = dict(init_components.get(component_name) or {})
    current["checkpoint"] = str(checkpoint)
    current["strict_load"] = bool(current.get("strict_load", True))
    if source_component not in (None, ""):
        current["source_component"] = str(source_component)
    elif "source_component" not in current:
        current["source_component"] = component_name
    init_components[component_name] = current


def _init_has_checkpoint(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("checkpoint") not in (None, "")


def _load_sample_pair(
    *,
    cfg: DictConfig,
    split: str,
    index_a: int,
    index_b: int,
    input_a: str | None,
    input_b: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if input_a not in (None, "") or input_b not in (None, ""):
        if input_a in (None, "") or input_b in (None, ""):
            raise ValueError("--input-a and --input-b must be provided together.")
        return _load_npz_batch(Path(str(input_a))), _load_npz_batch(Path(str(input_b)))

    datamodule = instantiate(cfg.datamodule)
    setup_stage = "validate" if str(split) == "val" else None
    datamodule.setup(setup_stage)
    dataset_attr = "val_dataset" if str(split) == "val" else "train_dataset"
    dataset = getattr(datamodule, dataset_attr, None)
    if dataset is None:
        raise RuntimeError(f"datamodule did not initialize {dataset_attr}.")
    batch_a = datamodule._collate([dataset[int(index_a)]])
    batch_b = datamodule._collate([dataset[int(index_b)]])
    return batch_a, batch_b


def _load_npz_batch(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"NPZ input not found: {path}")
    with np.load(path, allow_pickle=False) as pack:
        batch: dict[str, Any] = {}
        for key in pack.files:
            tensor = torch.as_tensor(np.asarray(pack[key]))
            if tensor.dtype.is_floating_point:
                tensor = tensor.float()
            batch[str(key)] = tensor.unsqueeze(0) if tensor.ndim > 0 else tensor.reshape(1)
    batch["sample_key"] = [path.stem]
    return batch


def _run_single_component(spec: ComponentSpec, batch: Mapping[str, Any]) -> dict[str, Any]:
    state: dict[str, Any] = {"batch": dict(batch)}
    local_inputs = {local_name: get_path(state, path) for local_name, path in spec.inputs.items()}
    outputs = spec.component(local_inputs)
    if not isinstance(outputs, Mapping):
        raise TypeError(f"component {spec.name!r} must return a mapping, got {type(outputs)!r}.")
    for local_name, path in spec.outputs.items():
        if local_name not in outputs:
            raise KeyError(f"component {spec.name!r} did not return output {local_name!r}.")
        set_path(state, path, outputs[local_name])
    return state


def _select_component_output(state: Mapping[str, Any], spec: ComponentSpec, output_name: str) -> torch.Tensor:
    if output_name not in spec.outputs:
        raise KeyError(f"component {spec.name!r} has no output {output_name!r}; valid outputs: {sorted(spec.outputs)}")
    value = get_path(state, spec.outputs[output_name])
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"component output {output_name!r} must be a torch.Tensor, got {type(value)!r}.")
    if value.ndim != 3:
        raise ValueError(f"component output {output_name!r} must have shape [B, L, D], got {tuple(value.shape)}")
    return value.float()


def _sample_with_fixed_initial_noise(
    sampler: LatentEDMSampler,
    condition: torch.Tensor,
    initial_noise: torch.Tensor,
) -> torch.Tensor:
    batch_size = int(condition.shape[0])
    if int(initial_noise.shape[0]) != batch_size:
        raise ValueError(
            f"initial_noise batch size {initial_noise.shape[0]} must match condition batch size {batch_size}."
        )

    sigmas = _edm_sigma_schedule(
        sigma_min=sampler.net.sigma_min,
        sigma_max=sampler.net.sigma_max,
        num_steps=sampler.num_steps,
        rho=sampler.rho,
        device=condition.device,
    )
    latent = initial_noise.to(device=condition.device, dtype=torch.float32) * sigmas[0]

    for step_index in range(sampler.num_steps):
        sigma_cur = sigmas[step_index]
        sigma_next = sigmas[step_index + 1]
        sigma_batch = sigma_cur.expand(batch_size)
        denoised = sampler.net(latent, sigma_batch, condition)
        d_cur = (latent - denoised) / sigma_cur
        latent_next = latent + (sigma_next - sigma_cur) * d_cur

        if sigma_next > 0:
            denoised_next = sampler.net(latent_next, sigma_next.expand(batch_size), condition)
            d_next = (latent_next - denoised_next) / sigma_next
            latent = latent + (sigma_next - sigma_cur) * (0.5 * d_cur + 0.5 * d_next)
        else:
            latent = latent_next

    return latent


def _decode_grid_logits(
    *,
    decoder: torch.nn.Module,
    latent: torch.Tensor,
    grid_points: torch.Tensor,
    chunk_size: int,
    logits_key: str,
) -> torch.Tensor:
    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    logits_chunks: list[torch.Tensor] = []
    for start in range(0, len(grid_points), chunk_size):
        points = grid_points[start : start + chunk_size].unsqueeze(0)
        outputs = decoder(
            {
                "latent": latent,
                "uniform_points": points,
                "near_surface_points": points,
            }
        )
        if not isinstance(outputs, Mapping):
            raise TypeError(f"occupancy decoder must return a mapping, got {type(outputs)!r}.")
        logits = outputs.get(logits_key)
        if not isinstance(logits, torch.Tensor):
            raise KeyError(f"occupancy decoder output {logits_key!r} is missing or not a tensor.")
        logits_chunks.append(logits.detach().reshape(-1).cpu())
    return torch.cat(logits_chunks, dim=0)


def _write_endpoint_exports(
    output_dir: Path,
    batch_a: Mapping[str, Any],
    batch_b: Mapping[str, Any],
    condition_a: torch.Tensor,
    condition_b: torch.Tensor,
) -> None:
    endpoints_dir = output_dir / "endpoints"
    endpoints_dir.mkdir(parents=True, exist_ok=True)
    torch.save(condition_a.detach().cpu(), endpoints_dir / "condition_a.pt")
    torch.save(condition_b.detach().cpu(), endpoints_dir / "condition_b.pt")
    for label, batch in (("a", batch_a), ("b", batch_b)):
        points = batch.get("pts_surface", batch.get("input_partialPC"))
        if isinstance(points, torch.Tensor):
            _write_point_cloud_ply(points.detach().cpu()[0].numpy(), endpoints_dir / f"points_{label}.ply")


def _write_records(output_dir: Path, records: Sequence[InterpolationRecord], args: InterpolationConfig) -> None:
    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(records[0]).keys()) if records else [])
        if records:
            writer.writeheader()
            for record in records:
                writer.writerow(asdict(record))

    manifest = {
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key != "progress"
        },
        "records": [asdict(record) for record in records],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _fixed_initial_noise(
    *,
    sampler: LatentEDMSampler,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randn(
        int(batch_size),
        int(sampler.n_latents),
        int(sampler.channels),
        generator=generator,
        dtype=torch.float32,
    ).to(device)


def _linspace_alphas(steps: int) -> list[float]:
    steps = int(steps)
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}.")
    return [index / float(steps - 1) for index in range(steps)]


def _interpolate_conditions(condition_a: torch.Tensor, condition_b: torch.Tensor, alpha: float) -> torch.Tensor:
    alpha = float(alpha)
    return condition_a * (1.0 - alpha) + condition_b * alpha


def _component_spec(task: ComponentTask, component_name: str) -> ComponentSpec:
    for spec in task.component_specs:
        if spec.name == component_name:
            return spec
    raise KeyError(f"component {component_name!r} not found; valid components: {list(task.component_modules.keys())}")


def _component_module(task: ComponentTask, component_name: str, expected_type: type[Any]) -> Any:
    if component_name not in task.component_modules:
        raise KeyError(f"component {component_name!r} not found; valid components: {list(task.component_modules.keys())}")
    module = task.component_modules[component_name]
    if not isinstance(module, expected_type):
        raise TypeError(f"component {component_name!r} must be {expected_type.__name__}, got {type(module).__name__}.")
    return module


def _plain_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping, got {type(value)!r}.")
    return dict(value)


def _bounds_tuple(value: Any) -> tuple[float, float]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray) and len(value) == 2:
        low = float(value[0])
        high = float(value[1])
        if not low < high:
            raise ValueError(f"bounds must be increasing, got {value!r}.")
        return low, high
    raise TypeError(f"bounds must be a two-item sequence, got {value!r}.")


def _require_component_cfg(components: Mapping[str, Any], name: str) -> dict[str, Any]:
    if name not in components:
        raise KeyError(f"component {name!r} not found; valid components: {sorted(components)}")
    value = components[name]
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"component {name!r} must be a mapping, got {type(value)!r}.")
    return dict(value)


def _resolve_device(value: str | torch.device) -> torch.device:
    if isinstance(value, torch.device):
        return value
    if str(value) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(str(value))


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _write_point_cloud_ply(points: np.ndarray, path: Path) -> None:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"point cloud must have shape [N, 3], got {points.shape}.")
    with path.open("w", encoding="utf-8") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("end_header\n")
        for x, y, z in points:
            file.write(f"{float(x)} {float(y)} {float(z)}\n")


def _sample_key(batch: Mapping[str, Any]) -> str:
    value = batch.get("sample_key")
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray) and value:
        return str(value[0])
    return "sample"


def _tensor_l1(value: torch.Tensor) -> float:
    return float(value.detach().float().abs().mean().cpu())


def _tensor_l2(value: torch.Tensor) -> float:
    return float(torch.sqrt(value.detach().float().pow(2).mean()).cpu())


def _safe_float(value: float) -> str:
    if math.isclose(value, 0.0):
        return "0"
    if math.isclose(value, 1.0):
        return "1"
    return f"{value:.4f}".rstrip("0").rstrip(".").replace(".", "p")


def _safe_filename(value: str) -> str:
    safe = _SAFE_NAME_PATTERN.sub("_", str(value)).strip("._")
    return safe or "value"


if __name__ == "__main__":
    main()
