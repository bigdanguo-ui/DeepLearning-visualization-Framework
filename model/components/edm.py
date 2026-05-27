from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from model.components.base import ModelComponent
from model.components.interface import ComponentInterface, TensorSpec
from model.diffusion import EDMLoss, EDMPrecond
from model.layers import CrossAttentionBlock, SelfAttentionBlock
from model.point import PointEmbed3D, fps, sample_points_fps_or_pad


class PartialPointConditionEncoder(ModelComponent):
    """EDM 条件编码部件：partial point cloud -> condition latent。"""

    interface = ComponentInterface(
        inputs={
            "points": TensorSpec(role="point_cloud", shape=("B", "N", 3), dtype="float32"),
        },
        outputs={
            "condition": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
    )

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 512,
        latent_dim: int = 16,
        num_latent_tokens: int = 256,
        point_embed_hidden_dim: int = 48,
        depth: int = 0,
        num_heads: int = 8,
        d_head: int = 64,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
        latent_key: str = "mean",
    ) -> None:
        super().__init__()
        if input_dim != 3:
            raise ValueError(f"PartialPointConditionEncoder expects input_dim=3, got {input_dim}")
        self.num_latent_tokens = int(num_latent_tokens)
        self.latent_key = str(latent_key)
        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=hidden_dim)
        self.pc_feature_extractor = CrossAttentionBlock(
            d_model=hidden_dim,
            heads=1,
            d_head=hidden_dim,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.pre_kl_processor = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=hidden_dim,
                    heads=num_heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(depth)
            ]
        )
        self.to_mean = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = None if self.latent_key == "mean" else nn.Linear(hidden_dim, latent_dim)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        points = _require_tensor(state, "points")
        points = sample_points_fps_or_pad(points, self.num_latent_tokens)
        latent_tokens = self.point_embed(fps(points, self.num_latent_tokens))
        point_tokens = self.point_embed(points)
        feature = self.pc_feature_extractor(latent_tokens, point_tokens)
        for block in self.pre_kl_processor:
            feature = block(feature)
        mean = self.to_mean(feature)
        if self.latent_key == "mean":
            return {"condition": mean}
        if self.to_logvar is None:
            raise RuntimeError("to_logvar is not initialized.")
        logvar = self.to_logvar(feature).clamp(-30.0, 20.0)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        if self.latent_key == "latent":
            return {"condition": latent}
        raise KeyError(f"unsupported latent_key: {self.latent_key!r}")


class LatentEDMDecoder(ModelComponent):
    """EDM latent 扩散部件：target latent + condition -> diffusion loss。"""

    interface = ComponentInterface(
        inputs={
            "target_latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "condition": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
        outputs={
            "diffusion_loss": TensorSpec(role="scalar_loss", shape=(), dtype="float32"),
            "pred_latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
    )

    def __init__(
        self,
        n_latents: int,
        channels: int,
        d_model: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        drop_path_rate: float,
        time_embedding_channels: int = 256,
        time_embedding_max_positions: float = 10000.0,
        time_embedding_endpoint: bool = False,
        sigma_min: float = 0.0,
        sigma_max: float = 80.0,
        sigma_data: float = 1.0,
        use_fp16: bool = False,
        P_mean: float = -1.2,
        P_std: float = 1.2,
    ) -> None:
        super().__init__()
        self.net = EDMPrecond(
            n_latents=n_latents,
            channels=channels,
            d_model=d_model,
            depth=depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
            time_embedding_channels=time_embedding_channels,
            time_embedding_max_positions=time_embedding_max_positions,
            time_embedding_endpoint=time_embedding_endpoint,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            use_fp16=use_fp16,
        )
        self.loss = EDMLoss(P_mean=P_mean, P_std=P_std, sigma_data=sigma_data)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        target_latent = _require_tensor(state, "target_latent")
        condition = _require_tensor(state, "condition")
        diffusion_loss = self.loss(self.net, target_latent, condition)
        return {
            "diffusion_loss": diffusion_loss,
            "pred_latent": target_latent.detach(),
        }


class LatentEDMSampler(ModelComponent):
    """EDM latent 推理采样部件：condition -> generated latent。"""

    interface = ComponentInterface(
        inputs={
            "condition": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
        outputs={
            "pred_latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
    )

    def __init__(
        self,
        n_latents: int,
        channels: int,
        d_model: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        drop_path_rate: float,
        time_embedding_channels: int = 256,
        time_embedding_max_positions: float = 10000.0,
        time_embedding_endpoint: bool = False,
        sigma_min: float = 0.0,
        sigma_max: float = 80.0,
        sigma_data: float = 1.0,
        use_fp16: bool = False,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        num_steps: int = 18,
        rho: float = 7.0,
    ) -> None:
        super().__init__()
        del P_mean, P_std
        self.n_latents = int(n_latents)
        self.channels = int(channels)
        self.num_steps = int(num_steps)
        self.rho = float(rho)
        self.net = EDMPrecond(
            n_latents=n_latents,
            channels=channels,
            d_model=d_model,
            depth=depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
            time_embedding_channels=time_embedding_channels,
            time_embedding_max_positions=time_embedding_max_positions,
            time_embedding_endpoint=time_embedding_endpoint,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
            use_fp16=use_fp16,
        )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        condition = _require_tensor(state, "condition")
        batch_size = int(condition.shape[0])
        sigmas = _edm_sigma_schedule(
            sigma_min=self.net.sigma_min,
            sigma_max=self.net.sigma_max,
            num_steps=self.num_steps,
            rho=self.rho,
            device=condition.device,
        )
        latent = torch.randn(
            batch_size,
            self.n_latents,
            self.channels,
            device=condition.device,
            dtype=torch.float32,
        ) * sigmas[0]

        for step_index in range(self.num_steps):
            sigma_cur = sigmas[step_index]
            sigma_next = sigmas[step_index + 1]
            sigma_batch = sigma_cur.expand(batch_size)
            denoised = self.net(latent, sigma_batch, condition)
            d_cur = (latent - denoised) / sigma_cur
            latent_next = latent + (sigma_next - sigma_cur) * d_cur

            if sigma_next > 0:
                denoised_next = self.net(latent_next, sigma_next.expand(batch_size), condition)
                d_next = (latent_next - denoised_next) / sigma_next
                latent = latent + (sigma_next - sigma_cur) * (0.5 * d_cur + 0.5 * d_next)
            else:
                latent = latent_next

        return {"pred_latent": latent}


def _edm_sigma_schedule(
    *,
    sigma_min: float,
    sigma_max: float,
    num_steps: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if sigma_max <= 0:
        raise ValueError(f"sigma_max must be > 0, got {sigma_max}")
    if rho <= 0:
        raise ValueError(f"rho must be > 0, got {rho}")

    sigma_min = max(float(sigma_min), 1.0e-4)
    sigma_max = float(sigma_max)
    ramp = torch.linspace(0.0, 1.0, num_steps, device=device)
    min_inv_rho = sigma_min ** (1.0 / rho)
    max_inv_rho = sigma_max ** (1.0 / rho)
    sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho
    return torch.cat([sigmas, sigmas.new_zeros(1)])


def _require_tensor(state: Mapping[str, Any], key: str) -> torch.Tensor:
    value = state.get(key)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"component input '{key}' must be a torch.Tensor, got {type(value)!r}.")
    return value
