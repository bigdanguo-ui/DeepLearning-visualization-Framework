from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.layers import Attention, FeedForward


class FourierTimeEmbedding(nn.Module):
    def __init__(self, num_channels: int, max_positions: float = 10000.0, endpoint: bool = False) -> None:
        super().__init__()
        if num_channels % 2 != 0:
            raise ValueError(f"num_channels must be even, got {num_channels}")
        self.num_channels = int(num_channels)
        self.max_positions = float(max_positions)
        self.endpoint = bool(endpoint)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        half_dim = self.num_channels // 2
        freq_idx = torch.arange(half_dim, dtype=torch.float32, device=x.device)
        denom = max(half_dim - (1 if self.endpoint else 0), 1)
        freq_idx = freq_idx / denom
        freqs = (1.0 / self.max_positions) ** freq_idx
        angles = x[:, None] * freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class AdaLayerNorm(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.to_scale_shift = nn.Linear(d_model, d_model * 2)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.to_scale_shift(time_emb).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class EDMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        d_head: int,
        ff_mult: int = 4,
        context_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.self_attn_norm = AdaLayerNorm(d_model)
        self.cross_attn_norm = AdaLayerNorm(d_model)
        self.ff_norm = AdaLayerNorm(d_model)
        self.self_attn = Attention(d_model, heads=heads, d_head=d_head)
        self.cross_attn = Attention(d_model, heads=heads, d_head=d_head)
        self.cross_kv = nn.Identity() if context_dim is None or context_dim == d_model else nn.Linear(context_dim, d_model)
        self.ff = FeedForward(d_model, mult=ff_mult)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor, context: torch.Tensor | None) -> torch.Tensor:
        h = self.self_attn_norm(x, time_emb)
        x = x + self.self_attn(h, h, h)
        if context is not None:
            context = self.cross_kv(context)
            h = self.cross_attn_norm(x, time_emb)
            x = x + self.cross_attn(h, context, context)
        x = x + self.ff(self.ff_norm(x, time_emb))
        return x


class EDMBackbone(nn.Module):
    def __init__(
        self,
        channels: int,
        d_model: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        time_embedding_channels: int,
        time_embedding_max_positions: float,
        time_embedding_endpoint: bool,
        context_dim: int | None,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(channels, d_model, bias=False)
        self.context_proj = nn.Identity() if context_dim is None or context_dim == d_model else nn.Linear(context_dim, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, channels, bias=False)
        nn.init.zeros_(self.output_proj.weight)
        self.time_embedding = FourierTimeEmbedding(
            num_channels=time_embedding_channels,
            max_positions=time_embedding_max_positions,
            endpoint=time_embedding_endpoint,
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_channels, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                EDMBlock(
                    d_model=d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    context_dim=d_model if context_dim is not None else None,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        time_emb = self.time_mlp(self.time_embedding(t)).unsqueeze(1)
        x = self.input_proj(x)
        cond = None if cond is None else self.context_proj(cond)
        for block in self.blocks:
            x = block(x, time_emb, cond)
        x = self.output_norm(x)
        return self.output_proj(x)


class EDMPrecond(nn.Module):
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
    ) -> None:
        super().__init__()
        del drop_path_rate
        self.n_latents = int(n_latents)
        self.channels = int(channels)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_data = float(sigma_data)
        self.use_fp16 = bool(use_fp16)
        self.backbone = EDMBackbone(
            channels=channels,
            d_model=d_model,
            depth=depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            time_embedding_channels=time_embedding_channels,
            time_embedding_max_positions=time_embedding_max_positions,
            time_embedding_endpoint=time_embedding_endpoint,
            context_dim=channels,
        )

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, class_labels: torch.Tensor | None = None) -> torch.Tensor:
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1)
        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1.0 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log().reshape(-1) / 4.0
        model_out = self.backbone(c_in * x, c_noise, class_labels)
        return c_skip * x + c_out * model_out.to(torch.float32)


class EDMLoss:
    def __init__(self, P_mean: float = -1.2, P_std: float = 1.2, sigma_data: float = 1.0) -> None:
        self.P_mean = float(P_mean)
        self.P_std = float(P_std)
        self.sigma_data = float(sigma_data)

    def __call__(self, net: nn.Module, inputs: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        rnd_normal = torch.randn((inputs.shape[0], 1, 1), device=inputs.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma**2 + self.sigma_data**2) / (sigma * self.sigma_data) ** 2
        noise = torch.randn_like(inputs) * sigma
        denoised = net(inputs + noise, sigma, labels)
        return (weight * (denoised - inputs).pow(2)).mean()
