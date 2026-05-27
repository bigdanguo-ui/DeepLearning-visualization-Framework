from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from model.components.base import ModelComponent
from model.components.interface import ComponentInterface, TensorSpec
from model.layers import CausalSelfAttentionBlock, CrossAttentionBlock, ReadoutHead, SelfAttentionBlock
from model.point import PointEmbed2D, fps


class DiagonalGaussianDistribution:
    def __init__(self, mean: torch.Tensor, logvar: torch.Tensor) -> None:
        self.mean = mean
        self.logvar = logvar.clamp(-30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

    def sample(self) -> torch.Tensor:
        return self.mean + self.std * torch.randn_like(self.std)

    def kl(self) -> torch.Tensor:
        return 0.5 * torch.mean(self.mean.pow(2) + self.var - 1.0 - self.logvar, dim=(1, 2))


class KLBottleneck2D(nn.Module):
    def __init__(self, d_model: int, latent_num: int) -> None:
        super().__init__()
        self.to_mean = nn.Linear(d_model, latent_num)
        self.to_logvar = nn.Linear(d_model, latent_num)
        self.to_feature = nn.Linear(latent_num, d_model)

    def encode(self, feature: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = self.to_mean(feature)
        logvar = self.to_logvar(feature)
        posterior = DiagonalGaussianDistribution(mean, logvar)
        latent = posterior.sample()
        return {
            "latent": latent,
            "mean": mean,
            "logvar": logvar,
            "kl": posterior.kl(),
        }

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.to_feature(latent)

class PointSetEncoder2D(nn.Module):
    def __init__(
        self,
        d_model: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class FieldDecoder2D(nn.Module):
    def __init__(self, d_model: int, query_embed: nn.Module) -> None:
        super().__init__()
        self.query_embed = query_embed
        self.readout = ReadoutHead(d_model=d_model, output_dim=3)

    def forward(self, shape_feature: torch.Tensor, query_points: torch.Tensor) -> dict[str, torch.Tensor]:
        query_tokens = self.query_embed(query_points)
        out = self.readout(query_tokens, shape_feature)
        return {
            "sdf": out[..., 0],
            "udf": out[..., 1],
            "occ_logits": out[..., 2],
        }


class TopologyDecoder2D(nn.Module):
    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        max_seq_len: int,
        heads: int = 8,
        d_head: int = 32,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)

        self.token_embed = nn.Embedding(self.vocab_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.max_seq_len, d_model) * 0.02)
        self.self_blocks = nn.ModuleList(
            [
                CausalSelfAttentionBlock(
                    d_model=d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(2)
            ]
        )
        self.cross_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(2)
            ]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.vocab_size),
        )

    def forward(self, shape_feature: torch.Tensor, token_inputs: torch.Tensor) -> torch.Tensor:
        b, length = token_inputs.shape
        if length > self.max_seq_len:
            raise ValueError(f"token length {length} exceeds max_seq_len={self.max_seq_len}")
        x = self.token_embed(token_inputs) + self.pos_embed[:, :length, :]
        for self_block, cross_block in zip(self.self_blocks, self.cross_blocks):
            x = self_block(x)
            x = cross_block(x, shape_feature)
        return self.out_proj(x)


class PointSetVAEEncoder2D(ModelComponent):
    """2D VAE 编码部件：多路点集输入 -> latent 与 shape_feature。"""

    interface = ComponentInterface(
        inputs={
            "edge_points": TensorSpec(role="point_cloud_2d", shape=("B", "N", 2), dtype="float32"),
            "shape_points": TensorSpec(role="point_cloud_2d", shape=("B", "N", 2), dtype="float32"),
            "gvd_points": TensorSpec(role="point_cloud_2d", shape=("B", "N", 2), dtype="float32"),
        },
        outputs={
            "latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "mean": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "logvar": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "kl": TensorSpec(role="kl_loss", shape=("B",), dtype="float32"),
            "shape_feature": TensorSpec(
                role="decoder_feature",
                shape=("B", "L", "C"),
                dtype="float32",
                constraints=("C == d_model",),
            ),
        },
    )

    def __init__(
        self,
        d_model: int,
        latent_length: int,
        latent_num: int,
        encoder_depth: int,
        fusion_depth: int,
        heads: int,
        d_head: int,
        point_embed_hidden_dim: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.latent_length = int(latent_length)

        self.point_embed = PointEmbed2D(hidden_dim=point_embed_hidden_dim, dim=d_model)
        self.shared_encoder = PointSetEncoder2D(
            d_model=d_model,
            depth=encoder_depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.shared_cross = CrossAttentionBlock(
            d_model=d_model,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.fuse_proj = nn.Linear(d_model * 3, d_model)
        self.fusion_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(fusion_depth)
            ]
        )
        self.kl_bottleneck = KLBottleneck2D(d_model=d_model, latent_num=latent_num)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        edge_points = _require_tensor(state, "edge_points")
        shape_points = _require_tensor(state, "shape_points")
        gvd_points = _require_tensor(state, "gvd_points")

        edge_tokens = self.point_embed(edge_points)
        shape_tokens = self.point_embed(shape_points)
        gvd_tokens = self.point_embed(gvd_points)

        edge_feature = self.shared_encoder(edge_tokens)
        shape_feature = self.shared_encoder(shape_tokens)
        gvd_feature = self.shared_encoder(gvd_tokens)

        latent_query_points = fps(shape_points, self.latent_length)
        latent_query_tokens = self.point_embed(latent_query_points)

        edge_query = self.shared_cross(latent_query_tokens, edge_feature)
        shape_query = self.shared_cross(latent_query_tokens, shape_feature)
        gvd_query = self.shared_cross(latent_query_tokens, gvd_feature)

        fused = self.fuse_proj(torch.cat([edge_query, shape_query, gvd_query], dim=-1))
        for block in self.fusion_blocks:
            fused = block(fused)

        encoded = self.kl_bottleneck.encode(fused)
        decoded_feature = self.kl_bottleneck.decode(encoded["latent"])
        for block in self.fusion_blocks:
            decoded_feature = block(decoded_feature)

        return {
            "latent": encoded["latent"],
            "mean": encoded["mean"],
            "logvar": encoded["logvar"],
            "kl": encoded["kl"],
            "shape_feature": decoded_feature,
        }


class FieldVAEDecoder2D(ModelComponent):
    """2D VAE 场解码部件：shape_feature + query_points -> SDF/UDF/OCC。"""

    interface = ComponentInterface(
        inputs={
            "shape_feature": TensorSpec(role="decoder_feature", shape=("B", "L", "C"), dtype="float32"),
            "query_points": TensorSpec(role="query_points_2d", shape=("B", "Q", 2), dtype="float32"),
        },
        outputs={
            "sdf": TensorSpec(role="sdf_values", shape=("B", "Q"), dtype="float32"),
            "udf": TensorSpec(role="udf_values", shape=("B", "Q"), dtype="float32"),
            "occ_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        point_embed_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.query_embed = PointEmbed2D(hidden_dim=point_embed_hidden_dim, dim=d_model)
        self.field_decoder = FieldDecoder2D(d_model=d_model, query_embed=self.query_embed)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        shape_feature = _require_tensor(state, "shape_feature")
        query_points = _require_tensor(state, "query_points")
        return self.field_decoder(shape_feature=shape_feature, query_points=query_points)


class TopologyVAEDecoder2D(ModelComponent):
    """2D VAE 拓扑解码部件：shape_feature + token_inputs -> token logits。"""

    interface = ComponentInterface(
        inputs={
            "shape_feature": TensorSpec(role="decoder_feature", shape=("B", "L", "C"), dtype="float32"),
            "token_inputs": TensorSpec(role="token_ids", shape=("B", "T"), dtype="int64"),
        },
        outputs={
            "logits": TensorSpec(role="token_logits", shape=("B", "T", "V"), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        max_seq_len: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.topology_decoder = TopologyDecoder2D(
            d_model=d_model,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        shape_feature = _require_tensor(state, "shape_feature")
        token_inputs = _require_tensor(state, "token_inputs").long()
        if token_inputs.shape[1] < 2:
            raise ValueError("token_inputs must contain at least two tokens for autoregressive training.")
        logits = self.topology_decoder(shape_feature=shape_feature, token_inputs=token_inputs[:, :-1])
        return {"logits": logits}


def _require_tensor(state: Mapping[str, Any], key: str) -> torch.Tensor:
    value = state.get(key)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"component input '{key}' must be a torch.Tensor, got {type(value)!r}.")
    return value
