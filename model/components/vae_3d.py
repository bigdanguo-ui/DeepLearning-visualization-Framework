from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from model.components.base import ModelComponent
from model.components.interface import ComponentInterface, TensorSpec
from model.layers import CrossAttentionBlock, ReadoutHead, SelfAttentionBlock
from model.point import PointEmbed3D, fps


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


class KLPosterior3D(nn.Module):
    def __init__(self, d_model: int, latent_dim: int) -> None:
        super().__init__()
        self.to_mean = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)

    def encode(self, feature: torch.Tensor) -> dict[str, torch.Tensor]:
        mean = self.to_mean(feature)
        logvar = self.to_logvar(feature)
        posterior = DiagonalGaussianDistribution(mean, logvar)
        return {
            "latent": posterior.sample(),
            "mean": mean,
            "logvar": logvar,
            "kl": posterior.kl(),
        }


class KLBottleneck3D(KLPosterior3D):
    def __init__(self, d_model: int, latent_dim: int) -> None:
        super().__init__(d_model=d_model, latent_dim=latent_dim)
        self.proj = nn.Linear(latent_dim, d_model)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.proj(latent)


class LatentShapeFeatureBuilder3D(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        d_model: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.d_model = int(d_model)
        self.proj = nn.Linear(self.latent_dim, self.d_model)
        self.processors = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=self.d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        shape_feature = self.proj(latent)
        for block in self.processors:
            shape_feature = block(shape_feature)
        return shape_feature


class SurfaceVAEEncoder3D(ModelComponent):
    """3D VAE 编码部件：surface points -> latent。"""

    interface = ComponentInterface(
        inputs={
            "points": TensorSpec(role="point_cloud", shape=("B", "N", 3), dtype="float32"),
        },
        outputs={
            "latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
            "mean": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
            "logvar": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
            "kl": TensorSpec(role="kl_loss", shape=("B",), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        latent_length: int,
        latent_dim: int,
        point_embed_hidden_dim: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.latent_length = int(latent_length)
        if self.latent_length <= 0:
            raise ValueError(f"latent_length must be positive, got {latent_length}")
        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=d_model)
        self.pc_feature_extractor = CrossAttentionBlock(
            d_model=d_model,
            heads=1,
            d_head=d_model,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.kl_bottleneck = KLPosterior3D(d_model=d_model, latent_dim=latent_dim)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        points = _require_tensor(state, "points")
        encoded = self.encode(points)
        return {
            "latent": encoded["latent"],
            "mean": encoded["mean"],
            "logvar": encoded["logvar"],
            "kl": encoded["kl"],
        }

    def encode(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.latent_length > points.shape[1]:
            raise ValueError(f"latent_length ({self.latent_length}) cannot exceed point count ({points.shape[1]})")
        latent_tokens = self.point_embed(fps(points, self.latent_length))
        surface_tokens = self.point_embed(points)
        pc_feature = self.pc_feature_extractor(latent_tokens, surface_tokens)
        return self.kl_bottleneck.encode(pc_feature)


class SurfacePointVAEDecoder3D(ModelComponent):
    """3D VAE surface point 解码部件：latent -> shape_feature -> surface_points。"""

    interface = ComponentInterface(
        inputs={
            "latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
        },
        outputs={
            "surface_points": TensorSpec(role="point_cloud", shape=("B", "Q", 3), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        latent_length: int,
        latent_dim: int,
        shape_feature_depth: int,
        num_points: int,
        depth: int,
        heads: int,
        d_head: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_length = int(latent_length)
        self.latent_dim = int(latent_dim)
        self.num_points = int(num_points)
        if self.latent_length <= 0:
            raise ValueError(f"latent_length must be positive, got {latent_length}")
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")
        if self.num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}")

        self.shape_feature_builder = LatentShapeFeatureBuilder3D(
            latent_dim=self.latent_dim,
            d_model=self.d_model,
            depth=shape_feature_depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.surface_queries = nn.Parameter(torch.randn(1, self.num_points, self.d_model) * 0.02)
        self.cross_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=self.d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_proj = nn.Linear(self.d_model, 3)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        latent = _require_latent_tensor(state, "latent", self.latent_length, self.latent_dim)
        shape_feature = self.build_shape_feature(latent)
        batch_size = shape_feature.shape[0]
        queries = self.surface_queries.expand(batch_size, -1, -1)
        for block in self.cross_blocks:
            queries = block(queries, shape_feature)
        return {"surface_points": self.output_proj(self.output_norm(queries))}

    def build_shape_feature(self, latent: torch.Tensor) -> torch.Tensor:
        return self.shape_feature_builder(latent)


class SurfaceVAEDecoder3D(ModelComponent):
    """3D VAE occupancy 解码部件：latent -> shape_feature + query points -> logits。"""

    interface = ComponentInterface(
        inputs={
            "latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
            "uniform_points": TensorSpec(role="query_points", shape=("B", "Q", 3), dtype="float32"),
            "near_surface_points": TensorSpec(role="query_points", shape=("B", "Q", 3), dtype="float32"),
        },
        outputs={
            "uniform_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
            "near_surface_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
            "logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        latent_length: int,
        latent_dim: int,
        shape_feature_depth: int,
        heads: int,
        d_head: int,
        point_embed_hidden_dim: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.latent_length = int(latent_length)
        self.latent_dim = int(latent_dim)
        if self.latent_length <= 0:
            raise ValueError(f"latent_length must be positive, got {latent_length}")
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        self.shape_feature_builder = LatentShapeFeatureBuilder3D(
            latent_dim=self.latent_dim,
            d_model=d_model,
            depth=shape_feature_depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=d_model)
        self.field_predictor = ReadoutHead(d_model=d_model, output_dim=1)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        latent = _require_latent_tensor(state, "latent", self.latent_length, self.latent_dim)
        uniform_points = _require_point_tensor(state, "uniform_points")
        near_surface_points = _require_point_tensor(state, "near_surface_points")
        shape_feature = self.build_shape_feature(latent)
        uniform_logits = self.query(shape_feature, uniform_points)
        near_surface_logits = self.query(shape_feature, near_surface_points)
        return {
            "uniform_logits": uniform_logits,
            "near_surface_logits": near_surface_logits,
            "logits": torch.cat([uniform_logits, near_surface_logits], dim=1),
        }

    def build_shape_feature(self, latent: torch.Tensor) -> torch.Tensor:
        return self.shape_feature_builder(latent)

    def query(self, shape_feature: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        logits = self.field_predictor(self.point_embed(points), shape_feature)
        return logits.squeeze(-1)


class OccFeatureVAEEncoder3D(ModelComponent):
    """3D VAE occupancy 编码部件：query_points + occ -> occ_feature。"""

    interface = ComponentInterface(
        inputs={
            "query_points": TensorSpec(role="query_points", shape=("B", "N", 3), dtype="float32"),
            "occ": TensorSpec(role="occupancy_values", shape=("B", "N"), dtype="float32"),
        },
        outputs={
            "latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "mean": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "logvar": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
            "kl": TensorSpec(role="kl_loss", shape=("B",), dtype="float32"),
            "occ_feature": TensorSpec(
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
        latent_dim: int,
        depth: int,
        heads: int,
        d_head: int,
        point_embed_hidden_dim: int,
        ff_mult: int,
        drop_path_rate: float,
        latent_key: str = "latent",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_length = int(latent_length)
        self.latent_key = str(latent_key)
        if self.latent_length <= 0:
            raise ValueError(f"latent_length must be positive, got {latent_length}")

        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=self.d_model)
        self.occ_embed = nn.Linear(1, self.d_model)
        self.feature_queries = nn.Parameter(torch.randn(1, self.latent_length, self.d_model) * 0.02)
        self.feature_extractor = CrossAttentionBlock(
            d_model=self.d_model,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.feature_processors = nn.ModuleList(
            [
                SelfAttentionBlock(
                    d_model=self.d_model,
                    heads=heads,
                    d_head=d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(depth)
            ]
        )
        self.kl_bottleneck = KLBottleneck3D(d_model=self.d_model, latent_dim=latent_dim)
        self.output_norm = nn.LayerNorm(self.d_model)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        query_points = _require_point_tensor(state, "query_points")
        occ = _require_occ_tensor(state, "occ", query_points)

        encoded = self.encode(query_points, occ)
        selected_latent = encoded.get(self.latent_key)
        if selected_latent is None:
            raise KeyError(f"latent_key {self.latent_key!r} is not available.")
        occ_feature = self.build_occ_feature(selected_latent)
        return {
            "latent": encoded["latent"],
            "mean": encoded["mean"],
            "logvar": encoded["logvar"],
            "kl": encoded["kl"],
            "occ_feature": occ_feature,
        }

    def encode(self, query_points: torch.Tensor, occ: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.point_embed(query_points) + self.occ_embed(occ)
        feature = self.feature_queries.expand(query_points.shape[0], -1, -1)
        feature = self.feature_extractor(feature, tokens)
        for block in self.feature_processors:
            feature = block(feature)
        return self.kl_bottleneck.encode(feature)

    def build_occ_feature(self, latent: torch.Tensor) -> torch.Tensor:
        occ_feature = self.kl_bottleneck.decode(latent)
        for block in self.feature_processors:
            occ_feature = block(occ_feature)
        return self.output_norm(occ_feature)


class OccFeatureVAEDecoder3D(ModelComponent):
    """3D VAE occupancy 解码部件：occ_feature + query_points -> occ。"""

    interface = ComponentInterface(
        inputs={
            "occ_feature": TensorSpec(role="decoder_feature", shape=("B", "L", "C"), dtype="float32"),
            "query_points": TensorSpec(role="query_points", shape=("B", "Q", 3), dtype="float32"),
        },
        outputs={
            "occ_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
            "occ": TensorSpec(role="occupancy_values", shape=("B", "Q"), dtype="float32"),
        },
    )

    def __init__(self, d_model: int, point_embed_hidden_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=self.d_model)
        self.readout = ReadoutHead(d_model=self.d_model, output_dim=1)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        occ_feature = _require_tensor(state, "occ_feature")
        if occ_feature.ndim != 3:
            raise ValueError(f"occ_feature must have shape [B, N, C], got {tuple(occ_feature.shape)}")
        if occ_feature.shape[-1] != self.d_model:
            raise ValueError(f"occ_feature channel dim must be {self.d_model}, got {occ_feature.shape[-1]}")

        query_points = _require_point_tensor(state, "query_points")
        if query_points.shape[0] != occ_feature.shape[0]:
            raise ValueError(
                f"query_points batch dim ({query_points.shape[0]}) must match occ_feature ({occ_feature.shape[0]})"
            )

        logits = self.readout(self.point_embed(query_points), occ_feature).squeeze(-1)
        return {
            "occ_logits": logits,
            "occ": torch.sigmoid(logits),
        }


class OccupancyVAEDecoder3D(ModelComponent):
    """3D VAE occupancy 解码部件：latent -> shape_feature -> query logits。"""

    interface = ComponentInterface(
        inputs={
            "latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("L == latent_length", "D == latent_dim"),
            ),
            "uniform_points": TensorSpec(role="query_points", shape=("B", "Q", 3), dtype="float32"),
            "near_surface_points": TensorSpec(role="query_points", shape=("B", "Q", 3), dtype="float32"),
        },
        outputs={
            "uniform_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
            "near_surface_logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
            "logits": TensorSpec(role="occupancy_logits", shape=("B", "Q"), dtype="float32"),
        },
    )

    def __init__(
        self,
        d_model: int,
        latent_length: int,
        latent_dim: int,
        shape_feature_depth: int,
        heads: int,
        d_head: int,
        point_embed_hidden_dim: int,
        ff_mult: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.latent_length = int(latent_length)
        self.latent_dim = int(latent_dim)
        if self.latent_length <= 0:
            raise ValueError(f"latent_length must be positive, got {latent_length}")
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        self.shape_feature_builder = LatentShapeFeatureBuilder3D(
            latent_dim=self.latent_dim,
            d_model=d_model,
            depth=shape_feature_depth,
            heads=heads,
            d_head=d_head,
            ff_mult=ff_mult,
            drop_path_rate=drop_path_rate,
        )
        self.point_embed = PointEmbed3D(hidden_dim=point_embed_hidden_dim, dim=d_model)
        self.field_predictor = ReadoutHead(d_model=d_model, output_dim=1)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        latent = _require_latent_tensor(state, "latent", self.latent_length, self.latent_dim)
        uniform_points = _require_point_tensor(state, "uniform_points")
        near_surface_points = _require_point_tensor(state, "near_surface_points")
        shape_feature = self.build_shape_feature(latent)
        uniform_logits = self.query(shape_feature, uniform_points)
        near_surface_logits = self.query(shape_feature, near_surface_points)
        return {
            "uniform_logits": uniform_logits,
            "near_surface_logits": near_surface_logits,
            "logits": torch.cat([uniform_logits, near_surface_logits], dim=1),
        }

    def build_shape_feature(self, latent: torch.Tensor) -> torch.Tensor:
        return self.shape_feature_builder(latent)

    def query(self, shape_feature: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        logits = self.field_predictor(self.point_embed(points), shape_feature)
        return logits.squeeze(-1)


def _require_tensor(state: Mapping[str, Any], key: str) -> torch.Tensor:
    value = state.get(key)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"component input '{key}' must be a torch.Tensor, got {type(value)!r}.")
    return value


def _require_point_tensor(state: Mapping[str, Any], key: str) -> torch.Tensor:
    value = _require_tensor(state, key)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"component input '{key}' must have shape [B, N, 3], got {tuple(value.shape)}")
    return value


def _require_latent_tensor(
    state: Mapping[str, Any],
    key: str,
    latent_length: int,
    latent_dim: int,
) -> torch.Tensor:
    value = _require_tensor(state, key)
    expected_shape = (latent_length, latent_dim)
    if value.ndim != 3:
        raise ValueError(
            f"component input '{key}' must have shape [B, {latent_length}, {latent_dim}], "
            f"got {tuple(value.shape)}"
        )
    if tuple(value.shape[1:]) != expected_shape:
        raise ValueError(
            f"component input '{key}' latent shape must be [{latent_length}, {latent_dim}], "
            f"got {tuple(value.shape[1:])}"
        )
    return value


def _require_occ_tensor(state: Mapping[str, Any], key: str, query_points: torch.Tensor) -> torch.Tensor:
    value = _require_tensor(state, key).float()
    if value.ndim == 2:
        value = value.unsqueeze(-1)
    if value.ndim != 3 or value.shape[-1] != 1:
        raise ValueError(f"component input '{key}' must have shape [B, N] or [B, N, 1], got {tuple(value.shape)}")
    if value.shape[:2] != query_points.shape[:2]:
        raise ValueError(
            f"component input '{key}' shape {tuple(value.shape[:2])} must match query_points {tuple(query_points.shape[:2])}"
        )
    return value
