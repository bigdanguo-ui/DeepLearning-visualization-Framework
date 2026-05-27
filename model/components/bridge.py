from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from model.components.base import ModelComponent
from model.components.interface import ComponentInterface, ComponentStructure, StructureSection, TensorSpec
from model.layers import CrossAttentionBlock


class BridgeMLP(ModelComponent):
    """轻量 latent 桥接组件：source latent -> target latent。"""

    interface = ComponentInterface(
        inputs={
            "source_latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "L", "D"),
                dtype="float32",
                constraints=("D == source_latent_dim",),
                description="源 latent 空间的 token 表示。",
            ),
        },
        outputs={
            "target_latent": TensorSpec(
                role="latent_tokens",
                shape=("B", "T", "C"),
                dtype="float32",
                constraints=("T == target_latent_length", "C == target_latent_dim"),
                description="预测得到的目标 latent 空间 token 表示。",
            ),
        },
    )

    structure = ComponentStructure(
        sections=(
            StructureSection(
                name="source projection",
                role="projection",
                params=("source_latent_dim", "d_model"),
                description="把源 latent token 投影到桥接隐藏维度。",
            ),
            StructureSection(
                name="learnable target queries",
                role="query_tokens",
                params=("target_latent_length",),
                description="目标 latent 空间的可学习初始 query token。",
            ),
            StructureSection(
                name="cross attention bridge",
                role="cross_attention_stack",
                params=("depth", "heads", "d_head", "ff_mult", "drop_path_rate"),
                repeat_from="depth",
                description="query token 对源 latent token 做 cross attention。",
            ),
            StructureSection(
                name="target projection",
                role="projection",
                params=("target_latent_dim",),
                description="把桥接隐藏表示投影为目标 latent 维度。",
            ),
        )
    )

    def __init__(
        self,
        source_latent_dim: int = 16,
        target_latent_length: int = 256,
        target_latent_dim: int = 16,
        d_model: int = 256,
        depth: int = 2,
        heads: int = 4,
        d_head: int = 64,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.source_latent_dim = _positive_int(source_latent_dim, "source_latent_dim")
        self.target_latent_length = _positive_int(target_latent_length, "target_latent_length")
        self.target_latent_dim = _positive_int(target_latent_dim, "target_latent_dim")
        self.d_model = _positive_int(d_model, "d_model")
        self.depth = _positive_int(depth, "depth")
        self.heads = _positive_int(heads, "heads")
        self.d_head = _positive_int(d_head, "d_head")

        self.source_proj = nn.Linear(self.source_latent_dim, self.d_model)
        self.target_queries = nn.Parameter(torch.randn(1, self.target_latent_length, self.d_model) * 0.02)
        self.cross_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=self.d_model,
                    heads=self.heads,
                    d_head=self.d_head,
                    ff_mult=ff_mult,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(self.depth)
            ]
        )
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_proj = nn.Linear(self.d_model, self.target_latent_dim)

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        source_latent = _require_source_latent(state, "source_latent", self.source_latent_dim)
        source_tokens = self.source_proj(source_latent)
        target_tokens = self.target_queries.expand(source_tokens.shape[0], -1, -1)
        for block in self.cross_blocks:
            target_tokens = block(target_tokens, source_tokens)
        return {"target_latent": self.output_proj(self.output_norm(target_tokens))}


def _positive_int(value: int, name: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return result


def _require_source_latent(state: Mapping[str, Any], key: str, source_latent_dim: int) -> torch.Tensor:
    value = state.get(key)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"component input '{key}' must be a torch.Tensor, got {type(value)!r}.")
    if value.ndim != 3:
        raise ValueError(f"component input '{key}' must have shape [B, L, {source_latent_dim}], got {tuple(value.shape)}")
    if value.shape[1] <= 0:
        raise ValueError(f"component input '{key}' must contain at least one source latent token.")
    if value.shape[-1] != source_latent_dim:
        raise ValueError(
            f"component input '{key}' latent dim must be {source_latent_dim}, got {value.shape[-1]}"
        )
    return value.float()
