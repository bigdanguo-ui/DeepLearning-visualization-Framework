from __future__ import annotations

import torch
import torch.nn as nn

from model.layers.attention import Attention


class ReadoutHead(nn.Module):
    def __init__(self, d_model: int, output_dim: int = 1) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, heads=1, d_head=d_model)
        self.output_proj = nn.Linear(d_model, output_dim)

    def forward(self, query_tokens: torch.Tensor, shape_feature: torch.Tensor) -> torch.Tensor:
        shape_feature = self.context_norm(shape_feature)
        out = self.attn(self.query_norm(query_tokens), shape_feature, shape_feature)
        return self.output_proj(out)
