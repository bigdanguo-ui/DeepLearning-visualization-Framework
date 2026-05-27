from __future__ import annotations

import torch
import torch.nn as nn

from model.layers.attention import Attention
from model.layers.drop_path import DropPath
from model.layers.feedforward import FeedForward


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        d_head: int,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)

        self.attn = Attention(d_model, heads=heads, d_head=d_head)
        self.ff = FeedForward(d_model, mult=ff_mult)

        self.attn_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.ff_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        context = self.context_norm(context)
        x = x + self.attn_drop(self.attn(self.query_norm(x), context, context))
        x = x + self.ff_drop(self.ff(self.ff_norm(x)))
        return x


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        d_head: int,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)

        self.attn = Attention(d_model, heads=heads, d_head=d_head)
        self.ff = FeedForward(d_model, mult=ff_mult)

        self.attn_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.ff_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        x = x + self.attn_drop(self.attn(h, h, h))
        x = x + self.ff_drop(self.ff(self.ff_norm(x)))
        return x


class CausalSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        heads: int,
        d_head: int,
        ff_mult: int = 4,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        self.d_head = int(d_head)
        inner_dim = self.heads * self.d_head
        self.scale = self.d_head**-0.5

        self.attn_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)

        self.to_q = nn.Linear(d_model, inner_dim, bias=False)
        self.to_k = nn.Linear(d_model, inner_dim, bias=False)
        self.to_v = nn.Linear(d_model, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, d_model)

        self.ff = FeedForward(d_model, mult=ff_mult)

        self.attn_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()
        self.ff_drop = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)

        q = self.to_q(h)
        k = self.to_k(h)
        v = self.to_v(h)

        b, n, _ = q.shape
        q = q.reshape(b, n, self.heads, self.d_head).transpose(1, 2)
        k = k.reshape(b, n, self.heads, self.d_head).transpose(1, 2)
        v = v.reshape(b, n, self.heads, self.d_head).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(torch.ones((n, n), device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).reshape(b, n, self.heads * self.d_head)
        out = self.to_out(out)

        x = x + self.attn_drop(out)
        x = x + self.ff_drop(self.ff(self.ff_norm(x)))
        return x
