from __future__ import annotations

import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, d_model: int, heads: int = 8, d_head: int = 64) -> None:
        super().__init__()
        self.heads = int(heads)
        self.d_head = int(d_head)
        inner_dim = self.heads * self.d_head
        self.scale = self.d_head**-0.5

        self.to_q = nn.Linear(d_model, inner_dim, bias=False)
        self.to_k = nn.Linear(d_model, inner_dim, bias=False)
        self.to_v = nn.Linear(d_model, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = self.to_q(q)
        k = self.to_k(k)
        v = self.to_v(v)

        b, nq, _ = q.shape
        nk = k.shape[1]

        q = q.reshape(b, nq, self.heads, self.d_head).transpose(1, 2)
        k = k.reshape(b, nk, self.heads, self.d_head).transpose(1, 2)
        v = v.reshape(b, nk, self.heads, self.d_head).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).reshape(b, nq, self.heads * self.d_head)
        return self.to_out(out)
