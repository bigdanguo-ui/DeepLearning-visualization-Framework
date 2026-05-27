from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int = 4) -> None:
        super().__init__()
        hidden_dim = int(d_model * mult)
        self.proj_in = nn.Linear(d_model, hidden_dim * 2)
        self.proj_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj_in(x).chunk(2, dim=-1)
        return self.proj_out(x * F.gelu(gate))
