from __future__ import annotations

import math

import torch
import torch.nn as nn


class PointEmbed2D(nn.Module):
    def __init__(self, hidden_dim: int = 48, dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = int(hidden_dim)

        freq = torch.pow(2, torch.arange(self.embedding_dim // 4, dtype=torch.float32)) * math.pi
        basis = torch.stack(
            [
                torch.cat([freq, torch.zeros_like(freq)]),
                torch.cat([torch.zeros_like(freq), freq]),
            ]
        )
        self.register_buffer("basis", basis, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(self.embedding_dim + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        proj = torch.einsum("bnd,de->bne", points, self.basis)
        emb = torch.cat([proj.sin(), proj.cos(), points], dim=-1)
        return self.mlp(emb)


class PointEmbed3D(nn.Module):
    def __init__(self, hidden_dim: int = 48, dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = int(hidden_dim)
        freq = torch.pow(2, torch.arange(self.embedding_dim // 6, dtype=torch.float32)) * math.pi
        basis = torch.stack(
            [
                torch.cat([freq, torch.zeros_like(freq), torch.zeros_like(freq)]),
                torch.cat([torch.zeros_like(freq), freq, torch.zeros_like(freq)]),
                torch.cat([torch.zeros_like(freq), torch.zeros_like(freq), freq]),
            ]
        )
        self.register_buffer("basis", basis, persistent=False)
        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        proj = torch.einsum("bnd,de->bne", points, self.basis)
        emb = torch.cat([proj.sin(), proj.cos(), points], dim=-1)
        return self.mlp(emb)
