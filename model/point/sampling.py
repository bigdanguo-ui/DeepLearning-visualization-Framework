from __future__ import annotations

import torch


def fps(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    b, n, _ = points.shape
    idx = torch.empty(b, num_samples, dtype=torch.long, device=points.device)
    dist = torch.full((b, n), float("inf"), device=points.device)
    farthest = torch.randint(0, n, (b,), device=points.device)
    batch = torch.arange(b, device=points.device)

    for i in range(num_samples):
        idx[:, i] = farthest
        current = points[batch, farthest][:, None]
        dist = torch.minimum(dist, ((points - current) ** 2).sum(dim=-1))
        farthest = dist.max(dim=-1).indices

    return points[batch[:, None], idx]


def sample_points_fps_or_pad(points: torch.Tensor, num_samples: int) -> torch.Tensor:
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"points must have shape [B, N, 3], got {tuple(points.shape)}")
    batch, total, channels = points.shape
    if total == num_samples:
        return points
    if total > num_samples:
        return fps(points, num_samples)
    if total <= 0:
        raise ValueError("point cloud is empty")
    pad = torch.zeros(batch, num_samples - total, channels, dtype=points.dtype, device=points.device)
    return torch.cat([points, pad], dim=1)
