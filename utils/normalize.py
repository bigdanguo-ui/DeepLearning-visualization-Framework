from __future__ import annotations

from typing import Union

import numpy as np
import torch

ArrayLike = Union[np.ndarray, torch.Tensor]

__all__ = [
    "normalize_pc_to_unit_sphere",
    "normalize_pc_to_unit_cube",
    "normalize_pc",
    "denormalize_pc",
]


# =========================
# internal helpers
# =========================


def _is_torch(x) -> bool:
    return torch.is_tensor(x)



def _to_backend_array(x, *, like: ArrayLike | None = None) -> ArrayLike:
    """
    Convert x to the same backend as `like`.
    - torch input -> torch.Tensor on the same device / dtype family
    - otherwise   -> np.ndarray
    """
    if like is not None and _is_torch(like):
        if _is_torch(x):
            out = x.to(device=like.device)
        else:
            out = torch.as_tensor(x, device=like.device)
        return out if out.is_floating_point() else out.to(torch.float32)

    if _is_torch(x):
        out = x
        return out if out.is_floating_point() else out.to(torch.float32)

    out = np.asarray(x)
    return out if np.issubdtype(out.dtype, np.floating) else out.astype(np.float32, copy=False)



def _validate_pc_shape(pc: ArrayLike) -> None:
    if pc.ndim < 2 or pc.shape[-1] != 3:
        raise ValueError("pc must have shape (N, 3) or (..., N, 3)")



def _expand_center_like_pc(center: ArrayLike, pc: ArrayLike) -> ArrayLike:
    # center of shape (..., 3) should align with the batch dims of pc (..., N, 3),
    # so we explicitly insert a singleton point dimension before the last coord dim.
    if center.ndim == 1:
        return center
    if center.ndim == pc.ndim - 1:
        return center[..., None, :]
    return center



def _sub_points(pc: ArrayLike, center: ArrayLike) -> ArrayLike:
    try:
        return pc - _expand_center_like_pc(center, pc)
    except Exception as e:  # noqa: BLE001
        raise ValueError(
            "center must be broadcastable to pc with shape (3,) or (..., 3)"
        ) from e



def _expand_scale_like_pc(scale: ArrayLike, pc: ArrayLike) -> ArrayLike:
    out = scale
    while out.ndim < pc.ndim:
        out = out[..., None]
    return out



def _ensure_scale_valid(scale: ArrayLike, eps: float) -> None:
    if _is_torch(scale):
        if bool(torch.any(scale < eps)):
            raise ValueError(f"scale must be >= {eps}")
    else:
        if np.any(scale < eps):
            raise ValueError(f"scale must be >= {eps}")



def _divide_by_scale(pc: ArrayLike, scale: ArrayLike) -> ArrayLike:
    try:
        return pc / _expand_scale_like_pc(scale, pc)
    except Exception as e:  # noqa: BLE001
        raise ValueError(
            "scale must be a scalar or broadcastable to the batch shape of pc"
        ) from e



def _mul_by_scale(pc: ArrayLike, scale: ArrayLike) -> ArrayLike:
    try:
        return pc * _expand_scale_like_pc(scale, pc)
    except Exception as e:  # noqa: BLE001
        raise ValueError(
            "scale must be a scalar or broadcastable to the batch shape of pc"
        ) from e



def _mean_points(pc: ArrayLike) -> ArrayLike:
    return pc.mean(dim=-2) if _is_torch(pc) else pc.mean(axis=-2)



def _max_point_radius(centered: ArrayLike) -> ArrayLike:
    if _is_torch(centered):
        return torch.linalg.norm(centered, dim=-1).amax(dim=-1)
    return np.linalg.norm(centered, axis=-1).max(axis=-1)



def _bbox_center_and_scale(pc: ArrayLike):
    if _is_torch(pc):
        mins = pc.amin(dim=-2)
        maxs = pc.amax(dim=-2)
        center = (mins + maxs) / 2
        half_extent = (maxs - mins) / 2
        scale = half_extent.amax(dim=-1)
        return center, scale

    mins = pc.min(axis=-2)
    maxs = pc.max(axis=-2)
    center = (mins + maxs) / 2
    half_extent = (maxs - mins) / 2
    scale = half_extent.max(axis=-1)
    return center, scale



def _clamp_min(x: ArrayLike, eps: float) -> ArrayLike:
    if _is_torch(x):
        eps_t = torch.as_tensor(eps, dtype=x.dtype, device=x.device)
        return torch.clamp(x, min=eps_t)
    return np.maximum(x, np.asarray(eps, dtype=x.dtype))


# =========================
# public api
# =========================


def normalize_pc_to_unit_sphere(pc: ArrayLike, eps: float = 1e-8):
    """
    将点云归一化到以 (0, 0, 0) 为圆心、半径 <= 1 的单位球内。

    支持：
    - 单个点云: (N, 3)
    - 批量点云: (..., N, 3)
    - numpy.ndarray / torch.Tensor

    归一化方式：
    1. 用点云质心（mean）作为 center
    2. 用点到 center 的最大欧氏距离作为 scale

    Returns:
        norm_pc: 与输入同 shape 的归一化点云
        center : (3,) 或 (..., 3)
        scale  : 标量 / (...,)
    """
    pc = _to_backend_array(pc)
    _validate_pc_shape(pc)

    center = _mean_points(pc)
    centered = _sub_points(pc, center)
    raw_scale = _max_point_radius(centered)
    scale = _clamp_min(raw_scale, eps)
    norm_pc = _divide_by_scale(centered, scale)

    if not _is_torch(norm_pc):
        norm_pc = norm_pc.astype(pc.dtype, copy=False)
        center = center.astype(pc.dtype, copy=False)
        scale = scale.astype(pc.dtype, copy=False) if isinstance(scale, np.ndarray) else scale

    return norm_pc, center, scale



def normalize_pc_to_unit_cube(pc: ArrayLike, eps: float = 1e-8):
    """
    将点云归一化到以 (0, 0, 0) 为中心、边长为 2 的单位立方体内（即 [-1, 1]^3）。

    支持：
    - 单个点云: (N, 3)
    - 批量点云: (..., N, 3)
    - numpy.ndarray / torch.Tensor

    归一化方式：
    1. 用轴对齐包围盒（AABB）中心作为 center
    2. 用最长边的一半作为 scale

    Returns:
        norm_pc: 与输入同 shape 的归一化点云
        center : (3,) 或 (..., 3)
        scale  : 标量 / (...,)
    """
    pc = _to_backend_array(pc)
    _validate_pc_shape(pc)

    center, raw_scale = _bbox_center_and_scale(pc)
    scale = _clamp_min(raw_scale, eps)
    centered = _sub_points(pc, center)
    norm_pc = _divide_by_scale(centered, scale)

    if not _is_torch(norm_pc):
        norm_pc = norm_pc.astype(pc.dtype, copy=False)
        center = center.astype(pc.dtype, copy=False)
        scale = scale.astype(pc.dtype, copy=False) if isinstance(scale, np.ndarray) else scale

    return norm_pc, center, scale



def normalize_pc(pc: ArrayLike, center: ArrayLike, scale: ArrayLike, eps: float = 1e-8):
    """
    使用给定的 center / scale 对点云做归一化：
        pc_norm = (pc - center) / scale

    支持：
    - 单个点云: (N, 3)
    - 批量点云: (..., N, 3)
    - numpy.ndarray / torch.Tensor

    参数广播规则：
    - center: (3,) 或可广播到 (..., 3)
    - scale : 标量或可广播到批量维 (...)
    """
    pc = _to_backend_array(pc)
    center = _to_backend_array(center, like=pc)
    scale = _to_backend_array(scale, like=pc)

    _validate_pc_shape(pc)
    _ensure_scale_valid(scale, eps)

    centered = _sub_points(pc, center)
    norm_pc = _divide_by_scale(centered, scale)

    if not _is_torch(norm_pc):
        norm_pc = norm_pc.astype(pc.dtype, copy=False)

    return norm_pc



def denormalize_pc(pc: ArrayLike, center: ArrayLike, scale: ArrayLike, eps: float = 1e-8):
    """
    将归一化点云还原到原坐标系：
        pc_denorm = pc * scale + center

    支持：
    - 单个点云: (N, 3)
    - 批量点云: (..., N, 3)
    - numpy.ndarray / torch.Tensor

    参数广播规则：
    - center: (3,) 或可广播到 (..., 3)
    - scale : 标量或可广播到批量维 (...)
    """
    pc = _to_backend_array(pc)
    center = _to_backend_array(center, like=pc)
    scale = _to_backend_array(scale, like=pc)

    _validate_pc_shape(pc)
    _ensure_scale_valid(scale, eps)

    out = _mul_by_scale(pc, scale)
    out = _sub_points(out, -center)

    if not _is_torch(out):
        out = out.astype(pc.dtype, copy=False)

    return out
