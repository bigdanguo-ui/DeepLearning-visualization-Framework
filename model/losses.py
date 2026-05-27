from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.components.interface import LossInterface, TensorSpec
from model.state import get_path


class VAE2DFieldLoss(nn.Module):
    """VAE2D field 训练损失：SDF/UDF/OCC + KL。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        return LossInterface(
            inputs={
                str(cfg.get("pred_sdf_path", "pred.sdf")): TensorSpec("sdf_values", ("B", "Q"), "float32"),
                str(cfg.get("pred_udf_path", "pred.udf")): TensorSpec("udf_values", ("B", "Q"), "float32"),
                str(cfg.get("pred_occ_path", "pred.occ_logits")): TensorSpec(
                    "occupancy_logits", ("B", "Q"), "float32"
                ),
                str(cfg.get("kl_path", "vae.kl")): TensorSpec("kl_loss", ("B",), "float32"),
                str(cfg.get("target_sdf_path", "batch.sdf")): TensorSpec("sdf_values", ("B", "Q"), "float32"),
                str(cfg.get("target_udf_path", "batch.udf")): TensorSpec("udf_values", ("B", "Q"), "float32"),
                str(cfg.get("target_occ_path", "batch.occ")): TensorSpec(
                    "occupancy_values", ("B", "Q"), "float32"
                ),
            }
        )

    def __init__(
        self,
        sdf: float = 1.0,
        udf: float = 1.0,
        occ: float = 1.0,
        kl: float = 1.0e-4,
        pred_sdf_path: str = "pred.sdf",
        pred_udf_path: str = "pred.udf",
        pred_occ_path: str = "pred.occ_logits",
        kl_path: str = "vae.kl",
        target_sdf_path: str = "batch.sdf",
        target_udf_path: str = "batch.udf",
        target_occ_path: str = "batch.occ",
    ) -> None:
        super().__init__()
        self.sdf_weight = float(sdf)
        self.udf_weight = float(udf)
        self.occ_weight = float(occ)
        self.kl_weight = float(kl)
        self.pred_sdf_path = pred_sdf_path
        self.pred_udf_path = pred_udf_path
        self.pred_occ_path = pred_occ_path
        self.kl_path = kl_path
        self.target_sdf_path = target_sdf_path
        self.target_udf_path = target_udf_path
        self.target_occ_path = target_occ_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        pred_sdf = _require_tensor(state, self.pred_sdf_path)
        pred_udf = _require_tensor(state, self.pred_udf_path)
        pred_occ = _require_tensor(state, self.pred_occ_path)
        kl_value = _require_tensor(state, self.kl_path)

        target_sdf = _require_tensor(state, self.target_sdf_path).float()
        target_udf = _require_tensor(state, self.target_udf_path).float()
        target_occ = _require_tensor(state, self.target_occ_path).float()

        loss_sdf = F.l1_loss(pred_sdf, target_sdf)
        loss_udf = F.l1_loss(pred_udf, target_udf)
        loss_occ = F.binary_cross_entropy_with_logits(pred_occ, target_occ)
        loss_kl = kl_value.mean()

        loss = (
            self.sdf_weight * loss_sdf
            + self.udf_weight * loss_udf
            + self.occ_weight * loss_occ
            + self.kl_weight * loss_kl
        )

        with torch.no_grad():
            occ_pred = (pred_occ >= 0).float()
            occ_gt = (target_occ > 0.5).float()
            inter = (occ_pred * occ_gt).sum(dim=1)
            union = ((occ_pred + occ_gt) > 0).float().sum(dim=1).clamp_min(1.0)
            occ_iou = (inter / union).mean()

        return {
            "loss": loss,
            "loss_sdf": loss_sdf,
            "loss_udf": loss_udf,
            "loss_occ": loss_occ,
            "loss_kl": loss_kl,
            "occ_iou": occ_iou,
        }


def _require_tensor(state: Mapping[str, Any], path: str) -> torch.Tensor:
    value = get_path(state, path)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"loss path '{path}' must resolve to a torch.Tensor, got {type(value)!r}.")
    return value


class VAE2DTopologyLoss(nn.Module):
    """VAE2D topology 自回归 token 损失 + KL。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        return LossInterface(
            inputs={
                str(cfg.get("pred_logits_path", "pred.topology_logits")): TensorSpec(
                    "token_logits", ("B", "T", "V"), "float32"
                ),
                str(cfg.get("target_tokens_path", "batch.edge_topology_tokens")): TensorSpec(
                    "token_ids", ("B", "T"), "int64"
                ),
                str(cfg.get("kl_path", "vae.kl")): TensorSpec("kl_loss", ("B",), "float32"),
            }
        )

    def __init__(
        self,
        topo: float = 1.0,
        kl: float = 1.0e-4,
        pad_id: int = 0,
        pred_logits_path: str = "pred.topology_logits",
        target_tokens_path: str = "batch.edge_topology_tokens",
        kl_path: str = "vae.kl",
    ) -> None:
        super().__init__()
        self.topo_weight = float(topo)
        self.kl_weight = float(kl)
        self.pad_id = int(pad_id)
        self.pred_logits_path = pred_logits_path
        self.target_tokens_path = target_tokens_path
        self.kl_path = kl_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        logits = _require_tensor(state, self.pred_logits_path)
        tokens = _require_tensor(state, self.target_tokens_path).long()
        kl_value = _require_tensor(state, self.kl_path)
        target = tokens[:, 1:]

        loss_topo = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            ignore_index=self.pad_id,
        )
        loss_kl = kl_value.mean()
        loss = self.topo_weight * loss_topo + self.kl_weight * loss_kl

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            valid = target != self.pad_id
            denom = valid.sum().clamp_min(1)
            token_acc = ((pred == target) & valid).sum().float() / denom.float()

        return {
            "loss": loss,
            "loss_topo": loss_topo,
            "loss_kl": loss_kl,
            "token_acc": token_acc,
        }


class VAE3DSurfaceLoss(nn.Module):
    """VAE3D surface point 重建损失：Chamfer distance + KL。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        return LossInterface(
            inputs={
                str(cfg.get("pred_surface_path", "pred.surface_points")): TensorSpec(
                    "point_cloud", ("B", "Q", 3), "float32"
                ),
                str(cfg.get("target_surface_path", "batch.pts_surface")): TensorSpec(
                    "point_cloud", ("B", "N", 3), "float32"
                ),
                str(cfg.get("kl_path", "vae.kl")): TensorSpec("kl_loss", ("B",), "float32"),
            }
        )

    def __init__(
        self,
        surface: float = 1.0,
        kl: float = 1.0e-3,
        pred_surface_path: str = "pred.surface_points",
        target_surface_path: str = "batch.pts_surface",
        kl_path: str = "vae.kl",
    ) -> None:
        super().__init__()
        self.surface_weight = float(surface)
        self.kl_weight = float(kl)
        self.pred_surface_path = pred_surface_path
        self.target_surface_path = target_surface_path
        self.kl_path = kl_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        pred_surface = _require_point_cloud(state, self.pred_surface_path)
        target_surface = _require_point_cloud(state, self.target_surface_path)
        kl_value = _require_tensor(state, self.kl_path)

        loss_surface = _chamfer_distance(pred_surface, target_surface)
        loss_kl = kl_value.mean()
        loss = self.surface_weight * loss_surface + self.kl_weight * loss_kl

        return {
            "loss": loss,
            "loss_surface": loss_surface,
            "loss_kl": loss_kl,
        }


class VAE3DOccFeatureLoss(nn.Module):
    """VAE3D occupancy feature 解码损失：BCE-with-logits occupancy。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        kl_weight = float(cfg.get("kl", 0.0))
        return LossInterface(
            inputs={
                str(cfg.get("pred_occ_path", "pred.occ_logits")): TensorSpec(
                    "occupancy_logits", ("B", "Q"), "float32"
                ),
                str(cfg.get("target_occ_path", "batch.occ")): TensorSpec(
                    "occupancy_values", ("B", "Q"), "float32"
                ),
                str(cfg.get("kl_path", "vae.kl")): TensorSpec(
                    "kl_loss", ("B",), "float32", required=kl_weight != 0.0
                ),
            }
        )

    def __init__(
        self,
        occ: float = 1.0,
        kl: float = 0.0,
        pred_occ_path: str = "pred.occ_logits",
        target_occ_path: str = "batch.occ",
        kl_path: str = "vae.kl",
    ) -> None:
        super().__init__()
        self.occ_weight = float(occ)
        self.kl_weight = float(kl)
        self.pred_occ_path = pred_occ_path
        self.target_occ_path = target_occ_path
        self.kl_path = kl_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        pred_occ = _require_tensor(state, self.pred_occ_path)
        target_occ = _require_tensor(state, self.target_occ_path).float()
        loss_occ = F.binary_cross_entropy_with_logits(pred_occ, target_occ)
        loss_kl = _optional_kl_loss(state, self.kl_path, pred_occ)
        loss = self.occ_weight * loss_occ + self.kl_weight * loss_kl

        with torch.no_grad():
            pred_binary = (pred_occ >= 0).float()
            target_binary = (target_occ > 0.5).float()
            occ_acc = (pred_binary == target_binary).float().mean()
            inter = (pred_binary * target_binary).sum(dim=1)
            union = ((pred_binary + target_binary) > 0).float().sum(dim=1).clamp_min(1.0)
            occ_iou = (inter / union).mean()

        return {
            "loss": loss,
            "loss_occ": loss_occ,
            "loss_kl": loss_kl,
            "occ_iou": occ_iou,
            "occ_acc": occ_acc,
        }


class VAE3DOccupancyLoss(nn.Module):
    """VAE3D occupancy 损失：uniform/near surface BCE + KL。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        kl_weight = float(cfg.get("kl", 1.0e-3))
        return LossInterface(
            inputs={
                str(cfg.get("uniform_logits_path", "pred.uniform_logits")): TensorSpec(
                    "occupancy_logits", ("B", "Q"), "float32"
                ),
                str(cfg.get("near_surface_logits_path", "pred.near_surface_logits")): TensorSpec(
                    "occupancy_logits", ("B", "Q"), "float32"
                ),
                str(cfg.get("uniform_target_path", "batch.occ_uniform")): TensorSpec(
                    "occupancy_values", ("B", "Q"), "float32"
                ),
                str(cfg.get("near_surface_target_path", "batch.occ_nearSurface")): TensorSpec(
                    "occupancy_values", ("B", "Q"), "float32"
                ),
                str(cfg.get("kl_path", "vae.kl")): TensorSpec(
                    "kl_loss", ("B",), "float32", required=kl_weight != 0.0
                ),
            }
        )

    def __init__(
        self,
        uniform: float = 1.0,
        nearSurface: float = 0.1,
        kl: float = 1.0e-3,
        uniform_logits_path: str = "pred.uniform_logits",
        near_surface_logits_path: str = "pred.near_surface_logits",
        uniform_target_path: str = "batch.occ_uniform",
        near_surface_target_path: str = "batch.occ_nearSurface",
        kl_path: str = "vae.kl",
    ) -> None:
        super().__init__()
        self.uniform_weight = float(uniform)
        self.near_surface_weight = float(nearSurface)
        self.kl_weight = float(kl)
        self.uniform_logits_path = uniform_logits_path
        self.near_surface_logits_path = near_surface_logits_path
        self.uniform_target_path = uniform_target_path
        self.near_surface_target_path = near_surface_target_path
        self.kl_path = kl_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        uniform_logits = _require_tensor(state, self.uniform_logits_path)
        near_logits = _require_tensor(state, self.near_surface_logits_path)
        uniform_target = _require_tensor(state, self.uniform_target_path).float()
        near_target = _require_tensor(state, self.near_surface_target_path).float()
        kl_value = _require_tensor(state, self.kl_path)

        loss_uniform = F.binary_cross_entropy_with_logits(uniform_logits, uniform_target)
        loss_near_surface = F.binary_cross_entropy_with_logits(near_logits, near_target)
        loss_kl = kl_value.mean()
        loss = (
            self.uniform_weight * loss_uniform
            + self.near_surface_weight * loss_near_surface
            + self.kl_weight * loss_kl
        )

        logits = torch.cat([uniform_logits, near_logits], dim=1)
        target = torch.cat([uniform_target, near_target], dim=1)
        with torch.no_grad():
            pred = (logits >= 0).float()
            gt = (target > 0.5).float()
            inter = (pred * gt).sum(dim=1)
            union = ((pred + gt) > 0).float().sum(dim=1).clamp_min(1.0)
            occ_iou = (inter / union).mean()

        return {
            "loss": loss,
            "loss_uniform": loss_uniform,
            "loss_near_surface": loss_near_surface,
            "loss_kl": loss_kl,
            "occ_iou": occ_iou,
        }


class StateValueLoss(nn.Module):
    """读取组件状态里的一个标量 loss。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        return LossInterface(
            inputs={
                str(cfg.get("loss_path", "loss")): TensorSpec("scalar_loss", (), "float32"),
            }
        )

    def __init__(self, loss_path: str = "loss") -> None:
        super().__init__()
        self.loss_path = loss_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        loss = _require_tensor(state, self.loss_path)
        return {"loss": loss}


class LatentMSELoss(nn.Module):
    """latent 桥接训练损失：预测目标 latent 与真实目标 latent 的 MSE。"""

    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = _loss_config(config)
        return LossInterface(
            inputs={
                str(cfg.get("pred_latent_path", "pred.target_latent")): TensorSpec(
                    "latent_tokens", ("B", "L", "D"), "float32"
                ),
                str(cfg.get("target_latent_path", "vae.target_latent")): TensorSpec(
                    "latent_tokens", ("B", "L", "D"), "float32"
                ),
            }
        )

    def __init__(
        self,
        mse: float = 1.0,
        pred_latent_path: str = "pred.target_latent",
        target_latent_path: str = "vae.target_latent",
    ) -> None:
        super().__init__()
        self.mse_weight = float(mse)
        self.pred_latent_path = pred_latent_path
        self.target_latent_path = target_latent_path

    def forward(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        pred_latent = _require_tensor(state, self.pred_latent_path).float()
        target_latent = _require_tensor(state, self.target_latent_path).float().detach()
        if pred_latent.shape != target_latent.shape:
            raise ValueError(
                f"latent MSE requires matching shapes, got pred {tuple(pred_latent.shape)} "
                f"and target {tuple(target_latent.shape)}."
            )

        loss_mse = F.mse_loss(pred_latent, target_latent)
        return {
            "loss": self.mse_weight * loss_mse,
            "loss_mse": loss_mse,
        }


def _require_point_cloud(state: Mapping[str, Any], path: str) -> torch.Tensor:
    value = _require_tensor(state, path).float()
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"point cloud path '{path}' must resolve to shape [B, N, 3], got {tuple(value.shape)}.")
    return value


def _chamfer_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dist_l1 = (pred[:, :, None, :] - target[:, None, :, :]).abs().sum(dim=-1)
    pred_to_target = dist_l1.min(dim=2).values.mean(dim=1)
    target_to_pred = dist_l1.min(dim=1).values.mean(dim=1)
    return (pred_to_target + target_to_pred).mean()


def _optional_kl_loss(state: Mapping[str, Any], path: str, reference: torch.Tensor) -> torch.Tensor:
    try:
        kl_value = _require_tensor(state, path)
    except KeyError:
        return reference.new_zeros(())
    return kl_value.mean()


def _loss_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(config or {})
