from __future__ import annotations

import sys
import types
import unittest

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf


class SurfacePointDecoderTests(unittest.TestCase):
    def test_surface_point_decoder_writes_surface_points_from_latent(self) -> None:
        _install_fake_lightning()

        cfg = OmegaConf.create(
            {
                "_target_": "framework.component_task.ComponentTask",
                "_recursive_": False,
                "components": {
                    "surface_point_decoder": {
                        "_target_": "model.components.vae_3d.SurfacePointVAEDecoder3D",
                        "inputs": {"latent": "batch.latent"},
                        "outputs": {"surface_points": "pred.surface_points"},
                        "d_model": 12,
                        "latent_length": 4,
                        "latent_dim": 4,
                        "shape_feature_depth": 1,
                        "num_points": 7,
                        "depth": 1,
                        "heads": 1,
                        "d_head": 8,
                        "ff_mult": 2,
                        "drop_path_rate": 0.0,
                    }
                },
                "loss": {
                    "_target_": "model.losses.StateValueLoss",
                    "loss_path": "batch.dummy_loss",
                },
                "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
                "freeze": {"default": False, "modules": [], "trainable_modules": []},
                "init_components": {},
            }
        )

        task = instantiate(cfg)
        latent = torch.randn(2, 4, 4)
        state = task.forward({"latent": latent, "dummy_loss": torch.tensor(0.0)})

        surface_points = state["pred"]["surface_points"]
        self.assertEqual((2, 7, 3), tuple(surface_points.shape))
        self.assertTrue(torch.isfinite(surface_points).all())


def _install_fake_lightning() -> None:
    if "lightning" in sys.modules:
        return

    class FakeLightningModule(nn.Module):
        def save_hyperparameters(self, *args, **kwargs) -> None:
            return None

        def log(self, *args, **kwargs) -> None:
            return None

    fake_lightning = types.ModuleType("lightning")
    fake_lightning.LightningModule = FakeLightningModule
    sys.modules["lightning"] = fake_lightning


if __name__ == "__main__":
    unittest.main()
