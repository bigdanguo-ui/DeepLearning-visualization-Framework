from __future__ import annotations

import sys
import types
import unittest

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf


class OccupancyFeatureComponentTests(unittest.TestCase):
    def test_occupancy_feature_encoder_and_decoder_run_as_components(self) -> None:
        _install_fake_lightning()

        cfg = OmegaConf.create(
            {
                "_target_": "framework.component_task.ComponentTask",
                "_recursive_": False,
                "components": {
                    "occ_encoder": {
                        "_target_": "model.components.vae_3d.OccFeatureVAEEncoder3D",
                        "inputs": {
                            "query_points": "batch.encoder_query_points",
                            "occ": "batch.encoder_occ",
                        },
                        "outputs": {
                            "latent": "vae.latent",
                            "mean": "vae.mean",
                            "logvar": "vae.logvar",
                            "kl": "vae.kl",
                            "occ_feature": "occ.feature",
                        },
                        "d_model": 16,
                        "latent_length": 4,
                        "latent_dim": 4,
                        "depth": 1,
                        "heads": 1,
                        "d_head": 8,
                        "point_embed_hidden_dim": 12,
                        "ff_mult": 2,
                        "drop_path_rate": 0.0,
                    },
                    "occ_decoder": {
                        "_target_": "model.components.vae_3d.OccFeatureVAEDecoder3D",
                        "inputs": {
                            "occ_feature": "occ.feature",
                            "query_points": "batch.decoder_query_points",
                        },
                        "outputs": {
                            "occ_logits": "pred.occ_logits",
                            "occ": "pred.occ",
                        },
                        "d_model": 16,
                        "point_embed_hidden_dim": 12,
                    },
                },
                "loss": {
                    "_target_": "model.losses.VAE3DOccFeatureLoss",
                    "target_occ_path": "batch.decoder_occ",
                },
                "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
                "freeze": {"default": False, "modules": [], "trainable_modules": []},
                "init_components": {},
            }
        )

        task = instantiate(cfg)
        state = task.forward(
            {
                "encoder_query_points": torch.randn(2, 6, 3),
                "encoder_occ": torch.randint(0, 2, (2, 6)).float(),
                "decoder_query_points": torch.randn(2, 5, 3),
                "decoder_occ": torch.randint(0, 2, (2, 5)).float(),
            }
        )

        self.assertEqual((2, 4, 16), tuple(state["occ"]["feature"].shape))
        self.assertEqual((2, 4, 4), tuple(state["vae"]["latent"].shape))
        self.assertEqual((2, 4, 4), tuple(state["vae"]["mean"].shape))
        self.assertEqual((2, 4, 4), tuple(state["vae"]["logvar"].shape))
        self.assertEqual((2,), tuple(state["vae"]["kl"].shape))
        self.assertEqual((2, 5), tuple(state["pred"]["occ_logits"].shape))
        self.assertEqual((2, 5), tuple(state["pred"]["occ"].shape))
        self.assertTrue(torch.isfinite(state["pred"]["occ_logits"]).all())
        self.assertTrue(((state["pred"]["occ"] >= 0.0) & (state["pred"]["occ"] <= 1.0)).all())

        metrics = task.compute_metrics(
            {
                "encoder_query_points": torch.randn(2, 6, 3),
                "encoder_occ": torch.randint(0, 2, (2, 6)).float(),
                "decoder_query_points": torch.randn(2, 5, 3),
                "decoder_occ": torch.randint(0, 2, (2, 5)).float(),
            }
        )
        self.assertIn("loss_occ", metrics)
        self.assertTrue(torch.isfinite(metrics["loss"]))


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
