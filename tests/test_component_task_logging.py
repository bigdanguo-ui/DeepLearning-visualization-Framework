from __future__ import annotations

import sys
import types
import unittest

import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import OmegaConf


class ComponentTaskLoggingTests(unittest.TestCase):
    def test_training_step_logs_metrics_with_explicit_batch_size(self) -> None:
        _install_fake_lightning()

        task = instantiate(
            OmegaConf.create(
                {
                    "_target_": "framework.component_task.ComponentTask",
                    "_recursive_": False,
                    "components": {},
                    "loss": {
                        "_target_": "model.losses.StateValueLoss",
                        "loss_path": "batch.loss",
                    },
                    "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
                    "freeze": {"default": False, "modules": [], "trainable_modules": []},
                    "init_components": {},
                }
            )
        )

        logged: list[dict] = []

        def capture_log(*args, **kwargs) -> None:
            del args
            logged.append(kwargs)

        task.log = capture_log
        batch = {
            "features": torch.randn(3, 2679, 3),
            "loss": torch.tensor(1.0),
        }

        task.training_step(batch, 0)

        self.assertTrue(logged)
        self.assertTrue(all(entry.get("batch_size") == 3 for entry in logged))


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
