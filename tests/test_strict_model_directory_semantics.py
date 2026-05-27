from __future__ import annotations

import importlib
import unittest
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class StrictModelDirectorySemanticsTests(unittest.TestCase):
    def test_model_state_exposes_component_path_contract(self) -> None:
        state_mod = importlib.import_module("model.state")
        state = state_mod.build_initial_state({"points": torch.zeros(1, 2, 3)})

        state_mod.set_path(state, "vae.latent", torch.ones(1, 4, 8))

        self.assertEqual((1, 2, 3), tuple(state_mod.get_path(state, "batch.points").shape))
        self.assertEqual((1, 4, 8), tuple(state_mod.get_path(state, "vae.latent").shape))

    def test_loss_components_are_instantiated_from_model_losses(self) -> None:
        loss_fn = instantiate(
            OmegaConf.create(
                {
                    "_target_": "model.losses.StateValueLoss",
                    "loss_path": "batch.loss",
                }
            )
        )

        metrics = loss_fn({"batch": {"loss": torch.tensor(2.0)}})

        self.assertEqual(torch.tensor(2.0), metrics["loss"])

    def test_framework_component_losses_module_is_not_available(self) -> None:
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("framework.component_losses")

    def test_training_configs_only_reference_model_losses(self) -> None:
        for config_path in CONFIG_DIR.glob("*.yaml"):
            with self.subTest(config=config_path.name):
                text = config_path.read_text(encoding="utf-8")
                self.assertNotIn("framework.component_losses", text)
                if "loss:" in text:
                    self.assertIn("model.losses.", text)

    def test_model_internal_shared_modules_are_split_by_semantics(self) -> None:
        for module_name in (
            "model.layers.attention",
            "model.layers.blocks",
            "model.layers.readout",
            "model.point.embedding",
            "model.point.sampling",
            "model.diffusion.edm",
        ):
            with self.subTest(module=module_name):
                importlib.import_module(module_name)

    def test_shared_fps_preserves_2d_oversampling_behavior(self) -> None:
        point_mod = importlib.import_module("model.point")
        points = torch.randn(1, 2, 2)

        sampled = point_mod.fps(points, 4)

        self.assertEqual((1, 4, 2), tuple(sampled.shape))

    def test_component_modules_do_not_import_other_component_domains(self) -> None:
        component_dir = CONFIG_DIR.parents[0] / "model" / "components"
        forbidden = {
            "vae_3d.py": ("model.components.vae_2d",),
            "vae_2d.py": ("model.components.vae_3d", "model.components.edm"),
            "edm.py": ("model.components.vae_2d", "model.components.vae_3d"),
        }
        for filename, forbidden_imports in forbidden.items():
            with self.subTest(component=filename):
                text = (component_dir / filename).read_text(encoding="utf-8")
                for forbidden_import in forbidden_imports:
                    self.assertNotIn(forbidden_import, text)


if __name__ == "__main__":
    unittest.main()
