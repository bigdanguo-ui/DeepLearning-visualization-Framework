from __future__ import annotations

import argparse
import unittest

import torch

from model.components.edm import LatentEDMSampler
from tools.bridge_condition_interpolation import (
    InterpolationConfig,
    _interpolation_config_from_mapping,
    _interpolate_conditions,
    _linspace_alphas,
    _merge_cli_overrides,
    _sample_with_fixed_initial_noise,
    _sampler_component_cfg,
)


class BridgeConditionInterpolationTests(unittest.TestCase):
    def test_interpolation_config_reads_experiment_fields(self) -> None:
        config = _interpolation_config_from_mapping(
            {
                "bridge_config": "configs/custom_bridge.yaml",
                "point_encoder_checkpoint": "surface.ckpt",
                "point_encoder_source_component": "vae_encoder",
                "steps": 5,
                "bounds": [-0.5, 0.75],
                "allow_random_weights": True,
            }
        )

        self.assertEqual("configs/custom_bridge.yaml", config.bridge_config)
        self.assertEqual("surface.ckpt", config.point_encoder_checkpoint)
        self.assertEqual("vae_encoder", config.point_encoder_source_component)
        self.assertEqual(5, config.steps)
        self.assertEqual((-0.5, 0.75), config.bounds)
        self.assertTrue(config.allow_random_weights)
        self.assertEqual("configs/vae_3d_occ.yaml", config.occ_config)

    def test_cli_values_override_config_values(self) -> None:
        config = InterpolationConfig(steps=9, index_a=0, progress=True)
        cli_args = argparse.Namespace(steps=3, index_a=2, progress=False)

        merged = _merge_cli_overrides(config, cli_args)

        self.assertEqual(3, merged.steps)
        self.assertEqual(2, merged.index_a)
        self.assertFalse(merged.progress)

    def test_alphas_include_endpoints(self) -> None:
        self.assertEqual([0.0, 0.25, 0.5, 0.75, 1.0], _linspace_alphas(5))

    def test_condition_interpolation_is_linear(self) -> None:
        condition_a = torch.zeros(1, 2, 3)
        condition_b = torch.ones(1, 2, 3) * 4.0

        mixed = _interpolate_conditions(condition_a, condition_b, 0.25)

        self.assertTrue(torch.equal(torch.ones(1, 2, 3), mixed))

    def test_decoder_component_config_is_converted_to_sampler_config(self) -> None:
        cfg = {
            "_target_": "model.components.edm.LatentEDMDecoder",
            "inputs": {
                "condition": "cond.latent",
                "target_latent": "vae.latent",
            },
            "outputs": {
                "diffusion_loss": "pred.diffusion_loss",
                "pred_latent": "pred.latent",
            },
        }

        sampler_cfg = _sampler_component_cfg(cfg, num_steps=7, rho=5.0)

        self.assertEqual("model.components.edm.LatentEDMSampler", sampler_cfg["_target_"])
        self.assertEqual({"condition": "cond.latent"}, sampler_cfg["inputs"])
        self.assertEqual({"pred_latent": "pred.latent"}, sampler_cfg["outputs"])
        self.assertEqual(7, sampler_cfg["num_steps"])
        self.assertEqual(5.0, sampler_cfg["rho"])

    def test_fixed_initial_noise_makes_sampler_reproducible(self) -> None:
        sampler = LatentEDMSampler(
            n_latents=4,
            channels=4,
            d_model=16,
            depth=0,
            heads=1,
            d_head=8,
            ff_mult=2,
            drop_path_rate=0.0,
            time_embedding_channels=8,
            sigma_min=0.0,
            sigma_max=1.0,
            sigma_data=1.0,
            num_steps=2,
        )
        condition = torch.randn(2, 4, 4)
        initial_noise = torch.randn(2, 4, 4)

        with torch.no_grad():
            first = _sample_with_fixed_initial_noise(sampler, condition, initial_noise)
            second = _sample_with_fixed_initial_noise(sampler, condition, initial_noise)

        self.assertTrue(torch.equal(first, second))
        self.assertEqual((2, 4, 4), tuple(first.shape))
        self.assertTrue(torch.isfinite(first).all())


if __name__ == "__main__":
    unittest.main()
