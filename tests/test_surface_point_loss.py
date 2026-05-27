from __future__ import annotations

import unittest

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


class SurfacePointLossTests(unittest.TestCase):
    def test_surface_loss_is_zero_for_permuted_matching_point_sets(self) -> None:
        loss_fn = instantiate(
            OmegaConf.create(
                {
                    "_target_": "model.losses.VAE3DSurfaceLoss",
                    "surface": 1.0,
                    "kl": 0.0,
                }
            )
        )

        points = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ]
            ]
        )
        state = {
            "pred": {"surface_points": points[:, [2, 0, 1]]},
            "batch": {"pts_surface": points},
            "vae": {"kl": torch.zeros(1)},
        }

        metrics = loss_fn(state)

        self.assertTrue(torch.equal(torch.zeros(()), metrics["loss_surface"]))
        self.assertTrue(torch.equal(torch.zeros(()), metrics["loss"]))


if __name__ == "__main__":
    unittest.main()
