from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf


class OccupancyFeatureLossTests(unittest.TestCase):
    def test_occ_feature_loss_reads_logits_and_target_occupancy(self) -> None:
        loss_fn = instantiate(
            OmegaConf.create(
                {
                    "_target_": "model.losses.VAE3DOccFeatureLoss",
                    "occ": 2.0,
                }
            )
        )

        logits = torch.tensor([[2.0, -2.0, 0.5, -0.5]])
        target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        state = {
            "pred": {"occ_logits": logits},
            "batch": {"occ": target},
        }

        metrics = loss_fn(state)

        expected_occ = F.binary_cross_entropy_with_logits(logits, target)
        self.assertTrue(torch.allclose(metrics["loss_occ"], expected_occ))
        self.assertTrue(torch.allclose(metrics["loss"], expected_occ * 2.0))
        self.assertEqual(torch.tensor(1.0), metrics["occ_acc"])
        self.assertEqual(torch.tensor(1.0), metrics["occ_iou"])


if __name__ == "__main__":
    unittest.main()
