from __future__ import annotations

import unittest

import torch

from model.losses import LatentMSELoss


class LatentMSELossTests(unittest.TestCase):
    def test_latent_mse_loss_only_backpropagates_prediction_branch(self) -> None:
        loss_fn = LatentMSELoss(
            pred_latent_path="pred.latent",
            target_latent_path="target.latent",
        )
        pred = torch.randn(2, 3, 4, requires_grad=True)
        target = torch.randn(2, 3, 4, requires_grad=True)

        metrics = loss_fn({"pred": {"latent": pred}, "target": {"latent": target}})
        metrics["loss"].backward()

        self.assertIsNotNone(pred.grad)
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)
        self.assertIsNone(target.grad)


if __name__ == "__main__":
    unittest.main()
