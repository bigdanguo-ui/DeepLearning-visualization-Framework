from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from Predict import load_predictor, run_predict


class PredictTests(unittest.TestCase):
    def test_load_predictor_uses_component_init_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_path = tmp_path / "model.ckpt"
            config_path = tmp_path / "config.yaml"
            output_dir = tmp_path / "exports"
            input_path = tmp_path / "sample.npz"

            task_cfg = _task_config(init_components={})
            task = instantiate(OmegaConf.create(task_cfg))
            with torch.no_grad():
                task.component_modules["prediction"].points.fill_(0.25)
            torch.save({"state_dict": task.state_dict()}, ckpt_path)

            cfg = {
                "predict": {
                    "device": "cpu",
                    "output_dir": str(output_dir),
                    "input": str(input_path),
                    "exports": {
                        "pred.result": "ply",
                        "batch.pts_surface": "npz",
                    },
                },
                "task": _task_config(
                    init_components={
                        "prediction": {
                            "checkpoint": str(ckpt_path),
                            "strict_load": True,
                        }
                    }
                ),
            }
            config_path.write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)), encoding="utf-8")
            np.savez(input_path, pts_surface=np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))

            predictor = load_predictor(config_path)
            result = next(predictor.iter_npz_input(input_path))
            written = run_predict(config_path)

            self.assertEqual(["sample"], result.sample_keys)
            self.assertTrue(torch.allclose(result.state["pred"]["result"], torch.full((1, 2, 3), 0.25)))
            self.assertIn(output_dir / "sample" / "pred.result.ply", written)
            self.assertIn(output_dir / "sample" / "batch.pts_surface.npz", written)
            self.assertTrue((output_dir / "sample" / "pred.result.ply").is_file())
            with np.load(output_dir / "sample" / "batch.pts_surface.npz") as pack:
                self.assertEqual((2, 3), pack["value"].shape)

    def test_obj_export_rejects_point_cloud_without_faces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_path = tmp_path / "model.ckpt"
            config_path = tmp_path / "config.yaml"
            input_path = tmp_path / "sample.npz"

            task = instantiate(OmegaConf.create(_task_config(init_components={})))
            torch.save({"state_dict": task.state_dict()}, ckpt_path)
            cfg = {
                "predict": {
                    "device": "cpu",
                    "exports": {"pred.result": "obj"},
                },
                "task": _task_config(
                    init_components={
                        "prediction": {
                            "checkpoint": str(ckpt_path),
                            "strict_load": True,
                        }
                    }
                ),
            }
            config_path.write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)), encoding="utf-8")
            np.savez(input_path, pts_surface=np.zeros((2, 3), dtype=np.float32))

            predictor = load_predictor(config_path)
            result = next(predictor.iter_npz_input(input_path))
            with self.assertRaisesRegex(ValueError, "vertices and faces"):
                predictor.export_result(result, output_dir=tmp_path / "exports")

    def test_load_predictor_requires_component_init_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            cfg = {
                "predict": {
                    "device": "cpu",
                    "exports": {"pred.result": "ply"},
                },
                "task": _task_config(init_components={}),
            }
            config_path.write_text(OmegaConf.to_yaml(OmegaConf.create(cfg)), encoding="utf-8")

            with self.assertRaisesRegex(KeyError, "task.init_components"):
                load_predictor(config_path)


def _task_config(*, init_components: dict) -> dict:
    return {
        "_target_": "framework.component_task.ComponentTask",
        "_recursive_": False,
        "components": {
            "prediction": {
                "_target_": "tests.fixtures.gui_components.ParameterizedPredictionEmitterForGuiTest",
                "inputs": {},
                "outputs": {"result": "pred.result"},
            }
        },
        "loss": {
            "_target_": "model.losses.StateValueLoss",
            "loss_path": "pred.result",
        },
        "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
        "freeze": {"default": False, "modules": [], "trainable_modules": []},
        "init_components": init_components,
    }


if __name__ == "__main__":
    unittest.main()
