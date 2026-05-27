from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from Predict import PredictionResult
from predict_occupancy_mesh import run_predict_occupancy_mesh


class PredictOccupancyMeshTests(unittest.TestCase):
    def test_run_predict_occupancy_mesh_exports_generic_outputs_and_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            predictor = _FakeOccMeshPredictor(tmp_path, _occ_mesh_config(tmp_path))

            with patch("predict_occupancy_mesh.load_predictor", return_value=predictor):
                written = run_predict_occupancy_mesh(tmp_path / "config.yaml")

            generic_path = tmp_path / "predict" / "sample" / "batch.input_partialPC.ply"
            mesh_path = tmp_path / "predict" / "sample" / "pred.mesh.obj"
            self.assertIn(generic_path, written)
            self.assertIn(mesh_path, written)
            self.assertTrue(generic_path.is_file())
            text = mesh_path.read_text(encoding="utf-8")
            self.assertIn("\nv ", "\n" + text)
            self.assertIn("\nf ", "\n" + text)

    def test_run_predict_occupancy_mesh_requires_occ_mesh_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            predictor = _FakeOccMeshPredictor(
                tmp_path,
                {
                    "predict": {
                        "input": str(tmp_path / "sample.npz"),
                        "output_dir": str(tmp_path / "predict"),
                    }
                },
            )

            with patch("predict_occupancy_mesh.load_predictor", return_value=predictor):
                with self.assertRaisesRegex(KeyError, "predict.occ_mesh"):
                    run_predict_occupancy_mesh(tmp_path / "config.yaml")

    def test_run_predict_occupancy_mesh_rejects_multi_sample_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            predictor = _FakeOccMeshPredictor(tmp_path, _occ_mesh_config(tmp_path), batch_size=2)

            with patch("predict_occupancy_mesh.load_predictor", return_value=predictor):
                with self.assertRaisesRegex(ValueError, "batch size 1"):
                    run_predict_occupancy_mesh(tmp_path / "config.yaml")

            self.assertFalse((tmp_path / "predict" / "sample_a" / "pred.mesh.obj").exists())


class _FakeOccMeshPredictor:
    def __init__(self, root: Path, cfg: dict[str, Any], *, batch_size: int = 1) -> None:
        self.cfg = OmegaConf.create(cfg)
        self.output_dir = root / "predict"
        self.batch_size = batch_size

    def iter_npz_input(self, input_path: str | Path, *, limit: int | None = None) -> Any:
        yield PredictionResult(
            index=0,
            sample_keys=[f"sample_{chr(ord('a') + index)}" for index in range(self.batch_size)]
            if self.batch_size > 1
            else ["sample"],
            batch={
                "sample_key": [f"sample_{chr(ord('a') + index)}" for index in range(self.batch_size)]
                if self.batch_size > 1
                else ["sample"],
                "input_partialPC": torch.zeros(self.batch_size, 2, 3),
                "pts_uniform": torch.zeros(self.batch_size, 1, 3),
                "pts_nearSurface": torch.zeros(self.batch_size, 1, 3),
            },
            state={"pred": {"uniform_logits": torch.zeros(self.batch_size, 1)}},
        )

    def iter_datamodule(self, *, split: str = "val", limit: int | None = None) -> Any:
        raise AssertionError("test config should use iter_npz_input")

    def export_result(self, result: PredictionResult) -> list[Path]:
        sample_key = result.sample_keys[0]
        out_path = self.output_dir / sample_key / "batch.input_partialPC.ply"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("ply\nformat ascii 1.0\nend_header\n", encoding="utf-8")
        return [out_path]

    def predict_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        points = batch["pts_uniform"]
        radius = torch.linalg.norm(points, dim=-1)
        logits = 0.55 - radius
        return {"pred": {"uniform_logits": logits}}


def _occ_mesh_config(root: Path) -> dict[str, Any]:
    return {
        "predict": {
            "input": str(root / "sample.npz"),
            "output_dir": str(root / "predict"),
            "occ_mesh": {
                "query_input_path": "batch.pts_uniform",
                "logits_path": "pred.uniform_logits",
                "mirror_query_paths": ["batch.pts_nearSurface"],
                "output_name": "pred.mesh",
                "bounds": [-1.0, 1.0],
                "resolution": 10,
                "chunk_size": 100,
                "threshold": 0.0,
            },
        }
    }


if __name__ == "__main__":
    unittest.main()
