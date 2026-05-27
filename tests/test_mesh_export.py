from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

import torch

from utils.mesh_export import export_occupancy_mesh_obj, occupancy_logits_to_mesh


class MeshExportTests(unittest.TestCase):
    def test_occupancy_logits_to_mesh_runs_marching_cubes(self) -> None:
        batch = {
            "pts_surface": torch.zeros(1, 2, 3),
            "pts_uniform": torch.zeros(1, 1, 3),
            "pts_nearSurface": torch.zeros(1, 1, 3),
        }

        vertices, faces = occupancy_logits_to_mesh(
            predict_batch=_sphere_predict_batch,
            batch=batch,
            bounds=(-1.0, 1.0),
            resolution=12,
            chunk_size=128,
            threshold=0.0,
        )

        self.assertEqual(2, vertices.ndim)
        self.assertEqual(3, vertices.shape[1])
        self.assertEqual(2, faces.ndim)
        self.assertEqual(3, faces.shape[1])
        self.assertGreater(len(vertices), 0)
        self.assertGreater(len(faces), 0)

    def test_export_occupancy_mesh_obj_writes_real_faces(self) -> None:
        batch = {
            "pts_surface": torch.zeros(1, 2, 3),
            "pts_uniform": torch.zeros(1, 1, 3),
            "pts_nearSurface": torch.zeros(1, 1, 3),
        }

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mesh.obj"
            export_occupancy_mesh_obj(
                predict_batch=_sphere_predict_batch,
                batch=batch,
                output_path=out_path,
                bounds=(-1.0, 1.0),
                resolution=10,
                chunk_size=100,
                threshold=0.0,
            )
            text = out_path.read_text(encoding="utf-8")

        self.assertIn("\nv ", "\n" + text)
        self.assertIn("\nf ", "\n" + text)


def _sphere_predict_batch(batch: dict[str, Any]) -> dict[str, Any]:
    points = batch["pts_uniform"]
    radius = torch.linalg.norm(points, dim=-1)
    logits = 0.55 - radius
    return {"pred": {"uniform_logits": logits}}


if __name__ == "__main__":
    unittest.main()
