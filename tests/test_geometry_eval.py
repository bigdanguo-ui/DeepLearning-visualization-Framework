from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from evaluate_geometry import run_evaluate_geometry
from utils.geometry_eval import l1_chamfer_distance, read_ply_points


class GeometryEvalTests(unittest.TestCase):
    def test_l1_chamfer_uses_bidirectional_l1_sum_without_halving(self) -> None:
        pred = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32)
        target = np.asarray([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float32)

        value = l1_chamfer_distance(pred, target, chunk_size=1)

        self.assertEqual(3.0, value)

    def test_ply_reader_treats_ply_as_point_cloud_and_ignores_faces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud_with_faces.ply"
            _write_ply_points(path, _triangle_points(), faces=[(0, 1, 2)])

            points = read_ply_points(path)

        self.assertEqual((3, 3), points.shape)
        self.assertTrue(np.allclose(points, _triangle_points()))

    def test_run_evaluate_geometry_writes_csv_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "sample.npz"
            pred_root = tmp_path / "predict"
            gt_root = tmp_path / "gt"
            output_dir = tmp_path / "metrics"
            config_path = tmp_path / "config.yaml"

            np.savez(input_path, value=np.asarray([0.0], dtype=np.float32))
            _write_obj_triangle(pred_root / "sample" / "pred.mesh.obj")
            _write_obj_triangle(gt_root / "sample.obj")
            config_path.write_text(
                OmegaConf.to_yaml(
                    OmegaConf.create(
                        {
                            "predict": {
                                "input": str(input_path),
                                "output_dir": str(pred_root),
                                "geometry_metrics": {
                                    "l1_chamfer": {
                                        "pred_filename": "pred.mesh.obj",
                                        "gt_root": str(gt_root),
                                        "gt_pattern": "{sample_key}.obj",
                                        "output_dir": str(output_dir),
                                        "sample_points": 16,
                                        "seed": 7,
                                    }
                                },
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )

            written = run_evaluate_geometry(config_path)

            csv_path = output_dir / "l1_chamfer.csv"
            summary_path = output_dir / "l1_chamfer_summary.json"
            self.assertEqual([csv_path, summary_path], written)
            with csv_path.open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(1, len(rows))
        self.assertEqual("sample", rows[0]["sample_key"])
        self.assertEqual("", rows[0]["error"])
        self.assertEqual(0.0, float(rows[0]["l1_cd"]))
        self.assertEqual(1, summary["num_samples"])
        self.assertEqual(1, summary["num_success"])
        self.assertEqual(0, summary["num_failed"])
        self.assertEqual(0.0, summary["mean_l1_cd"])

    def test_run_evaluate_geometry_records_failures_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_dir = tmp_path / "inputs"
            pred_root = tmp_path / "predict"
            gt_root = tmp_path / "gt"
            output_dir = tmp_path / "metrics"
            config_path = tmp_path / "config.yaml"
            input_dir.mkdir()

            np.savez(input_dir / "ok.npz", value=np.asarray([0.0], dtype=np.float32))
            np.savez(input_dir / "missing.npz", value=np.asarray([0.0], dtype=np.float32))
            _write_ply_points(pred_root / "ok" / "pred.mesh.ply", _triangle_points())
            _write_ply_points(gt_root / "ok.ply", _triangle_points())
            _write_ply_points(gt_root / "missing.ply", _triangle_points())
            config_path.write_text(
                OmegaConf.to_yaml(
                    OmegaConf.create(
                        {
                            "predict": {
                                "input": str(input_dir),
                                "output_dir": str(pred_root),
                                "geometry_metrics": {
                                    "l1_chamfer": {
                                        "pred_filename": "pred.mesh.ply",
                                        "gt_root": str(gt_root),
                                        "gt_candidates": ["{sample_key}.obj", "{sample_key}.ply"],
                                        "output_dir": str(output_dir),
                                    }
                                },
                            }
                        }
                    )
                ),
                encoding="utf-8",
            )

            run_evaluate_geometry(config_path)

            with (output_dir / "l1_chamfer.csv").open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            summary = json.loads((output_dir / "l1_chamfer_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(2, len(rows))
        self.assertEqual(2, summary["num_samples"])
        self.assertEqual(1, summary["num_success"])
        self.assertEqual(1, summary["num_failed"])
        failures = {row["sample_key"]: row["error"] for row in rows if row["error"]}
        self.assertIn("missing", failures)
        self.assertIn("No such file", failures["missing"])


def _triangle_points() -> np.ndarray:
    return np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _write_obj_triangle(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "v 0.0 0.0 0.0",
                "v 1.0 0.0 0.0",
                "v 0.0 1.0 0.0",
                "f 1 2 3",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_ply_points(path: Path, points: np.ndarray, faces: list[tuple[int, int, int]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faces = list(faces or [])
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if faces:
        lines.extend(
            [
                f"element face {len(faces)}",
                "property list uchar int vertex_indices",
            ]
        )
    lines.append("end_header")
    lines.extend(f"{float(x)} {float(y)} {float(z)}" for x, y, z in points)
    lines.extend(f"3 {i} {j} {k}" for i, j, k in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
