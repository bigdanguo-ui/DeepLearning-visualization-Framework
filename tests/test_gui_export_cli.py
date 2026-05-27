from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "export_gui_graph.py"


class GuiExportCliTests(unittest.TestCase):
    def test_cli_writes_graph_and_returns_success_when_graph_has_no_error_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / "good_config.yaml"
            out_dir = tmp_path / "gui_out"
            OmegaConf.save(
                {
                    "datamodule": {
                        "_target_": "tests.fixtures.gui_components.GuiTestDataModule",
                    },
                    "components": {
                        "surface.point_embed": {
                            "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                            "inputs": {"points": "batch.pts_surface"},
                            "outputs": {"tokens": "vae.surface_tokens"},
                        }
                    }
                },
                config_path,
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--config",
                    str(config_path),
                    "--out",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(0, result.returncode, result.stderr)
            graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
            self.assertEqual([], graph["diagnostics"])

    def test_cli_writes_graph_and_returns_failure_when_graph_has_error_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / "bad_config.yaml"
            out_dir = tmp_path / "gui_out"
            OmegaConf.save(
                {
                    "components": {
                        "surface.point_embed": {
                            "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                            "inputs": {"points": "vae.missing_points"},
                            "outputs": {"tokens": "vae.surface_tokens"},
                        }
                    }
                },
                config_path,
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--config",
                    str(config_path),
                    "--out",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(1, result.returncode, result.stderr)
            graph_path = out_dir / "graph.json"
            self.assertTrue(graph_path.is_file())
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            self.assertEqual("MissingInputSource", graph["diagnostics"][0]["code"])

    def test_cli_loads_component_templates_from_template_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / "template_config.yaml"
            template_dir = tmp_path / "component_templates"
            template_dir.mkdir()
            out_dir = tmp_path / "gui_out"
            OmegaConf.save(
                {
                    "datamodule": {
                        "_target_": "tests.fixtures.gui_components.GuiTestDataModule",
                    },
                    "components": {
                        "surface": {
                            "template": "single_point_embed",
                            "prefix": "surface",
                            "overrides": {"point_embed.inputs.points": "batch.pts_surface"},
                        }
                    }
                },
                config_path,
            )
            OmegaConf.save(
                {
                    "components": {
                        "point_embed": {
                            "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                            "inputs": {"points": "batch.default_points"},
                            "outputs": {"tokens": "vae.surface_tokens"},
                        }
                    }
                },
                template_dir / "single_point_embed.yaml",
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(CLI_PATH),
                    "--config",
                    str(config_path),
                    "--template-dir",
                    str(template_dir),
                    "--out",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(0, result.returncode, result.stderr)
            graph = json.loads((out_dir / "graph.json").read_text(encoding="utf-8"))
            node = next(node for node in graph["nodes"] if node["id"] == "surface.point_embed")
            self.assertEqual("batch.pts_surface", node["inputs"][0]["path"])
            self.assertEqual("single_point_embed", graph["groups"][0]["template"])


if __name__ == "__main__":
    unittest.main()
