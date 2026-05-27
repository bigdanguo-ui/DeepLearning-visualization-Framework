from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from framework.gui_component_catalog import build_component_catalog


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "export_gui_component_catalog.py"


class GuiComponentCatalogTests(unittest.TestCase):
    def test_build_component_catalog_exports_interfaces_structure_and_defaults(self) -> None:
        catalog = build_component_catalog(module_names=("tests.fixtures.gui_components",))

        self.assertEqual("gui.component_catalog.v1", catalog["schema_version"])
        datamodule = next(
            item
            for item in catalog["datamodules"]
            if item["target"] == "tests.fixtures.gui_components.GuiTestDataModule"
        )
        self.assertIn("pts_surface", datamodule["batch_interface"]["outputs"])
        self.assertEqual(
            {
                "root": "",
                "loader": {},
                "num_surface": None,
            },
            datamodule["default_params"],
        )
        component = next(
            item
            for item in catalog["components"]
            if item["target"] == "tests.fixtures.gui_components.PointEmbedForGuiTest"
        )
        self.assertEqual("PointEmbedForGuiTest", component["name"])
        self.assertEqual(
            {
                "role": "point_cloud",
                "shape": ["B", "N", 3],
                "dtype": "float32",
                "constraints": [],
                "required": True,
                "description": "",
            },
            component["interface"]["inputs"]["points"],
        )
        self.assertEqual(["d_model"], component["structure"]["sections"][0]["params"])
        self.assertEqual({"d_model": 16}, component["default_params"])
        loss = next(
            item
            for item in catalog["losses"]
            if item["target"] == "tests.fixtures.gui_components.GuiTestLoss"
        )
        self.assertIn("pred.result", loss["loss_interface"]["inputs"])
        self.assertEqual({"pred.result": "prediction_path"}, loss["path_params"])

    def test_npz_datamodule_catalog_exports_dataset_parameter_template(self) -> None:
        catalog = build_component_catalog(module_names=("datamodule.npz",))

        datamodule = next(
            item
            for item in catalog["datamodules"]
            if item["target"] == "datamodule.npz.NPZDataModule"
        )

        params = datamodule["default_params"]
        self.assertIn("root", params)
        self.assertIn("loader", params)
        self.assertIn("train_dataset", params)
        self.assertIn("num_surface", params["train_dataset"])
        self.assertNotIn("split", params)
        self.assertNotIn("split", params["train_dataset"])

    def test_cli_writes_catalog_json_to_stdout(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(CLI_PATH),
                "--module",
                "tests.fixtures.gui_components",
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(0, result.returncode, result.stderr)
        catalog = json.loads(result.stdout)
        self.assertEqual("gui.component_catalog.v1", catalog["schema_version"])
        self.assertTrue(
            any(
                item["target"] == "tests.fixtures.gui_components.PointEmbedForGuiTest"
                for item in catalog["components"]
            )
        )
        self.assertTrue(
            any(
                item["target"] == "tests.fixtures.gui_components.GuiTestDataModule"
                for item in catalog["datamodules"]
            )
        )
        self.assertTrue(
            any(
                item["target"] == "tests.fixtures.gui_components.GuiTestLoss"
                for item in catalog["losses"]
            )
        )


if __name__ == "__main__":
    unittest.main()
