from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from framework.gui_config_import import import_gui_config


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "import_gui_config.py"


class GuiConfigImportTests(unittest.TestCase):
    def test_import_existing_yaml_returns_session_without_writing_intermediate_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            work_dir = Path(tmp_dir)
            config_path = work_dir / "visual source.yaml"
            config_path.write_text(
                """
defaults:
  - base_train
  - _self_

paths:
  dataset_root: /data

experiment:
  name: imported_exp

datamodule:
  _target_: tests.fixtures.gui_components.GuiTestDataModule

task:
  _target_: framework.component_task.ComponentTask
  _recursive_: false
  components: ${components}
  loss:
    _target_: tests.fixtures.gui_components.GuiTestLoss
    prediction_path: pred.result
  optimizer:
    lr: 0.001
  freeze:
    default: false
    modules: [prediction]
    trainable_modules: []
  init_components:
    prediction:
      checkpoint: ${paths.result_root}/prediction.ckpt
      strict_load: false

components:
  prediction:
    _target_: tests.fixtures.gui_components.PredictionEmitterForGuiTest
    outputs:
      result: pred.result
""",
                encoding="utf-8",
            )

            result = import_gui_config(config_path=config_path, project_root=REPO_ROOT)

            self.assertEqual([], result.diagnostics)
            session = result.session
            self.assertEqual("gui.session.v1", session["schema_version"])
            self.assertEqual("visual_source", session["metadata"]["experiment_name"])
            self.assertEqual(str(config_path), session["metadata"]["source_config_path"])
            self.assertEqual("tests.fixtures.gui_components.GuiTestDataModule", session["datamodule"]["target"])
            self.assertEqual("tests.fixtures.gui_components.GuiTestLoss", session["loss"]["target"])
            self.assertEqual("prediction", session["components"][0]["name"])
            self.assertEqual(0.001, session["raw_overrides"]["task"]["optimizer"]["lr"])
            self.assertEqual(["prediction"], session["task"]["freeze"]["modules"])
            self.assertEqual("${paths.result_root}/prediction.ckpt", session["task"]["init_components"]["prediction"]["checkpoint"])
            self.assertNotIn("freeze", session["raw_overrides"]["task"])
            self.assertNotIn("init_components", session["raw_overrides"]["task"])
            self.assertFalse((work_dir / "config-draft.json").exists())
            self.assertFalse((work_dir / "layout.json").exists())
            self.assertFalse((work_dir / "import-diagnostics.json").exists())

    def test_cli_prints_import_session_json_to_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "source.yaml"
            config_path.write_text(
                """
components:
  prediction:
    _target_: tests.fixtures.gui_components.PredictionEmitterForGuiTest
    outputs:
      result: pred.result
""",
                encoding="utf-8",
            )

            result = subprocess.run(
                [sys.executable, str(CLI_PATH), "--config", str(config_path)],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(0, result.returncode, result.stderr)
            payload = json.loads(result.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual("gui.session.v1", payload["session"]["schema_version"])
            self.assertEqual([], payload["diagnostics"])


if __name__ == "__main__":
    unittest.main()
