from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf

from framework.gui_config_compile import compile_gui_config


REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "tools" / "compile_gui_config.py"


class GuiConfigCompileTests(unittest.TestCase):
    def test_compile_session_writes_only_final_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            work_dir = Path(tmp_dir)
            config_path = work_dir / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "visual_occ_test",
                    },
                    "experiment": {
                        "name": "visual_occ_test",
                        "display_name": "可视化 OCC 测试",
                    },
                    "datamodule": {
                        "target": "tests.fixtures.gui_components.GuiTestDataModule",
                        "params": {},
                    },
                    "loss": {
                        "target": "tests.fixtures.gui_components.GuiTestLoss",
                        "params": {"prediction_path": "pred.result"},
                    },
                    "components": [
                        {
                            "name": "prediction",
                            "target": "tests.fixtures.gui_components.PredictionEmitterForGuiTest",
                            "order": 0,
                            "enabled": True,
                            "params": {},
                            "inputs": {},
                            "outputs": {"result": "pred.result"},
                        }
                    ],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(0, result.exit_code)
            self.assertEqual([], result.diagnostics)
            self.assertTrue(config_path.is_file())
            self.assertFalse((work_dir / "graph.json").exists())
            self.assertFalse((work_dir / "compile-diagnostics.json").exists())
            self.assertFalse((work_dir / "config-draft.json").exists())

            compiled = OmegaConf.load(config_path)
            self.assertEqual(["base_train", "_self_"], list(compiled.defaults))
            self.assertEqual("visual_occ_test", compiled.experiment.name)
            self.assertEqual(
                "tests.fixtures.gui_components.PredictionEmitterForGuiTest",
                compiled.components.prediction._target_,
            )
            self.assertEqual("pred.result", compiled.components.prediction.outputs.result)
            self.assertTrue(compiled.components.prediction.enabled)
            self.assertEqual("framework.component_task.ComponentTask", compiled.task._target_)
            self.assertEqual("tests.fixtures.gui_components.GuiTestLoss", compiled.task.loss._target_)

    def test_cli_reads_session_from_stdin_and_returns_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"
            session = {
                "schema_version": "gui.session.v1",
                "metadata": {
                    "experiment_name": "cli_visual_test",
                    "base_config_path": "configs/base_train.yaml",
                },
                "datamodule": {
                    "target": "tests.fixtures.gui_components.GuiTestDataModule",
                    "params": {},
                },
                "loss": {
                    "target": "tests.fixtures.gui_components.GuiTestLoss",
                    "params": {"prediction_path": "pred.result"},
                },
                "components": [
                    {
                        "name": "prediction",
                        "target": "tests.fixtures.gui_components.PredictionEmitterForGuiTest",
                        "order": 0,
                        "params": {},
                        "inputs": {},
                        "outputs": {"result": "pred.result"},
                    }
                ],
            }

            result = subprocess.run(
                [sys.executable, str(CLI_PATH), "--session", "-", "--out", str(config_path)],
                input=json.dumps(session, ensure_ascii=False),
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(0, result.returncode, result.stderr)
            payload = json.loads(result.stdout)
            self.assertTrue(payload["ok"])
            self.assertEqual([], payload["diagnostics"])
            self.assertIn("configYaml", payload["files"])
            self.assertTrue(config_path.is_file())

    def test_invalid_experiment_name_returns_diagnostics_without_config_or_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            work_dir = Path(tmp_dir)
            config_path = work_dir / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "中文 实验",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "components": [],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(1, result.exit_code)
            self.assertFalse(config_path.exists())
            self.assertFalse((work_dir / "compile-diagnostics.json").exists())
            self.assertEqual("InvalidExperimentName", result.diagnostics[0]["code"])
            self.assertEqual("metadata.experiment_name", result.diagnostics[0]["path"])

    def test_compile_requires_datamodule_and_loss_for_training_config(self) -> None:
        result = compile_gui_config(
            session={
                "schema_version": "gui.session.v1",
                "metadata": {"experiment_name": "missing_required_nodes"},
                "components": [],
            },
            out_path=Path("unused.yaml"),
            project_root=REPO_ROOT,
        )

        self.assertEqual(1, result.exit_code)
        self.assertEqual(["MissingDataModule", "MissingTaskLoss"], [item["code"] for item in result.diagnostics])

    def test_windows_reserved_experiment_name_with_extension_is_invalid(self) -> None:
        result = compile_gui_config(
            session={
                "schema_version": "gui.session.v1",
                "metadata": {"experiment_name": "CON.txt"},
                "components": [],
            },
            out_path=Path("unused.yaml"),
            project_root=REPO_ROOT,
        )

        self.assertEqual(1, result.exit_code)
        self.assertEqual("InvalidExperimentName", result.diagnostics[0]["code"])

    def test_validation_error_does_not_overwrite_existing_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            work_dir = Path(tmp_dir)
            config_path = work_dir / "config.yaml"
            previous_config = "previous: true\n"
            config_path.write_text(previous_config, encoding="utf-8")

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "graph_error_test",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "components": [
                        {
                            "name": "consumer",
                            "target": "tests.fixtures.gui_components.LatentConsumerForGuiTest",
                            "order": 0,
                            "inputs": {"latent": "vae.missing_latent"},
                            "outputs": {"result": "pred.result"},
                        }
                    ],
                    "datamodule": {
                        "target": "tests.fixtures.gui_components.GuiTestDataModule",
                        "params": {},
                    },
                    "loss": {
                        "target": "tests.fixtures.gui_components.GuiTestLoss",
                        "params": {"prediction_path": "pred.result"},
                    },
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(1, result.exit_code)
            self.assertEqual(previous_config, config_path.read_text(encoding="utf-8"))
            self.assertEqual("MissingInputSource", result.diagnostics[0]["code"])
            self.assertFalse((work_dir / "graph.json").exists())

    def test_unknown_component_target_returns_diagnostics_instead_of_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "unknown_target_test",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "components": [
                        {
                            "name": "broken.component",
                            "target": "tests.fixtures.gui_components.DoesNotExist",
                            "order": 0,
                            "inputs": {},
                            "outputs": {},
                        }
                    ],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(1, result.exit_code)
            self.assertFalse(config_path.exists())
            self.assertEqual("UnknownComponentTarget", result.diagnostics[0]["code"])
            self.assertEqual("broken.component", result.diagnostics[0]["component"])

    def test_unknown_component_param_is_rejected_before_writing_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "unknown_param_test",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "components": [
                        {
                            "name": "surface.point_embed",
                            "target": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                            "order": 0,
                            "params": {"hidden_dim": 32},
                            "inputs": {"points": "batch.pts_surface"},
                            "outputs": {"tokens": "vae.surface_tokens"},
                        }
                    ],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(1, result.exit_code)
            self.assertFalse(config_path.exists())
            self.assertEqual("UnknownComponentParam", result.diagnostics[0]["code"])
            self.assertEqual("components.surface.point_embed.params.hidden_dim", result.diagnostics[0]["path"])

    def test_compile_session_with_datamodule_loss_and_topological_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "loss_compile_test",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "raw_overrides": {
                        "task": {
                            "optimizer": {"lr": 0.001, "weight_decay": 0.01},
                        }
                    },
                    "datamodule": {
                        "target": "tests.fixtures.gui_components.GuiTestDataModule",
                        "params": {},
                    },
                    "loss": {
                        "target": "tests.fixtures.gui_components.GuiTestLoss",
                        "params": {"prediction_path": "pred.result"},
                    },
                    "components": [
                        {
                            "name": "consumer",
                            "target": "tests.fixtures.gui_components.LatentConsumerForGuiTest",
                            "order": 0,
                            "inputs": {"latent": "vae.latent"},
                            "outputs": {"result": "pred.result"},
                        },
                        {
                            "name": "latent_source",
                            "target": "tests.fixtures.gui_components.LatentEmitterForGuiTest",
                            "order": 1,
                            "inputs": {},
                            "outputs": {"latent": "vae.latent"},
                        },
                    ],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(0, result.exit_code)
            compiled = OmegaConf.load(config_path)
            self.assertEqual(["latent_source", "consumer"], list(compiled.components.keys()))
            self.assertEqual("tests.fixtures.gui_components.GuiTestDataModule", compiled.datamodule._target_)
            self.assertEqual("tests.fixtures.gui_components.GuiTestLoss", compiled.task.loss._target_)
            self.assertEqual(0.001, compiled.task.optimizer.lr)

    def test_compile_session_writes_freeze_and_component_init_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "config.yaml"

            result = compile_gui_config(
                session={
                    "schema_version": "gui.session.v1",
                    "metadata": {
                        "experiment_name": "component_training_controls",
                        "base_config_path": "configs/base_train.yaml",
                    },
                    "loss": {
                        "target": "tests.fixtures.gui_components.GuiTestLoss",
                        "params": {"prediction_path": "pred.result"},
                    },
                    "datamodule": {
                        "target": "tests.fixtures.gui_components.GuiTestDataModule",
                        "params": {},
                    },
                    "task": {
                        "freeze": {
                            "default": False,
                            "modules": ["prediction"],
                            "trainable_modules": [],
                        },
                        "init_components": {
                            "prediction": {
                                "checkpoint": "${paths.result_root}/prediction.ckpt",
                                "strict_load": False,
                                "source_component": "old_prediction",
                            }
                        },
                    },
                    "components": [
                        {
                            "name": "prediction",
                            "target": "tests.fixtures.gui_components.PredictionEmitterForGuiTest",
                            "order": 0,
                            "inputs": {},
                            "outputs": {"result": "pred.result"},
                        }
                    ],
                },
                out_path=config_path,
                project_root=REPO_ROOT,
            )

            self.assertEqual(0, result.exit_code)
            compiled = OmegaConf.load(config_path)
            compiled_plain = OmegaConf.to_container(compiled, resolve=False)
            self.assertFalse(compiled.task.freeze.default)
            self.assertEqual(["prediction"], list(compiled.task.freeze.modules))
            self.assertEqual([], list(compiled.task.freeze.trainable_modules))
            self.assertEqual(
                "${paths.result_root}/prediction.ckpt",
                compiled_plain["task"]["init_components"]["prediction"]["checkpoint"],
            )
            self.assertFalse(compiled_plain["task"]["init_components"]["prediction"]["strict_load"])
            self.assertEqual(
                "old_prediction",
                compiled_plain["task"]["init_components"]["prediction"]["source_component"],
            )

    def test_invalid_component_name_and_reserved_output_are_rejected(self) -> None:
        result = compile_gui_config(
            session={
                "schema_version": "gui.session.v1",
                "metadata": {"experiment_name": "invalid_component_test"},
                "components": [
                    {
                        "name": "中文 component",
                        "target": "tests.fixtures.gui_components.PredictionEmitterForGuiTest",
                        "order": 0,
                        "inputs": {},
                        "outputs": {"result": "batch.bad"},
                    }
                ],
            },
            out_path=Path("unused.yaml"),
            project_root=REPO_ROOT,
        )

        self.assertEqual(1, result.exit_code)
        self.assertIn("InvalidComponentName", [item["code"] for item in result.diagnostics])
        self.assertIn("ReservedComponentPath", [item["code"] for item in result.diagnostics])

    def test_raw_override_conflict_is_rejected(self) -> None:
        result = compile_gui_config(
            session={
                "schema_version": "gui.session.v1",
                "metadata": {"experiment_name": "raw_conflict_test"},
                "raw_overrides": {
                    "components": {
                        "other": {"_target_": "tests.fixtures.gui_components.PredictionEmitterForGuiTest"}
                    }
                },
                "datamodule": {
                    "target": "tests.fixtures.gui_components.GuiTestDataModule",
                    "params": {},
                },
                "loss": {
                    "target": "tests.fixtures.gui_components.GuiTestLoss",
                    "params": {"prediction_path": "pred.result"},
                },
                "components": [],
            },
            out_path=Path("unused.yaml"),
            project_root=REPO_ROOT,
        )

        self.assertEqual(1, result.exit_code)
        self.assertEqual("RawOverrideConflict", result.diagnostics[0]["code"])

    def test_raw_override_task_training_controls_conflict_is_rejected(self) -> None:
        result = compile_gui_config(
            session={
                "schema_version": "gui.session.v1",
                "metadata": {"experiment_name": "raw_training_conflict_test"},
                "raw_overrides": {
                    "task": {
                        "freeze": {"default": True, "modules": [], "trainable_modules": []},
                    }
                },
                "datamodule": {
                    "target": "tests.fixtures.gui_components.GuiTestDataModule",
                    "params": {},
                },
                "loss": {
                    "target": "tests.fixtures.gui_components.GuiTestLoss",
                    "params": {"prediction_path": "pred.result"},
                },
                "components": [],
            },
            out_path=Path("unused.yaml"),
            project_root=REPO_ROOT,
        )

        self.assertEqual(1, result.exit_code)
        self.assertEqual("RawOverrideConflict", result.diagnostics[0]["code"])
        self.assertEqual("raw_overrides.task.freeze", result.diagnostics[0]["path"])


if __name__ == "__main__":
    unittest.main()
