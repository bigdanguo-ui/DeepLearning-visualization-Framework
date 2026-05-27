from __future__ import annotations

import unittest
from pathlib import Path

from omegaconf import OmegaConf

from framework.gui_export import build_graph_document

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
TRAIN_CONFIGS = ("vae_2dfield", "vae_2dtopo", "vae_3d", "vae_3d_occ", "vae_3d_surface2surface", "EDM")
TEST_DATAMODULE = OmegaConf.create({"_target_": "tests.fixtures.gui_components.GuiTestDataModule"})


class GuiExportTests(unittest.TestCase):
    def test_direct_components_export_graph_nodes_ports_and_batch_edge(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "batch.pts_surface"},
                    "outputs": {"tokens": "vae.surface_tokens"},
                    "d_model": 16,
                }
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("gui.graph.v1", graph["schema_version"])
        self.assertEqual("configs/test.yaml", graph["metadata"]["config_path"])
        self.assertEqual([], graph["groups"])
        self.assertEqual([], graph["diagnostics"])
        datamodule_node = next(node for node in graph["nodes"] if node["id"] == "datamodule")
        self.assertEqual("tests.fixtures.gui_components.GuiTestDataModule", datamodule_node["target"])
        self.assertEqual("pts_surface", datamodule_node["outputs"][0]["name"])
        component_node = next(node for node in graph["nodes"] if node["id"] == "surface.point_embed")
        self.assertEqual("tests.fixtures.gui_components.PointEmbedForGuiTest", component_node["target"])
        self.assertEqual({"d_model": 16}, component_node["params"])
        self.assertEqual(
            {
                "sections": [
                    {
                        "name": "point embedding",
                        "role": "embedding",
                        "params": ["d_model"],
                        "repeat_from": None,
                        "description": "project points into tokens",
                    }
                ]
            },
            component_node["structure"],
        )
        self.assertEqual("points", component_node["inputs"][0]["name"])
        self.assertEqual("batch.pts_surface", component_node["inputs"][0]["path"])
        self.assertEqual(["B", "N", 3], component_node["inputs"][0]["spec"]["shape"])
        self.assertEqual("tokens", component_node["outputs"][0]["name"])
        self.assertEqual("vae.surface_tokens", component_node["outputs"][0]["path"])
        self.assertEqual(["C == d_model"], component_node["outputs"][0]["spec"]["constraints"])
        self.assertEqual(
            {
                "component": "datamodule",
                "port": "pts_surface",
                "path": "batch.pts_surface",
            },
            graph["edges"][0]["source"],
        )
        self.assertEqual("surface.point_embed", graph["edges"][0]["target"]["component"])

    def test_missing_non_batch_input_source_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "vae.missing_points"},
                    "outputs": {"tokens": "vae.surface_tokens"},
                }
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("error", graph["edges"][0]["status"])
        self.assertEqual(["diag-0001"], graph["edges"][0]["diagnostic_ids"])
        self.assertEqual(
            {
                "id": "diag-0001",
                "severity": "error",
                "code": "MissingInputSource",
                "message": "Input path 'vae.missing_points' has no source before component 'surface.point_embed'.",
                "component": "surface.point_embed",
                "port": "points",
                "path": "vae.missing_points",
                "expected": {
                    "role": "point_cloud",
                    "shape": ["B", "N", 3],
                    "dtype": "float32",
                    "constraints": [],
                },
                "actual": None,
            },
            graph["diagnostics"][0],
        )

    def test_duplicate_output_path_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "surface.first_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "batch.pts_surface"},
                    "outputs": {"tokens": "vae.shared_tokens"},
                },
                "surface.second_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "batch.pts_surface"},
                    "outputs": {"tokens": "vae.shared_tokens"},
                },
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("DuplicateOutputPath", graph["diagnostics"][0]["code"])
        self.assertEqual("surface.second_embed", graph["diagnostics"][0]["component"])
        self.assertEqual("tokens", graph["diagnostics"][0]["port"])
        self.assertEqual("vae.shared_tokens", graph["diagnostics"][0]["path"])
        self.assertEqual(
            {"component": "surface.first_embed", "port": "tokens", "path": "vae.shared_tokens"},
            graph["diagnostics"][0]["actual"],
        )

    def test_unknown_input_and_output_ports_are_error_diagnostics(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"wrong_points": "batch.pts_surface"},
                    "outputs": {"wrong_tokens": "vae.surface_tokens"},
                }
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual(
            ["MissingRequiredInput", "UnknownInputPort", "MissingRequiredOutput", "UnknownOutputPort"],
            [diagnostic["code"] for diagnostic in graph["diagnostics"]],
        )
        self.assertEqual("points", graph["diagnostics"][0]["port"])
        self.assertEqual("wrong_points", graph["diagnostics"][1]["port"])
        self.assertEqual("tokens", graph["diagnostics"][2]["port"])
        self.assertEqual("wrong_tokens", graph["diagnostics"][3]["port"])

    def test_missing_required_input_port_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {},
                    "outputs": {"tokens": "vae.surface_tokens"},
                }
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("MissingRequiredInput", graph["diagnostics"][0]["code"])
        self.assertEqual("surface.point_embed", graph["diagnostics"][0]["component"])
        self.assertEqual("points", graph["diagnostics"][0]["port"])
        self.assertIsNone(graph["diagnostics"][0]["path"])

    def test_incompatible_role_between_connected_ports_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "batch.pts_surface"},
                    "outputs": {"tokens": "vae.shared"},
                },
                "latent.consumer": {
                    "_target_": "tests.fixtures.gui_components.LatentConsumerForGuiTest",
                    "inputs": {"latent": "vae.shared"},
                    "outputs": {"result": "pred.result"},
                },
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("error", graph["edges"][1]["status"])
        self.assertEqual("IncompatibleRole", graph["diagnostics"][0]["code"])
        self.assertEqual("latent.consumer", graph["diagnostics"][0]["component"])
        self.assertEqual("latent", graph["diagnostics"][0]["port"])
        self.assertEqual("latent_tokens", graph["diagnostics"][0]["expected"]["role"])
        self.assertEqual("point_tokens", graph["diagnostics"][0]["actual"]["role"])

    def test_incompatible_dtype_between_connected_ports_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "surface.point_embed": {
                    "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                    "inputs": {"points": "batch.pts_surface"},
                    "outputs": {"tokens": "vae.shared"},
                },
                "surface.int_consumer": {
                    "_target_": "tests.fixtures.gui_components.IntPointTokenConsumerForGuiTest",
                    "inputs": {"tokens": "vae.shared"},
                    "outputs": {"result": "pred.result"},
                },
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("error", graph["edges"][1]["status"])
        self.assertEqual("IncompatibleDType", graph["diagnostics"][0]["code"])
        self.assertEqual("int64", graph["diagnostics"][0]["expected"]["dtype"])
        self.assertEqual("float32", graph["diagnostics"][0]["actual"]["dtype"])

    def test_incompatible_shape_literal_between_connected_ports_is_error_diagnostic(self) -> None:
        components = OmegaConf.create(
            {
                "vector.emit": {
                    "_target_": "tests.fixtures.gui_components.Vector3EmitterForGuiTest",
                    "inputs": {},
                    "outputs": {"vectors": "vae.vectors"},
                },
                "vector.consume": {
                    "_target_": "tests.fixtures.gui_components.Vector4ConsumerForGuiTest",
                    "inputs": {"vectors": "vae.vectors"},
                    "outputs": {"result": "pred.result"},
                },
            }
        )

        graph = build_graph_document(
            components,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual("error", graph["edges"][0]["status"])
        self.assertEqual("IncompatibleShape", graph["diagnostics"][0]["code"])
        self.assertEqual(["B", "N", 4], graph["diagnostics"][0]["expected"]["shape"])
        self.assertEqual(["B", "N", 3], graph["diagnostics"][0]["actual"]["shape"])

    def test_component_template_use_expands_nodes_and_groups_by_prefix(self) -> None:
        components = OmegaConf.create(
            {
                "occ_encoder": {
                    "template": "single_point_embed",
                    "prefix": "occ_encoder",
                    "overrides": {
                        "point_embed.inputs.points": "batch.pts_uniform",
                        "point_embed.outputs.tokens": "occ.tokens",
                    },
                }
            }
        )
        component_templates = OmegaConf.create(
            {
                "single_point_embed": {
                    "components": {
                        "point_embed": {
                            "_target_": "tests.fixtures.gui_components.PointEmbedForGuiTest",
                            "inputs": {"points": "batch.pts_surface"},
                            "outputs": {"tokens": "vae.surface_tokens"},
                        }
                    }
                }
            }
        )

        graph = build_graph_document(
            components,
            datamodule_cfg=TEST_DATAMODULE,
            component_templates=component_templates,
            config_path="configs/test.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual(
            {
                "id": "occ_encoder",
                "kind": "component_template",
                "template": "single_point_embed",
                "prefix": "occ_encoder",
                "node_ids": ["occ_encoder.point_embed"],
            },
            graph["groups"][0],
        )
        point_embed_node = next(node for node in graph["nodes"] if node["id"] == "occ_encoder.point_embed")
        self.assertEqual("occ_encoder.point_embed", point_embed_node["id"])
        self.assertEqual(
            {"name": "single_point_embed", "prefix": "occ_encoder", "stage": "point_embed"},
            point_embed_node["template"],
        )
        self.assertEqual("batch.pts_uniform", point_embed_node["inputs"][0]["path"])
        self.assertEqual("occ.tokens", point_embed_node["outputs"][0]["path"])

    def test_existing_vae3d_occ_config_exports_meaningful_component_interface_specs(self) -> None:
        cfg = OmegaConf.load(CONFIG_DIR / "vae_3d_occ.yaml")

        graph = build_graph_document(
            cfg.components,
            datamodule_cfg=cfg.datamodule,
            loss_cfg=cfg.task.loss,
            config_path="configs/vae_3d_occ.yaml",
            project_root="D:/repo",
            generated_at="2026-05-21T12:00:00+08:00",
        )

        self.assertEqual([], graph["diagnostics"])
        self.assertEqual("datamodule", graph["nodes"][0]["id"])
        self.assertEqual("task.loss", graph["nodes"][-1]["id"])
        decoder_node = next(node for node in graph["nodes"] if node["id"] == "vae_decoder")
        latent_input = next(port for port in decoder_node["inputs"] if port["name"] == "latent")
        self.assertEqual("latent_tokens", latent_input["spec"]["role"])
        self.assertEqual(["B", "L", "D"], latent_input["spec"]["shape"])
        self.assertEqual("float32", latent_input["spec"]["dtype"])
        latent_edge = next(edge for edge in graph["edges"] if edge["target"]["path"] == "vae.latent")
        self.assertEqual("ok", latent_edge["status"])
        loss_edge = next(edge for edge in graph["edges"] if edge["target"]["component"] == "task.loss")
        self.assertEqual("ok", loss_edge["status"])

    def test_existing_training_configs_export_known_component_port_specs(self) -> None:
        for config_name in TRAIN_CONFIGS:
            with self.subTest(config=config_name):
                cfg = OmegaConf.load(CONFIG_DIR / f"{config_name}.yaml")

                graph = build_graph_document(
                    cfg.components,
                    datamodule_cfg=cfg.datamodule,
                    loss_cfg=cfg.task.loss,
                    config_path=f"configs/{config_name}.yaml",
                    project_root="D:/repo",
                    generated_at="2026-05-21T12:00:00+08:00",
                )

                self.assertEqual([], graph["diagnostics"])
                for node in graph["nodes"]:
                    for port in [*node["inputs"], *node["outputs"]]:
                        self.assertNotEqual("unknown", port["spec"]["role"], (config_name, node["id"], port["name"]))
                        self.assertNotEqual("unknown", port["spec"]["dtype"], (config_name, node["id"], port["name"]))


if __name__ == "__main__":
    unittest.main()
