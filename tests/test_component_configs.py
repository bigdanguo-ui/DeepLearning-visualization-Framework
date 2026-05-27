from __future__ import annotations

import unittest
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
TRAIN_CONFIGS = ("vae_2dfield", "vae_2dtopo", "vae_3d", "vae_3d_occ", "vae_3d_surface2surface", "EDM")
EXPECTED_COMPONENTS = {
    "vae_2dfield": ("vae_encoder", "vae_decoder"),
    "vae_2dtopo": ("vae_encoder", "vae_decoder"),
    "vae_3d": ("vae_encoder", "vae_decoder"),
    "vae_3d_occ": ("vae_encoder", "vae_decoder"),
    "vae_3d_surface2surface": ("vae_encoder", "surface_point_decoder"),
    "EDM": ("vae_encoder", "partial_condition_encoder", "latent_edm_decoder"),
}
TASK_KEYS = ("_target_", "_recursive_", "components", "loss", "optimizer", "freeze", "init_components")
FREEZE_KEYS = ("default", "modules", "trainable_modules")
INIT_COMPONENT_KEYS = {"checkpoint", "strict_load", "source_component"}
PREDICT_KEYS = ("input", "split", "output_dir", "device", "limit", "exports")


class ComponentConfigTests(unittest.TestCase):
    def test_original_training_configs_use_explicit_component_task_shape(self) -> None:
        for config_name in TRAIN_CONFIGS:
            with self.subTest(config=config_name):
                raw_cfg = OmegaConf.load(CONFIG_DIR / f"{config_name}.yaml")
                expected_components = EXPECTED_COMPONENTS[config_name]

                self.assertIn("task", raw_cfg)
                self.assertIn("components", raw_cfg)
                self.assertEqual(expected_components, tuple(raw_cfg.components.keys()))
                self.assertTrue(all(value is not None for value in raw_cfg.components.values()))
                self.assertEqual(TASK_KEYS, tuple(raw_cfg.task.keys()))
                self.assertEqual(FREEZE_KEYS, tuple(raw_cfg.task.freeze.keys()))
                self.assertLessEqual(set(raw_cfg.task.init_components.keys()), set(raw_cfg.components.keys()))
                for component_name, init_cfg in raw_cfg.task.init_components.items():
                    self.assertIn(component_name, raw_cfg.components)
                    self.assertIn("checkpoint", init_cfg)
                    self.assertLessEqual(set(init_cfg.keys()), INIT_COMPONENT_KEYS)
                for field_name in ("modules", "trainable_modules"):
                    self.assertLessEqual(set(raw_cfg.task.freeze[field_name]), set(raw_cfg.components.keys()) | {"all"})

                with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
                    cfg = compose(config_name=config_name)

                self.assertEqual("framework.component_task.ComponentTask", cfg.task._target_)
                self.assertEqual(expected_components, tuple(cfg.components.keys()))
                self.assertEqual(PREDICT_KEYS, tuple(cfg.predict.keys()))
                self.assertIsNone(cfg.predict.input)
                self.assertEqual("val", cfg.predict.split)
                self.assertEqual("auto", cfg.predict.device)
                self.assertIsNone(cfg.predict.limit)
                self.assertIsInstance(OmegaConf.to_container(cfg.predict.exports, resolve=True), dict)

    def test_component_training_configs_compute_one_small_loss(self) -> None:
        _install_fake_lightning()

        cases = {
            "vae_2dfield": (
                _small_vae_2d_overrides(),
                {
                    "edge_point": torch.randn(2, 6, 2),
                    "shape_point": torch.randn(2, 8, 2),
                    "gvd_point": torch.randn(2, 6, 2),
                    "query_points": torch.randn(2, 5, 2),
                    "sdf": torch.randn(2, 5),
                    "udf": torch.rand(2, 5),
                    "occ": torch.randint(0, 2, (2, 5)).float(),
                },
            ),
            "vae_2dtopo": (
                [
                    *_small_vae_2d_overrides(include_decoder=False),
                    "task.init_components.vae_encoder.checkpoint=null",
                    "task.loss.pad_id=0",
                    "components.vae_decoder.d_model=16",
                    "components.vae_decoder.vocab_size=20",
                    "components.vae_decoder.max_seq_len=6",
                    "components.vae_decoder.heads=1",
                    "components.vae_decoder.d_head=8",
                    "components.vae_decoder.ff_mult=2",
                    "components.vae_decoder.drop_path_rate=0.0",
                ],
                {
                    "edge_point": torch.randn(2, 6, 2),
                    "shape_point": torch.randn(2, 8, 2),
                    "gvd_point": torch.randn(2, 6, 2),
                    "edge_topology_tokens": torch.randint(0, 20, (2, 6)).long(),
                },
            ),
            "vae_3d": (
                _small_surface_vae_3d_overrides(),
                {
                    "pts_surface": torch.randn(2, 8, 3),
                    "pts_uniform": torch.randn(2, 5, 3),
                    "pts_nearSurface": torch.randn(2, 6, 3),
                    "occ_uniform": torch.randint(0, 2, (2, 5)).float(),
                    "occ_nearSurface": torch.randint(0, 2, (2, 6)).float(),
                },
            ),
            "vae_3d_occ": (
                [
                    *_small_surface_vae_3d_overrides(prefix="components.vae_encoder", include_decoder=False),
                    "components.vae_decoder.d_model=16",
                    "components.vae_decoder.latent_length=4",
                    "components.vae_decoder.latent_dim=4",
                    "components.vae_decoder.shape_feature_depth=1",
                    "components.vae_decoder.heads=1",
                    "components.vae_decoder.d_head=8",
                    "components.vae_decoder.point_embed_hidden_dim=12",
                    "components.vae_decoder.ff_mult=2",
                    "components.vae_decoder.drop_path_rate=0.0",
                ],
                {
                    "pts_surface": torch.randn(2, 8, 3),
                    "pts_uniform": torch.randn(2, 5, 3),
                    "occ_uniform": torch.randint(0, 2, (2, 5)).float(),
                    "pts_nearSurface": torch.randn(2, 6, 3),
                    "occ_nearSurface": torch.randint(0, 2, (2, 6)).float(),
                },
            ),
            "vae_3d_surface2surface": (
                [
                    *_small_surface_vae_3d_overrides(prefix="components.vae_encoder", include_decoder=False),
                    *_small_surface_point_decoder_overrides(),
                ],
                {
                    "pts_surface": torch.randn(2, 8, 3),
                },
            ),
            "EDM": (
                [
                    *_small_surface_vae_3d_overrides(prefix="components.vae_encoder", include_decoder=False),
                    "task.init_components.vae_encoder.checkpoint=null",
                    "task.init_components.vae_encoder.strict_load=false",
                    "components.partial_condition_encoder.hidden_dim=16",
                    "components.partial_condition_encoder.latent_dim=4",
                    "components.partial_condition_encoder.num_latent_tokens=4",
                    "components.partial_condition_encoder.point_embed_hidden_dim=12",
                    "components.partial_condition_encoder.depth=0",
                    "components.partial_condition_encoder.num_heads=1",
                    "components.partial_condition_encoder.d_head=8",
                    "components.partial_condition_encoder.ff_mult=2",
                    "components.partial_condition_encoder.drop_path_rate=0.0",
                    "components.latent_edm_decoder.n_latents=4",
                    "components.latent_edm_decoder.channels=4",
                    "components.latent_edm_decoder.d_model=16",
                    "components.latent_edm_decoder.depth=1",
                    "components.latent_edm_decoder.heads=1",
                    "components.latent_edm_decoder.d_head=8",
                    "components.latent_edm_decoder.ff_mult=2",
                    "components.latent_edm_decoder.drop_path_rate=0.0",
                    "components.latent_edm_decoder.time_embedding_channels=8",
                    "components.latent_edm_decoder.time_embedding_max_positions=10000.0",
                    "components.latent_edm_decoder.time_embedding_endpoint=false",
                    "components.latent_edm_decoder.sigma_min=0.0",
                    "components.latent_edm_decoder.sigma_max=10.0",
                    "components.latent_edm_decoder.sigma_data=1.0",
                    "components.latent_edm_decoder.use_fp16=false",
                    "components.latent_edm_decoder.P_mean=-1.2",
                    "components.latent_edm_decoder.P_std=1.2",
                ],
                {
                    "pts_surface": torch.randn(2, 8, 3),
                    "input_partialPC": torch.randn(2, 8, 3),
                },
            ),
        }

        for config_name, (overrides, batch) in cases.items():
            with self.subTest(config=config_name):
                with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
                    cfg = compose(config_name=config_name, overrides=overrides)

                task = instantiate(cfg.task)
                task.eval()

                with torch.no_grad():
                    metrics = task.compute_metrics(batch)

                self.assertIn("loss", metrics)
                self.assertTrue(torch.isfinite(metrics["loss"]))

    def test_component_task_loads_legacy_vae2d_checkpoint_keys(self) -> None:
        _install_fake_lightning()

        with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
            cfg = compose(
                config_name="vae_2dtopo",
                    overrides=[
                        *_small_vae_2d_overrides(include_decoder=False),
                        "task.init_components.vae_encoder.checkpoint=null",
                        "components.vae_decoder.d_model=16",
                        "components.vae_decoder.vocab_size=20",
                    "components.vae_decoder.max_seq_len=6",
                    "components.vae_decoder.heads=1",
                    "components.vae_decoder.d_head=8",
                    "components.vae_decoder.ff_mult=2",
                    "components.vae_decoder.drop_path_rate=0.0",
                ],
            )

        source_task = instantiate(cfg.task)
        target_key = "component_modules.vae_encoder.point_embed.mlp.0.weight"
        expected = torch.full_like(source_task.state_dict()[target_key], 0.25)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "legacy.ckpt"
            torch.save({"state_dict": {"net.point_embed.mlp.0.weight": expected}}, ckpt_path)

            with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
                load_cfg = compose(
                    config_name="vae_2dtopo",
                    overrides=[
                        *_small_vae_2d_overrides(include_decoder=False),
                        "components.vae_decoder.d_model=16",
                        "components.vae_decoder.vocab_size=20",
                        "components.vae_decoder.max_seq_len=6",
                        "components.vae_decoder.heads=1",
                        "components.vae_decoder.d_head=8",
                        "components.vae_decoder.ff_mult=2",
                        "components.vae_decoder.drop_path_rate=0.0",
                    ],
                )
            load_cfg.task.init_components.vae_encoder.checkpoint = str(ckpt_path)

            loaded_task = instantiate(load_cfg.task)

        self.assertTrue(torch.equal(expected, loaded_task.state_dict()[target_key]))

    def test_edm_component_task_loads_init_checkpoint_and_freezes_encoder(self) -> None:
        _install_fake_lightning()

        overrides = _small_edm_overrides()
        with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
            cfg = compose(config_name="EDM", overrides=overrides)

        source_task = instantiate(cfg.task)
        target_key = "component_modules.vae_encoder.point_embed.mlp.weight"
        expected = torch.full_like(source_task.state_dict()[target_key], 0.75)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "edm_encoder.ckpt"
            torch.save({"state_dict": {target_key: expected}}, ckpt_path)

            with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
                load_cfg = compose(
                    config_name="EDM",
                    overrides=[
                        override
                        for override in overrides
                        if not override.startswith("task.init_components.vae_encoder.checkpoint=")
                    ],
                )
            load_cfg.task.init_components.vae_encoder.checkpoint = str(ckpt_path)
            load_cfg.task.init_components.vae_encoder.strict_load = False

            loaded_task = instantiate(load_cfg.task)

        self.assertTrue(torch.equal(expected, loaded_task.state_dict()[target_key]))
        self.assertTrue(
            all(not param.requires_grad for param in loaded_task.component_modules["vae_encoder"].parameters())
        )
        self.assertTrue(
            any(param.requires_grad for param in loaded_task.component_modules["latent_edm_decoder"].parameters())
        )
        trainable_param_ids = {id(param) for param in loaded_task.parameters() if param.requires_grad}
        encoder_param_ids = {id(param) for param in loaded_task.component_modules["vae_encoder"].parameters()}
        self.assertTrue(trainable_param_ids.isdisjoint(encoder_param_ids))

    def test_component_init_checkpoint_must_match_at_least_one_tensor(self) -> None:
        _install_fake_lightning()

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "empty_match.ckpt"
            torch.save({"state_dict": {"unrelated.weight": torch.ones(2, 2)}}, ckpt_path)

            with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
                cfg = compose(
                    config_name="vae_2dtopo",
                    overrides=[
                        *_small_vae_2d_overrides(include_decoder=False),
                        "components.vae_decoder.d_model=16",
                        "components.vae_decoder.vocab_size=20",
                        "components.vae_decoder.max_seq_len=6",
                        "components.vae_decoder.heads=1",
                        "components.vae_decoder.d_head=8",
                        "components.vae_decoder.ff_mult=2",
                        "components.vae_decoder.drop_path_rate=0.0",
                        f"task.init_components.vae_encoder.checkpoint={ckpt_path.as_posix()}",
                    ],
                )

            with self.assertRaisesRegex(Exception, "did not contain any tensors matching component"):
                instantiate(cfg.task)

    def test_component_init_checkpoint_can_load_from_source_component_name(self) -> None:
        _install_fake_lightning()

        expected = torch.full((1, 2, 3), 0.5)
        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "renamed_component.ckpt"
            torch.save(
                {"state_dict": {"component_modules.old_prediction.points": expected}},
                ckpt_path,
            )
            task_cfg = OmegaConf.create(
                {
                    "_target_": "framework.component_task.ComponentTask",
                    "_recursive_": False,
                    "components": {
                        "new_prediction": {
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
                    "init_components": {
                        "new_prediction": {
                            "checkpoint": str(ckpt_path),
                            "strict_load": True,
                            "source_component": "old_prediction",
                        }
                    },
                }
            )

            task = instantiate(task_cfg)

        loaded = task.component_modules["new_prediction"].state_dict()["points"]
        self.assertTrue(torch.equal(expected, loaded))

    def test_latent_edm_sampler_generates_latent_without_target_latent(self) -> None:
        from model.components.edm import LatentEDMSampler

        sampler = LatentEDMSampler(
            n_latents=4,
            channels=4,
            d_model=16,
            depth=0,
            heads=1,
            d_head=8,
            ff_mult=2,
            drop_path_rate=0.0,
            time_embedding_channels=8,
            sigma_min=0.0,
            sigma_max=1.0,
            sigma_data=1.0,
            num_steps=2,
        )

        with torch.no_grad():
            outputs = sampler({"condition": torch.randn(2, 4, 4)})

        self.assertEqual((2, 4, 4), tuple(outputs["pred_latent"].shape))
        self.assertTrue(torch.isfinite(outputs["pred_latent"]).all())

    def test_latent_edm_sampler_loads_old_decoder_checkpoint_keys(self) -> None:
        _install_fake_lightning()
        from model.components.edm import LatentEDMDecoder

        decoder = LatentEDMDecoder(
            n_latents=4,
            channels=4,
            d_model=16,
            depth=0,
            heads=1,
            d_head=8,
            ff_mult=2,
            drop_path_rate=0.0,
            time_embedding_channels=8,
            sigma_min=0.0,
            sigma_max=1.0,
            sigma_data=1.0,
        )
        decoder_state = decoder.state_dict()
        target_key = "net.backbone.output_norm.weight"
        expected = torch.full_like(decoder_state[target_key], 0.5)
        decoder_state[target_key] = expected

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "old_decoder.ckpt"
            torch.save(
                {
                    "state_dict": {
                        f"component_modules.latent_edm_decoder.{key}": value
                        for key, value in decoder_state.items()
                    }
                },
                ckpt_path,
            )
            task_cfg = OmegaConf.create(
                {
                    "_target_": "framework.component_task.ComponentTask",
                    "_recursive_": False,
                    "components": {
                        "latent_edm_decoder": {
                            "_target_": "model.components.edm.LatentEDMSampler",
                            "inputs": {"condition": "cond.latent"},
                            "outputs": {"pred_latent": "pred.latent"},
                            "n_latents": 4,
                            "channels": 4,
                            "d_model": 16,
                            "depth": 0,
                            "heads": 1,
                            "d_head": 8,
                            "ff_mult": 2,
                            "drop_path_rate": 0.0,
                            "time_embedding_channels": 8,
                            "sigma_min": 0.0,
                            "sigma_max": 1.0,
                            "sigma_data": 1.0,
                            "num_steps": 2,
                        }
                    },
                    "loss": {
                        "_target_": "model.losses.StateValueLoss",
                        "loss_path": "pred.latent",
                    },
                    "optimizer": {"lr": 1.0e-4, "weight_decay": 0.0},
                    "freeze": {"default": False, "modules": [], "trainable_modules": []},
                    "init_components": {
                        "latent_edm_decoder": {
                            "checkpoint": str(ckpt_path),
                            "strict_load": True,
                        }
                    },
                }
            )

            task = instantiate(task_cfg)

        loaded = task.component_modules["latent_edm_decoder"].state_dict()[target_key]
        self.assertTrue(torch.equal(expected, loaded))

def _install_fake_lightning() -> None:
    if "lightning" in sys.modules:
        return

    class FakeLightningModule(nn.Module):
        def save_hyperparameters(self, *args, **kwargs) -> None:
            return None

        def log(self, *args, **kwargs) -> None:
            return None

    fake_lightning = types.ModuleType("lightning")
    fake_lightning.LightningModule = FakeLightningModule
    sys.modules["lightning"] = fake_lightning


def _small_vae_2d_overrides(include_decoder: bool = True) -> list[str]:
    overrides = [
        "components.vae_encoder.d_model=16",
        "components.vae_encoder.latent_length=4",
        "components.vae_encoder.latent_num=4",
        "components.vae_encoder.encoder_depth=1",
        "components.vae_encoder.fusion_depth=1",
        "components.vae_encoder.heads=1",
        "components.vae_encoder.d_head=8",
        "components.vae_encoder.point_embed_hidden_dim=8",
        "components.vae_encoder.ff_mult=2",
        "components.vae_encoder.drop_path_rate=0.0",
    ]
    if include_decoder:
        overrides.extend([
        "components.vae_decoder.d_model=16",
        "components.vae_decoder.point_embed_hidden_dim=8",
        ])
    return overrides


if __name__ == "__main__":
    unittest.main()


def _small_vae_3d_overrides(prefix: str = "components.vae_encoder", include_decoder: bool = True) -> list[str]:
    overrides = [
        f"{prefix}.depth=1",
        f"{prefix}.latent_length=4",
        f"{prefix}.latent_dim=4",
        f"{prefix}.point_embed_hidden_dim=12",
        f"{prefix}.d_model=16",
        f"{prefix}.heads=1",
        f"{prefix}.d_head=8",
        f"{prefix}.ff_mult=2",
        f"{prefix}.drop_path_rate=0.0",
    ]
    if include_decoder:
        overrides.extend([
        "components.vae_decoder.d_model=16",
        "components.vae_decoder.point_embed_hidden_dim=12",
        ])
    return overrides


def _small_surface_vae_3d_overrides(prefix: str = "components.vae_encoder", include_decoder: bool = True) -> list[str]:
    overrides = [
        f"{prefix}.latent_length=4",
        f"{prefix}.latent_dim=4",
        f"{prefix}.point_embed_hidden_dim=12",
        f"{prefix}.d_model=16",
        f"{prefix}.ff_mult=2",
        f"{prefix}.drop_path_rate=0.0",
    ]
    if include_decoder:
        overrides.extend([
        "components.vae_decoder.d_model=16",
        "components.vae_decoder.latent_length=4",
        "components.vae_decoder.latent_dim=4",
        "components.vae_decoder.shape_feature_depth=1",
        "components.vae_decoder.heads=1",
        "components.vae_decoder.d_head=8",
        "components.vae_decoder.point_embed_hidden_dim=12",
        "components.vae_decoder.ff_mult=2",
        "components.vae_decoder.drop_path_rate=0.0",
        ])
    return overrides


def _small_surface_point_decoder_overrides(prefix: str = "components.surface_point_decoder") -> list[str]:
    return [
        f"{prefix}.d_model=16",
        f"{prefix}.latent_length=4",
        f"{prefix}.latent_dim=4",
        f"{prefix}.shape_feature_depth=1",
        f"{prefix}.num_points=5",
        f"{prefix}.depth=1",
        f"{prefix}.heads=1",
        f"{prefix}.d_head=8",
        f"{prefix}.ff_mult=2",
        f"{prefix}.drop_path_rate=0.0",
    ]


def _small_edm_overrides() -> list[str]:
    return [
        *_small_surface_vae_3d_overrides(prefix="components.vae_encoder", include_decoder=False),
        "task.init_components.vae_encoder.checkpoint=null",
        "task.init_components.vae_encoder.strict_load=false",
        "components.partial_condition_encoder.hidden_dim=16",
        "components.partial_condition_encoder.latent_dim=4",
        "components.partial_condition_encoder.num_latent_tokens=4",
        "components.partial_condition_encoder.point_embed_hidden_dim=12",
        "components.partial_condition_encoder.depth=0",
        "components.partial_condition_encoder.num_heads=1",
        "components.partial_condition_encoder.d_head=8",
        "components.partial_condition_encoder.ff_mult=2",
        "components.partial_condition_encoder.drop_path_rate=0.0",
        "components.latent_edm_decoder.n_latents=4",
        "components.latent_edm_decoder.channels=4",
        "components.latent_edm_decoder.d_model=16",
        "components.latent_edm_decoder.depth=1",
        "components.latent_edm_decoder.heads=1",
        "components.latent_edm_decoder.d_head=8",
        "components.latent_edm_decoder.ff_mult=2",
        "components.latent_edm_decoder.drop_path_rate=0.0",
        "components.latent_edm_decoder.time_embedding_channels=8",
        "components.latent_edm_decoder.time_embedding_max_positions=10000.0",
        "components.latent_edm_decoder.time_embedding_endpoint=false",
        "components.latent_edm_decoder.sigma_min=0.0",
        "components.latent_edm_decoder.sigma_max=10.0",
        "components.latent_edm_decoder.sigma_data=1.0",
        "components.latent_edm_decoder.use_fp16=false",
        "components.latent_edm_decoder.P_mean=-1.2",
        "components.latent_edm_decoder.P_std=1.2",
    ]
