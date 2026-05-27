from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from model.components.base import ModelComponent
from model.components.interface import (
    BatchInterface,
    ComponentInterface,
    ComponentStructure,
    LossInterface,
    StructureSection,
    TensorSpec,
)


class GuiTestDataModule:
    def __init__(
        self,
        root: str,
        loader: dict[str, Any],
        split: str = "train",
        num_surface: int | None = None,
    ) -> None:
        del root, loader, split, num_surface

    @classmethod
    def batch_interface(cls, config: Mapping[str, Any] | None = None) -> BatchInterface:
        del config
        return BatchInterface(
            outputs={
                "pts_surface": TensorSpec("point_cloud", ("B", "N", 3), "float32"),
                "pts_uniform": TensorSpec("query_points", ("B", "Q", 3), "float32"),
                "target_tokens": TensorSpec("point_tokens", ("B", "N", "C"), "float32"),
            }
        )


class GuiTestLoss:
    @classmethod
    def loss_interface(cls, config: Mapping[str, Any] | None = None) -> LossInterface:
        cfg = dict(config or {})
        return LossInterface(
            inputs={
                str(cfg.get("prediction_path", "pred.result")): TensorSpec(
                    "prediction", ("B", "N", "C"), "float32"
                )
            }
        )

    def __init__(self, prediction_path: str = "pred.result") -> None:
        self.prediction_path = prediction_path

    def __call__(self, state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        del state
        return {"loss": torch.zeros(())}


class PointEmbedForGuiTest(ModelComponent):
    interface = ComponentInterface(
        inputs={
            "points": TensorSpec(role="point_cloud", shape=("B", "N", 3), dtype="float32"),
        },
        outputs={
            "tokens": TensorSpec(
                role="point_tokens",
                shape=("B", "N", "C"),
                dtype="float32",
                constraints=("C == d_model",),
            ),
        },
    )
    structure = ComponentStructure(
        sections=(
            StructureSection(
                name="point embedding",
                role="embedding",
                params=("d_model",),
                description="project points into tokens",
            ),
        )
    )

    def __init__(self, d_model: int = 16) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        points = state["points"]
        return {"tokens": torch.zeros(*points.shape[:2], self.d_model)}


class LatentConsumerForGuiTest(ModelComponent):
    interface = ComponentInterface(
        inputs={
            "latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
        outputs={
            "result": TensorSpec(role="prediction", shape=("B", "L", "D"), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        return {"result": state["latent"]}


class IntPointTokenConsumerForGuiTest(ModelComponent):
    interface = ComponentInterface(
        inputs={
            "tokens": TensorSpec(role="point_tokens", shape=("B", "N", "C"), dtype="int64"),
        },
        outputs={
            "result": TensorSpec(role="prediction", shape=("B", "N", "C"), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        return {"result": state["tokens"].float()}


class Vector3EmitterForGuiTest(ModelComponent):
    interface = ComponentInterface(
        outputs={
            "vectors": TensorSpec(role="point_vectors", shape=("B", "N", 3), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        del state
        return {"vectors": torch.zeros(1, 2, 3)}


class Vector4ConsumerForGuiTest(ModelComponent):
    interface = ComponentInterface(
        inputs={
            "vectors": TensorSpec(role="point_vectors", shape=("B", "N", 4), dtype="float32"),
        },
        outputs={
            "result": TensorSpec(role="prediction", shape=("B", "N", 4), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        return {"result": state["vectors"]}


class PredictionEmitterForGuiTest(ModelComponent):
    interface = ComponentInterface(
        outputs={
            "result": TensorSpec(role="prediction", shape=("B", "N", "C"), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        del state
        return {"result": torch.zeros(1, 2, 3)}


class ParameterizedPredictionEmitterForGuiTest(ModelComponent):
    interface = ComponentInterface(
        outputs={
            "result": TensorSpec(role="prediction", shape=("B", "N", 3), dtype="float32"),
        },
    )

    def __init__(self) -> None:
        super().__init__()
        self.points = nn.Parameter(torch.zeros(1, 2, 3))

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        del state
        return {"result": self.points}


class LatentEmitterForGuiTest(ModelComponent):
    interface = ComponentInterface(
        outputs={
            "latent": TensorSpec(role="latent_tokens", shape=("B", "L", "D"), dtype="float32"),
        },
    )

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        del state
        return {"latent": torch.zeros(1, 2, 3)}
