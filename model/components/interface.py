from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """组件端口的 tensor 接口规格。"""

    role: str
    shape: tuple[str | int, ...]
    dtype: str
    required: bool = True
    constraints: tuple[str, ...] = ()
    description: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "role": self.role,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "constraints": list(self.constraints),
        }


@dataclass(frozen=True, slots=True)
class ComponentInterface:
    """模型组件的局部输入输出端口规格。"""

    inputs: dict[str, TensorSpec] = field(default_factory=dict)
    outputs: dict[str, TensorSpec] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchInterface:
    """DataModule 输出的 batch 字段接口规格。"""

    outputs: dict[str, TensorSpec] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {"outputs": {name: spec.to_json() | {"required": spec.required, "description": spec.description} for name, spec in self.outputs.items()}}


@dataclass(frozen=True, slots=True)
class LossInterface:
    """损失组件读取组件状态路径的接口规格。"""

    inputs: dict[str, TensorSpec] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {"inputs": {name: spec.to_json() | {"required": spec.required, "description": spec.description} for name, spec in self.inputs.items()}}


@dataclass(frozen=True, slots=True)
class StructureSection:
    """GUI 节点内部结构视图的一段显式结构元数据。"""

    name: str
    role: str
    params: tuple[str, ...] = ()
    repeat_from: str | None = None
    description: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "params": list(self.params),
            "repeat_from": self.repeat_from,
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class ComponentStructure:
    """组件内部结构视图的显式元数据。"""

    sections: tuple[StructureSection, ...] = ()

    def to_json(self) -> dict[str, object]:
        return {"sections": [section.to_json() for section in self.sections]}
