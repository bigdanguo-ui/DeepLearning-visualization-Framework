from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import torch.nn as nn


class ModelComponent(nn.Module, ABC):
    """模型部件契约：读取局部状态，返回局部输出。"""

    @abstractmethod
    def forward(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        """执行部件逻辑。

        `state` 的 key 来自组件配置里的 `inputs` 左侧局部名称。
        返回值的 key 必须覆盖组件配置里 `outputs` 左侧局部名称。
        """
        raise NotImplementedError


class PassthroughComponent(ModelComponent):
    """测试和原型用：原样返回局部状态。"""

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        return dict(state)
