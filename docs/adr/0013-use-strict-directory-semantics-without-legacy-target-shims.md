# Use Strict Directory Semantics Without Legacy Target Shims

模型侧代码目录按职责拆分：可调度语义阶段组件放在 `model.components`，损失组件放在 `model.losses`，组件状态路径契约放在 `model.state`，内部共享层按语义放在 `model.layers`、`model.point` 和 `model.diffusion`。迁移旧代码时不保留 `framework.component_losses.*` 或跨领域组件模块 re-export 这类兼容路径，因为兼容层会削弱目录语义，让未来读者误以为旧归属仍然被允许。

**Considered Options**

- 保留旧 `_target_` 路径，通过 re-export 平滑迁移历史配置。
- 一次性更新配置、测试和文档，删除旧路径。

**Consequences**

- 历史实验配置需要同步更新后才能继续运行。
- 测试和文档必须使用新 `_target_` 路径。
- 目录语义成为强约束：模型侧代码不反向依赖 `framework`，具体网络结构模块之间不互相借用内部实现。
