# Use generic component task for component configs

组件式实验配置使用通用 `ComponentTask` 组装训练任务，而不是在每个实验配置里直接展开具体单体 LightningModule。单个实验文件在 `components` 中按执行顺序声明任意数量的模型部件，组件名是实验局部模块 ID，不是固定槽位。`task` 保持统一外壳：`ComponentTask`、loss target、optimizer、冻结策略和稀疏的 `init_components`。

这样做的取舍是：训练入口更统一，组件依赖关系由 `inputs` / `outputs` 显式表达，初始化 checkpoint 也由训练任务统一分发到具体组件；组件命名和数量保持开放，避免把 VAE/EDM 的当前结构固化为框架规则。代价是冻结策略和初始化策略必须引用真实组件名，配置重命名时需要同步更新这些引用。
