# PRD: 组件式实验组装层

Status: ready-for-agent

## Problem Statement

当前项目的实验配置仍容易把 **框架**、**训练任务** 和 **具体网络结构** 混在一起。用户希望把框架定义为“实验组装层”，而不是某个 Encoder、Decoder 或完整网络类。单个实验配置应该直观表达模型由哪些部件组成，并且这些部件在模型中的相对位置应该能从配置的上下顺序看出来。

现状已经完成了 VAE2D field 路径的第一段组件化切片，但整体框架还没有完全覆盖 VAE topology、VAE3D、EDM、组件级初始化 checkpoint、复杂 validation artifact 和更完整的测试矩阵。后续工作需要把这种组件式配置从 prototype 扩展成项目统一范式。

## Solution

建立统一的 **模型组件配置** 和 **组件式训练任务**。实验配置只声明四个固定部件槽位：`vae_encoder`、`vae_decoder`、`custom_encoder`、`custom_decoder`。每个非空部件通过 Hydra `_target_` 指向一个实现 **模型部件契约** 的类，并用 `inputs` / `outputs` 的 **组件路径** 显式声明数据依赖。

框架层负责读取实验元信息、运行策略、数据模块、训练器参数、组件配置、loss 配置和 optimizer 配置，然后组装一次可训练实验。具体网络结构保留在组件 target 内部；新增或替换 Encoder、Decoder、条件编码器、扩散解码器或 loss 时，不应要求改动调度核心。

## User Stories

1. 作为研究者，我想让实验配置只展示模型由哪些组件组成，以便快速理解一次实验的结构。
2. 作为研究者，我想用固定的 `vae_encoder`、`vae_decoder`、`custom_encoder`、`custom_decoder` 槽位，以便所有实验配置看起来一致。
3. 作为研究者，我想让组件按 YAML 从上到下执行，以便配置的空间顺序能表达模型的信息流方向。
4. 作为研究者，我想在 `inputs` 中声明每个组件读取哪些状态字段，以便多个输入不会隐藏在位置参数里。
5. 作为研究者，我想在 `outputs` 中声明每个组件写回哪些状态字段，以便下游组件的数据来源清晰可追踪。
6. 作为研究者，我想把原始 batch 字段、VAE 产物、条件产物和预测产物放在不同命名空间，以便避免字段名冲突。
7. 作为研究者，我想把未使用的组件槽位写成 `null`，以便配置仍然保留统一形状。
8. 作为研究者，我想替换 VAE encoder 时只改 `_target_` 和组件参数，以便快速做 ablation。
9. 作为研究者，我想替换 VAE decoder 时不改训练入口，以便比较 field decoder、topology decoder 或其它 decoder。
10. 作为研究者，我想添加 custom encoder 读取 partial point cloud 或其它条件，以便支持条件生成任务。
11. 作为研究者，我想添加 custom decoder 读取 VAE latent 和条件 latent，以便支持 EDM 或其它后处理任务。
12. 作为研究者，我想让 `task.freeze` 使用组件槽位名，以便清楚控制哪些部件参与训练。
13. 作为研究者，我想把恢复训练 checkpoint 和初始化 checkpoint 分开，以便不会混淆 Trainer 状态恢复和新训练权重初始化。
14. 作为研究者，我想把初始化 checkpoint 逐步下沉到组件级别，以便只初始化某个 encoder、decoder 或条件模块。
15. 作为研究者，我想让 loss 读取组件状态而不是直接依赖单体模型输出，以便 loss 可以和组件组合独立演化。
16. 作为研究者，我想让基础训练配置保存通用训练默认值，以便每个实验文件只覆盖局部差异。
17. 作为研究者，我想让组件式任务复用统一调度逻辑，以便训练入口不会为每种模型复制一套 LightningModule。
18. 作为开发者，我想让组件契约足够小，以便单独测试组件运行时、路径解析和错误提示。
19. 作为开发者，我想让组件 target 是普通 PyTorch 模块，以便组件可被 Hydra 实例化、可注册参数、可参与 optimizer。
20. 作为开发者，我想让路径不存在、输出缺失、字段类型错误时尽早失败，以便配置错误不会变成隐蔽训练问题。
21. 作为开发者，我想有一个规定的 components 模板，并标出可自定义部分，以便新增组件时不会破坏框架字段。
22. 作为开发者，我想让文档中的术语和代码保持一致，以便后续 agent 或人类开发者能按相同语言协作。
23. 作为开发者，我想把 validation artifact 从旧单体任务逐步迁移到组件式任务能力，以便组件化后仍保留评估输出。
24. 作为开发者，我想让 VAE2D、VAE3D、EDM 最终都能使用同一套组件配置思想，以便框架真正统一。
25. 作为使用者，我想用同一条训练命令运行组件式实验，以便迁移后使用方式不变。

## Implementation Decisions

- 使用 **模型组件配置** 作为实验配置里的模型组装入口，而不是直接在每个实验文件中展开完整训练任务。
- 使用四个固定槽位表达模型部件相对位置：`vae_encoder`、`vae_decoder`、`custom_encoder`、`custom_decoder`。
- 组件按 YAML 书写顺序执行；这是用户可见的信息流顺序，不额外引入单链 pipeline 字段。
- 每个非空组件都必须实现 **模型部件契约**：读取局部 `state`，返回局部输出映射。
- `inputs` 和 `outputs` 是框架字段，不属于具体网络结构；它们声明局部名字和全局组件路径之间的映射。
- 除 `_target_`、`enabled`、`inputs`、`outputs` 之外的组件字段都视为部件参数，并传给对应 target 的构造函数。
- 组件路径使用命名空间：`batch` 表示原始 batch，`vae` 表示 VAE 产物，`cond` 表示条件产物，`pred` 表示预测产物。
- 组件运行时是一个 deep module：它封装路径读取、路径写入、Hydra 实例化、顺序执行、输出校验和错误提示，对外只暴露构建组件规格与运行组件序列的简单接口。
- 组件式训练任务是一个 deep module：它封装组件注册、forward、loss 调用、metric logging、freeze 和 optimizer，对外由每个实验 config 的 `task` 显式实例化。
- Loss 逐步迁移为可实例化模块，读取完整组件状态并返回包含 `loss` 的 metrics 映射。
- VAE2D field 是第一个竖向切片：VAE encoder 输出 latent、KL 和 decoder 可消费的 shape feature；field decoder 读取 shape feature 和 query points 输出 SDF/UDF/OCC。
- `vae.latent` 和 `vae.shape_feature` 概念上区分：latent 是可保存、可传递的压缩表示；shape feature 是 decoder 使用的解码特征。
- 组件式实验继续组合通用基础训练配置，但 `task` 必须在实验 config 中显式出现，和 `components` 放在同一层语义里。
- `task.freeze` 使用组件槽位名作为模块名；组件式任务把非空组件注册为可训练模块。
- 恢复训练 checkpoint 继续属于运行策略；初始化 checkpoint 后续应迁移为组件级能力。
- 框架层继续使用 Hydra `_target_`，不引入额外 registry。
- 配置文档必须包含固定 components 模板，并明确标注可自定义部分。
- 域文档必须继续区分 **框架** 和 **具体网络结构**，避免后续重构又把两者混在一起。
- 旧单体任务暂时可以作为兼容路径存在，但新增组件式实验应优先使用组件配置。
- 环境依赖问题不属于组件框架设计本身，但真实训练验证需要先保证 Lightning、Torch 及其依赖完整可导入。

## Testing Decisions

- 好测试应该验证外部行为，而不是绑定实现细节。组件运行时测试应关注给定 batch 和组件配置后状态如何流动，而不是组件内部用了哪些层。
- 组件路径测试应覆盖读取存在路径、读取缺失路径、写入新命名空间、写入非 mapping 子路径失败等行为。
- 组件规格构建测试应覆盖 `null` 槽位跳过、`enabled: false` 跳过、缺少 `_target_` 报错、`inputs` / `outputs` 非 mapping 报错。
- 组件顺序测试应验证 YAML 顺序决定执行顺序，并且后续组件能读取前序组件写入的状态。
- 模型部件契约测试应验证组件返回非 mapping 时失败，以及声明的输出缺失时失败。
- 组件式训练任务测试应验证非空组件被注册为模块、freeze 使用槽位名生效、无可训练参数时报错。
- Loss 模块测试应验证它从组件状态读取预测与目标，返回包含 `loss` 的 metrics，并在缺失路径或非 tensor 值时清晰报错。
- VAE2D field 切片测试应使用随机小 batch 验证 encoder + decoder 前向形状、loss 可计算、Hydra compose 能解析 target。
- 配置 compose 测试应覆盖组件式 VAE2D field、prototype config，以及旧配置仍能解析。
- 真实 Lightning 集成测试应在依赖完整的环境中验证 `ComponentTask` 可由 Hydra 实例化、可创建 optimizer、可运行一个 train step。
- 文档一致性测试可以轻量检查规定模板中的固定槽位与运行时支持的槽位一致。
- 当前已有的手动验证包括 Python 编译、Hydra compose、随机 batch 前向、field loss 计算，以及 fake Lightning 下的组件式任务逻辑验证。后续应把这些验证固化为自动测试。

## Out of Scope

- 不在本 PRD 中重新设计具体 VAE2D、VAE3D 或 EDM 网络结构。
- 不在本 PRD 中改变数据集文件格式或数据预处理流程。
- 不在本 PRD 中要求一次性删除所有旧单体 LightningModule。
- 不在本 PRD 中实现完整可视化 artifact 迁移，但需要为后续迁移保留接口空间。
- 不在本 PRD 中解决环境安装、CUDA wheel 或第三方依赖下载问题。
- 不在本 PRD 中定义所有未来组件的具体超参数，只定义组件配置和契约规则。

## Further Notes

- 用户已经明确“框架 = 实验组装层，不等于具体网络结构”，后续讨论和实现都应使用这个定义。
- 用户希望 config 简洁、统一，并且每个 config 除基础训练参数外主要保留 `VAE_encoder`、`VAE_decoder`、`custom_encoder`、`custom_decoder` 对应的组件声明。
- 用户希望 components 的相对分布能体现模型中各部件的位置，例如输入先进入 VAE encoder，再进入 custom decoder。
- 多输入通过 `inputs` 显式声明解决，不使用隐式位置参数。
- 当前 VAE2D field 组件闭环已经验证可运行，但仍需要补齐 topology、3D、EDM、组件级 checkpoint 初始化和真实 Lightning 训练集成测试。
