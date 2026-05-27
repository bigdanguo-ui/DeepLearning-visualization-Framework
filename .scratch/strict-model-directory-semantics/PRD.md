# PRD: 严格模型目录语义迁移

Status: ready-for-agent

## Problem Statement

当前代码目录没有严格表达职责边界：`vae_3d` 和 `edm` 会复用 `vae_2d` 中的 attention、feedforward、readout 等内部实现，`component_losses` 作为 **损失组件** 却放在 **框架** 目录下，组件状态路径工具也由框架模块拥有。用户希望目录名字本身能体现项目术语：**框架** 只负责实验组装，模型侧可替换部件、损失组件、组件状态契约和模型内部共享层各自放在语义清晰的位置。

如果继续保留这些跨目录依赖，新增 VAE3D、EDM、occupancy 或后续 GUI 静态检查能力时，开发者会继续把“共享层”“语义阶段组件”“损失组件”和“框架执行器”混在一起，组件解耦目标无法真正落地。

## Solution

执行一次严格目录语义迁移，把模型侧代码按职责拆开：可调度 **语义阶段组件** 只放在 `model.components`，**损失组件** 放在 `model.losses`，**组件状态** 和 **组件路径** 的读写契约放在 `model.state`，模型内部共享层按语义拆到 `model.layers`、`model.point` 和 `model.diffusion`。**框架** 目录只保留实验组装、组件执行、冻结、checkpoint 初始化、配置解析等调度逻辑。

迁移不保留旧 `_target_` 或 re-export 兼容路径。已有实验配置、测试和文档必须一次性改到新路径，避免未来读者误以为旧目录仍然是允许的归属。

## User Stories

1. 作为研究者，我想从目录名直接看出模型代码职责，以便快速定位要替换或修改的部件。
2. 作为研究者，我想 `framework` 目录只包含实验组装逻辑，以便不会把训练调度和具体网络结构混淆。
3. 作为研究者，我想 **损失组件** 位于模型侧目录，以便 loss 和具体模型输出语义一起演化。
4. 作为研究者，我想 `task.loss` 指向 `model.losses`，以便配置能表达 loss 是模型侧可替换部件。
5. 作为研究者，我想 `components` 只包含进入 **组件执行图** 的节点，以便 GUI 和静态检查不会把 loss 误认为图节点。
6. 作为研究者，我想 VAE2D、VAE3D、EDM 都依赖中立共享层，以便不同具体网络结构之间不会互相借内部实现。
7. 作为研究者，我想 3D 组件不再 import 2D 组件模块，以便替换 2D 实现不会意外影响 3D 实验。
8. 作为研究者，我想 EDM 组件不再混入扩散网络内部细节，以便可调度组件和扩散 backbone 的边界清楚。
9. 作为研究者，我想历史配置被显式迁移到新 `_target_`，以便配置文件不会保留过时目录语义。
10. 作为研究者，我想旧 `_target_` 直接失败，以便错误能暴露过时配置，而不是被兼容层掩盖。
11. 作为开发者，我想 `model.components` 只放实现 **模型部件契约** 的类，以便新增组件时判断标准明确。
12. 作为开发者，我想 `model.losses` 只放读取 **组件状态** 并返回 loss/metrics 的模块，以便 loss 契约可以单独测试。
13. 作为开发者，我想 `model.state` 拥有 `batch.*`、`vae.*`、`occ.*`、`cond.*`、`pred.*` 这类路径读写规则，以便框架执行器和损失组件共享同一契约。
14. 作为开发者，我想 `framework` 依赖 `model.state`，而不是模型侧反向依赖 `framework`，以便依赖方向保持干净。
15. 作为开发者，我想 attention、feedforward、readout 这类形态无关层归入 `model.layers`，以便 2D、3D、EDM 可共同复用。
16. 作为开发者，我想 FPS、point embedding、点云 shape 校验归入 `model.point`，以便点集逻辑集中维护。
17. 作为开发者，我想 EDM 预条件、时间嵌入、扩散 block 和扩散 loss 采样规则归入 `model.diffusion`，以便扩散内部实现不污染组件目录。
18. 作为开发者，我想 `model.components.edm` 只保留条件编码器和 latent diffusion decoder 这类可调度组件，以便组件执行图语义稳定。
19. 作为开发者，我想 VAE2D 组件继续表达 2D VAE 语义，而不是顺便充当共享层库。
20. 作为开发者，我想 VAE3D 组件继续表达 3D VAE 语义，而不是顺便暴露点云工具给 EDM。
21. 作为开发者，我想迁移后 import 关系呈单向依赖，以便以后能用简单静态检查发现跨领域耦合。
22. 作为开发者，我想测试覆盖旧路径不存在，以便不小心新增兼容 shim 时能被发现。
23. 作为开发者，我想配置 compose 测试覆盖所有新 loss `_target_`，以便 YAML 迁移不会漏掉实验。
24. 作为开发者，我想 loss 测试覆盖新 `model.losses` 路径，以便训练任务仍能实例化并计算指标。
25. 作为开发者，我想组件任务测试覆盖 `framework` 使用 `model.state` 运行组件，以便状态读写迁移不改变外部行为。
26. 作为开发者，我想 EDM 组件测试覆盖拆分后的 diffusion 内部实现，以便行为不被文件移动破坏。
27. 作为开发者，我想点云工具测试覆盖 FPS 和 point embedding 的输入输出形状，以便 3D 和 EDM 共享逻辑可独立验证。
28. 作为开发者，我想 attention/readout 共享层测试覆盖基本形状和 dtype 行为，以便多个组件复用时有基础保障。
29. 作为后续 agent，我想 PRD、CONTEXT 和 ADR 使用同一套术语，以便接手实现时不用重新解释目录归属。
30. 作为后续 agent，我想知道不保留兼容层是刻意决策，以便不会为了“修旧配置”重新加回旧路径。
31. 作为后续 agent，我想知道这次迁移必须同步改配置、测试和文档，以便工作完成标准明确。
32. 作为维护者，我想目录语义成为强约束，以便代码 review 可以直接拒绝把模型侧逻辑放回框架目录。
33. 作为维护者，我想具体网络结构模块之间禁止互相 import，以便长期保持 Encoder、Decoder 和 EDM 部件可替换。
34. 作为维护者，我想共享层按语义拆成多个目录，而不是一个大杂烩文件，以便模块规模增长后仍能维护。
35. 作为维护者，我想迁移后所有文档示例使用新路径，以便新开发者复制示例时不会复制旧架构。

## Implementation Decisions

- **框架** 只保留实验组装和训练调度职责，不拥有具体网络结构、损失组件、组件状态契约或模型内部共享层。
- `model.components` 只保留进入 `components` 配置、实现 **模型部件契约** 的 **语义阶段组件**。
- `model.losses` 承载由 `task.loss` 实例化的 **损失组件**。
- `model.state` 承载 **组件状态** 和 **组件路径** 的读写契约，包括初始状态构造、路径读取和路径写入。
- `model.layers` 承载 attention、feedforward、readout、归一化等与输入数据形态无关的神经网络共享层。
- `model.point` 承载 FPS、point embedding、点云 shape 校验等点集/点云相关共享逻辑。
- `model.diffusion` 承载 EDM 预条件、时间嵌入、扩散 block、扩散训练 loss 采样规则等扩散内部实现。
- `model.components.edm` 只保留可调度 EDM 语义阶段组件，例如 partial point condition encoder 和 latent EDM decoder。
- 具体网络结构模块之间不应互相 import；共享实现必须先抽到中立模型侧模块。
- **损失组件** 读取 **组件状态**，返回包含 `loss` 的 metrics 映射，但不是 **组件执行图** 节点。
- `task.loss` 的 `_target_` 必须使用 `model.losses.*`。
- 不保留旧 `_target_` 兼容路径，不通过 re-export 支持历史路径。
- 已有实验配置、测试和文档必须一次性迁移到新路径。
- `framework` 的组件执行器应依赖 `model.state` 提供的状态路径工具。
- `model.losses` 不允许 import `framework`。
- 迁移应保持训练外部行为不变：相同组件配置和 batch 应产生相同状态结构、loss 名称和指标名称。
- 迁移应优先做机械移动和 import 修正，不在同一 PRD 中重写网络结构或改变数学行为。
- ADR-0013 已记录“不保留旧 target shim”的架构理由，后续实现不得绕过该决策。

## Testing Decisions

- 好测试应该验证外部行为，而不是绑定文件内部实现细节。目录迁移测试应关注新模块路径可实例化、旧模块路径不可用、训练输出和 loss 指标保持一致。
- 配置测试应覆盖所有实验 YAML 的 Hydra compose，确认 loss `_target_` 已迁移到 `model.losses.*`。
- 配置测试应确认不再存在 `framework.component_losses.*` 引用。
- 损失组件测试应覆盖 field、topology、surface、occupancy、state value loss 的 forward 行为。
- 损失组件测试应验证缺失路径、非 tensor 值、shape 不符合预期时仍给出清晰错误。
- 组件状态测试应覆盖初始 batch 状态构造、读取嵌套路径、写入新命名空间、缺失路径报错、非 mapping 中间节点报错。
- 组件执行器测试应验证它通过 `model.state` 读写状态，且顺序执行行为不变。
- VAE2D 组件测试应验证迁移到共享层后 encoder/decoder 的输出 key 和输出 shape 不变。
- VAE3D 组件测试应验证不再依赖 VAE2D 模块，surface、occupancy feature、occupancy decoder 前向行为不变。
- EDM 组件测试应验证 `model.components.edm` 可以实例化可调度组件，并通过 `model.diffusion` 运行扩散内部网络。
- 共享层测试应覆盖 attention、cross attention、self attention、causal attention、readout 的基本 shape 行为。
- 点云共享逻辑测试应覆盖 FPS 正常采样、采样数超过点数报错、point embedding 输出通道正确。
- 依赖方向测试可以用轻量静态检查，确认 `model.losses` 不 import `framework`，具体网络结构模块不互相 import。
- 旧路径失败测试应确认旧 `framework.component_losses.*` 不再可导入或不可被 Hydra 实例化。
- 文档一致性测试或简单搜索应确认文档示例不再出现旧 loss `_target_`。
- 现有测试先例包括组件配置测试、组件任务 logging 测试、占用特征组件测试、占用特征 loss 测试、surface point decoder 和 loss 测试；新测试应沿用小输入、快速执行、验证外部行为的风格。

## Out of Scope

- 不重新设计 VAE2D、VAE3D 或 EDM 的数学结构。
- 不改变 **模型部件契约** 的 `state -> outputs` 调用形式。
- 不改变 **组件接口规格** 或 GUI 数据契约。
- 不新增旧路径兼容 shim。
- 不把 loss 加入 `components` 配置或 **组件执行图**。
- 不引入新的 registry；继续使用 Hydra `_target_`。
- 不在本 PRD 中实现 GUI、模板展开或静态接口检查器。
- 不在本 PRD 中迁移数据模块、数据集格式或训练器参数语义。
- 不保证历史未维护实验配置自动运行；历史配置必须显式迁移后才支持。

## Further Notes

- 本 PRD 延续 `CONTEXT.md` 的术语：**框架** 是实验组装层，**具体网络结构** 是模型能力实现，**损失组件** 是模型侧可替换部件，**模型内部共享层** 不直接进入实验调度。
- ADR-0013 明确拒绝旧 `_target_` 兼容路径，后续实现应把旧引用视为需要修复的错误。
- 已同步的文档包括组件配置说明、训练框架配置说明和上下文术语表。
- 建议后续拆 issue 时按深模块切片：`model.state`、`model.losses`、`model.layers`、`model.point`、`model.diffusion`、组件 import 迁移、配置迁移、测试与文档清理。
