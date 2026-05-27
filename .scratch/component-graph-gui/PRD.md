# PRD: 组件执行图 GUI 与严格接口规格

Status: ready-for-agent

## Problem Statement

用户需要一个简洁、美观的 GUI，用来可视化模型部件的调动关系和输入输出流向。当前项目已经有 **模型组件配置**、**模型部件契约**、**组件输入输出映射** 和 **组件路径**，但这些约束主要存在于配置和运行时逻辑中；研究者无法在训练前直观看到哪些 **语义阶段组件** 被调用、哪些路径被读取或写回、哪些连接存在 shape、dtype 或 role 风险。

随着模型部件切分从完整 Encoder/Decoder 走向更细的语义阶段，项目还需要一个严格的 **组件接口规格** 和一个可复用的 **组件组合模板** 机制，避免 GUI、配置、组件代码和静态检查器各自理解输入输出含义。

## Solution

建立一套以组件类为权威来源的 **组件接口规格**，用 Python dataclass 描述局部端口的 role、shape、dtype、required 和简单维度约束。实验 YAML 继续只负责把局部端口映射到全局 **组件路径**，不重写完整接口。

建立 **组件组合模板** 机制，用于记录常用语义阶段组件组合。模板展开后仍然是普通组件，组件名使用 `<prefix>.<stage_name>`，GUI 默认按前缀折叠展示，展开后显示内部语义阶段组件。

建立 Python 导出器，从实验配置、组件接口规格、组件组合模板和静态检查结果生成 `graph.json`。React 本地 Web GUI 读取 `graph.json`，用 React Flow 展示 **组件执行图**、模板折叠分组、端口连线和诊断。第一版 GUI 是 **只读组件图 GUI**，不写回 YAML、不做拖拽编辑、不启动训练。运行时 `trace.json` 数据契约保留，但不作为第一版强制实现。

## User Stories

1. 作为研究者，我想在训练前看到模型由哪些组件组成，以便快速理解一次实验的结构。
2. 作为研究者，我想看到组件按 YAML 展开后的执行顺序，以便确认信息流是否符合预期。
3. 作为研究者，我想看到每个组件读取哪些输入路径，以便发现缺失或错误接线。
4. 作为研究者，我想看到每个组件写回哪些输出路径，以便追踪中间产物来源。
5. 作为研究者，我想把 `batch.*` 显示为外部输入节点，以便区分原始数据和组件产物。
6. 作为研究者，我想看到 `vae.*`、`occ.*`、`cond.*`、`pred.*` 等路径命名空间，以便理解不同产物的语义边界。
7. 作为研究者，我想让常用组件组合在 GUI 中折叠显示，以便大模型图不会过度拥挤。
8. 作为研究者，我想展开组件组合模板，以便查看模板内部每个语义阶段组件。
9. 作为研究者，我想看到模板展开后的 `<prefix>.<stage_name>` 组件名，以便把 GUI 节点和冻结/初始化策略对应起来。
10. 作为研究者，我想看到组件端口的 role，以便判断某条连线是否语义正确。
11. 作为研究者，我想看到组件端口的 shape，以便判断 latent、tokens、point cloud 和 query points 是否匹配。
12. 作为研究者，我想看到组件端口的 dtype，以便提前发现 label、index、float tensor 混用问题。
13. 作为研究者，我想让 GUI 标红缺失输入来源，以便在训练前修复配置。
14. 作为研究者，我想让 GUI 标红重复写入同一路径的问题，以便避免下游读到不可预期的产物。
15. 作为研究者，我想让 GUI 标红未知输入端口，以便发现 YAML 和组件接口不一致。
16. 作为研究者，我想让 GUI 标红未知输出端口，以便发现组件配置写错端口名。
17. 作为研究者，我想让 GUI 标红 shape 不兼容的连线，以便避免训练运行到 forward 后才报错。
18. 作为研究者，我想让 GUI 标红 dtype 不兼容的连线，以便避免隐式类型假设。
19. 作为研究者，我想让 GUI 标红 role 不兼容的连线，以便避免把不同语义的张量误接。
20. 作为研究者，我想看到 warning 和 error 的区别，以便知道哪些问题必须先修复。
21. 作为研究者，我想在配置存在 error 时仍然能打开 GUI，以便直接定位错误节点和错误边。
22. 作为研究者，我想在命令行中知道配置是否有 error，以便未来可以接入脚本或 CI。
23. 作为研究者，我想第一版 GUI 只读展示，以便先把检查和可视化做准，不被编辑器复杂度拖慢。
24. 作为开发者，我想组件接口规格由组件类声明，以便组件代码和 GUI 约束不会漂移。
25. 作为开发者，我想用 dataclass 表示接口规格，以便静态检查器、导出器和测试可以共享结构化对象。
26. 作为开发者，我想用统一维度符号表示 shape，以便检查器能理解 `B`、`N`、`Q`、`L`、`C`、`D` 的兼容关系。
27. 作为开发者，我想支持简单维度约束关系，以便把 `C == d_model`、`D == latent_dim` 这类组件参数约束纳入检查。
28. 作为开发者，我想把复杂表达式先降级为 warning，以便第一版检查器保持可实现。
29. 作为开发者，我想让 Python 导出器输出稳定 JSON，以便 React 前端不需要直接解析 Hydra 配置。
30. 作为开发者，我想让 React 前端只消费 GUI 数据契约，以便前端不会反向污染训练框架。
31. 作为开发者，我想把 React Flow 仅作为展示层，以便组件契约和诊断逻辑仍由 Python 侧负责。
32. 作为开发者，我想让 `graph.json` 包含 schema version，以便后续升级时能做兼容检查。
33. 作为开发者，我想让 `graph.json` 包含 metadata，以便定位它来自哪个实验配置。
34. 作为开发者，我想让 `graph.json` 包含 groups，以便 GUI 能恢复模板折叠关系。
35. 作为开发者，我想让 `graph.json` 包含 diagnostics，以便 GUI 不需要重新实现静态检查。
36. 作为开发者，我想让 `graph.json` 中的 edges 带有 status，以便前端可以直接渲染正常、warning 和 error 连线。
37. 作为开发者，我想把 `trace.json` 契约先保留，以便后续可以叠加运行时 shape、dtype、device 和耗时。
38. 作为开发者，我想第一版不验证 DataModule 的 batch schema，以便不把数据模块契约混入组件图第一版。
39. 作为后续 agent，我想有项目级文档背书，以便实现时不用重新争论 React、React Flow、JSON 契约和只读范围。
40. 作为后续 agent，我想有明确的出错退出规则，以便实现 CLI 时行为一致。

## Implementation Decisions

- GUI 第一版是 **只读组件图 GUI**，只展示和检查，不编辑实验配置。
- GUI 主技术栈采用 React 本地 Web 前端。
- 第一版图渲染库采用 React Flow。
- Python 侧负责配置解析、组件组合模板展开、组件接口规格读取、静态检查和 JSON 导出。
- 第一版通信方式是文件式 JSON 导出，不引入常驻 Python Web API。
- 第一版 Python 导出器只强制生成 `graph.json`；`trace.json` 作为后续增强保留数据契约。
- 导出器遇到 error 级诊断时仍然写出 `graph.json`，但命令退出码为失败；没有 error 时退出码为成功。
- React 前端只读取 `graph.json`，不直接解析 Hydra 配置，不 import Python 模块。
- React Flow 只负责渲染和交互，不作为组件契约、端口兼容或诊断逻辑的权威来源。
- **组件接口规格** 使用 Python dataclass 作为权威结构。
- 实验 YAML 只声明局部端口到全局组件路径的映射，并可做有限覆盖；它不能重写完整接口。
- 组件接口规格至少描述局部端口名、role、shape、dtype、required 和简单维度约束。
- shape 使用统一 **维度符号**，基础符号至少包括 `B`、`N`、`Q`、`L`、`C`、`D`。
- 静态检查器支持相同符号一致、整数字面量一致、上游绑定下游符号、组件参数约束等简单规则。
- 静态检查器遇到无法判断的复杂 shape 表达式时给 warning，不静默通过。
- 默认不做隐式 role、dtype 或 shape 转换；需要转换时应新增显式语义阶段组件。
- **组件组合模板** 是配置层复用机制，不是新的运行时大组件封装。
- 组件组合模板统一存放为配置模板，每个模板展开为多个普通组件配置条目。
- 模板展开后的组件名统一使用 `<prefix>.<stage_name>`。
- 模板前缀用于 GUI 折叠分组，也可用于冻结策略和组件初始化策略。
- GUI 默认可以折叠模板分组，但必须允许展开查看每个语义阶段组件。
- 模板不能拥有独立权重身份；checkpoint、冻结和错误定位最终都落到展开后的组件名。
- 第一版静态检查器把 `batch.*` 当作外部输入节点，不验证 DataModule/Dataset 是否真实产出这些字段。
- 后续如需验证原始 batch 字段，应单独设计 DataModule batch 接口规格。
- `graph.json` 必须包含 schema version、metadata、groups、nodes、edges 和 diagnostics。
- `trace.json` 必须包含 schema version、metadata 和 events，但第一版不强制导出。
- GUI 数据契约是 Python 导出器和 React 前端之间的边界；字段变更必须遵守版本兼容策略。
- 第一版前端工程放在项目内独立前端区域，训练框架代码不混入前端构建产物。
- Python CLI 入口和核心导出逻辑分离：入口负责参数解析，核心模块负责可测试的图构建和诊断。
- 不把 GUI 导出逻辑塞进训练入口或模型组件文件。
- 文档已经为该方案建立背书：组件接口规格、GUI 数据契约、React GUI、React Flow 和 dataclass 决策都已记录。

## Testing Decisions

- 好测试应该验证外部行为，而不是绑定实现细节。静态检查器测试应关注给定配置和接口规格后产生哪些节点、边和诊断，而不是内部如何遍历字典。
- 组件接口规格测试应覆盖 dataclass 默认值、required/optional 端口、shape、dtype、role 和约束序列化。
- 组件接口导出测试应验证组件类接口可以稳定导出为 JSON 友好的结构。
- 组件端口检查测试应覆盖未知输入端口、未知输出端口、缺失 required 输入、缺失 required 输出。
- 路径依赖测试应覆盖上游路径存在、组件读取未来路径、组件读取不存在路径、`batch.*` 外部输入不报错。
- 重复写入测试应覆盖两个组件写入同一个非 batch 组件路径时产生 error 诊断。
- role 兼容测试应覆盖相同 role 通过、不兼容 role 报错、显式允许转换时通过。
- dtype 兼容测试应覆盖相同 dtype 通过、不兼容 dtype 报错、显式允许转换时通过或 warning。
- shape 兼容测试应覆盖相同 rank、不同 rank、整数字面量不一致、符号绑定、组件参数约束。
- 复杂 shape 表达式测试应验证检查器给 warning 而不是静默通过。
- 组件组合模板展开测试应覆盖模板展开顺序、`<prefix>.<stage_name>` 组件名、groups 中的 node_ids。
- GUI 数据契约测试应验证导出的 `graph.json` 包含 schema version、metadata、groups、nodes、edges、diagnostics。
- CLI 行为测试应验证没有 error 时退出成功并写出 `graph.json`。
- CLI 行为测试应验证存在 error 时仍写出 `graph.json`，但退出失败。
- JSON 兼容测试应验证前端可忽略未知字段，Python 导出器不会生成缺失必需字段的图数据。
- React 前端测试应优先验证数据适配行为：给定 graph JSON，能生成 React Flow nodes/edges、模板分组状态和错误样式。
- React 前端测试不应重新测试 Python 静态检查规则；前端只消费 diagnostics。
- GUI 视觉 smoke test 应覆盖无错误图、有 warning 图、有 error 图、模板折叠图和空 trace 图。
- 当前测试先例包括组件配置测试、组件任务 logging 测试、占用特征组件测试、占用特征 loss 测试、surface point decoder 和 loss 测试；新测试应延续这种小输入、外部行为、快速失败的风格。

## Out of Scope

- 第一版不做可视化编辑器。
- 第一版不写回 YAML。
- 第一版不提供拖拽创建、删除或重连组件的能力。
- 第一版不启动、暂停或控制训练流程。
- 第一版不强制生成运行时 `trace.json`。
- 第一版不验证 `batch.*` 字段是否真实存在于 DataModule/Dataset 输出中。
- 第一版不重新设计 VAE、EDM 或具体网络层实现。
- 第一版不把单个 attention block 或 feedforward block 暴露成实验级组件，除非后续明确它已成为稳定语义阶段。
- 第一版不引入 FastAPI、WebSocket 或长期运行的 GUI 后端服务。
- 第一版不把 React Flow 的内部 node/edge 结构作为 Python 导出契约。
- 第一版不保证所有历史实验配置都已迁移到语义阶段组件；它先提供契约、导出器和可视化闭环。

## Further Notes

- 该 PRD 延续项目术语：**框架** 指实验组装层，不指具体网络结构。
- 现有 **组件式训练任务** 和 **模型组件配置** 是本功能的基础；GUI 应围绕这些配置生成 **组件执行图**。
- 已确认的第一版闭环是：实验配置和组件接口规格进入 Python 导出器，导出 `graph.json`，React GUI 用 React Flow 展示。
- 已确认的用户偏好是 GUI 简洁、美观、信息密度适中，重点服务模型部件调度、输入输出检查和模板折叠查看。
- 已记录的 ADR 包括：Python dataclass 作为接口规格权威来源、React 本地 Web GUI、React Flow 渲染组件图。
- 后续如果要把 PRD 拆成实现 issues，建议按深模块切片：组件接口规格、模板展开、静态检查器、GUI 数据导出、React Flow 前端、文档和测试。
