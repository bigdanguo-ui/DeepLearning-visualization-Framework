# Agents.md

## 项目目标

本项目旨在构建一个简洁、直观、易于维护和扩展的 VAE 训练框架。

框架需要满足以下目标：

1. VAE 的编码器 Encoder 可方便替换。
2. VAE 的解码器 Decoder 可方便替换。
3. 每个核心部件必须独立存放在单独文件中。
4. 使用统一的整体调度程序负责组装模型、加载数据、训练、验证、保存和恢复。
5. 代码结构清晰，避免把模型结构、训练逻辑、数据处理和实验配置混在一起。
6. 新增一个 Encoder、Decoder、Loss、Dataset 或 Trainer 时，应尽量不修改已有核心代码。

---

## 推荐技术栈

默认使用：

- Python
- PyTorch
- YAML / JSON 配置文件
- argparse 或 hydra 管理实验参数
- tqdm 显示训练进度
- tensorboard / wandb 作为可选日志工具

如无特殊需求，优先保持依赖简单，避免引入过重的框架。

## 面向开发者
我是中文开发者，代码注释和语言回答首选用中文，文档和配置说明应使用中文友好的 UTF-8 编码。

---

## 核心设计原则

### 1. 组件解耦

Encoder、Decoder、VAE Model、Loss、Dataset、Trainer、Scheduler 都应相互解耦。


---

### 2. 每个部件一个文件

每个核心组件必须独立成文件，便于替换和维护。

---

### 3. GUI 与组件执行图约束

后续新增 GUI、可视化或检查工具时，目标是提供一个 React 本地 Web 前端，用 React Flow 直接承载用户的组件编排交互。GUI 不再要求写出 `config-draft.json`、`graph.json`、`layout.json`、诊断 JSON 或其它中间产物；前端可以在内存中维护会话状态并展示未连接端口。唯一必须落盘的 GUI 编译产物是 Python 配置编译器成功生成的最终 `config.yaml`。端口规格、兼容性诊断、编译检查和最终写出必须由 Python 侧校验和规范化。GUI 界面应保持简洁、美观、信息密度适中，优先服务组件调度、输入输出检查和模板折叠查看。

必须遵守：

1. React 前端工程放在仓库根目录 `gui/`。
2. React Flow 只负责渲染、自由连线和交互，不作为组件契约、端口兼容、YAML 规范化或最终诊断逻辑的权威来源。
3. 前端会话状态只存在于前端运行时内存中；除最终 `config.yaml` 外，不要求保存任何 GUI 中间文件。
4. GUI 必须在界面中标出未连接 required 输入、重复输出路径、接口规格不匹配和其它 Python 编译诊断；未连接输入只需在前端界面显示，不需要写成中间文件。
5. 新增普通模型组件时，只增加组件节点本身、参数快照和输出默认路径 `<component_name>.<output_port>`；输入端口不得自动猜测来源。
6. 前端必须支持连线新增、删除和重连。自由连线不应被前端即时检查阻断；前端只做轻量提示，例如显示未连接、明显维度不匹配或上一次编译诊断。
7. DataModule 输出作为 `batch.*` 输入来源展示在 GUI 中。`batch.*` 是否存在和是否兼容由 Python 侧 DataModule 数据批接口规格强校验。
8. `task.loss` 必须展示为终点 loss 节点；loss 不进入 `components`，但必须由配置编译器写回 `task.loss`，并通过损失接口规格校验它读取的状态路径。
9. 前端只能编辑构造参数和接口覆盖参数来影响 tensor 维度；不得直接改写端口 `TensorSpec`、dtype、端口集合或前端自维护的接口 schema。
10. 导出 `config.yaml` 必须走 Python 配置编译器。配置编译器读取前端提交的会话状态，执行组件接口读取、静态检查、模板展开、依赖拓扑排序、参数字段检查和 YAML 规范化；编译失败时不写出或覆盖 `config.yaml`。
11. 配置编译器默认实现为 Python 侧一次性 CLI，入口使用 `tools/compile_gui_config.py`，核心逻辑放在 `framework/gui_config_compile.py`；不要为了配置编译引入常驻 Python Web API，除非后续明确需要在线交互能力。
12. 本地 Node/Vite bridge 如存在，只能把前端内存会话提交给白名单编译 CLI、读取最终 `config.yaml` 和返回编译结果；不得实现组件接口判断、端口兼容判断、YAML 规范化或任意命令执行。
13. 可视化配置编排器的自由连线不直接决定 YAML 书写顺序；配置编译器必须根据端口依赖拓扑排序生成最终 `components` 顺序，多个合法顺序以前端提交的组件列表顺序作为稳定 tie-breaker。
14. 节点详情应在节点内部展开，展示端口、参数、结构摘要和节点相关诊断；侧栏和顶栏是浮动全局面板，只放组件库、诊断列表、实验/编译状态、搜索过滤、导入、编译、导出、缩放和诊断开关，并在内容溢出时支持滚动。
15. 第一版配置编排图固定支持一个 DataModule 起点节点和一个 loss 终点节点；多个 DataModule、多个 loss 加权或多任务训练需要后续单独扩展配置 schema 与编译规则。
16. 可视化配置编排器拖入组件组合模板时必须展开为多个普通组件节点，并保留 `template: {name, prefix, stage}` 元数据供 GUI 折叠分组；第一版配置编译器默认写出展开后的普通 `components`，不写回模板引用。
17. 第一版可视化配置编排器不提供 YAML 文本编辑器；可以导入已有 YAML 到前端会话，也可以只读预览编译后的 `config.yaml`，但用户编辑必须通过节点、端口连线和参数控件完成。
18. GUI 组件库必须由 Python 侧提供 `datamodules`、`components`、`losses` 三类候选。DataModule 和 loss 只能替换各自唯一节点；普通模型组件可以拖入多个。前端不得维护独立候选列表或硬编码端口 schema。
19. 组件名必须是安全语义 ID：只允许 ASCII 字母、数字、下划线、连字符和点，不得为空、以点开头或结尾、包含连续点或其它空路径段，同一会话内不得重复。中文、空格或友好标题只能放在可选组件展示名中，不得用于 YAML key、组件路径、冻结策略或初始化策略。
20. 组件路径必须是点路径，每段只允许 ASCII 字母、数字、下划线或连字符；`batch.*` 只能由 DataModule 输出，普通组件不得写入；`task.*`、`loss.*`、`metadata.*` 是框架保留命名空间，普通组件不得读写。`pred.*`、`vae.*`、`occ.*`、`cond.*` 是推荐命名空间但不封死扩展，端口兼容性由接口规格判断。

---

### 4. 模型部件架构约束

模型部件拆分应优先使用 **语义阶段组件** 粒度，例如 point embedding、backbone、bottleneck、feature fusion、field head、occupancy head、surface point head、condition encoder 和 diffusion backbone。

必须遵守：

1. 不要把完整 Encoder/Decoder 继续作为唯一可调度大块。
2. 不要把单个 attention block 或 feedforward block 暴露为实验级组件，除非该 block 本身已经成为稳定可替换语义阶段。
3. 每个可调度组件必须继承 `model.components.base.ModelComponent`。
4. 每个可调度组件必须实现 `state -> outputs` 契约：输入 key 来自配置 `inputs` 左侧局部名，输出 key 覆盖配置 `outputs` 左侧局部名。
5. 组件内部可以继续使用普通 `nn.Module` 组织网络细节，但这些内部模块不应泄漏成框架契约。
6. GUI 可以展示组件内部 layer / 子模块摘要并提供参数编辑入口，但参数必须通过组件类显式声明的结构元数据暴露，并写回组件配置字段；不要自动扫描内部 `nn.Module`，也不要把任意内部模块属性直接写入实验配置。

---

### 5. 严格输入输出接口

每个语义阶段组件必须提供机器可读的 **组件接口规格**。组件接口规格是 GUI、静态检查器和运行时校验理解输入输出的权威来源。

必须遵守：

1. 组件接口规格以组件类为权威来源。
2. 组件接口规格的数据结构应使用 Python dataclass 定义，例如 `TensorSpec`、`PortSpec`、`ComponentInterface`。
3. GUI 或外部工具需要读取接口时，应由 dataclass 导出 JSON/YAML，不要把 YAML schema 当作权威来源。
4. 实验 YAML 只声明局部输入输出名到全局组件路径的映射。
5. 实验 YAML 只能做有限覆盖，例如维度别名、可选开关或模板参数，不能重写整个接口规格。
6. 组件接口规格至少应描述局部输入输出名、语义角色、shape、dtype 和是否必需。
7. shape 必须使用统一维度符号表表达动态维度，基础符号至少包括 `B`、`N`、`Q`、`L`、`C`、`D`。
8. 组件接口规格应支持简单维度约束关系，例如 `C == d_model`、`D == latent_dim`。
9. 静态检查必须基于组件接口规格检查端口兼容性，运行时追踪必须把真实 tensor shape 和 dtype 与接口规格对比。

---

### 6. 组件组合模板

常用组件组合应通过 **组件组合模板** 复用。组件组合模板是配置层复用机制，不是新的运行时大组件封装。组件组合模板统一存放在 `configs/component_templates/`，每个模板一个 YAML 文件。

必须遵守：

1. 组件组合模板展开为多个普通组件配置条目。
2. 模板展开后的组件名使用 `<prefix>.<stage_name>`。
3. 模板前缀用于 GUI 折叠分组，也可用于冻结策略和组件初始化策略。
4. 模板内部节点在 GUI 中默认可折叠，但必须能展开查看每个语义阶段组件的输入输出。
5. 模板不能拥有独立权重身份；checkpoint、冻结和错误定位最终都落到展开后的组件名。

---

### 7. 文档与实现同步

涉及组件契约、组件路径、组件模板、GUI 可视化或运行时追踪的改动，必须同步检查文档。

必须遵守：

1. 术语变化先更新 `CONTEXT.md`。
2. 配置结构变化同步更新 `docs/framework-config.md` 或 `docs/component-config.md`。
3. 如果引入难以回退、未来读者会疑惑、且存在真实取舍的架构决策，应在 `docs/adr/` 新增 ADR。
4. 后续代码实现不得绕过本文件定义的组件执行图、组件接口规格和组件组合模板语义。

---

## Agent skills

### Issue tracker

Issues are tracked as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Triage uses the default five-label vocabulary. See `docs/agents/triage-labels.md`.

### Domain docs

This repo uses a single-context domain docs layout. See `docs/agents/domain.md`.

### Framework config

训练框架配置 schema 见 `docs/framework-config.md`，模型组件配置见 `docs/component-config.md`，组件接口规格约束见 `docs/component-interface.md`，GUI JSON 数据契约见 `docs/gui-data-contract.md`。
