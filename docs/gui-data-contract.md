# GUI 交互与配置编译契约

本文档定义 React 本地 Web GUI 与 Python 配置编译器之间的职责边界。GUI 不再使用文件式中间产物：不要求写出 `config-draft.json`、`graph.json`、`layout.json`、导入诊断 JSON、编译诊断 JSON 或其它 GUI 工作目录文件。GUI 可以在前端运行时内存中维护编排状态；唯一必须落盘的编译产物是 Python 配置编译器成功生成的 `config.yaml`。

## 总原则

React Flow 负责画布渲染、节点交互、自由连线和轻量提示。组件接口规格、DataModule 数据批接口规格、loss 接口规格、端口兼容判断、依赖拓扑排序、模板展开和最终 YAML 规范化都由 Python 侧负责。

前端不得把 React Flow 状态、前端拼接 YAML 或前端轻量提示当作可运行配置。用户点击导出或编译时，前端把当前内存会话提交给 Python 配置编译器；只有编译器成功写出的 `config.yaml` 才能作为训练入口。

## 前端会话状态

前端会话状态是浏览器内存中的编辑状态，不是仓库产物。它至少包含：

- 实验名称和可选展示名。
- 唯一 DataModule 节点及其参数。
- 唯一 `task.loss` 节点及其参数和路径参数。
- 普通模型组件节点列表。
- 每个组件的 `name`、可选 `display_name`、`target`、`enabled`、`params`、`inputs`、`outputs` 和可选 `template` 元数据。
- `task.freeze` 训练状态控制，以及稀疏的 `task.init_components` 组件初始化 checkpoint 控制。
- React Flow 节点位置、折叠态和缩放等纯展示状态。

前端可以刷新页面后丢失未导出的会话状态。若后续需要保存草稿，应另行设计持久化能力；第一版不要求任何草稿文件。

## 多画布页面

GUI 可以包含多个画布页面。每个画布页面是前端会话状态的上层容器，至少维护：

- 一份前端会话状态。
- 一份由前端会话状态和组件库生成的配置编排图。
- 最近一次成功导入校验或编译生成的可运行 `config.yaml` 路径。
- 当前页面关联的运行作业列表和最近作业摘要。

多个画布页面可以并行存在，并可分别启动训练或推理作业。第一版不自动持久化完整前端会话草稿，也不写出 `config-draft.json`、`graph.json`、`layout.json` 之类中间文件。若需要恢复页面，用户应从最近配置路径重新导入已有 YAML；GUI 可以保存页面标题、最近配置路径、最近编译输出路径和作业历史摘要这类轻量页面索引状态，但不得把它当作可运行配置或完整草稿。

## 节点

配置编排图固定包含一个 DataModule 起点节点和一个 loss 终点节点。普通模型组件可以有多个。

新增普通模型组件时，前端只创建组件节点本身、参数快照和输出默认路径。输出默认路径为：

```text
<component_name>.<output_port>
```

新增组件不得自动填充任何输入。输入端口只由用户连线、模板展开或导入已有 YAML 时的明确映射产生。未连接 required 输入只需在前端节点上显示未连接状态，最终是否阻止导出由 Python 编译器决定。

组件名必须是安全语义 ID：只允许 ASCII 字母、数字、下划线、连字符和点，不得为空、以点开头或结尾、包含连续点或其它空路径段，同一会话内不得重复。中文、空格或友好标题只能放在展示名中。

## 端口与连线

前端必须支持连线新增、删除和重连。

普通组件连线规则：

- 新增或重连输入边时，前端更新目标组件的 `inputs[local_input_name]`。
- 删除输入边时，前端移除对应 `inputs` 映射或置为未连接 UI 状态。
- 输出端口路径可以由用户编辑，但普通组件不得写入 `batch.*`、`task.*`、`loss.*` 或 `metadata.*`。

loss 连线规则：

- loss 节点显示为终点节点。
- loss 不写入 `components`。
- loss 输入连线只修改 loss 构造参数中声明的路径参数。
- 配置编译器负责把 loss 写回 `task.loss` 并校验 loss 接口规格。

DataModule 连线规则：

- DataModule 节点显示 `batch.*` 输出端口。
- `batch.*` 字段必须来自 Python 侧 DataModule 数据批接口规格。
- 前端不得维护独立 batch 字段列表。

## 训练状态与初始化 checkpoint

普通模型组件节点必须显示冻结策略的最终有效状态：`task.freeze.default: true` 时默认冻结，`trainable_modules` 中的组件可训练；`task.freeze.default: false` 时默认可训练，`modules` 中的组件冻结。前端显示的雪花标记表示该组件最终冻结，火焰标记表示该组件最终参与训练。

前端切换单个组件冻结状态时，只能更新 `task.freeze.modules` 或 `task.freeze.trainable_modules`，不得把冻结状态写入 `components.<component_name>`。组件名重命名或删除时，前端会话必须同步更新冻结策略中的组件名引用。

组件初始化 checkpoint 只通过 `task.init_components.<component_name>.checkpoint` 声明。`task.init_components` 是稀疏 mapping：没有 checkpoint 的组件不写空占位。前端可以编辑 `checkpoint`、`strict_load` 和可选的 `source_component`，但不得把初始化 checkpoint 写入组件自身参数。组件名重命名或删除时，前端会话必须同步更新初始化策略中的组件名引用；如果仍需从旧 checkpoint 的旧组件名加载权重，保留 `source_component` 指向 checkpoint 内的源组件名。

## 运行与推理策略编辑

GUI 可以提供运行策略编辑视图，但它不是 YAML 文本编辑器。第一版只允许编辑这些运行策略受控字段：

- `run.devices`
- `run.batch_size`
- `run.steps.total`
- `run.steps.evaluation`
- `run.steps.checkpoint`
- `run.resume_from_checkpoint`

GUI 可以提供推理策略编辑视图，但第一版只允许编辑这些推理策略受控字段：

- `predict.input`
- `predict.split`
- `predict.output_dir`
- `predict.device`
- `predict.limit`
- `predict.exports`

这些字段修改后，当前前端会话应标记为待重新编译。开始训练或推理时，只能使用最近一次成功导入校验或编译生成的可运行 `config.yaml`；如果前端会话已经变更但尚未重新编译，运行按钮必须禁用或提示先编译。

## 前端轻量提示

前端轻量提示只用于用户体验，不是阻断规则。前端可以显示：

- required 输入未连接。
- 明显 shape rank 不一致。
- 明显 dtype 不一致。
- 可能重复写入同一路径。
- 上一次 Python 编译返回的诊断摘要。

即使存在这些提示，前端也应允许用户继续编辑、保留当前画布状态并再次提交编译。只有 Python 配置编译器能决定 `config.yaml` 是否可写出。

## 组件库

GUI 组件库必须由 Python 侧提供，分为：

- `datamodules`：可替换唯一 DataModule 起点节点。
- `components`：可拖入多个普通模型组件。
- `losses`：可替换唯一 loss 终点节点。

组件库数据来自 Python 类声明的接口规格、结构元数据和默认参数。前端不得硬编码组件候选列表、端口 schema、DataModule batch 字段或 loss 输入 schema。

本地 Node/Vite bridge 可以提供读取组件库的接口，但 bridge 只负责调用白名单 Python 逻辑并把结果返回给前端，不承担接口判断。

## 配置编译

配置编译器入口：

```text
tools/compile_gui_config.py
```

核心逻辑模块：

```text
framework/gui_config_compile.py
```

前端提交当前内存会话给配置编译器。配置编译器必须执行：

1. 组件名和组件路径格式检查。
2. `_target_` 解析。
3. 组件接口规格、DataModule 数据批接口规格和 loss 接口规格读取。
4. required 输入连接检查。
5. `batch.*` 字段存在性检查。
6. 重复输出路径检查。
7. role、shape、dtype 和维度约束兼容检查。
8. 依赖环检查和组件拓扑排序。
9. 组件参数字段检查。
10. 组件组合模板展开。
11. `task.loss` 写回。
12. 最终 `config.yaml` 规范化写出。

编译失败时，配置编译器不得写出或覆盖已有 `config.yaml`。前端只在界面中显示诊断，不要求写出诊断文件。

编译成功时，配置编译器写出最终 `config.yaml`。不要求自动写出组件图 JSON；如果前端需要展示最终图，应直接用当前会话状态和编译结果在界面中更新。

## GUI 运行控制台

GUI 运行控制台用于基于可运行 `config.yaml` 启动、停止和观察真实训练或推理作业。它不直接运行前端会话状态，不解释 React Flow 状态，也不跳过配置编译器。

第一版运行控制台至少支持：

- 基于当前页面最近一次可运行 `config.yaml` 开始训练。
- 基于当前页面最近一次可运行 `config.yaml` 开始通用推理。
- 查看训练 loss 和其它标量指标曲线。
- 请求优雅停止，并尽量让训练保存可恢复 checkpoint。
- 请求强制终止，不保证保存 checkpoint。
- 查看作业输出目录、作业配置和作业输出清单。

每次启动作业前，GUI 应生成唯一 `job_id` 和唯一作业输出目录，并基于最近可运行 `config.yaml` 写出作业运行配置副本。作业运行配置副本可以注入唯一运行名或输出位置，避免多个并行作业共享同一个 `log/`、`checkpoint/` 或 `predict/` 目录。作业运行配置副本必须落盘到作业输出目录，作为本次实际运行的配置快照；它不是 GUI 草稿中间产物。GUI 也可以写出轻量 `gui-job.json` 这类作业元信息文件，只记录 job id、作业类型、源配置、作业配置、页面 id 和启动时间等摘要，不保存完整前端会话状态。

多个画布页面可以并行启动多个运行作业。第一版不做自动 GPU 调度、排队、抢占或资源锁；如果多个作业可能使用同一设备或输出位置，GUI 只显示非阻断资源冲突提示，由用户决定是否继续。

## 运行时事件流

GUI 作业入口应输出机器可读运行时事件流，供 bridge 转发给前端。第一版事件只表达作业生命周期、导出和标量指标，不做普通训练 step 的组件级运行时执行追踪，也不传真实 tensor 内容。

建议第一版事件类型包括：

- `job_started`
- `job_cancel_requested`
- `job_cancelled`
- `job_killed`
- `job_failed`
- `job_completed`
- `artifact_exported`
- `metric_updated`

`metric_updated` 事件是前端训练指标视图的实时数据源。长期实验记录仍由 Lightning logger、TensorBoard 或 wandb 等训练日志系统负责；前端不直接解析 TensorBoard event 文件作为实时 loss 数据源。

训练或推理运行中，前端可以在配置编排图节点和连线上显示作业活跃动画。该动画只表示作业处于活跃状态，不表示真实 tensor 沿某条 React Flow 边传输，也不能替代组件级运行时执行追踪。

## 作业输出查看

第一版输出查看只展示：

- 作业输出目录。
- 作业运行配置副本，例如 `<job_output_dir>/config.yaml`。
- 作业元信息文件，例如 `<job_output_dir>/gui-job.json`。
- 作业输出清单，例如 `checkpoint/*.ckpt`、`predict/**/*`、`log/*`。

第一版不内置 OBJ、PLY、NPZ 或 tensor 预览器。几何或张量预览应作为后续独立能力设计。

## 导入已有 YAML

导入已有 YAML 是前端交互能力，不要求生成中间文件。导入流程应由 Python 侧解析已有训练配置，并把解析出的会话状态直接返回给前端内存。

导入器可以复用：

```text
tools/import_gui_config.py
framework/gui_config_import.py
```

## 端口级画布反馈

配置编排图在前端画布中的连线必须保持端口级语义：每条 React Flow 边都应绑定到源节点的具体输出端口和目标节点的具体输入端口。组件到组件的连接不得退化成节点级默认 handle，也不得为了表达组件之间的连接创建额外中间节点。

同一对组件之间可以存在多条信息路径连接，例如一个组件同时输出 `latent` 和 `tokens` 给下游组件。前端应把这些路径显示成多条独立连线，并用稳定的路径派生颜色区分不同信息；诊断状态可以通过虚线、动画、线宽或节点诊断摘要表达，但不应覆盖“不同路径不同颜色”的基本反馈。

## DataModule 参数模板

GUI 组件库必须为 DataModule 导出可编辑参数模板。模板来自 Python 侧 DataModule 类声明或构造签名，不由前端硬编码。对于 NPZ 类数据模块，前端应能预先显示 `root`、`loader.batch_size`、`train_dataset.num_surface` 等输入框；`split` 这类由 DataModule 内部固定传入 Dataset 的参数不进入模板，也不需要在前端编辑。

参数模板可以包含嵌套对象。前端展示时可以把嵌套键展开成点路径输入框，例如 `train_dataset.num_surface`，但提交给配置编译器的前端会话仍必须保留嵌套对象结构，不能把点路径当成最终 YAML 的扁平 key。

但导入器不写 `config-draft.json`、`layout.json` 或导入诊断文件。导入成功只表示前端会话可被初始化，不代表配置已经通过编译。

当前 GUI 不支持但训练配置加载器支持的字段，应在前端会话中的保留区保存，并在编译时由 Python 合并回最终 `config.yaml`。如果保留字段与节点、端口连线或参数控件管理字段冲突，配置编译器必须返回 error 诊断，不能静默覆盖。

## Bridge 约束

浏览器前端不能直接执行本地 Python 命令。需要触发 Python 时，可以在 `gui/` 中提供本地 Node/Vite bridge。

bridge 只允许：

- 读取 Python 侧组件库。
- 调用导入逻辑并返回前端会话状态。
- 调用配置编译逻辑并在成功时返回或写出 `config.yaml`。
- 把编译错误摘要返回给前端展示。
- 调用白名单 GUI 作业入口启动训练或推理作业。
- 管理 GUI 作业进程生命周期，并把运行时事件流转发给前端。
- 处理优雅停止、强制终止和作业输出清单读取请求。

bridge 不得：

- 解析 Hydra 配置。
- import 任意 Python 模块来做接口判断。
- 判断端口兼容性。
- 生成或规范化最终 YAML。
- 暴露任意命令执行接口。
- 承担自动 GPU 调度、作业排队或资源抢占。
- 把未编译前端会话状态当作训练或推理输入。

## 工程目录

React 前端工程放在仓库根目录：

```text
gui/
```

Python 配置编译逻辑放在：

```text
framework/gui_config_compile.py
```

Python 配置导入逻辑放在：

```text
framework/gui_config_import.py
```

Python GUI 作业入口建议放在：

```text
tools/run_gui_job.py
framework/gui_run_job.py
```

后续若需要持久化草稿、布局或编译诊断，应作为新的能力单独设计，不要隐式恢复 `config-draft.json` / `graph.json` 文件式工作流。
