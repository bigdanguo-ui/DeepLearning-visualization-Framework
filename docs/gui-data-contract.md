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

bridge 不得：

- 解析 Hydra 配置。
- import 任意 Python 模块来做接口判断。
- 判断端口兼容性。
- 生成或规范化最终 YAML。
- 暴露任意命令执行接口。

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

后续若需要持久化草稿、布局或编译诊断，应作为新的能力单独设计，不要隐式恢复 `config-draft.json` / `graph.json` 文件式工作流。
