# 组件接口规格说明

本文档定义 **语义阶段组件** 的严格输入输出框架约束。它服务于三个目标：

1. 让组件代码、实验配置、GUI 和静态检查器共享同一套接口语言。
2. 让 GUI 能从配置生成 **组件执行图**，并在运行前发现明显接线错误。
3. 为后续组件级运行时执行追踪提供统一规格，使真实 tensor shape、dtype、device、耗时和错误可以叠加回组件执行图。

## 权威来源

**组件接口规格** 的权威来源是组件类，而不是实验 YAML。

实验配置可以提供有限的 **接口覆盖参数**，例如 `d_model`、`latent_dim`、`num_surface`、维度别名或可选开关。这些参数只作为组件、DataModule 或 loss 接口计算的输入；用户不能直接在前端改写完整 `TensorSpec`，也不能直接删除端口、修改 dtype 或绕过 Python 侧接口计算。前端修改参数后，必须由 Python 重新导出接口规格和诊断结果。

组件类必须声明机器可读接口规格。推荐使用 Python dataclass：

```python
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TensorSpec:
    role: str
    shape: tuple[str | int, ...]
    dtype: str
    required: bool = True
    constraints: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True, slots=True)
class ComponentInterface:
    inputs: dict[str, TensorSpec] = field(default_factory=dict)
    outputs: dict[str, TensorSpec] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchInterface:
    outputs: dict[str, TensorSpec] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LossInterface:
    inputs: dict[str, TensorSpec] = field(default_factory=dict)
```

DataModule 类必须显式声明数据批接口规格。推荐提供一个配置感知的类方法，例如 `batch_interface(config) -> BatchInterface`：它可以读取 DataModule 配置中的采样数量、tokenizer 参数等静态配置来生成 shape 约束，但不能读取真实数据文件，也不能通过运行 `Dataset.__getitem__` 自动推断字段。这样静态检查在没有数据集文件的环境中也能复现，并且接口变化由 DataModule 类显式维护。

损失组件也必须显式声明损失接口规格。推荐提供 `loss_interface(config) -> LossInterface`：它声明损失会读取哪些状态路径以及对应的 `TensorSpec`，例如 `pred.occ_logits`、`batch.occ_nearSurface` 或 `vae.kl`。损失组件不是 `ModelComponent`，不进入 `components`，但应作为 `task.loss` 终点节点进入 GUI 编排界面，并且它的输入必须参与与组件输入相同的 role、shape 和 dtype 静态检查。

组件类还可以声明用于 GUI 节点内部展示的结构元数据。结构元数据只描述展示分区和可编辑配置字段，不描述权重名，也不改变组件接口规格：

```python
@dataclass(frozen=True, slots=True)
class StructureSection:
    name: str
    role: str
    params: tuple[str, ...] = ()
    repeat_from: str | None = None
    description: str = ""


@dataclass(frozen=True, slots=True)
class ComponentStructure:
    sections: tuple[StructureSection, ...] = ()
```

示例：

```python
structure = ComponentStructure(
    sections=(
        StructureSection("point embedding", role="embedding", params=("point_embed_hidden_dim", "d_model")),
        StructureSection("feature extractor", role="cross_attention", params=("heads", "d_head", "ff_mult")),
        StructureSection("processor blocks", role="self_attention_stack", params=("depth", "drop_path_rate"), repeat_from="depth"),
        StructureSection("KL bottleneck", role="bottleneck", params=("latent_dim",)),
    )
)
```

实验 YAML 只负责把接口里的局部输入输出名连接到全局 **组件路径**：

```yaml
components:
  surface.point_embed:
    _target_: model.components.vae_3d.SurfacePointEmbed3D
    inputs:
      points: batch.pts_surface
    outputs:
      tokens: vae.surface_tokens
```

GUI 或外部工具需要读取接口时，应由组件类接口规格导出 JSON/YAML；不要把实验 YAML 当成完整接口定义。

## 局部端口

组件接口规格约束的是局部端口名。

配置作者不应靠记忆或阅读 `forward` 实现来猜局部端口名。选定组件 `_target_` 后，开发工具应从组件类的 `interface` 自动导出输入/输出局部端口名，并可生成 `inputs` / `outputs` 配置骨架；配置作者只负责把这些局部端口名连接到右侧的全局 **组件路径**。

- `inputs` 左侧 key 必须是组件接口规格中声明的输入端口。
- `outputs` 左侧 key 必须是组件接口规格中声明的输出端口。
- required 输入端口必须在实验 YAML 中接线。
- optional 输入端口可以不接线；未接线时组件必须有明确默认行为。
- required 输出端口必须由组件 `forward` 返回。
- optional 输出端口可以由组件按配置或运行分支返回。

组件实现仍然遵守 `state -> outputs`：

```python
def forward(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
    points = state["points"]
    return {"tokens": tokens}
```

## 组件路径

全局组件路径使用点路径字符串。

建议命名空间：

- `batch.xxx`：原始 batch 字段
- `vae.xxx`：VAE 相关中间产物
- `occ.xxx`：占用编码产物
- `cond.xxx`：条件编码产物
- `pred.xxx`：预测产物

组件路径每段只能包含 ASCII 字母、数字、下划线或连字符，不允许空段、中文或空格。`batch.*` 是 DataModule 输出保留命名空间，普通模型组件不得写入；`task.*`、`loss.*`、`metadata.*` 是框架保留命名空间，普通组件不得读写。推荐命名空间之外可以扩展普通状态命名空间，但端口兼容性必须由 role、shape、dtype 和维度约束判断。

静态检查器必须把 `batch.xxx` 连接到当前 DataModule 的 **数据批接口规格**。数据批接口规格使用与组件端口一致的 `TensorSpec` 语言声明 batch 字段的 role、shape、dtype 和必需性；如果配置引用了数据批接口规格中不存在的 `batch.xxx` 字段，必须报告 error 级诊断。不能再把未知 `batch.xxx` 当作无条件存在的外部输入。数据批接口规格的权威来源是 DataModule 类的显式声明，而不是 Dataset 实现、样本文件或前端字段列表。

静态检查器必须检查：

1. 输入路径是否已有来源；`batch.xxx` 必须来自当前 DataModule 的数据批接口规格。
2. 输出路径是否重复写入。
3. 同一路径被多个组件读取时，其接口规格是否兼容。
4. 损失接口规格读取的状态路径是否存在且与声明兼容。
5. 组件书写顺序是否满足输入依赖。

## 维度符号

shape 使用统一 **维度符号** 表达动态维度。

基础符号：

- `B`：batch size
- `N`：输入点数量
- `Q`：query 点数量
- `L`：latent token 数量
- `C`：通道宽度或模型宽度
- `D`：latent 维度或特征维度

示例：

```python
ComponentInterface(
    inputs={
        "points": TensorSpec(role="point_cloud", shape=("B", "N", 3), dtype="float32"),
    },
    outputs={
        "tokens": TensorSpec(role="point_tokens", shape=("B", "N", "C"), dtype="float32"),
    },
)
```

组件可以声明简单维度约束：

```python
TensorSpec(
    role="latent_tokens",
    shape=("B", "L", "D"),
    dtype="float32",
    constraints=("L == latent_length", "D == latent_dim"),
)
```

静态检查器至少应支持：

1. 相同符号代表相同维度。
2. 整数字面量必须完全相同。
3. 未绑定符号可以从上游输出绑定。
4. `C == d_model`、`D == latent_dim` 这类组件参数约束。
5. 不支持判断的复杂表达式应给出 warning，而不是静默通过。

## 端口兼容规则

上游输出连接到下游输入时，静态检查器必须检查：

1. `role` 是否相同，或是否存在显式允许的 role 转换。
2. `dtype` 是否相同，或是否存在显式允许的 dtype 转换。
3. `shape` rank 是否相同。
4. 每一维的符号、整数或约束是否兼容。
5. required 输入是否全部有来源。

默认不做隐式转换。需要转换时，应新增显式语义阶段组件，例如 projection、reshape、sample、cast。

## dtype 规则

推荐 dtype 字符串：

- `float32`
- `float16`
- `bfloat16`
- `int64`
- `bool`

默认规则：

1. 训练主干 tensor 默认使用 `float32`。
2. 混合精度属于运行策略，不改变组件接口规格的默认 dtype。
3. label 或 index 类输入应显式声明 `int64` 或 `bool`。
4. 组件不能隐式假设输入 dtype；需要 dtype 变化时使用显式转换组件或在接口中声明允许转换。

## 静态检查错误

静态检查器必须至少能报告：

- `InvalidComponentName`：组件名不满足安全标识规则，例如为空、包含中文或空格、以点开头或结尾，或包含空路径段。
- `DuplicateComponentName`：前端会话中出现重复组件名。
- `InvalidComponentPath`：组件路径不满足点路径格式规则，例如包含中文、空格或空路径段。
- `ReservedComponentPath`：普通组件读写了保留命名空间，例如写入 `batch.*` 或读写 `task.*`。
- `ComponentDependencyCycle`：前端会话中的端口依赖形成环，无法拓扑排序为最终 YAML 执行顺序。
- `UnknownInputPort`：YAML 中声明了组件接口不存在的输入端口。
- `UnknownOutputPort`：YAML 中声明了组件接口不存在的输出端口。
- `MissingRequiredInput`：required 输入端口没有接线。
- `MissingRequiredOutput`：required 输出端口没有映射到组件路径。
- `MissingInputSource`：输入组件路径在当前执行顺序之前没有来源。
- `MissingBatchInterface`：当前 DataModule 没有提供可读取的数据批接口规格。
- `UnknownBatchField`：配置引用了数据批接口规格中不存在的 `batch.xxx` 字段。
- `MissingLossInterface`：当前损失组件没有提供可读取的损失接口规格。
- `UnknownLossInput`：损失接口规格声明或配置引用了不存在的输入状态路径。
- `RawOverrideConflict`：`raw_overrides` 试图覆盖节点、端口连线或参数控件管理的字段。
- `DuplicateOutputPath`：多个组件写入同一个组件路径。
- `IncompatibleRole`：上游输出 role 与下游输入 role 不兼容。
- `IncompatibleDType`：上游输出 dtype 与下游输入 dtype 不兼容。
- `IncompatibleShape`：shape rank、整数字面量或维度约束不兼容。
- `UnknownComponentParam`：前端会话声明了组件结构元数据未暴露的可编辑参数字段。
- `UnreturnedRequiredOutput`：运行时组件没有返回 required 输出。

错误消息必须包含组件名、端口名、组件路径和期望/实际规格，方便 GUI 定位。

## 运行时执行追踪

运行时执行追踪依附于一次组件执行图，不改变组件契约。

它是组件级诊断能力，不是第一版 GUI 运行控制台的普通训练动画机制。第一版训练或推理运行中，连线流动属于作业活跃动画，只表示作业正在运行；它不要求每个 batch 都采集组件输入输出，也不传真实 tensor 内容。

建议记录：

- 组件名
- 输入路径和输出路径
- 每个 tensor 的 shape、dtype、device
- 组件耗时
- 错误类型和错误消息

运行时检查必须把真实 tensor 与组件接口规格对比：

1. shape rank 不一致时报错。
2. 整数字面量维度不一致时报错。
3. dtype 不一致时报错或 warning，取决于接口是否允许转换。
4. device 只作为运行时观察值，不作为静态接口规格。

## GUI 展示规则

GUI 主实现采用 React 本地 Web 前端，工程目录为 `gui/`，图渲染使用 React Flow。前端直接维护运行时内存会话状态，不要求写出 `config-draft.json`、`graph.json`、`layout.json` 或诊断 JSON。唯一必须落盘的 GUI 编译产物是 Python 配置编译器成功生成的最终 `config.yaml`。

GUI 是可视化配置编排器：用户通过选择组件 `_target_`、查看组件类 `interface` 导出的局部端口名、连接组件路径并填写参数来生成前端会话状态。组件接口规格、端口兼容性诊断和最终配置写出必须由 Python 侧作为权威来源；React Flow 只负责交互和展示。前端即时检查只能作为轻量提示，不应阻止用户新增、删除或重连边。

前端可以提供“编译/导出 config.yaml”动作，并在编译成功后把可直接运行的 `config.yaml` 返回给用户。这个动作的权威检查必须由 Python 侧配置编译器完成：编译器读取前端提交的会话状态、组件类接口规格、组件结构元数据和模板规则，执行静态检查、规范化和 YAML 写出。前端可以做即时交互检查，但这些检查只用于标记和提示，不能把 React Flow 状态或前端拼接的 YAML 当作正确性证明。

浏览器前端不能直接执行本地 Python 命令。可以在 `gui/` 中提供本地 Node/Vite bridge 触发白名单 Python CLI：提交前端会话状态，调用 `tools/compile_gui_config.py`，并读取或返回 `config.yaml`。bridge 只负责进程调用和结果转发，不解析 Hydra 配置，不读取组件接口规格，不执行端口兼容判断，也不生成 YAML。

GUI 运行控制台可以基于最近一次成功导入校验或编译生成的可运行 `config.yaml` 启动训练或推理作业。运行控制台不直接运行前端会话状态；开始训练、开始推理、查看 loss、请求优雅停止、请求强制终止和查看输出清单的细节由 `docs/gui-data-contract.md` 约束。

节点布局只保存在前端运行时状态中，例如节点位置、缩放、模板折叠态和组件内部结构视图的简洁/展开态；它不改变 YAML 书写顺序、组件路径、端口连线或组件执行图语义。后续如果需要持久化布局，应单独设计，不要隐式恢复文件式 GUI 中间产物。

第二版组件节点可以包含组件内部结构视图，用于展示 layer / 子模块摘要和参数编辑入口。内部结构视图必须嵌入组件节点内部，不参与组件执行图连线，也不生成新的 `components` 条目。可编辑参数必须是组件配置字段或由组件显式声明的参数，不允许前端直接把任意内部 `nn.Module` 属性写入 YAML。

组件内部结构视图的数据来源必须是组件类显式声明的结构元数据。导出器可以读取 `ComponentStructure`，但不能把 `named_modules()`、参数名或权重路径自动提升为 GUI 可编辑契约。结构元数据中的 `params` 必须对应组件配置字段或明确声明的构造参数。

GUI 与 Python 配置编译器的交互必须遵守 `docs/gui-data-contract.md`。

必须展示：

1. 组件节点：组件名、`_target_`、接口摘要。
2. 输入输出端口：局部端口名、role、shape、dtype、required。
3. 连线：从上游输出组件路径到下游输入端口。
4. 错误标记：缺失输入、重复写入、端口未知、shape/dtype/role 不兼容。
5. YAML 书写顺序。

第二版可视化配置编排器还应在节点内部展示：

1. 组件内部结构摘要，例如 embedding、backbone、processor blocks、bottleneck、head。
2. 与内部结构相关的可调组件参数，例如 `depth`、`d_model`、`heads`、`latent_dim`。
3. 参数来源和写出字段，确保用户知道修改会落到哪个组件配置字段。

组件内部结构视图应支持简洁态和展开态。简洁态默认显示组件名、`_target_` 短名、输入/输出端口和一行内部结构摘要，例如 `embed -> extractor -> blocks x24 -> bottleneck`。展开态显示每个结构分区、参数控件、参数当前值和写回字段。深层或重复 block 不应逐个展开成大量 UI 节点，除非后续有明确逐层诊断需求。

参数控件类型应来自结构元数据或组件参数元数据，至少支持 `int`、`float`、`bool`、`enum`、`string`、`path` 和简单 `list[int|string]`。Hydra 插值或复杂表达式不在前端求值；前端只显示引用并允许保留或替换，解析和校验由 Python 侧完成。

可选增强：

1. 运行时 shape、dtype、device。
2. 组件耗时。
3. traceback 摘要。
4. 组件组合模板折叠和展开。

第一版不做：

1. 把普通训练 step 的作业活跃动画当作组件级运行时执行追踪。
2. 把真实 tensor 内容传给 GUI 作为连线动画数据。
3. 在前端直接运行未编译的前端会话状态。
4. 可视化修改组件组合模板。

这些边界不是永久禁止所有相关能力；如果后续需要组件级 trace、真实数据预览、会话持久化或更复杂运行控制，应作为独立能力设计。节点位置拖拽属于画布布局状态，不等于拖拽编辑组件语义。前端可以直接在内存会话中维护这些状态，失败时在界面中展示 Python 编译诊断。

导出 `config.yaml` 时，编译器至少应检查 `_target_` 可解析、局部端口名存在、required 输入已连接、输出路径无重复写入、端口 shape/dtype/role 兼容、模板展开/折叠写回语义明确、组件参数字段属于允许写出的配置字段。编译失败时前端应显示诊断并保持当前会话，不应生成标记为可运行的 YAML。

## 组件组合模板

组件组合模板是配置层复用机制。模板统一存放在 `configs/component_templates/`，每个模板一个 YAML 文件；模板展开后仍然是多个普通组件。

模板展开后的组件名使用：

```text
<prefix>.<stage_name>
```

GUI 必须体现模板打包关系：默认可以按 `<prefix>` 折叠显示，展开后必须显示每个语义阶段组件及其端口、连线、接口规格和运行时追踪。冻结策略、组件初始化策略和错误定位最终都应落到展开后的组件名。

## 实现约束

后续实现时应优先补齐：

1. `model.components.interface`：定义 `TensorSpec`、`ComponentInterface` 和导出工具。
2. 静态检查器：执行端口、路径、shape、dtype、role 检查。
3. 组件级运行时追踪器：后续诊断场景需要时，记录每个组件真实输入输出规格。
4. React 本地 Web 前端：放在 `gui/`，用 React Flow 负责折叠模板、自由连线、未连接提示、错误标记和运行时追踪展示。
5. 可在 `gui/` 内提供本地 Node/Vite bridge，用于触发白名单 Python CLI；bridge 不拥有配置语义。
6. 配置编译 CLI 入口使用 `tools/compile_gui_config.py`，核心编译逻辑放在 `framework/gui_config_compile.py`。
7. 配置导入逻辑使用 `tools/import_gui_config.py` / `framework/gui_config_import.py`，但默认直接返回前端会话状态，不写中间 JSON 文件。
8. 配置编译器有 error 级诊断时不得写出或覆盖标记为可运行的 `config.yaml`；没有 error 时写出 `config.yaml` 并返回退出码 0。
9. GUI 作业入口使用 `tools/run_gui_job.py` / `framework/gui_run_job.py` 这类白名单入口，读取可运行 `config.yaml` 并输出运行时事件流。
10. 后续确有在线选择配置、启动组件级 trace、热更新或会话持久化需求时，再引入本地 API 服务或持久化文件；不要默认恢复 `config-draft.json` / `graph.json` 文件式工作流。
