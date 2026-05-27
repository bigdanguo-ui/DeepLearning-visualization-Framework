# 模型组件配置说明

模型组件配置用于描述可替换模型部件，以及这些部件之间的数据依赖。它的目标是让单个实验配置从“写完整训练任务”收敛到“声明模型由哪些部件组成”。

组件配置只负责路径映射和部件参数。严格输入输出接口、shape、dtype、role 和静态检查规则见 `docs/component-interface.md`。

常用组件组合应作为 **组件组合模板** 存放在 `configs/component_templates/`。模板展开后仍然生成普通 `components` 条目，组件名使用 `<prefix>.<stage_name>`，便于 GUI 折叠展示、冻结策略和组件初始化策略定位。

可视化配置编排器中，用户从组件库拖入模板时，前端会话应立即展开为多个普通组件节点，并在每个节点上保留 `template: {name, prefix, stage}` 元数据。画布可以默认折叠显示模板组，也必须允许展开查看和编辑内部语义阶段组件的参数、端口和连线。第一版配置编译器默认写出展开后的普通 `components`，不尝试把会话状态写回模板引用形式。

`components` 只声明参与模型组件调度的语义阶段组件。训练 loss 不写在 `components` 里，而是作为 `task.loss` 下的 **损失组件** 单独配置；loss 读取组件状态并返回 `loss` 和指标。可视化配置编排器应把 loss 展示为配置编排图的终点节点；导出时仍由配置编译器写回 `task.loss`，并基于损失接口规格校验它读取的状态路径。

第一版配置编排图固定使用一个 DataModule 起点节点和一个 loss 终点节点。模型组件节点可以有任意多个；多个 DataModule 或多个 loss 的组合不通过 `components` 绕行表达，后续需要时再扩展训练配置和编译器。

GUI 组件库应由 Python 侧导出为 `datamodules`、`components`、`losses` 三类。前端可以用 `datamodules` 替换唯一数据源节点，用 `losses` 替换唯一损失终点节点，用 `components` 新增普通模型组件节点；三类节点都必须从 Python 声明的接口规格和默认参数生成，不允许前端硬编码。

损失组件 `_target_` 必须使用 `model.losses.*`。迁移到新目录时不保留 `framework.component_losses.*` 兼容路径；已有实验配置、测试和文档必须一次性改到新路径。

## 基本结构

组件按 YAML 书写顺序从上到下执行：

```yaml
components:
  vae_encoder:
    _target_: model.components.vae_2d.PointSetVAEEncoder2D
    inputs:
      edge_points: batch.edge_point
      shape_points: batch.shape_point
      gvd_points: batch.gvd_point
    outputs:
      latent: vae.latent
      shape_feature: vae.shape_feature
      kl: vae.kl

  vae_decoder:
    _target_: model.components.vae_2d.FieldVAEDecoder2D
    inputs:
      shape_feature: vae.shape_feature
      query_points: batch.query_points
    outputs:
      sdf: pred.sdf
      udf: pred.udf
      occ_logits: pred.occ_logits
```

`components` 是有序 mapping，不是固定槽位列表。组件数量由实验决定；没有使用的部件不要写 `null` 占位。

组件式训练任务会把这里出现的每个部件注册为可训练模块，模块名就是 mapping key。因此冻结策略和初始化策略也使用这些实验局部组件名，例如 `vae_encoder`、`partial_condition_encoder`、`latent_edm_decoder`。

组件名是语义 ID，不是展示标题。组件名必须匹配 `^[A-Za-z0-9_.-]+$`，不得为空，不得以点开头或结尾，不得包含连续点或其它空路径段，并且同一实验内不能重复。模板展开产生的 `<prefix>.<stage_name>` 也必须满足同一规则。中文、空格或更友好的节点标题应放在可选展示字段里，不能作为 YAML key、组件路径、冻结策略或初始化策略的引用目标。

配置作者写 `inputs` / `outputs` 时，左侧局部端口名必须来自 `_target_` 指向组件类的 `interface`。长期目标是不直接手写完整 `components` 配置，而是通过可视化配置编排器先选 `_target_`，再由前端展示 Python 导出的局部端口名，最后把端口连接到右侧的全局组件路径。例如把 `shape_feature` 接到 `vae.shape_feature`，或把 `query_points` 接到 `batch.pts_uniform`。

新增普通模型组件节点时，前端可以为输出端口生成默认路径，规则是 `<component_name>.<local_output_name>`。例如组件名为 `occ_encoder`、输出局部端口为 `latent` 时，初始输出路径可以是 `occ_encoder.latent`。输入端口不得自动猜测来源；新增组件只创建组件节点、参数快照和输出默认路径，输入映射保持为空或缺省。只有用户连线、模板展开或配置导入器明确给出的输入映射才写入前端会话，缺失 required 输入只需在界面中显示未连接，并由配置编译器在导出时诊断。

不要靠猜测、复制旧配置或阅读 `forward` 实现来确定局部端口名。新增组件时，必须先补齐组件类的 `interface`，再让可视化配置编排器、GUI 和静态检查器从同一个接口规格读取端口。可视化编排器的前端会话在导出 `config.yaml` 前必须经过 Python 侧静态检查和规范化。

可视化配置编排器最终应能导出一个可直接运行的 `config.yaml`。前端的“导出”按钮不应直接拼接 YAML 字符串，而应把当前前端会话提交给 Python 侧配置编译器；只有编译器完成接口读取、模板展开处理、端口兼容检查、参数字段检查和 YAML 规范化后，前端才把生成的 `config.yaml` 标记为可运行配置。

第一版编排器不提供 YAML 文本编辑器。已有 YAML 可以作为导入来源，由 Python 侧解析成前端会话状态；编译成功后的 `config.yaml` 可以在前端只读预览。用户实际编辑必须通过节点、端口连线和参数控件完成，不能通过修改 YAML 文本绕过配置编译器。

导入已有 YAML 是第一版必需能力。导入入口应是 Python 侧一次性逻辑，例如 `tools/import_gui_config.py`，核心逻辑放在 `framework/gui_config_import.py`。导入器读取已有训练配置并直接返回前端会话状态；不要求写出草稿、布局或诊断 JSON 文件。编排器暂不支持但不应丢失的配置字段必须保存在会话保留区中，并在后续编译时带回最终 `config.yaml`。导入成功只表示会话初始化成功，不表示配置已经通过编译或静态检查。

会话保留区只能保存编排器暂不管理的字段。若它与节点、端口连线或参数控件管理的字段冲突，编译器必须返回 error 级诊断；节点和控件中的用户编辑优先，保留区不得静默覆盖这些字段。

可视化配置编排器可以在前端根据内存会话状态和组件库数据生成实时画布，让新增、删除、重命名、启用/禁用和端口路径调整立即反映到界面。这个画布只服务于编辑体验，不能作为训练入口；用户真正导出的目标仍是经过 Python 配置编译器生成的 `config.yaml`。

配置编译器默认使用一次性 CLI 形式，入口为 `tools/compile_gui_config.py`，核心逻辑放在 `framework/gui_config_compile.py`。它读取前端提交的会话状态，成功时只输出最终 `config.yaml`，失败时把诊断返回前端显示；不要为了配置编译复制组件接口规格到前端，也不要默认引入常驻 Python Web API。

浏览器前端不能直接执行本地 Python 命令，因此可以在 `gui/` 内提供本地 Node/Vite bridge。bridge 的职责只限于把前端内存会话提交给 `tools/import_gui_config.py` / `tools/compile_gui_config.py` 等白名单逻辑、读取或返回最终 `config.yaml` 与诊断摘要；它不应解析 Hydra 配置、不做接口规格判断、不做端口兼容判断、不拼接最终 YAML，也不提供任意命令执行能力。

GUI 不要求固定工作目录，也不要求保存任何中间产物。新建编排时前端仍应让用户填写实验名；从已有 YAML 导入时，默认实验名使用 YAML 文件名去掉扩展名。`experiment.name` 写入最终训练配置时默认同值。需要中文或带空格名称时，使用可选 `experiment.display_name`。

可视化配置编排器可以在组件节点内部展示 layer / 子模块摘要，并提供参数编辑入口。参数编辑必须落到组件配置字段，例如 `depth`、`d_model`、`heads`、`latent_dim` 或 `point_embed_hidden_dim`；不要把 `feature_processors.0.attn.to_q.weight` 这类内部模块属性暴露为实验配置。内部结构视图服务于理解和配置，不改变组件执行图的节点粒度。

用户可以通过参数控件修改会影响 tensor 维度的构造参数或接口覆盖参数，例如 `d_model`、`latent_dim`、`num_surface` 或维度别名。前端不能直接编辑端口的完整 `TensorSpec`，也不能直接把某个端口 dtype 从 `float32` 改成 `int64`、删除组件声明的输出端口，或手写一份替代接口 schema。参数变化写回前端会话后，必须由 Python 侧在编译时重新计算接口规格并执行静态检查。

组件内部结构视图应由组件类显式声明的结构元数据驱动。结构元数据中的可编辑参数是白名单：只有出现在结构元数据 `params` 中、且能写回组件配置字段的参数才允许在前端节点内部编辑。前端不能通过扫描内部 `nn.Module` 自动发现可编辑项。

前端节点默认使用简洁态展示内部结构摘要，不逐层展开重复 block。需要编辑参数时，用户展开节点，按结构分区修改对应参数；这些修改仍然写回组件配置字段，而不是写入内部模块路径。

节点详情应在节点内部展开显示。单个节点的端口、参数、结构摘要和节点相关诊断不放在全局侧栏；全局侧栏只用于组件库、诊断列表、搜索过滤和实验状态等跨节点信息。顶栏用于导入、编译、导出、视图缩放和诊断显示开关等全局操作。侧栏和顶栏可以采用浮动样式，内容溢出时必须支持滚动。

可视化配置编排器的参数控件先支持常见配置类型：

- `int`：数字输入或 stepper，例如 `depth`、`latent_dim`。
- `float`：数字输入，例如 `drop_path_rate`、`lr`。
- `bool`：开关。
- `enum`：下拉选择，例如 `latent_key: mean | latent`。
- `string` / `path`：文本输入；路径类参数需要在元数据中显式标记。
- `list[int|string]`：简单列表，例如 `devices` 或模块名列表。

Hydra 插值或复杂表达式，例如 `${run.batch_size}`，第一版编排器不做可视化求值器。前端应能显示为引用值，并允许用户保留引用或替换为具体值；最终解析和校验仍由 Python 侧负责。

数据端口连接和配置参数引用必须分开表达。`inputs` / `outputs` 映射形成组件执行图的边；组件参数中的 Hydra 插值或引用值只显示在参数控件内部，不画成执行图边，也不参与端口兼容性判断。

可视化配置编排器允许用户自由连线。前端应支持连线新增、删除和重连，并把普通组件输入连线写入或移除目标组件的 `inputs` 映射；loss 输入连线写入或清空对应的 loss 路径参数。前端即时检查只做轻量提示，例如标出明显 shape 不匹配、缺失 required 输入或上一次 Python 诊断，不应阻止用户保留当前连线状态。最终 `config.yaml` 中的 `components` 顺序由配置编译器根据端口依赖拓扑排序生成；当多个组件之间没有依赖约束、存在多个合法顺序时，使用前端提交的组件列表顺序作为稳定 tie-breaker。节点布局编辑只保存前端画布状态，例如节点位置、缩放、模板折叠态和组件内部结构视图展开态。布局状态不属于实验配置，不写入 `components`，也不能改变最终 YAML 书写顺序、组件路径或端口连接。

配置编译成功的最低条件：

- 生成的 YAML 能被框架配置加载器解析。
- 每个组件 `_target_` 可解析到组件类。
- 组件 `inputs` / `outputs` 左侧局部端口名来自组件接口规格。
- required 输入端口已连接，输出路径没有重复写入。
- 端口 role、shape、dtype 和维度约束静态兼容；这些接口规格必须由 Python 根据组件类和接口覆盖参数重新计算，不能来自前端直接改写。
- 组件之间的端口依赖可以拓扑排序；依赖环必须作为 error 级诊断返回。
- 可编辑参数来自组件配置字段或结构元数据允许的字段。
- 模板实例能无歧义地展开为普通组件。

编译成功后，配置编译器只需写出最终 `config.yaml`。不要求刷新或写出组件图 JSON；前端可以用当前会话状态和编译结果更新界面。

编译失败时，前端应保留当前会话并显示诊断；不得覆盖已经成功导出的 `config.yaml`。

## 代码目录语义

目录名必须表达代码职责：

- `model.components`：放进入 `components` 配置、实现 `ModelComponent` 契约的语义阶段组件，例如 VAE、EDM、occupancy 相关组件。
- `model.losses`：放由 `task.loss` 实例化的损失组件，例如 field、topology、surface、occupancy loss。
- `model.state`：放组件状态、组件路径读写、初始状态构造等模型侧共享契约工具，供组件执行器、损失组件和 GUI 导出逻辑共同使用。
- `model.layers`：放 attention、feedforward、readout、归一化等与输入数据形态无关的神经网络共享层。
- `model.point`：放 FPS、point embedding、点云 shape 校验等点集/点云相关共享逻辑。
- `model.diffusion`：放 EDM 预条件、时间嵌入、扩散 block、扩散 loss 采样规则等扩散模型内部共享逻辑；只有可调度语义阶段仍放在 `model.components.edm`。
- `framework`：只放实验组装、组件运行、冻结、checkpoint 初始化、配置解析等框架逻辑，不放具体网络结构、模型内部共享层或损失组件。

具体网络结构模块之间不应互相 import。比如 `model.components.vae_3d` 不应从 `model.components.vae_2d` 复用 attention/readout；这类复用应先抽到中立共享模块，再由 2D、3D、EDM 组件共同依赖。

`model.components.edm` 只保留进入 `components` 配置的 EDM 语义阶段组件，例如条件编码、latent diffusion 训练解码组件和推理采样组件。`EDMPrecond`、`EDMBackbone`、`EDMBlock`、时间嵌入、预条件公式和扩散训练 loss 采样逻辑属于 `model.diffusion`，不直接作为组件执行图节点。

组件状态路径工具不属于 `framework`。`get_path`、`set_path`、`build_initial_state` 这类函数表达的是模型侧组件状态契约，应该由 `model.state` 提供；`framework` 的组件执行器、`model.losses` 的损失组件和 GUI 导出逻辑都依赖这个中立模块。

目录迁移不提供旧路径兼容 shim。旧 `_target_` 一旦移出原目录，就应从配置、测试和文档中删除旧引用，避免未来读者误以为旧目录仍然是允许的归属。

## 规定模板

实验配置里的每个 component 必须使用下面的固定内部外壳。标注为 `CUSTOM` 的位置可以改；未标注的位置保持不变。组件名 `<component_name>` 由实验自行命名，但必须能清楚表达这个部件在实验中的角色。

```yaml
components:
  "<component_name>":
    # CUSTOM: 指向具体模型部件类
    _target_: "model.components.<domain>.<ComponentClass>"
    # optional: false 时跳过这个部件
    enabled: true

    # CUSTOM: 局部输入名 -> 全局组件路径
    inputs:
      "<local_input_name>": "batch.<field_name>"

    # CUSTOM: 局部输出名 -> 全局组件路径
    outputs:
      latent: "vae.latent"
      "<local_output_name>": "vae.<artifact_name>"

    # CUSTOM: 以下字段全部传给 _target_ 的 __init__
    "<param_name>": "<param_value>"
```

可运行 YAML 中的多部件实验继续按 `components` 书写顺序表达执行顺序。该顺序可以由配置编译器从前端会话的自由连线拓扑排序生成：

```yaml
components:
  vae_encoder: ...
  partial_condition_encoder: ...
  latent_edm_decoder: ...
```

每个 component 只有三类内容：

- 固定框架字段：`_target_`、`enabled`、`inputs`、`outputs`。
- 可自定义映射：`inputs` 和 `outputs` 里的局部名字与组件路径。
- 可自定义部件参数：除固定框架字段外的其它字段，全部传给 `_target_` 的 `__init__`。

初始化 checkpoint 不写在 `components` 里。组件是否从 checkpoint 初始化，统一由 `task.init_components.<component_name>.checkpoint` 声明，避免同一个语义分散在任务和部件两处。`task.init_components` 是稀疏 mapping：只写需要初始化的组件；没有 checkpoint 的组件不要写空占位。组件改名后复用旧 checkpoint 时，在同一初始化项里写 `source_component` 指向 checkpoint 中的旧组件名。

可视化配置编排器可以在组件节点内编辑冻结状态和初始化 checkpoint，但这两类控制仍然属于训练任务：冻结写入 `task.freeze`，初始化写入 `task.init_components`。组件节点只承载组件结构、参数、输入输出映射和展示状态；不要把冻结或初始化 checkpoint 下沉到单个组件配置字段。

## 部件代码模板

每个 `_target_` 指向的类必须继承 `ModelComponent`。框架只认识 `state -> outputs` 这个契约，不认识部件内部网络结构。

```python
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from model.components.base import ModelComponent


class CustomComponent(ModelComponent):
    def __init__(
        self,
        # CUSTOM: 写这个部件需要的结构参数
        hidden_dim: int,
    ) -> None:
        super().__init__()
        # CUSTOM: 在这里定义具体网络结构

    def forward(self, state: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
        # CUSTOM: key 必须来自 YAML inputs 左侧局部名字
        x = state["<local_input_name>"]

        # CUSTOM: 在这里写部件特定前向逻辑
        y = x

        # CUSTOM: key 必须覆盖 YAML outputs 左侧局部名字
        return {
            "<local_output_name>": y,
        }
```

## 模型部件契约

每个非空 component 都是 Hydra `_target_`，并实现同一个调用契约：

```python
class ModelComponent(nn.Module):
    def forward(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        ...
```

运行时会把 `inputs` 右侧点路径读出来，组成局部 `state` 传给部件。部件返回局部输出字典，运行时再按照 `outputs` 写回全局组件状态。

## 点路径

`inputs` 和 `outputs` 使用点路径：

- `batch.xxx`：原始 batch 字段
- `vae.xxx`：VAE 部件产物
- `occ.xxx`：占用编码产物
- `cond.xxx`：条件编码产物
- `pred.xxx`：预测产物

组件路径每段只能包含 ASCII 字母、数字、下划线或连字符，不允许空段、中文或空格。`batch.*` 是 DataModule 输出保留命名空间，普通组件不能写入；`task.*`、`loss.*`、`metadata.*` 是框架保留命名空间，普通组件不能读写。`vae.*`、`occ.*`、`cond.*`、`pred.*` 是推荐命名空间，但不是唯一允许的普通组件状态命名空间。端口是否兼容仍由接口规格的 role、shape、dtype 和维度约束判断，不能只看路径前缀。

如果输入路径不存在，运行时直接报错。这样多个输入不会隐藏在位置参数里。

`vae.latent` 是可保存、可传递的压缩表示。3D VAE 中，`SurfaceVAEEncoder3D` / `OccFeatureVAEEncoder3D` 与下游 latent decoder 之间只传递 `vae.latent`（形状为 `[B, 256, 16]`，或由 `latent_length` / `latent_dim` 覆盖）；`shape_feature` 由 `SurfaceVAEDecoder3D`、`SurfacePointVAEDecoder3D` 或 `OccupancyVAEDecoder3D` 在组件内部从 latent 构建，不再作为 encoder 到这些 decoder 的组件路径传递。2D VAE 和 occupancy-feature 专用解码链仍可按各自接口声明传递 `shape_feature` / `occ_feature`。

## Surface point decoder 例子

如果实验需要直接从 VAE latent 重建 surface point cloud，可以添加一个 surface point decoder 部件：

```yaml
components:
  surface_point_decoder:
    _target_: model.components.vae_3d.SurfacePointVAEDecoder3D
    inputs:
      latent: vae.latent
    outputs:
      surface_points: pred.surface_points
    d_model: 512
    latent_length: 256
    latent_dim: 16
    shape_feature_depth: 24
    num_points: 2048
    depth: 4
    heads: 8
    d_head: 64
    ff_mult: 4
    drop_path_rate: 0.1
```

对应的任务级 loss 使用 Chamfer distance 比较无序点集，并可叠加 KL：

```yaml
task:
  loss:
    _target_: model.losses.VAE3DSurfaceLoss
    surface: 1.0
    kl: 1.0e-3
```

## Occupancy feature 编码/解码例子

如果实验需要先从 occupancy samples 编码出占用特征，再对另一组查询点预测 occupancy，可以组合两个部件：

```yaml
components:
  occ_encoder:
    _target_: model.components.vae_3d.OccFeatureVAEEncoder3D
    inputs:
      query_points: batch.pts_uniform
      occ: batch.occ_uniform
    outputs:
      latent: vae.latent
      mean: vae.mean
      logvar: vae.logvar
      kl: vae.kl
      occ_feature: occ.feature
    d_model: 512
    latent_length: 256
    latent_dim: 16
    depth: 4
    heads: 8
    d_head: 64
    point_embed_hidden_dim: 48
    ff_mult: 4
    drop_path_rate: 0.1

  occ_decoder:
    _target_: model.components.vae_3d.OccFeatureVAEDecoder3D
    inputs:
      occ_feature: occ.feature
      query_points: batch.pts_nearSurface
    outputs:
      occ_logits: pred.occ_logits
      occ: pred.occ
    d_model: 512
    point_embed_hidden_dim: 48
```

`occ_logits` 适合交给 BCE-with-logits 类 loss；`occ` 是 sigmoid 后的 occupancy 概率，适合推理或可视化。
`OccFeatureVAEEncoder3D` 是 VAE encoder，因此同时输出 `latent`、`mean`、`logvar`、`kl` 和用于解码的 `occ_feature`。

对应的任务级 loss 可以直接读取 `pred.occ_logits` 和目标 occupancy：

```yaml
task:
  loss:
    _target_: model.losses.VAE3DOccFeatureLoss
    occ: 1.0
    target_occ_path: batch.occ_nearSurface
```

## 多输入例子

EDM 类任务可以同时读取完整点云 latent 和 partial point cloud 条件：

```yaml
components:
  vae_encoder:
    _target_: model.components.vae_3d.SurfaceVAEEncoder3D
    inputs:
      points: batch.pts_surface
    outputs:
      latent: vae.latent

  partial_condition_encoder:
    _target_: model.components.edm.PartialPointConditionEncoder
    inputs:
      points: batch.input_partialPC
    outputs:
      condition: cond.latent

  latent_edm_decoder:
    _target_: model.components.edm.LatentEDMDecoder
    inputs:
      target_latent: vae.latent
      condition: cond.latent
    outputs:
      pred_latent: pred.latent
```

这比单链 `pipeline` 更明确，因为每个部件声明自己的输入来源。

EDM 推理不应继续使用训练 loss 组件。训练阶段的 `LatentEDMDecoder` 需要 `target_latent`，因为它计算 diffusion loss；推理阶段应使用只读取 `condition` 的采样组件，并保持组件名不变以便从同一个 checkpoint 加载 `latent_edm_decoder.net.*` 权重：

```yaml
components:
  latent_edm_decoder:
    _target_: model.components.edm.LatentEDMSampler
    inputs:
      condition: cond.latent
    outputs:
      pred_latent: pred.latent
    num_steps: 18
    rho: 7.0
```

这里的 `latent_edm_decoder` 是实验局部组件名，不是 Python 类名。只要组件名和内部网络参数路径保持一致，组件初始化策略仍可复用训练得到的 `component_modules.latent_edm_decoder.net.*` 权重。
