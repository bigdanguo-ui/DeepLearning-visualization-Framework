# 训练框架配置说明

本项目里的 **框架** 指实验组装层，不指具体 Encoder、Decoder 或网络结构。训练配置的职责是把一次实验需要的数据、训练任务、训练器、日志和 checkpoint 规则清楚地组装起来。

## 顶层结构

训练实验配置统一使用这些顶层字段：

```yaml
defaults:
  - base_train
  - _self_

experiment:
  name: exp_name

run:
  devices: [0]

datamodule:
  _target_: ...

components:
  vae_encoder: ...
  vae_decoder: ...

task:
  _target_: framework.component_task.ComponentTask
  _recursive_: false
  components: ${components}
  loss:
    _target_: ...
  optimizer:
    lr: ...
    weight_decay: ...
  freeze:
    default: false
    modules: []
    trainable_modules: []
  init_components:
    vae_encoder:
      checkpoint: ${paths.result_root}/BPCC3D/exp0402_vae/checkpoint/step0050000.ckpt
      strict_load: true

trainer:
  ...

predict:
  input: null
  split: val
  output_dir: ${experiment.result_dir}/${experiment.project}/${experiment.name}/predict
  device: auto
  limit: null
  exports: {}
```

各字段职责：

- `paths`：跨机器可变的路径根，例如 `paths.result_root` 和 `paths.dataset_root`。
- `experiment`：实验元信息，例如项目名、实验名、输出目录、环境变量和日志开关。
- `run`：运行策略，例如设备、batch size、恢复训练 checkpoint、checkpoint 间隔和验证间隔。
- `datamodule`：Hydra 实例化的 Lightning DataModule。DataModule 类必须显式提供数据批接口规格，供 GUI 和静态检查器强校验 `batch.*` 输入路径；该接口可以读取 DataModule 配置生成 shape 约束，但不能读取真实数据或从 Dataset 样本自动推断。
- `components`：实验要组装的模型部件。
- `task`：实验显式声明的 LightningModule。组件式实验使用 `ComponentTask`，并在这里声明 loss、optimizer、freeze 和初始化策略；`task.loss` 指向 `model.losses` 下的损失组件，不属于 `framework`。损失组件必须显式提供损失接口规格，供 GUI 和静态检查器校验它读取的 `batch.*`、`pred.*`、`vae.*` 等状态路径。
- `trainer`：直接传给 Lightning Trainer 的参数。
- `predict`：通用推理入口读取的推理策略，包括输入来源、输出目录、导出路径和格式；模型权重来源仍由 `task.init_components` 决定。

第一版可视化配置编排器与当前训练配置结构保持一致：一个实验配置只有一个 `datamodule` 和一个 `task.loss`。多个 DataModule、多个 loss 组合、loss 权重编排或多任务训练不在第一版配置编排图语义内，后续需要单独扩展配置 schema 和编译规则。

GUI 可以导入已有训练配置并生成配置草稿，也可以只读展示配置编译器生成的 `config.yaml`。第一版不把 YAML 文本编辑作为配置入口；可运行 YAML 必须由 Python 侧配置编译器写出。

导入已有训练配置必须由 Python 侧配置导入器完成，不能由前端解析 YAML。导入器应把当前编排器能理解的 `datamodule`、`components`、`task.loss`、端口映射和参数转换为配置草稿；暂不支持但应保留的字段写入 `raw_overrides`，并在后续编译时合并回最终训练配置。

GUI 组件库必须同时导出可选 DataModule、模型组件和损失组件。DataModule 候选来自显式声明数据批接口规格的 DataModule 类；模型组件候选来自声明组件接口规格的 `ModelComponent` 子类；loss 候选来自声明损失接口规格的损失组件类。前端只消费该目录数据，不维护独立候选列表。

通用默认值放在 `configs/base_train.yaml`。单个实验配置显式保留 `components` 和 `task`，从基础训练配置继承路径、运行策略、训练器默认值和通用推理默认值。

`framework` 可以执行组件状态契约，但不拥有这个契约。组件状态和组件路径读写工具由 `model.state` 提供，避免模型侧损失组件反向依赖框架目录。

目录语义修正采用直接迁移，不保留旧 `_target_` 兼容路径。例如损失组件迁入 `model.losses` 后，实验配置必须使用 `model.losses.*`，不继续支持 `framework.component_losses.*`。

## GUI 受控运行字段

GUI 可以编辑部分 `run` 和 `predict` 字段，但它不是 YAML 文本编辑器。字段被修改后，必须重新经过配置编译器生成可运行 `config.yaml`，才能交给训练或推理作业运行。

第一版运行策略受控字段：

```yaml
run:
  devices: [0]
  batch_size: 64
  resume_from_checkpoint: null
  steps:
    total: 50000
    checkpoint: 2000
    evaluation: 2000
```

这些字段分别对应 GUI 中的设备、批大小、恢复训练 checkpoint、最大步数、checkpoint 保存频率和验证频率。第一版不开放任意 `run.*` 字段，也不开放完整 `trainer.*` 编辑；`trainer` 仍作为直接传给 Lightning Trainer 的配置分组，由配置文件或后续高级能力管理。

第一版推理策略受控字段：

```yaml
predict:
  input: null
  split: val
  output_dir: ${experiment.result_dir}/${experiment.project}/${experiment.name}/predict
  device: auto
  limit: null
  exports: {}
```

GUI 第一版只通过这些字段启动通用推理入口。`predict.occ_mesh`、`predict.geometry_metrics` 等特定任务后处理配置不在第一版运行控制台编辑范围内，后续应作为单独推理模式扩展。

## GUI 作业运行配置

GUI 运行控制台启动训练或推理时，只能使用最近一次成功导入校验或编译生成的可运行 `config.yaml`。如果前端会话已经变更但尚未重新编译，不能直接用该会话启动作业。

每次启动 GUI 运行作业前，应基于最近可运行 `config.yaml` 生成一份作业运行配置副本，并写入唯一作业输出目录。该副本是本次实际运行的配置快照，不是 GUI 草稿中间产物。

训练作业的唯一输出目录应避免复用原始实验目录。当前训练框架使用：

```text
<experiment.result_dir>/<experiment.project>/<experiment.name>/
```

作为训练根目录，因此 GUI 作业运行配置可以给 `experiment.name` 注入唯一运行名，例如：

```text
surface2surface_20260601_153012_a1b2
```

推理作业也应把 `predict.output_dir` 指向该作业独占目录下的推理输出位置，避免多个并行作业写入同一路径。

建议作业输出目录至少包含：

```text
config.yaml
gui-job.json
log/
checkpoint/
predict/
```

`config.yaml` 是作业运行配置副本。`gui-job.json` 是轻量作业元信息文件，只记录 job id、作业类型、源配置路径、作业配置路径、页面 id 和启动时间等摘要，不保存完整前端会话状态。

多个 GUI 作业可以并行运行，但第一版不做自动 GPU 调度、排队、抢占或资源锁。GUI 只能根据 `run.devices`、`trainer.devices` 或 `predict.device` 显示资源冲突提示，由用户决定是否继续启动。

## Checkpoint 语义

本项目区分两类 checkpoint：

```yaml
run:
  resume_from_checkpoint: null
```

`run.resume_from_checkpoint` 用于恢复同一次训练。它会交给 Lightning `Trainer.fit(ckpt_path=...)`，语义是恢复模型权重、optimizer、scheduler 和 global step。

初始化 checkpoint 用于一次新训练开始前初始化权重，例如 fine-tune 或只训练某个 head。它不是恢复训练，不应该承担 optimizer 或 global step 的语义。组件式任务使用稀疏的 `task.init_components` 声明哪些组件从 checkpoint 初始化：

```yaml
task:
  init_components:
    surface_encoder:
      checkpoint: ${paths.result_root}/BPCC3D/exp0402_vae/checkpoint/step0050000.ckpt
      strict_load: true
      source_component: vae_encoder
```

没有初始化的组件不要写空占位。`components` 不承载初始化 checkpoint；它只描述部件结构、输入输出映射和部件自身参数。`task.init_components` 的 key 必须匹配 `components` 中实际出现的组件名。只要声明了 checkpoint，框架至少要匹配并加载一个 tensor；如果 key 前缀或模型结构不兼容导致匹配数量为 0，训练会直接报错，避免静默跳过初始化。

当当前实验组件名与 checkpoint 里的组件名不一致时，使用 `source_component` 显式声明 checkpoint 中的源组件名。例如当前组件叫 `surface_encoder`，但旧 checkpoint 保存的是 `component_modules.vae_encoder.*`，则写 `source_component: vae_encoder`。不写 `source_component` 时默认使用当前组件名。

可视化配置编排器编辑组件初始化时，也必须写入同一个 `task.init_components.<component_name>` 位置。前端只负责采集 checkpoint 路径和 `strict_load` 开关，最终 YAML 仍由 Python 配置编译器规范化写出。

推理入口不单独声明 checkpoint。模型权重来源沿用组件初始化策略，由 `task.init_components.<component_name>.checkpoint` 决定：

```yaml
task:
  init_components:
    vae_encoder:
      checkpoint: ${paths.result_root}/EXP/name/checkpoint/last.ckpt
      strict_load: true
    vae_decoder:
      checkpoint: ${paths.result_root}/EXP/name/checkpoint/last.ckpt
      strict_load: true
```

`predict` 只描述推理输入和导出行为：

```yaml
predict:
  input: null
  split: val
  output_dir: ${experiment.result_dir}/${experiment.project}/${experiment.name}/predict
  device: auto
  limit: null
  exports:
    pred.surface_points: ply
    batch.gt_completePC: ply
```

推理入口实例化 `cfg.task` 时会保留 `task.init_components`，由组件初始化逻辑加载每个组件的 checkpoint。通用推理不恢复 optimizer、scheduler 或 global step；同一个完整训练 checkpoint 可以被多个组件初始化项引用，最终由组件名匹配各自权重。

通用推理入口只负责加载配置、按 `task.init_components` 初始化组件权重、准备输入 batch、运行模型并导出声明的组件状态路径。特定任务后处理不写在通用推理入口内；例如 occupancy 体素场到 OBJ 网格的 marching cubes 重建应放在 `utils` 中，并由 occupancy 专用推理入口在复用通用推理能力后显式调用。

occupancy 网格推理入口使用同一个特定任务入口覆盖直接 occupancy VAE 和 surface-to-occupancy bridge。入口不根据组件类或组件名猜测语义，只读取 `predict.occ_mesh` 中显式声明的查询输入路径和 logits 输出路径：

```yaml
predict:
  occ_mesh:
    query_input_path: batch.pts_uniform
    logits_path: pred.uniform_logits
    mirror_query_paths: [batch.pts_nearSurface]
    output_name: pred.mesh
    bounds: [-1.0, 1.0]
    resolution: 128
    chunk_size: 65536
    threshold: 0.0
```

第一版 occupancy 网格推理要求单样本 batch。用于 mesh 导出的 DataModule 或外部 `.npz` 输入必须让每次推理只包含一个样本；如果入口检测到 batch size 大于 1，应直接报错并提示把推理 batch size 调为 1。

occupancy 网格推理入口仍应执行通用 `predict.exports`，用于导出输入 partial 点云、GT 点云或调试 tensor；marching cubes OBJ 是 `predict.occ_mesh` 声明的额外后处理产物，不替代通用导出。

occupancy 网格推理入口文件命名为 `predict_occupancy_mesh.py`，并提供 `run_predict_occupancy_mesh(config_path)` 函数，便于脚本入口和测试复用。

occupancy mesh OBJ 输出沿用通用推理的样本目录布局：`<predict.output_dir>/<sample_key>/<output_name>.obj`。例如 `output_name: pred.mesh` 会写出 `pred.mesh.obj`，并与同一样本的点云或调试导出放在同一目录。

`predict.exports` 使用组件路径到导出格式的 mapping。`batch.*` 路径按 DataModule 字段名导出，`pred.*` / `vae.*` 等路径按组件状态导出。通用推理入口第一版支持：

- `ply`：点云 tensor，形状为 `[N, 3]`。
- `obj`：真实 mesh，必须包含 `vertices` 和 `faces`，不能把点云写成 vertex-only OBJ。
- `npz` / `npy` / `pt`：保存 tensor 或数组数据。

通用推理入口不解析命令行参数。使用时只在 `Predict.py` 顶部指定 `CONFIG_PATH`，或在其它特定任务推理入口中调用 `run_predict(config_path)` / `load_predictor(config_path)`；输入来源、split、导出路径、导出格式、设备和数量限制都从 `predict.*` 读取，权重来源从 `task.init_components.*.checkpoint` 读取。

通用推理入口默认使用 `predict.split: val`，也可显式指定 `test`；只有 DataModule 真正提供 `test_dataloader()` 时才能使用 test split。`predict.input` 为空时使用 DataModule；非空时走外部输入。外部输入第一版支持单个 `.npz` 文件或 `.npz` 目录，字段名必须与 DataModule batch 字段一致。

## 几何后评估

几何后评估用于在推理完成后比较预测几何产物和数据集真实几何，不属于训练 loss，也不进入 `components` 或 `task.loss`。第一版目标是计算 L1 Chamfer Distance，并支持预测或 GT 任一侧为 OBJ mesh 或 PLY 点云。

几何后评估入口文件命名为 `evaluate_geometry.py`，并提供 `run_evaluate_geometry(config_path)` 函数；可复用核心逻辑放在 `utils/geometry_eval.py`。评估配置挂在 `predict.geometry_metrics` 下，不与 `predict.exports` 混用。

```yaml
predict:
  geometry_metrics:
    l1_chamfer:
      pred_filename: pred.mesh.obj
      gt_root: ${paths.dataset_root}/gt_mesh
      gt_candidates: ["{sample_key}.obj", "{sample_key}.ply"]
      output_dir: ${predict.output_dir}/geometry_metrics
      sample_points: 10000
      seed: 0
      resample_pred: false
      resample_gt: false
      fail_fast: false
```

几何后评估读取已经落盘的推理产物和 GT 几何文件。预测文件默认沿用通用推理的样本目录布局，通过 `<predict.output_dir>/<sample_key>/<pred_filename>` 定位；GT 文件由 DataModule 提供的 `sample_key` 和评估配置中的根目录、文件名模板对应。DataModule 只负责提供样本身份，不在 batch 中直接塞入 mesh 文件内容。

GT 几何文件必须通过显式模板匹配，不能由评估器扫描目录后模糊猜测。单一格式数据集可使用 `gt_pattern`，例如 `"{sample_key}.obj"`；混合格式数据集可使用 `gt_candidates`，例如 `["{sample_key}.obj", "{sample_key}.ply"]`，评估器按顺序查找，全部缺失时报错。

OBJ 参与 L1CD 时必须先按三角面面积加权采样为点集；采样点数和随机种子由评估配置显式声明，保证可复现。PLY 在第一版一律作为点云输入，只读取 vertex xyz，即使文件包含 faces 也忽略；PLY 默认按原点集参与计算，不做隐式重采样，只有配置显式开启预测侧或 GT 侧重采样时才改变点集数量。

`l1_cd` 的定义必须与训练侧 surface Chamfer 损失保持一致：`mean_x min_y ||x-y||_1 + mean_y min_x ||y-x||_1`，双向项相加，不除以 2。

L1CD 评估必须同时写出逐样本 CSV 和汇总 JSON。逐样本 CSV 至少包含 `sample_key`、`pred_path`、`gt_path`、`l1_cd`、`pred_points` 和 `gt_points`；汇总 JSON 至少包含 `mean_l1_cd`、`median_l1_cd`、`num_samples`、`num_failed`、采样配置和失败样本列表。

几何后评估默认遇到单样本失败时记录错误并继续处理后续样本；可通过 `fail_fast: true` 切换为首次失败即中断。预测文件缺失、GT 文件缺失、OBJ 没有 faces、PLY 空点云或采样失败都必须进入失败记录，不能静默跳过。

## 训练输出与冻结策略

本项目区分 **训练输出** 和 **冻结策略**：

组件式配置中，哪些输出参与 loss 由 `task.loss` 决定；哪些参数参与优化由 `task.freeze` 决定。组件名就是冻结策略里的模块名：

```yaml
task:
  freeze:
    default: true
    modules: []
    trainable_modules: [vae_decoder]
```

含义是默认冻结所有组件，只放开 `vae_decoder`。

GUI 中的冻结/可训练标记显示的是这段配置的最终有效结果：雪花表示组件参数冻结，火焰表示组件参数参与训练。前端切换单个组件状态时只修改 `task.freeze`，不在 `components.<component_name>` 下新增冻结字段。

## Hydra 实例化

组件替换继续使用 Hydra `_target_`：

```yaml
datamodule:
  _target_: datamodule.npz_2d.NPZ2DDataModule

components:
  vae_encoder:
    _target_: model.components.vae_2d.PointSetVAEEncoder2D
```

框架层只做组装、路径解析、类型检查和错误提示，不维护额外的 registry。

## 模型组件配置

新的可替换部件配置见 `docs/component-config.md`。组件配置是有序 mapping，组件名和数量由实验决定，并用 `inputs` / `outputs` 点路径声明数据依赖。
