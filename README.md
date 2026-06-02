# DeepLearning Visualization Framework

这是一个面向 VAE / diffusion 实验的 PyTorch 训练框架，目标是把数据加载、模型语义阶段组件、损失、训练任务、推理和 GUI 配置编排解耦，方便替换 Encoder、Decoder、Loss、DataModule 或 Trainer。

## 核心能力

- 组件式模型：普通模型部件继承 `model.components.base.ModelComponent`，通过 `inputs` / `outputs` 读写统一状态路径。
- 严格接口规格：组件、DataModule 和 loss 通过 Python dataclass 暴露机器可读接口，供 GUI、静态检查和运行时校验使用。
- Hydra 配置：训练配置以 `configs/base_train.yaml` 为基础，通过实验 YAML 组装 DataModule、components、task loss 和 trainer。
- 通用推理：`Predict.py` 读取 `predict.*` 配置导出指定状态路径；occupancy mesh 推理入口见 `predict_occupancy_mesh.py`。
- 本地 GUI：`gui/` 提供 React Flow 配置编排器，前端只维护内存会话，最终 `config.yaml` 必须由 Python 编译器生成。
- GUI 运行控制台：GUI 可基于最近成功导入或编译的可运行 YAML 启动训练/推理、查看标量指标、停止作业并查看输出清单。

## 环境准备

Python 依赖推荐使用 `uv`：

```powershell
uv sync
```

前端 GUI 依赖在 `gui/` 内安装：

```powershell
cd gui
npm install
```

## 训练

常用训练命令：

```powershell
uv run train.py --config-name vae_3d
```

其它配置示例位于 `configs/`，例如：

- `configs/vae_3d_occ.yaml`
- `configs/sur2occ.yaml`
- `configs/EDM.yaml`

训练输出默认由配置中的 `experiment.result_dir`、`experiment.project` 和 `experiment.name` 共同决定。配置 schema 说明见 `docs/framework-config.md`。

## 推理与评估

通用推理入口：

```powershell
uv run python Predict.py --config-name vae_3d_surface2surface_predcit
```

occupancy mesh 推理入口：

```powershell
uv run python predict_occupancy_mesh.py --config-name sur2occ_predict
```

几何评估入口：

```powershell
uv run python evaluate_geometry.py --help
```

## GUI 配置编排器

启动本地 GUI：

```powershell
cd gui
npm run dev
```

打开终端输出的本地地址，例如 `http://127.0.0.1:5173/`。

GUI 的边界：

- 前端可以导入已有 YAML、编辑节点、端口连线和参数。
- 前端不直接解析或生成权威 YAML。
- 端口兼容、拓扑排序、字段校验和最终 YAML 写出由 Python 侧完成。
- 编译成功后，最终配置默认写入 `configs/<experiment_name>.yaml`。

常用 GUI 后端 CLI：

```powershell
uv run python tools/export_gui_component_catalog.py
uv run python tools/import_gui_config.py --config configs/vae_3d_occ.yaml
uv run python tools/compile_gui_config.py --session session.json --out configs/demo.yaml
uv run python tools/run_gui_job.py --help
```

更详细的 GUI 使用说明见 `gui/README.md`。

## 测试

Python 测试：

```powershell
uv run python -m unittest discover -s tests -v
```

前端测试和构建：

```powershell
cd gui
npm test
npm run build
```

## 目录概览

- `datamodule/`：数据模块与 batch 接口规格。
- `model/components/`：可调度语义阶段组件。
- `model/losses.py`：损失组件。
- `framework/`：训练任务、配置编译、GUI 导入导出、作业运行入口。
- `tools/`：可由命令行或本地 bridge 调用的白名单工具。
- `configs/`：训练、推理和组件模板配置。
- `docs/`：框架配置、组件接口、GUI 数据契约和 ADR。
- `gui/`：React 本地 Web 前端。
- `tests/`：Python 行为测试。

## 开发约束

新增模型部件时，优先新增独立组件文件，并声明 `ComponentInterface`。不要把完整 Encoder/Decoder 继续作为唯一实验级大块，也不要让 GUI 或 YAML schema 成为接口权威。涉及组件契约、组件路径、GUI 或运行时追踪的改动，需要同步检查 `CONTEXT.md` 和 `docs/`。
