# GUI 使用说明

本目录是 Brep VAE 的本地 React Web 配置编排器。它用于选择 DataModule、模型组件和 loss，连接端口，编辑参数，并把前端内存会话提交给 Python 配置编译器生成最终 `config.yaml`。

GUI 不直接拼接 YAML，也不维护组件接口权威。端口规格、兼容性诊断、拓扑排序和最终 YAML 写出都由 Python 侧完成。

## 环境准备

在仓库根目录已安装 Python 依赖的前提下，进入 `gui/` 安装前端依赖：

```powershell
cd D:\all_my_code\Brep_VAE\gui
npm install
```

## 启动前端

```powershell
cd D:\all_my_code\Brep_VAE\gui
npm run dev
```

启动后终端会输出本地地址，例如：

```text
Local: http://127.0.0.1:5173/
```

如果端口被占用，Vite 会自动尝试后续端口，例如 `5174`、`5175`。用浏览器打开终端输出的实际地址。

## 基本使用流程

1. 打开本地地址。
2. 输入或保留“导入 YAML 路径”，例如 `configs/vae_3d_occ.yaml`。
3. 点击“导入已有 YAML”，前端会显示可编辑画布。
4. 在画布中查看 DataModule、普通组件和 `task.loss` 节点。
5. 从右侧组件库选择组件 target，填写组件名，点击“添加组件”。
6. 从输出端口拖到输入端口新增连线。
7. 选中连线后按 `Delete` 或 `Backspace` 断开连线。
8. 拖动已有连线端点可以重连到其它端口。
9. 点击节点展开节点内部详情，编辑端口路径、参数、冻结状态和初始化 checkpoint。
10. 确认或修改导出路径。
11. 点击“编译 config.yaml”。
12. 编译成功后，最终配置默认写到 `outputs/gui/<experiment_name>/config.yaml`。

## 组件库刷新规则

前端启动或页面刷新时会读取一次 Python 侧组件库：

```text
GET /api/gui/component-catalog
  -> tools/export_gui_component_catalog.py
  -> framework/gui_component_catalog.py
```

后端新增组件后，前端不会自动热更新组件列表。需要刷新浏览器页面，或重启 Vite 后再打开页面。

新增普通组件要出现在前端组件库中，必须满足：

- 类继承 `model.components.base.ModelComponent`。
- 类声明 `interface = ComponentInterface(...)`。
- 模块在 `framework/gui_component_catalog.py` 的 `DEFAULT_COMPONENT_MODULES` 扫描范围内，或通过组件库导出 CLI 指定模块。
- 如果希望前端显示参数编辑控件，类还应声明 `structure = ComponentStructure(...)`，并把可编辑参数放入 `StructureSection.params`。

新增 DataModule 要出现在前端 DataModule 下拉列表中，必须提供：

- `batch_interface(config) -> BatchInterface`。
- 可选 `gui_default_params`，用于前端显示参数模板。

新增 loss 要出现在前端 Loss 下拉列表中，必须提供：

- `loss_interface(config) -> LossInterface`。
- 带默认值的路径构造参数，例如 `prediction_path`、`target_path`、`loss_path`，用于前端连线改写 loss 输入。

组件组合模板显示为“组件包”。模板保存到 `configs/component_templates/<template_name>.yaml`；保存模板只保留包内组件和包内连线，不保存连接到 DataModule、loss 或包外组件的外部连线。保存时包内输出路径会规范化为 `<stage_name>.<output_port>`，拖入模板时按新前缀重写。删除组件包会直接物理删除该目录下对应模板文件。删除模板不会自动删除当前画布中已经展开的组件。

## 本地 bridge 职责

`viteBridge.ts` 只做本地浏览器和 Python CLI 的薄桥接：

- `GET /api/gui/component-catalog`：导出组件库。
- `POST /api/gui/import-config`：导入已有 YAML 为前端会话。
- `POST /api/gui/compile-config`：编译前端会话为最终 `config.yaml`。

bridge 不做：

- 端口兼容判断。
- Hydra 配置解析。
- YAML 规范化。
- 任意命令执行。
- 组件接口 schema 硬编码。

## 常用命令

运行测试：

```powershell
cd D:\all_my_code\Brep_VAE\gui
npm test
```

生产构建：

```powershell
cd D:\all_my_code\Brep_VAE\gui
npm run build
```

单独查看 Python 组件库输出：

```powershell
cd D:\all_my_code\Brep_VAE
python tools/export_gui_component_catalog.py
```

导入已有配置：

```powershell
cd D:\all_my_code\Brep_VAE
python tools/import_gui_config.py --config configs/vae_3d_occ.yaml
```

编译前端会话：

```powershell
cd D:\all_my_code\Brep_VAE
python tools/compile_gui_config.py --session session.json --out outputs/gui/demo/config.yaml
```

也可以通过 stdin 提交会话：

```powershell
Get-Content session.json | python tools/compile_gui_config.py --session - --out outputs/gui/demo/config.yaml
```

## 交互说明

节点：

- DataModule 是唯一数据起点，输出展示为 `batch.*`。
- 普通模型组件可以新增多个，输出默认路径为 `<component_name>.<output_port>`。
- 重复添加同一类组件时，前端会自动追加 `_2`、`_3` 等后缀生成唯一组件名。
- `task.loss` 是唯一 loss 终点，不进入 `components`。

连线：

- 从输出端口拖到输入端口新增连线。
- 选中连线后按 `Delete` 或 `Backspace` 删除。
- 删除普通组件输入边会移除目标组件 `inputs[local_input_name]`。
- 删除 loss 输入边会清空对应 loss 路径参数。
- 前端允许自由连线；最终是否可导出由 Python 编译器诊断决定。

参数：

- 节点内部参数控件只编辑构造参数或接口覆盖参数。
- 前端不能直接编辑完整 `TensorSpec`、dtype 或端口集合。
- Hydra 插值可以保留为字符串，由 Python 侧最终解析。

编译：

- 编译成功才写出最终配置 YAML。
- 编译失败不会覆盖已有成功配置。
- 诊断只显示在前端，不要求写出诊断 JSON 文件。
- 导出路径默认是 `outputs/gui/<experiment_name>/config.yaml`，可以改为仓库内相对 `.yaml` / `.yml` 路径；绝对路径、`..` 逃逸路径和非 YAML 后缀会被拒绝。

## 常见问题

**后端新增组件后前端没看到**

刷新浏览器页面。若仍没有，检查组件是否继承 `ModelComponent`、是否声明 `interface`、所在模块是否在 `DEFAULT_COMPONENT_MODULES` 中。

**端口连上了但编译失败**

前端允许自由连线。编译失败通常表示 Python 静态检查发现 required 输入缺失、路径不存在、role/shape/dtype 不兼容、重复输出路径或依赖环。

**点不到连线或无法删除**

先确认页面使用的是最新构建或 dev server 已刷新。连线选中后应高亮为深色粗线；再按 `Delete` 或 `Backspace` 删除。

**编译后 YAML 在哪里**

默认写到：

```text
outputs/gui/<experiment_name>/config.yaml
```

其中 `<experiment_name>` 来自 GUI 顶部的新建会话实验名或导入 YAML 时生成的实验名。也可以在界面中改成仓库内的相对 YAML 路径，例如 `configs/gui/demo.yaml`。
