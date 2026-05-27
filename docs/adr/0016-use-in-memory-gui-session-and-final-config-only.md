# ADR 0016: GUI 使用前端内存会话并只导出最终 config.yaml

## Status

Accepted

## Context

ADR 0015 规定第二版 GUI 使用 `config-draft.json` 作为编辑源，并在编译成功后刷新 `graph.json`。这个方案让 Python 侧权威检查更容易落地，但也引入了一组用户不直接需要的中间产物：草稿 JSON、图 JSON、布局 JSON 和诊断 JSON。

当前目标是让 GUI 更像一个直接的配置编排界面：用户在前端自由新增组件、删除连线、重连端口，并只关心界面上的未连接提示和最终可运行配置。中间文件会增加实现面和理解成本，也会让“当前状态到底以哪个文件为准”变复杂。

## Decision

GUI 不再要求写出 `config-draft.json`、`graph.json`、`layout.json`、导入诊断 JSON、编译诊断 JSON 或其它 GUI 中间产物。

React 前端在运行时内存中维护会话状态，并在界面中显示未连接 required 输入、明显接口不匹配和上一次编译诊断。前端轻量提示不阻断用户连线。

导出时，前端把当前会话状态提交给 Python 配置编译器。Python 配置编译器负责读取组件接口规格、DataModule 数据批接口规格和 loss 接口规格，执行静态检查、模板展开、依赖拓扑排序和 YAML 规范化。编译成功时只写出最终 `config.yaml`；编译失败时不写出或覆盖 `config.yaml`，诊断直接返回给前端显示。

## Consequences

- GUI 产物更少，用户只需要理解前端界面和最终 `config.yaml`。
- 前端刷新页面后可以丢失未导出的会话状态；持久化草稿若后续需要，应单独设计。
- 不再有 `graph.json` 作为只读图数据来源；前端图来自当前会话状态和 Python 返回的接口/诊断结果。
- Python 侧仍是最终配置有效性的权威来源，React Flow 状态不能作为训练入口。
- 旧的 ADR 0015 被取代。
