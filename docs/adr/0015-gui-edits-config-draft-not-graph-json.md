# ADR 0015: GUI 编辑配置草稿而不是 graph.json

## Status

Superseded by ADR 0016

第二版 GUI 的编辑源是 `config-draft.json`，前端可以用草稿实时生成画布预览并支持拖拽、添加和删除节点，但不得把 `graph.json` 或 React Flow 状态当作可写配置来源。`config.yaml` 只能由 Python 配置编译器从草稿生成，并在成功后自动刷新最终 `graph.json`；这样保留前端交互效率，同时保持组件接口规格、端口兼容检查、模板展开和 YAML 规范化都由 Python 侧掌权。
