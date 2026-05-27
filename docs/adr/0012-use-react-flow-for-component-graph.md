# Use React Flow For The Component Graph

第一版 React GUI 使用 React Flow 渲染组件执行图。组件执行图需要节点、端口、边、缩放、拖拽、模板折叠和错误状态样式；React Flow 能覆盖这些交互，避免在第一版手写 SVG 或 Canvas 图系统。

**Considered Options**

- React Flow 作为图渲染库。
- 手写 SVG/Canvas 图渲染。

**Consequences**

- 前端工程会引入 React Flow 依赖。
- React Flow 只负责展示和交互，组件接口规格、端口兼容性和诊断逻辑仍然以 Python 配置编译器为准。
- ADR 0016 之后，React Flow 不再要求读取 Python 导出的图 JSON；前端图来自当前前端会话状态。
