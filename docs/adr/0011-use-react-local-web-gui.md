# Use React For The Local Component Graph GUI

组件执行图 GUI 使用 React 本地 Web 前端，Python 侧只负责配置解析、组件接口规格读取、静态检查和图数据导出。这个选择是为了支持组件图、端口连线、模板折叠、错误标记和运行时追踪叠加这些图形化交互；tkinter 可以用于一次性原型，但不作为主 GUI 技术路线。

**Considered Options**

- React 本地 Web 前端，Python 输出结构化图数据。
- tkinter 桌面 GUI，直接在 Python 进程内绘制和交互。

**Consequences**

- 仓库后续会增加前端工程和 Node 侧依赖。
- Python 层必须保持 GUI 无关，只输出稳定 JSON/API 数据结构。
- GUI 的视觉和交互复杂度不应反向污染训练框架和模型组件契约。
