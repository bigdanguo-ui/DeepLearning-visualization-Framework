# Use Python Dataclasses For Component Interface Specs

组件接口规格的权威结构使用 Python dataclass，而不是 YAML schema。组件类需要直接声明 `TensorSpec`、`PortSpec`、`ComponentInterface` 这类结构，静态检查器和 GUI 再从这些结构导出 JSON/YAML；这样可以让组件代码、接口约束和运行时校验保持同一个真相来源，同时避免实验 YAML 重写完整接口后与真实组件能力漂移。

**Considered Options**

- Python dataclass 作为权威来源，并导出 JSON/YAML 给 GUI 使用。
- YAML schema 作为权威来源，再由组件代码适配。

**Consequences**

- 新增语义阶段组件时，必须在组件类旁边维护接口规格。
- GUI 不能直接把实验 YAML 当成完整接口定义，只能把它当成本次实验的路径映射和有限覆盖。
