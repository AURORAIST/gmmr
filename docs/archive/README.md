# 设计文档归档

本目录保存历史设计文档，用于追溯设计意图与决策来源。**归档内容描述的是当时的代码结构，不代表当前实现。**

## v1.0.0 / v1.0.1.dev0

来源：`GMMR_v1.0.1_dev0_reconciled_source.zip`（2025 年 v1.0.1 源码快照）。当时的包结构是 `gmmr/core/`、`gmmr/storage/`、`gmmr/execution/`、`gmmr/resources/`、`gmmr/transactions/`；v1.1.0 已扁平化为 `gmmr/*.py`。因此这些文档里的模块路径、类名引用与当前代码不再一一对应。

| 文档 | 内容 | 当前仍然有效的部分 |
|---|---|---|
| [GMMR_Interface_Specification_v1.0.md](v1.0/architecture/GMMR_Interface_Specification_v1.0.md) | 身份类型、Logical Storage Model、Layout/Page Mapping、Memory Contract 与 Adapter SPI、AccessPlan/UpdatePlan、执行图接口 | 身份模型、三种 generation、Adapter SPI 目标形状 |
| [GMMR_Execution_Specification_v1.0.md](v1.0/architecture/GMMR_Execution_Specification_v1.0.md) | 执行上下文、Task/Binding、分块合法性、Working Set Plan、Residency、Transfer Batch、Buffer Pool | 执行上下文划分、分块合法性、Transfer Batch 目标语义 |
| [GMMR_Core_Data_Model_v1.0.md](v1.0/architecture/GMMR_Core_Data_Model_v1.0.md) | 不可变/可变对象边界、四种 generation、PageMap、PageVersion 语义 | 对象模型与 generation 定义 |
| [GMMR_MVP_Architecture_v1.0.md](v1.0/architecture/GMMR_MVP_Architecture_v1.0.md) | MVP 完成定义、八模块架构、Host/HBM 数据流、Planner 最小策略、V1 Public API | 模块职责划分、V1 Public API 形状 |
| [GMMR_Minimal_Executable_Prototype_v1.0.md](v1.0/architecture/GMMR_Minimal_Executable_Prototype_v1.0.md) | V0-A/V0-B 分层、数据模型、模块 API、伪代码 | 原型分层与伪代码 |
| [GMMR_Requirements_and_Design_Backup_v1.0.md](v1.0/architecture/GMMR_Requirements_and_Design_Backup_v1.0.md) | 完整需求、通用性边界、A/B/C 模式、后续路线 | 需求全集与通用性边界 |
| [GMMR_PROJECT_BACKUP_v1.0.0.md](v1.0/architecture/GMMR_PROJECT_BACKUP_v1.0.0.md) | v1.0.0 项目总备份 | 历史状态快照 |
| [CODEBASE_ARCHITECTURE.md](v1.0/CODEBASE_ARCHITECTURE.md) | v1.0.1 代码目录与模块职责 | 已失效（目录结构已变） |
| [REFACTOR_PLAN.md](v1.0/REFACTOR_PLAN.md) | 从分层子包扁平化的重构计划 | 已执行完毕 |

## 与当前规范的关系

当前生效的契约是 [`docs/spec/v1.2/GMMR_Specification_v1.2.md`](../spec/v1.2/GMMR_Specification_v1.2.md)。归档文档只作为输入：凡与 v1.2 规范冲突之处，以 v1.2 为准。
