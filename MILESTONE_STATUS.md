# GMMR Milestone Status

本文件只保留里程碑状态；详细设计与验收见 [`docs/ROADMAP.md`](docs/ROADMAP.md) 和 [`docs/spec/v1.2/Acceptance_Matrix.md`](docs/spec/v1.2/Acceptance_Matrix.md)。历史 v1.0.0 状态已移入 [`docs/archive/v1.0/`](docs/archive/README.md)。

**当前版本：** `gmmr.__version__`（单一来源），`pyproject.toml` 动态读取。

| 里程碑 | 主题 | 状态 | 关闭的验收行 |
|---|---|---|---|
| M0 | 仓库与法务基线 | 已完成 | C-68、C-69 |
| M1 | 稳定性修复 | 已完成 | C-27、C-28、C-29、C-62 |
| M2 | 公开可用 | 核心完成 | C-21、C-63、C-72、C-73、C-75（C-70/71 待 CI 首跑，C-74 部分） |
| M3 | 性能与可观测性 | 已完成 | C-76 |
| M4 | 持久化与恢复 | 未开始 | C-31 |
| M5 | 多对象统一发布 | 未开始 | C-65 |
| M6 | 大数据与依赖算子 | 未开始 | C-30、C-54、C-55、C-77 |
| M7 | 算法适配器与 MemT | 未开始 | C-66、C-67 |
| M8 | API 冻结与 2.0 | 未开始 | C-56 |

## 完成定义

一个里程碑只有在以下条件同时满足时才标记为完成：规范条款有实现、回归测试覆盖失败路径、验收矩阵行状态与测试名更新、文档与 CHANGELOG 同步、CI 全绿。

## 已知限制

- 默认存储是临时目录，不提供崩溃一致性（M4）。
- 跨对象提交彼此独立，不构成组提交（M5）。
- halo／跨页依赖／gather／稀疏流式／流式 append 未实现（M6）。
- 没有算法适配器 SPI 与 MemT 集成（M7）。
- CUDA 用例需要真实 GPU；CI 上标记为 `cuda-pending`，不以跳过代替通过。
