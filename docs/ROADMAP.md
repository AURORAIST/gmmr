# GMMR 路线图

配套文档：[v1.2 契约规范](spec/v1.2/GMMR_Specification_v1.2.md)、[验收矩阵](spec/v1.2/Acceptance_Matrix.md)、[v1.0 设计归档](archive/README.md)。

## 1. 推进原则

1. **合同先行，详细设计跟随里程碑。** L1 契约（不变量、API、预算、并发、持久化边界）已冻结；每个里程碑动手前先写一份 5–15 页的详细设计，评审通过后再改代码。
2. **一个里程碑一次发布。** 里程碑结束时的验收矩阵行必须全绿，否则不进入下一个里程碑。
3. **失败路径与成功路径同等验收。** 每个新行为至少一条回滚/拒绝用例。
4. **文档与代码同 PR。** 规范、README、CHANGELOG、验收矩阵同一提交更新。
5. **不可用的环境要显式标注。** CUDA 用例在 CI 上是 `cuda-pending`，不得默认为通过。

## 2. 里程碑总览

| 里程碑 | 主题 | 目标版本 | 关闭的矩阵行 |
|---|---|---|---|
| M0 | 仓库与法务基线 | 0.9.x（预发布） | C-68、C-69 |
| M1 | 稳定性修复 | 1.1.1 | C-27、C-28、C-29、C-62 |
| M2 | 公开可用 | 1.2.0 | C-21、C-63、C-70…C-75 |
| M3 | 性能与可观测性 | 1.2.x | C-76 |
| M4 | 持久化与恢复 | 1.3.0 | C-31 |
| M5 | 多对象统一发布 | 1.3.x | C-65 |
| M6 | 大数据与依赖算子 | 1.4.0 | C-30、C-54、C-55 |
| M7 | 算法适配器与 MemT | 1.5.0 | C-66、C-67 |
| M8 | API 冻结与 2.0 清理 | 2.0.0 | C-56 等遗留项 |

---

## M0 — 仓库与法务基线

**目标：** 让项目具备被公开协作的最低条件。

**交付**
- `git init`，首次提交包含当前源码与文档；建立 `main` + 短生命周期分支的约定。
- `LICENSE`（Apache-2.0）、`NOTICE`、`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`SECURITY.md`、`CHANGELOG.md` 规范化。
- `.gitattributes`（文本换行、二进制标记）、`.editorconfig`。
- 仓库内禁止提交 `__pycache__`、构建产物、临时 pack 文件。

**验收：** 全新克隆后能按 README 跑通测试；`git log` 可追溯。

**非目标：** CI、打包、代码改动。

---

## M1 — 稳定性修复

**目标：** 消除已证明的错误行为，且不改变公开 API。

**设计文档：** `docs/spec/v1.2/milestones/M1-stability.md`（开工前编写）

**交付**
- 修复 `PageCache.read_if_resident` 兼容分支死循环；同一修复补一条"全部 pin 时不得前进"的回归用例（规范 Q1）。
- `DiskStore.create_disk_replica` 增加容量检查。
- 元数据预算改为"PageVersion + Manifest + Segment"计数，去掉 PageMap 重复项（Q2）。
- 统一 staging 用量口径，报告不再低估实际磁盘占用。
- 复查所有 `except Exception: pass`，要么转成 `cleanup_errors`，要么写明为何必须忽略。

**验收：** C-27、C-28、C-29、C-62 转 ✅；新增用例覆盖每个修复；既有 211 用例不回归。

**非目标：** 不改公开签名，不动执行模型，不做性能优化。

---

## M2 — 公开可用

**目标：** 达到"陌生人可以安装、阅读、信任"的状态。

**设计文档：** `docs/spec/v1.2/milestones/M2-publication.md`

**交付**
- API 边界收敛：`managed.py`、`region_execution.py`、`transaction.py` 对私有成员的访问改走显式内部接口；`__all__` 与稳定性分级对齐。
- `close()` / `__exit__` 语义修正：关闭失败不得覆盖原始异常；`Transaction` 构造失败不得泄漏 Snapshot（C-21、C-63、Q3）。
- 版本号单一来源：`pyproject.toml` 为权威，`__init__` 由构建注入。
- 打包：可选依赖 `[project.optional-dependencies] cuda = ["torch>=2.0"]`、entry point、classifiers、license 元数据。
- CI：Windows + Linux × Python 3.10–3.13；`unittest` + `ruff`（E/F/W）+ 覆盖率阈值；构建 wheel 并在干净环境 `pip install` 后跑 `python -m gmmr --device cpu`。
- 文档：API 参考（从 docstring 生成）、英文 README、重写 `MILESTONE_STATUS.md` / `VALIDATION.md` / `README.md` 到 1.2 事实（C-75）。
- 发布 1.2.0 到 TestPyPI → PyPI。

**验收：** C-21、C-63、C-70…C-75 转 ✅；CI 全绿；`pip install gmmr` 后快速开始可复现。

**非目标：** 不新增运行时能力。

---

## M3 — 性能与可观测性

**目标：** 让"有界"和"快"都可测量、可复现。

**设计文档：** `docs/spec/v1.2/milestones/M3-performance.md`

**交付**
- Page 级读取的校验和缓存（按 PageVersion 代次），消除全矩阵扫描的重复 SHA-256。
- 基准套件：固定矩阵形状/Page/Pool 的 CPU 与 CUDA 基准，输出 JSON 结果与机器信息；替代手工填写的 VALIDATION 数字。
- 报告口径统一：`RuntimeStats` / `DevicePoolStats` / `DeviceResidencyStats` / `StreamingExecutionReport` 字段说明进入 API 参考。
- 可选日志钩子（不引入后台线程）。

**验收：** C-76 转 ✅；基准结果可在 CI 上生成并归档；规范 §9 字段与实现一致。

**非目标：** 不做异步 reduce（Q9）；不改变数值策略。

---

## M4 — 持久化与恢复

**目标：** 从"进程内原子"扩展到"崩溃后可恢复"。

**设计文档：** `docs/spec/v1.3/milestones/M4-durability.md`（本里程碑会把规范升到 v1.3）

**交付**
- 显式持久模式：目录布局、元数据格式、数据落盘顺序（先内容后根，根用原子替换）。
- 恢复流程：只恢复已提交根；未引用候选区段按策略清理。
- 崩溃注入测试：在写入/封存/发布/清理四个时点注入中断，验证恢复后状态。
- 文档明确：默认模式仍是临时目录，不得混淆。

**验收：** C-31 转 ✅；崩溃注入用例在 Windows 与 Linux 均通过。

**非目标：** 不承诺跨机复制、不承诺多进程并发写。

---

## M5 — 多对象统一发布

**目标：** 让一组矩阵作为一次可见性切换发布。

**设计文档：** `docs/spec/v1.3/milestones/M5-group-commit.md`

**交付**
- 组提交根：`commit_group`（名称待定，Q5），一次 CAS 切换多个对象根。
- 组内冲突检测与整体回滚；组提交失败的清理语义与单对象一致。
- 与 Snapshot/GC 的交互：组根作为一等 GC 根。

**验收：** C-65 转 ✅；组提交失败不留半发布状态；并发冲突用例。

**非目标：** 不引入分布式协调。

---

## M6 — 大数据与依赖算子

**目标：** 补齐 v1.0 规格里承诺、当前缺失的三块：传输批次、重布局、依赖型算子。

**设计文档：** `docs/spec/v1.4/milestones/M6-data-movement.md`

**交付**
- Transfer Batch：多区间合并提交、批内独立完成状态、失败隔离。
- Page 重布局：`relayout` 与 `layout_epoch` 的真实语义（Q7）。
- pack 合并/压缩：在独立预算下合并活跃数据并回收旧 pack。
- 依赖型算子：halo/跨 Page 依赖的最小可用支持；`gather`、流式 append、稀疏流式按优先级排序。
- 计划器扩展：显式依赖声明与不可行性报错。

**验收：** C-30、C-54、C-55 转 ✅；依赖算子有数值对照与回滚用例。

**非目标：** 不做任意 DAG 调度器；不承诺自动发现依赖。

---

## M7 — 算法适配器与 MemT

**目标：** 让 GMMR 从"独立库"变成"可被记忆算法使用"。

**设计文档：** `docs/spec/v1.5/milestones/M7-adapter.md`

**交付**
- MemoryAdapter SPI 落地：`MemoryContract`、`OperatorDescriptor`、`DecompositionPolicy`、`NumericalPolicy`、`ResourceProfile`（Q8）。
- 参考适配器：MemT（复用其 Kernel），覆盖读、写、变换、归约四类调用。
- 端到端验收：真实工作负载 + 有界预算 + 与原生实现数值对照。
- 适配器开发指南与最小示例。

**验收：** C-66、C-67 转 ✅；示例可在 CPU 与 CUDA 运行；预算报告可解释。

**非目标：** 不把 MemT 的算法语义写进核心；不追求性能超越原生实现。

---

## M8 — API 冻结与 2.0

**目标：** 清理 1.x 的兼容包袱。

**交付**
- 移除 `HostStore.create_host_replica` 兼容路径（若 M1 选择保留）与所有标记 Deprecated 的符号。
- Fast/Experimental 分级重排；公开 API 完整参考与迁移指南。
- 决定 Q9（异步 reduce）与 Q10（文档生成方式）的最终形态。
- 发布 2.0.0。

**验收：** 验收矩阵无 ⚠️/🟡/❌；升级指南覆盖所有破坏性变更。

---

## 3. 每个里程碑的工作流

```text
1. 写详细设计（范围、数据结构、状态机、失败路径、non-goals）
2. 对照验收矩阵，确认要关闭哪些行
3. 评审：不变量是否被破坏？预算口径是否变？API 是否改动？
4. 实现：先失败用例，再实现，再回归
5. 更新矩阵 + 规范条款 + CHANGELOG + README
6. CI 全绿 → 打 tag → 发布
```

## 4. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 逐里程碑设计仍可能返工 | 中 | L1 不变量已冻结；任何改不变量必须升级 MAJOR |
| CUDA 环境不可持续获得 | 高 | CUDA 验收单独标记；CPU 参考后端必须保持语义等价 |
| 持久化引入新故障面 | 高 | 崩溃注入是 M4 的准入条件，不是加分项 |
| Adapter SPI 过早公开 | 中 | M7 之前标 Experimental，不进入 Stable |
| 文档再次与代码脱节 | 中 | 矩阵行与规范条款绑定；DoD 要求同 PR 更新 |
| 范围膨胀（尤其 M6） | 中 | 每项能力独立行；未排期项明确写"不在本里程碑" |

## 5. 当前状态

- P0（归档 v1.0 规格）已完成：见 [docs/archive/README.md](archive/README.md)。
- L1 契约与验收矩阵已完成初稿：[规范](spec/v1.2/GMMR_Specification_v1.2.md)、[矩阵](spec/v1.2/Acceptance_Matrix.md)。
- M1–M7 详细设计已全部完成，待评审：

| 里程碑 | 设计文档 | 关闭问题 |
|---|---|---|
| M1 | [M1-stability.md](spec/v1.2/milestones/M1-stability.md) | Q1、Q2 |
| M2 | [M2-publication.md](spec/v1.2/milestones/M2-publication.md) | Q3、Q10 |
| M3 | [M3-performance.md](spec/v1.2/milestones/M3-performance.md) | — |
| M4 | [M4-durability.md](spec/v1.3/milestones/M4-durability.md) | Q4 |
| M5 | [M5-group-commit.md](spec/v1.3/milestones/M5-group-commit.md) | Q5 |
| M6 | [M6-data-movement.md](spec/v1.4/milestones/M6-data-movement.md) | Q6、Q7 |
| M7 | [M7-adapter.md](spec/v1.5/milestones/M7-adapter.md) | Q8 |

- 下一步：评审并冻结 L1 + M1–M7 设计 → 按 M1 开始实现。

### 实现进度

| 里程碑 | 状态 | 说明 |
|---|---|---|
| M1 | 已实现 | 4 个缺陷修复 + 7 条回归用例；矩阵 C-27/28/29/62 关闭 |
| M2 | 核心已实现 | close 语义、事务泄漏、版本单一来源、打包元数据、CI；`_internal` 收敛、mkdocs/英文文档、LICENSE 未做 |
| M3 | 核心已实现 | 校验缓存、`Runtime.metrics()`、`python -m benchmarks`；首个基准结果未归档 |
| M0/M4–M7 | 未开始 | 按顺序推进 |
