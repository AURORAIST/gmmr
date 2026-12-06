# General Matrix Memory Runtime（GMMR）

# MVP Architecture：最小可运行系统架构 v1.0

**所属项目：** General Matrix Memory Runtime\
**上位文档：**《项目完整需求与设计备份 v1.0》\
**接口规范：**《GMMR Interface Specification v1.0》\
**数据模型：**《GMMR Core Data Model v1.0》\
**文档类型：** MVP Architecture / Implementation Blueprint\
**版本：** 1.0\
**状态：** 实施架构基线候选\
**范围：** 独立矩阵记忆
Runtime、通用分页、版本管理、工作集规划、Host/GPU 执行\
**明确排除：** 多用户公平性、租户配额、复杂多租户调度

------------------------------------------------------------------------

# 0. 本文目的

前两份设计文档分别确定了：

-   Interface Specification：模块之间如何交互；
-   Core Data Model：内部对象如何组织。

本文件进一步回答：

> 如何用最少且职责明确的模块，把 GMMR 实现成一个可以独立使用的 Runtime
> Library？

本文件不再扩展顶层概念，而是确定：

1.  V1 最小系统由哪些模块构成；
2.  模块之间的依赖方向；
3.  Create / Read / Update / Append / Commit 的真实调用流程；
4.  CPU/Host 和 GPU 的分阶段实现方式；
5.  有限 HBM 工作集如何形成；
6.  A/B/C 三类矩阵如何共用同一个管理器；
7.  如何组织测试、Smoke、Debug 和 Benchmark；
8.  何时可以认为 MVP 真正完成。

本文件是实施架构，不代表代码已经实现或测试已经通过。

------------------------------------------------------------------------

# 1. MVP 的完成定义

MVP 不是一组能单独运行的类，而是一个可以独立使用、具备正确数据生命周期的
Library。

## 1.1 必须具备的能力

  能力         MVP 要求
  ------------ -------------------------------------------
  独立运行     不依赖 SGLang、MemT
  对象管理     创建、打开、关闭、删除矩阵对象
  逻辑分页     Shape / Layout / Page Mapping
  物理管理     Host / HBM 分配与释放
  版本管理     Generation、Manifest、PageVersion
  版本读取     Snapshot 固定读取版本
  更新         Full / Partial / Sparse / Append / Resize
  事务         Candidate、Commit、Rollback
  资源管理     Lease、Transfer、Buffer、Event
  工作集管理   在受限 HBM Pool 中执行合法的分块计算
  通用接入     A/B/C 共用同一个 Core
  可观测性     资源占用、传输量、执行状态和错误
  工程交付     可安装、可导入、可独立执行示例和测试

## 1.2 两个不同的完成层次

**Level 1：Logical Runtime MVP**

不需要 GPU 即可验证：

-   矩阵对象；
-   Page Mapping；
-   Manifest；
-   Snapshot；
-   COW；
-   Commit / Rollback；
-   Append / Resize；
-   GC。

**Level 2：GPU Runtime MVP**

在 Level 1 之上增加：

-   有界 HBM Pool；
-   GPU Page Residency；
-   Host ↔ HBM DMA；
-   有限工作集；
-   异步 Lease / Event 生命周期；
-   GPU Kernel Execution；
-   真实显存峰值约束。

Level 1 是正确性基础，Level 2 才证明 GPU 工作集管理的价值。

CPU 路径不是最终替代品，而是 GPU 路径的 Reference Implementation。

------------------------------------------------------------------------

# 2. 必须明确的通用性边界

这是整个项目最重要的研究边界之一。

## 2.1 通用的是管理机制，不是任意算法的数学分解

GMMR 负责通用管理：

-   矩阵对象；
-   逻辑分页；
-   物理分配；
-   Page 驻留；
-   Host / HBM 迁移；
-   版本共享；
-   更新事务；
-   Snapshot；
-   资源预算；
-   执行生命周期。

Adapter 描述算法语义：

-   哪些区域需要读取；
-   哪些区域会被写入；
-   哪些区域需要保留；
-   哪些维度允许分块；
-   是否存在全局归约；
-   是否存在递推依赖；
-   分块结果如何合并；
-   数值计算必须满足什么约束。

**不能因为一个矩阵可以被切成多个 Page，就认定它可以被独立分块计算。**

例如：

-   某个算子可以按行分块；
-   某个算子必须保留完整 K 维归约；
-   某个算子可以按 V 维分块；
-   某个算子存在跨 Tile 的递推依赖。

这些差异必须通过 Contract 表达。

## 2.2 对不同矩阵形式的承诺

GMMR V1 的目标是：

> 只要矩阵的数据布局、访问范围、更新语义和必要计算约束能够被 Contract
> 准确描述，就可以使用同一套逻辑存储、分页、物理驻留、版本和事务管理机制。

如果某个算子无法合法分块，Runtime 可以：

1.  在完整工作集能够容纳时采用 Materialized Execution；
2.  使用 Adapter 提供的其他合法分解；
3.  如果最低工作集超过预算，明确返回不可行或未知。

不得伪造一个不正确的分块计划。

因此，通用性不等于保证所有算法都能在任意小的 HBM 预算下执行。

------------------------------------------------------------------------

# 3. V1 最小模块架构

V1 只保留八个主要模块。

``` text
                  Application
                       |
                       v
                +-------------+
                | Public API  |
                +-------------+
                       |
                       v
                +-------------+
                | Memory Core |
                |             |
                | Object      |
                | Manifest    |
                | PageMap     |
                | Snapshot    |
                +-------------+
                       |
              +--------+--------+
              |                 |
              v                 v
       +-------------+   +-------------+
       | Contract /  |   | Transaction |
       | Adapter    |   | Manager     |
       +-------------+   +-------------+
              |                 |
              +--------+--------+
                       |
                       v
                +-------------+
                | Planner     |
                |             |
                | Legality    |
                | Working Set|
                | Scheduling  |
                +-------------+
                       |
                       v
                +-------------+
                | Runtime     |
                | Dispatcher  |
                +-------------+
                       |
             +---------+---------+
             |         |         |
             v         v         v
          Storage    Transfer   Kernel
          Manager    Engine     Backend
             |         |         |
             +---------+---------+
                       |
                       v
               Host / HBM Memory
```

图中的 Transaction Manager 与 Memory Core
共享逻辑对象模型；它们是职责边界，不要求拆成独立进程。

## 3.1 八个模块的职责

  模块                  负责的事情
  --------------------- -------------------------------------------------
  Public API            对应用提供统一接口
  Memory Core           Object、Segment、Manifest、PageMap、PageVersion
  Contract / Adapter    描述矩阵、更新、算子和合法分解
  Transaction Manager   Candidate、Commit、Rollback、GC
  Planner               合法性检查、工作集估计和计划生成
  Runtime Dispatcher    任务执行、依赖推进和完成管理
  Storage Manager       Pool、Page、Replica、Lease、Allocation
  Backend Engine        DMA、CPU/GPU Kernel 和 Event

## 3.2 为什么不再增加独立模块

V1 暂不单独建立：

-   Predictive Scheduler；
-   Learned Prefetcher；
-   Distributed Storage Manager；
-   Remote Memory Service；
-   Multi-Tenant Fair Scheduler；
-   SSD Cache Manager；
-   独立 Metadata Server。

这些不是当前核心问题的必要条件。

------------------------------------------------------------------------

# 4. 建议的代码目录

``` text
gmmr/
|
+-- CMakeLists.txt
+-- pyproject.toml
+-- README.md
|
+-- include/
|   +-- gmmr/
|       +-- types.hpp
|       +-- object.hpp
|       +-- manifest.hpp
|       +-- page_map.hpp
|       +-- contract.hpp
|       +-- transaction.hpp
|       +-- planner.hpp
|       +-- runtime.hpp
|       +-- storage.hpp
|       +-- backend.hpp
|
+-- src/
|   +-- core/
|   |   +-- object.cpp
|   |   +-- manifest.cpp
|   |   +-- page_map.cpp
|   |   +-- snapshot.cpp
|   |
|   +-- contract/
|   |   +-- registry.cpp
|   |   +-- validator.cpp
|   |
|   +-- transaction/
|   |   +-- transaction.cpp
|   |   +-- commit.cpp
|   |   +-- rollback.cpp
|   |   +-- gc.cpp
|   |
|   +-- planner/
|   |   +-- legality.cpp
|   |   +-- working_set.cpp
|   |   +-- scheduler.cpp
|   |
|   +-- runtime/
|   |   +-- dispatcher.cpp
|   |   +-- execution.cpp
|   |
|   +-- storage/
|   |   +-- allocation.cpp
|   |   +-- replica.cpp
|   |   +-- page_pool.cpp
|   |   +-- lease.cpp
|   |
|   +-- backend/
|       +-- cpu/
|       +-- cuda/
|       +-- transfer/
|
+-- python/
|   +-- gmmr/
|       +-- __init__.py
|       +-- runtime.py
|       +-- memory.py
|       +-- transaction.py
|       +-- adapter.py
|
+-- adapters/
|   +-- examples/
|   +-- memt/
|
+-- tests/
|   +-- unit/
|   +-- conformance/
|   +-- integration/
|   |   +-- cpu/
|   |   +-- cuda/
|   +-- fault_injection/
|   +-- smoke/
|
+-- benchmarks/
|   +-- capacity/
|   +-- transfer/
|   +-- working_set/
|   +-- end_to_end/
|
+-- tools/
|   +-- inspect_runtime.py
|   +-- capacity_report.py
|   +-- benchmark_runner.py
|
+-- docs/
|   +-- PROJECT_MASTER.md
|   +-- INTERFACE_SPEC.md
|   +-- CORE_DATA_MODEL.md
|   +-- MVP_ARCHITECTURE.md
|
+-- examples/
    +-- fixed_matrix.py
    +-- append_matrix.py
    +-- sparse_update.py
```

目录只是建议，不要求每个文件立即创建。

## 4.1 工程文件管理原则

-   `tests/smoke/` 只保存稳定的快速验证入口；
-   `tests/fault_injection/` 保存可重复的故障测试；
-   `benchmarks/` 保存正式实验；
-   `tools/` 保存有长期用途的诊断和报告工具；
-   临时探针不进入正式源码目录；
-   Debug 输出统一到可配置日志目录；
-   生成的 Snapshot、Trace、Profile 和结果文件不得混入源码根目录；
-   不因清理目录而删除已有用户数据或未提交修改。

------------------------------------------------------------------------

# 5. 核心模块的调用关系

## 5.1 Create Matrix

``` text
Application
    |
    v
Runtime.create_matrix()
    |
    v
Contract Validation
    |
    v
Memory Core
    |
    +--> Create MemoryObject
    +--> Create SegmentDescriptor
    +--> Create PageVersions
    +--> Create PageMapRoot
    +--> Create SegmentVersion
    +--> Create RootManifest G0
    |
    v
Transaction / Initial Publish
    |
    v
PublishedRoot = G0
```

初始化数据必须按 Page Mapping 形成完整有效区域。

## 5.2 Read Matrix

``` text
Application
    |
    v
Memory.read(region)
    |
    v
Pin Snapshot
    |
    v
Resolve Manifest
    |
    v
Resolve PageMap
    |
    v
Obtain PageVersion IDs
    |
    v
Planner: Build Access Plan
    |
    v
Storage Manager: Find Valid Replicas
    |
    +--> Host Replica available
    |
    +--> HBM Replica available
    |
    +--> Transfer required
    |
    v
Acquire Lease
    |
    v
Execute CPU / GPU Operation
    |
    v
Wait Completion Event
    |
    v
Release Lease / Buffer
    |
    v
Return Result
```

Read 必须绑定一个固定 Snapshot，不能在执行过程中切换到新 Generation。

## 5.3 Update Matrix

``` text
Application
    |
    v
begin_transaction()
    |
    v
Pin Base Manifest
    |
    v
Adapter builds UpdatePlan
    |
    v
Validate Write / Preserve / Allocation
    |
    v
Create Candidate PageVersions
    |
    v
Build Candidate PageMap
    |
    v
Build Candidate SegmentVersion
    |
    v
Build Candidate RootManifest
    |
    v
Execute Required Tasks
    |
    v
Validate Candidate
    |
    v
Atomic Publish
    |
    v
Generation += 1
```

如果任何阶段失败：

``` text
Failure
   |
   v
Stop New Submissions
   |
   v
Drain In-flight Operations
   |
   v
Invalidate Incomplete Replicas
   |
   v
Release Candidate Resources
   |
   v
Keep Base Manifest Published
```

------------------------------------------------------------------------

# 6. Page 与 Physical Allocation 的实现关系

## 6.1 三层结构

``` text
Logical PageVersion
        |
        v
Physical Replica
        |
        v
Physical Slice
        |
        v
Physical Allocation
```

不要实现成：

``` text
Page = GPU Pointer
```

因为这会使：

-   Page 身份与 GPU 地址绑定；
-   HBM Eviction 改变逻辑 Page；
-   Host / HBM 无法独立表示副本；
-   Allocation 复用容易产生 ABA 问题；
-   多 Page 共用 Slab 变得困难。

## 6.2 V1 Page 分配

V1 使用：

-   Page 是逻辑内容区域；
-   Replica 表示物理副本；
-   Physical Slice 表示某 Allocation 内的范围；
-   Pool 管理 Physical Allocation。

初期可以让一个 Page 对应一个或多个独立 Allocation，后续再将多个 Slice
聚合到 Slab。

不要为了提高分配器复杂度而在第一版同时实现多种 Pool 算法。

## 6.3 Page Size

Page Size 不设置一个对所有矩阵固定的数值。

选择顺序：

1.  Adapter 声明数学合法的逻辑分块边界；
2.  Layout 决定逻辑 Page 坐标；
3.  Planner 根据访问局部性和工作集确定 Execution Tile；
4.  Storage 根据 DMA 和分配器约束安排 Physical Slice；
5.  Transfer Engine 合并相邻物理传输。

Page Size 与 DMA Batch Size 可以不同。

------------------------------------------------------------------------

# 7. Host / HBM 数据流

## 7.1 V1 内存层次

``` text
               Matrix Memory
                     |
                     v
           +-------------------+
           | Pageable Host    |
           | Main Replica      |
           +-------------------+
                     |
                     v
           +-------------------+
           | Bounded Pinned    |
           | Staging Pool      |
           +-------------------+
                     |
                  DMA
                     |
                     v
           +-------------------+
           | Bounded HBM Pool  |
           | Working Set       |
           +-------------------+
                     |
                     v
                GPU Kernel
```

## 7.2 主体状态和工作集

V1 GPU Runtime 采用明确的 Host-resident 模式：

-   Pageable Host 保存可恢复的主体状态；
-   HBM 只保存当前执行需要的 Page；
-   Pinned Staging 负责有界传输；
-   HBM Page 可以被 Evict；
-   Evict 不改变 PageVersion；
-   Host 副本有效时可以重新加载。

这里的 Host-resident 是进程运行期保证，不代表进程崩溃后可以恢复。

## 7.3 有界 HBM

设：

-   (B\_{`\mathrm{HBM}`{=tex}})：GMMR 可管理的 HBM Pool；
-   (B\_{`\mathrm{reserve}`{=tex}})：Runtime 安全预留；
-   (B\_{`\mathrm{active}`{=tex}})：当前执行中的 Page；
-   (B\_{`\mathrm{workspace}`{=tex}})：Kernel 工作区；
-   (B\_{`\mathrm{buffer}`{=tex}})：输入输出 Buffer。

必须满足：

\[ B\_{`\mathrm{active}`{=tex}}+ B\_{`\mathrm{workspace}`{=tex}}+
B\_{`\mathrm{buffer}`{=tex}} `\leq`{=tex}
B\_{`\mathrm{HBM}`{=tex}}-B\_{`\mathrm{reserve}`{=tex}} \]

实际可用预算还需要扣除设备上其他未纳入 GMMR 管理的显存使用。

Pinned Staging 使用独立预算，不计入 HBM Pool。

## 7.4 HBM 窗口

V1 使用有限的工作集窗口：

``` text
Host Pages
    |
    v
Prefetch Window
    |
    v
HBM Slot 0
HBM Slot 1
...
HBM Slot N
    |
    v
Kernel Consume
    |
    v
Event Complete
    |
    v
Release / Reuse Slot
```

只有当对应 Event 完成后，Slot 才能被复用。

双缓冲可以作为一种实现策略，但不能作为正确性前提。

------------------------------------------------------------------------

# 8. Planner：V1 的最小规划策略

Planner 不能变成一个复杂的智能调度系统。

V1 只做四件事：

1.  检查计算分解是否合法；
2.  估算最低工作集；
3.  生成确定性的执行顺序；
4.  在资源预算内进行 Admission。

## 8.1 输入

``` text
PlanRequest:
    Snapshot
    AccessPlan / UpdatePlan
    OperatorDescriptor
    HardwareCapabilities
    ResourceBudget
```

## 8.2 输出

``` text
PlanResult:
    FEASIBLE_STREAMING
    FEASIBLE_MATERIALIZED
    INFEASIBLE_PROVEN
    UNKNOWN
    UNSUPPORTED
```

## 8.3 规划步骤

``` text
Operation Request
       |
       v
Validate Contract
       |
       v
Validate Decomposition
       |
       v
Estimate Minimum Working Set
       |
       v
Compare with Resource Budget
       |
       +----------------------+
       |                      |
       v                      v
  Fits Budget            Exceeds Budget
       |                      |
       v                      v
Materialized or         Find Legal Tiling
Streaming                    |
                              v
                       Re-estimate
                              |
                     +--------+--------+
                     |                 |
                     v                 v
                   Feasible         Not Proven
                     |                 |
                     v                 v
                Stream Plan       UNKNOWN / Reject
```

## 8.4 不可行性判断

只有在数学或资源下界足以证明无法执行时，才返回 `INFEASIBLE_PROVEN`。

搜索策略没找到计划，不代表不存在计划，应返回 UNKNOWN。

## 8.5 V1 不做的事情

-   不做机器学习预测；
-   不做复杂自适应调度；
-   不做跨用户公平性；
-   不做基于历史价值的淘汰；
-   不自动修改算法计算顺序；
-   不将未知分解视为合法分解。

------------------------------------------------------------------------

# 9. Transaction Manager 的最小实现

V1 只需要一个写事务状态机：

``` text
CREATED
   |
   v
BASE_PINNED
   |
   v
CANDIDATE_BUILDING
   |
   v
EXECUTING
   |
   v
VALIDATING
   |
   v
READY_TO_PUBLISH
   |
   v
COMMITTED
```

失败路径：

``` text
EXECUTING / VALIDATING
           |
           v
        ABORTING
           |
           v
         DRAINING
           |
           v
         ABORTED
```

## 9.1 Full Overwrite

目标 Page 的所有有效区域都由新输出构造：

-   不读取旧 Page；
-   创建新的 PageVersion；
-   新 Manifest 引用新 PageVersion。

## 9.2 Partial Update

-   读取旧 PageVersion；
-   创建 Candidate Page；
-   保留未修改区域；
-   写入更新区域；
-   验证完整覆盖；
-   发布新 PageVersion。

## 9.3 Append

-   保留未修改 PageVersion；
-   若追加内容进入旧尾 Page，创建新尾 PageVersion；
-   新增 Page 只分配新增部分；
-   更新 Shape；
-   仅在坐标映射变化时递增 LayoutEpoch。

## 9.4 Commit

V1 使用单对象单写事务。

发布动作：

\[ CAS(BaseRoot, CandidateRoot) \]

只有 CAS 成功后，Candidate 才对新的 Snapshot 可见。

------------------------------------------------------------------------

# 10. Backend 的最小实现

## 10.1 CPU Backend

CPU Backend 作为 Reference Implementation：

-   使用 Host 内存；
-   执行简单矩阵读写；
-   验证 PageMap；
-   验证事务；
-   验证更新语义；
-   为 GPU 结果提供参考输出。

CPU Backend 不要求支持所有高性能算子。

## 10.2 CUDA Backend

CUDA Backend 提供：

-   HBM Allocation；
-   Kernel Launch；
-   CUDA Event；
-   Stream 管理；
-   设备端 Buffer；
-   受控的资源释放。

CUDA Backend 不拥有逻辑版本管理权。

## 10.3 Transfer Engine

Transfer Engine 负责：

-   H2D；
-   D2H；
-   H2H；
-   DMA Batch；
-   Transfer Ticket；
-   Event；
-   失败处理。

它不决定 Page 的逻辑身份。

## 10.4 Backend 能力注册

Backend 必须声明：

-   支持的 Memory Tier；
-   对齐约束；
-   最大可分配容量；
-   DMA 能力；
-   支持的算子；
-   异步 Event 能力；
-   错误和设备丢失处理能力。

------------------------------------------------------------------------

# 11. V1 Public API

V1 不需要暴露所有内部结构。

建议的最小调用：

``` python
from gmmr import Runtime

runtime = Runtime.open(config)

memory = runtime.create_matrix(
    descriptor=descriptor,
    adapter=adapter,
    initial_data=data,
)

snapshot = memory.snapshot()
result = snapshot.read(region)

with memory.begin_transaction() as txn:
    txn.write(region, updated_data)
    txn.commit()

snapshot.close()
runtime.close()
```

增长矩阵：

``` python
with memory.begin_transaction() as txn:
    txn.append(axis=0, data=additional_data)
    txn.commit()
```

算子执行：

``` python
with memory.begin_transaction() as txn:
    handle = txn.execute_async(
        operator_id="memory_update",
        bindings=bindings,
    )
    handle.wait()
    txn.commit()
```

同步 API 可以封装异步 API，但不得绕过相同的 Lease、Event 和 Commit
约束。

------------------------------------------------------------------------

# 12. A/B/C 通用性验证

A/B/C 是三种工作负载，不是三套 Manager。

  类型   矩阵特性           更新方式                  主要验证
  ------ ------------------ ------------------------- ---------------------
  A      固定 Shape         Full Overwrite            基本 Page / Version
  B      增长 Shape         Append / Resize           Shape 和 Layout
  C      固定或可变 Shape   Sparse / Partial Update   Preserve / COW

## 12.1 A：固定矩阵

验证：

-   创建矩阵；
-   Page Mapping；
-   全量更新；
-   Snapshot；
-   Commit；
-   旧版本共享和 GC。

## 12.2 B：增长矩阵

验证：

-   Append；
-   尾 Page 重建；
-   新 Page 创建；
-   LayoutEpoch 判断；
-   Shape 变化；
-   旧 Page 复用。

## 12.3 C：局部更新矩阵

验证：

-   稀疏访问；
-   局部写入；
-   Preserve；
-   COW；
-   PageMap 结构共享；
-   未修改区域不复制。

## 12.4 通用性判据

对 A/B/C：

-   使用相同 Memory Core；
-   使用相同 Page Manager；
-   使用相同 Transaction Manager；
-   使用相同 Storage Manager；
-   使用相同 Runtime；
-   允许不同 Adapter；
-   不允许为了某一类矩阵复制一套 Manager。

如果必须新增算法专用代码，只允许放在 Adapter / Operator Backend
边界内，并说明为什么属于计算语义而不是通用管理机制。

------------------------------------------------------------------------

# 13. MemT 的接入位置

MemT 是 GMMR 的一个 Adapter 和算子工作负载，不是 GMMR Core 的定义。

``` text
MemT Algorithm
      |
      v
MemT Adapter
      |
      +--> MemoryDescriptor
      +--> LayoutDescriptor
      +--> OperatorDescriptor
      +--> AccessPlan
      +--> UpdatePlan
      +--> DecompositionPolicy
      |
      v
GMMR Core
      |
      v
Generic Page / Storage / Transaction / Runtime
      |
      v
MemT CPU / CUDA Kernel
```

MemT Adapter 负责描述：

-   状态矩阵 Shape；
-   状态更新区域；
-   Query / Commit 读写依赖；
-   K / V 轴的计算约束；
-   必要的跨 Tile 归约；
-   数值一致性要求。

它不负责：

-   自己维护 Page Pool；
-   自己维护 Manifest；
-   自己实现 Host / HBM Replica Catalog；
-   自己实现通用 Transaction；
-   自己绕过 Runtime 进行资源回收。

MemT 可以拥有专用 Kernel，但不能拥有第二套通用存储管理器。

------------------------------------------------------------------------

# 14. 测试与实验组织

## 14.1 测试分层

  测试类型           内容                              是否要求 GPU
  ------------------ --------------------------------- ----------------
  Unit               ID、PageMap、Manifest、状态机     否
  Conformance        A/B/C Adapter 统一接口            否
  CPU Integration    Create / Read / Update / Commit   否
  CUDA Integration   DMA、Kernel、Lease、Event         是
  Fault Injection    DMA / Kernel / Commit 故障        部分需要
  Smoke              最小端到端快速验证                CPU / GPU 分开

## 14.2 Smoke 与 Debug 规则

-   Smoke 必须可重复执行；
-   Smoke 不得偷偷生成源码目录中的临时文件；
-   Debug Trace 输出到统一目录；
-   Debug 默认关闭；
-   Profile 与 Benchmark 输出按日期或运行 ID 组织；
-   正式测试不得依赖某次历史运行留下的文件；
-   临时脚本不得作为正式测试入口；
-   清理工具必须只删除明确指定的生成目录。

## 14.3 必须记录的资源指标

-   HBM Pool 容量；
-   HBM 实际峰值；
-   Host 占用；
-   Pinned Staging 峰值；
-   同时驻留 Page 数；
-   H2D / D2H 字节数；
-   DMA Batch 数量；
-   Workspace 大小；
-   Page Fault / Load 次数；
-   Commit / Rollback 时间；
-   实际工作集与估算工作集差异。

不能只报告逻辑 Page 数量来证明显存下降。

------------------------------------------------------------------------

# 15. 正确性与性能验收

## 15.1 正确性

GPU 与 CPU Reference 比较：

1.  Read 输出；
2.  更新后最终矩阵；
3.  多次更新后的状态；
4.  Append / Resize 边界；
5.  Rollback 后 Base 内容；
6.  Snapshot 旧版本内容；
7.  不同 Page Size 下的逻辑结果；
8.  不同合法 Tile 分解下的数值结果。

根据 NumericalPolicy 判断逐位一致或容差一致。

## 15.2 HBM 有界性

关键验收：

> 当完整矩阵状态超过配置的 HBM Pool
> 时，只要合法分解的最低工作集能够容纳，Runtime 仍应在受限 HBM
> 预算内完成操作。

必须通过实际 CUDA 统计和 Pool 账本交叉验证：

\[ PeakManagedHBM `\leq `{=tex}B\_{`\mathrm{HBM}`{=tex}} \]

并报告外部未管理显存和安全预留。

## 15.3 性能

至少报告：

-   完整驻留与流式执行的时间；
-   H2D / D2H 传输量；
-   DMA 提交数量；
-   Kernel 时间；
-   计划和管理开销；
-   HBM 峰值；
-   不同 Page / Tile 大小的影响。

不能仅凭 Page 化后 HBM 峰值降低，就认定整体性能提高。

------------------------------------------------------------------------

# 16. 分阶段实施路线

## Phase 0：接口与模型检查

目标：确认接口规范和数据模型不存在互相矛盾的核心语义。

交付：

-   类型定义；
-   对象关系；
-   状态机；
-   API Skeleton；
-   Conformance Test Skeleton。

退出条件：核心 ID、引用和状态转换明确。

## Phase 1：CPU / Host Logical Runtime

目标：不依赖 GPU 验证通用数据管理。

实现：

-   MemoryObject；
-   Manifest；
-   SegmentVersion；
-   PageMap；
-   PageVersion；
-   Snapshot；
-   Transaction；
-   Full / Partial / Append / Resize；
-   GC。

退出条件：A/B/C 在同一 Core 上通过正确性测试。

## Phase 2：GPU Resource Runtime

目标：让 GPU 成为受控的有限工作集。

实现：

-   HBM Pool；
-   Pageable Host Store；
-   Pinned Staging；
-   Replica Catalog；
-   Page Lease；
-   Transfer Ticket；
-   CUDA Event；
-   Buffer Pool；
-   Allocation Ledger。

退出条件：真实异步操作完成前不释放资源，Pool 不超预算。

## Phase 3：Working Set Planner

目标：根据合法计算分解规划有限工作集。

实现：

-   Decomposition Validator；
-   Minimum Working Set；
-   Resource Estimator；
-   Deterministic Scheduler；
-   Admission；
-   Streaming Execution。

退出条件：超过完整 HBM 容量的矩阵，在最低工作集可容纳时仍能正确执行。

## Phase 4：MemT Adapter

目标：证明 GMMR 能承载真实矩阵记忆算法。

实现：

-   MemT Descriptor；
-   Query / Commit Operator；
-   合法 Tile 分解；
-   CPU / CUDA Kernel Binding；
-   数值一致性检查。

退出条件：MemT 接入不需要重写 GMMR Core。

## Phase 5：独立 Library 发布

目标：成为可以单独安装和使用的软件库。

实现：

-   C++ Core；
-   Python Bindings；
-   CPU Backend；
-   CUDA Backend；
-   安装和构建；
-   示例；
-   API 文档；
-   Conformance Suite。

退出条件：不启动 SGLang / MemT
服务，也能创建、读取、更新和管理矩阵记忆。

------------------------------------------------------------------------

# 17. V1 暂不实现的功能

为了避免项目膨胀，以下内容明确后置：

  功能                       后置原因
  -------------------------- ------------------------------------
  多用户公平性               由独立任务负责，不属于本项目范围
  Tenant 配额                不是单用户 Runtime 的必要条件
  学习型预取                 缺乏必要性，先使用确定性预取
  复杂 LRU 变体              先实现安全的基础回收
  SSD / Remote Storage       先证明 Host / HBM 数据流
  Process Crash Recovery     需要 Journal / Manifest 持久化协议
  Multi-GPU                  先完成单 GPU
  自动算法重写               无法通用保证数学等价
  内容哈希去重               PageVersion 共享已能解决基础复用
  动态 Segment Split/Merge   V1 可以采用稳定逻辑分区

------------------------------------------------------------------------

# 18. MVP 的最终验收清单

## 独立性

-   [ ] 可以单独编译；
-   [ ] 可以单独安装；
-   [ ] 可以不启动 SGLang；
-   [ ] 可以不启动 MemT；
-   [ ] Python API 可独立调用；
-   [ ] CPU Backend 可独立运行；
-   [ ] CUDA Backend 可独立运行。

## 通用性

-   [ ] A/B/C 共用同一个 Core；
-   [ ] A/B/C 共用同一个 Page Manager；
-   [ ] A/B/C 共用同一个 Transaction Manager；
-   [ ] Adapter 不拥有自己的通用 Pool；
-   [ ] 新增矩阵形式不需要复制 Core。

## 数据正确性

-   [ ] Manifest 不可变；
-   [ ] PageVersion 不可变；
-   [ ] Snapshot 固定版本；
-   [ ] Commit 原子发布；
-   [ ] Rollback 保留 Base；
-   [ ] Partial Update 正确 Preserve；
-   [ ] Append 尾 Page 正确；
-   [ ] GC 不提前释放数据。

## GPU 资源正确性

-   [ ] HBM Pool 有明确上限；
-   [ ] DMA 完成前不释放资源；
-   [ ] Kernel 完成前不释放资源；
-   [ ] AllocationGeneration 防止 ABA；
-   [ ] Pinned Staging 有界；
-   [ ] Host 副本可恢复被 Evict 的 HBM Page；
-   [ ] 真实 HBM 峰值可观测。

## 工程质量

-   [ ] Unit / Conformance / Integration 分离；
-   [ ] Smoke 入口统一；
-   [ ] Debug 输出统一；
-   [ ] Benchmark 结果独立存储；
-   [ ] 临时文件不污染源码；
-   [ ] README 能让新用户独立运行示例。

------------------------------------------------------------------------

# 19. 本阶段最终设计结论

GMMR V1 应当是一个边界清晰的 Library：

``` text
Application
    |
    v
GMMR Public API
    |
    v
Generic Memory Core
    |
    +--> Logical Objects / Manifest / PageMap
    |
    +--> Snapshot / Transaction / GC
    |
    +--> Contract / Adapter
    |
    +--> Planner
    |
    +--> Runtime Dispatcher
    |
    +--> Storage Manager
    |
    +--> CPU / CUDA / Transfer Backend
```

核心设计原则：

1.  一个通用 Core，不按矩阵类型创建不同 Manager；
2.  一个逻辑 Page 模型，不绑定 GPU 地址；
3.  一个版本体系，支持未修改 Page 跨版本共享；
4.  一个事务协议，覆盖全量、局部和增长更新；
5.  一个 Storage Manager，管理 Host / HBM；
6.  一个 Planner，遵守 Adapter 声明的计算合法性；
7.  一个 Runtime，管理异步资源生命周期；
8.  一个 Library，可以独立安装和使用。

**V1
的研究目标不是支持所有可能的优化，而是首先证明：不同矩阵记忆形式可以使用同一套底层管理系统，在保证数据与计算正确性的前提下，实现逻辑分页、有限
GPU 工作集、版本共享和独立部署。**

**当前状态：** MVP Architecture v1.0
已形成实施基线候选。下一阶段应根据该架构完成模块接口与调用时序的最终核对，然后进入最小实现，而不是继续增加顶层抽象。
