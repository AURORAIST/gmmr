# General Matrix Memory Runtime

# 项目完整需求与设计备份（Master Backup）

**文档版本：** 1.0\
**架构基线：** General Matrix Memory Runtime Architecture v2.0\
**文档性质：** 项目主备份 / 需求基线 / 设计基线\
**当前阶段：** 架构收敛，准备接口冻结与独立 Runtime MVP\
**目标交付形态：** 可独立安装和使用的矩阵记忆管理
Library，后续可扩展为独立 Service\
**研究范围：** 通用矩阵记忆管理，不包含多用户公平调度\
**维护原则：**
后续需求、架构决策、实现状态和实验结果均以本文件为主线持续更新

------------------------------------------------------------------------

# 0. 本文件的用途与使用规则

本文件是项目的统一备份，用于在新对话、新
Agent、新工作区或代码迁移时恢复项目背景、研究目标、设计决策、边界、实现要求和未解决问题。

它不是某一个模块的局部设计文档，也不代表文中所有功能已经实现。

后续工作必须区分三种状态：

-   **已确定（Decision）：** 用户和项目已经明确接受的设计决策。
-   **设计中（Designed）：** 已形成设计，但还需要接口审查或一致性验证。
-   **未实现 / 待验证（Pending）：** 需要代码实现、测试或实测证明。

不得把"写入设计文档"表述为"代码已经实现"，也不得把"测试脚本通过"直接等同于通用性已经得到证明。

本文件优先记录稳定决策。新的设计修改应更新对应章节，并在最后的变更记录中说明：

1.  修改了什么；
2.  为什么修改；
3.  解决了哪个具体问题；
4.  是否引入新的复杂度、内存开销或运行时成本；
5.  是否影响已有接口或兼容性；
6.  如何验证。

------------------------------------------------------------------------

# 1. 项目定位与核心研究问题

## 1.1 项目名称

**General Matrix Memory Runtime（GMMR）**

中文名称：通用矩阵记忆管理运行时。

## 1.2 核心目标

构建一套独立、可复用、算法无关的矩阵记忆管理运行时，使不同矩阵记忆算法能够复用统一的：

-   矩阵状态对象管理；
-   Segment 与 Page 管理；
-   逻辑布局与物理存储映射；
-   HBM / Host 数据驻留与迁移；
-   工作集规划；
-   GPU 异步执行；
-   更新事务；
-   版本发布与回滚；
-   资源回收。

不同记忆算法不应该各自重新实现一套分页、显存管理、数据迁移和版本事务机制。

接入方需要描述自己的矩阵布局、访问区域、更新行为、合法计算分解、数值约束和资源需求，并提供必要的算子实现。底层管理机制由
GMMR 统一提供。

## 1.3 核心研究问题

> 能否建立一种计算语义驱动的通用矩阵记忆管理机制，使矩阵记忆的计算分解、逻辑分页、物理驻留、工作集调度、数据迁移和版本更新彼此解耦，同时又能够组合成一个正确、有界、可恢复的运行时？

项目不是简单地把矩阵切成 Page，也不是为某一种记忆算法设计专用缓存。

真正关注的是：**不同矩阵记忆是否能够通过统一契约接入同一套底层管理机制。**

## 1.4 目标应用

-   MemT 等具有矩阵状态的记忆算法；
-   固定 Shape 的矩阵记忆；
-   随时间增长或缩小的矩阵记忆；
-   全量更新、局部更新、稀疏更新、追加更新；
-   具有 Recurrence、Reduction 或其他依赖结构的矩阵状态；
-   未来其他能够声明访问和更新语义的矩阵记忆算法。

上述应用是目标范围，不代表每种计算都天然可以流式分块。能否 Streaming
取决于合法分解和最低工作集。

------------------------------------------------------------------------

# 2. 明确的范围与非目标

## 2.1 本项目负责

1.  通用矩阵记忆对象模型；
2.  Segment / Page / Manifest / Generation；
3.  Logical Tile、Execution Tile、Physical Page 解耦；
4.  通用更新语义与局部保留；
5.  计算合法分解描述；
6.  资源需求推导；
7.  Working Set Planner；
8.  GPU / Host 数据迁移；
9.  异步 DMA 与 Kernel 生命周期；
10. Candidate、COW、Commit、Rollback；
11. HBM 有界工作集执行；
12. 独立 Library API、Adapter SDK 和部署方式；
13. 接入 MemT / SGLang 等现有系统的适配能力。

## 2.2 明确不负责

**多用户公平性不是本项目任务。**

以下内容由其他研究任务负责，不应混入 GMMR 的核心设计：

-   Tenant 配额；
-   多用户公平调度；
-   用户间资源借用；
-   用户优先级与收益分配；
-   多租户公平驱逐策略。

本项目可以提供资源使用量、驻留状态、访问和事务等基础观测数据，但不负责制定多用户公平策略。

## 2.3 暂不作为 V1 目标

-   学习型或预测型预取；
-   复杂全局最优调度；
-   自动证明任意算子的数学等价性；
-   自动生成任意算子的 GPU Kernel；
-   多 GPU 跨设备一致性；
-   完整 SSD 分层优化；
-   Process Crash Recovery（除非同时实现持久化 Manifest、Journal
    和恢复协议）；
-   任意算子的自动重计算；
-   多用户公平调度。

------------------------------------------------------------------------

# 3. 核心设计原则

## 3.1 算法无关，但不假设计算无关

GMMR 不按照记忆算法类型分别实现 Manager。

不同算法可以具有不同的计算语义，但必须通过统一 Contract 描述这些差异。

底层管理器只依赖统一的对象、访问、更新、资源和执行协议。

## 3.2 计算语义与物理存储分离

上层决定矩阵如何合法计算；下层决定矩阵如何分页、驻留、迁移和回收。

二者通过逻辑区域、Page 映射和 Execution Plan 连接。

## 3.3 三种粒度必须分离

\[ Logical Tile `\neq `{=tex}Execution Tile `\neq `{=tex}Physical Page
\]

-   Logical Tile：计算语义中的逻辑区域；
-   Execution Tile：一次 Kernel 实际处理的区域；
-   Physical Page：存储、驻留和迁移的基本单位。

三者可以不同。一个 Execution Tile 可以访问多个 Page；一个 Page
可以包含多个 Logical Tile。

## 3.4 正确性优先于性能

不能为了降低 HBM 或 DMA 开销而改变原始计算语义。

所有分解、重排、重计算和异步执行都必须满足算子声明的依赖和数值策略。

## 3.5 资源预算必须可审计

所有由 GMMR 控制的 GPU 分配都必须进入统一资源账本。Kernel
启动前必须预留输入、输出、Workspace 和 Buffer。

不能依靠"运行时应该有空闲显存"作为资源正确性保证。

## 3.6 逻辑对象不依赖物理地址

Page 被迁移、回收或重新分配，不应改变逻辑记忆内容身份。

## 3.7 事务原子发布

新版本在完整验证之前不能对外可见。Published State 不允许被 Candidate
原地破坏。

## 3.8 简单、确定、可验证

V1
优先采用确定性规则和最小必要组件。只有在真实限制被证明后，才引入更复杂的调度或优化策略。

------------------------------------------------------------------------

# 4. 最终目标架构

GMMR 收敛为六个核心抽象。这些是职责边界，不要求一一对应六个独立软件包。

``` text
Application / Memory Algorithm
       |
       v
Memory Adapter / Contract
       |
       v
Semantic Execution Graph
       |
       v
Plan Compiler <------ Logical Storage Model
       |
       v
Immutable Execution Plan
       |
       v
Runtime Dispatcher
   |        |        |
   v        v        v
Page     DMA       Kernel
Manager Runtime   Backend
   |        |        |
   +--------+--------+
            |
      Completion Events
            |
            v
Transaction & Recovery
            |
            v
Root Manifest / Memory State
            |
            v
HBM / Host / Persistent Storage
```

## 4.1 六个核心抽象

  ------------------------------------------------------------------------------------
  抽象                                职责
  ----------------------------------- ------------------------------------------------
  Memory Contract                     描述矩阵结构、访问、更新、数值和资源语义

  Semantic Execution Graph            描述计算依赖、合法分解和组合正确性

  Logical Storage Model               管理
                                      Object、Segment、Generation、Manifest、Logical
                                      Page

  Working Set Planner                 选择 Tile、驻留、迁移、并发和资源计划

  Execution Runtime                   通过 Lease、Ticket、Buffer、CUDA Event 执行计划

  Transaction & Recovery              管理 Candidate、原子发布、回滚、GC 和恢复边界
  ------------------------------------------------------------------------------------

## 4.2 独立部署形态

V1 优先实现为独立 Library，而不是先实现远程服务。

建议的目标形态：

``` text
GMMR
├── Core API
├── Memory Contract / Adapter SDK
├── Logical Storage Model
├── Page Manager
├── Working Set Planner
├── Runtime Dispatcher
├── DMA Runtime
├── Kernel Backend
├── Transaction Manager
├── Storage Backend
└── Python / C++ Bindings
```

应用通过 API 使用 GMMR。MemT、SGLang 或其他记忆算法是调用方，不是 GMMR
的内部前提。

未来可以增加 Service / RPC 模式，但不应让 V1
为跨进程通信引入不必要的复杂度。

------------------------------------------------------------------------

# 5. Memory Contract：通用矩阵接口

## 5.1 设计目标

新矩阵记忆不应因为 Shape、更新方式或算法不同，就需要新写 Page Manager 或
Transaction Manager。

Adapter 描述事实与能力，不实现专用存储系统。

## 5.2 Contract 组成

``` text
MemoryDescriptor
LayoutDescriptor
AccessPlan
UpdatePlan
DecompositionPolicy
NumericalPolicy
ResourceProfile
PersistenceRequirement
```

  描述                     内容
  ------------------------ ---------------------------------------------------
  MemoryDescriptor         稳定 Handle、对象属性、逻辑 Shape
  LayoutDescriptor         Dtype、Stride、坐标映射、对齐、Layout Epoch
  AccessPlan               Read、Write、Preserve、Allocation、Delete 区域
  UpdatePlan               更新范围、输出覆盖、Shape 变化和初始化规则
  DecompositionPolicy      合法切分轴、依赖、组合规则、边界条件
  NumericalPolicy          精度、归约顺序、确定性和容差
  ResourceProfile          Workspace、最小输入输出驻留、Scratch、Buffer 需求
  PersistenceRequirement   所需副本等级和持久化保证

## 5.3 算子级能力声明

每个计算节点需要声明：

-   输入和输出逻辑区域；
-   Read / Write 依赖；
-   是否可以分解；
-   可分解轴及边界；
-   是否存在全局 Reduce；
-   是否存在 Recurrence；
-   是否允许重计算；
-   是否有副作用；
-   是否支持局部输出覆盖；
-   Workspace 与数值约束。

## 5.4 通用性边界

通用性不代表所有算子都能在任意小的 HBM 中运行。

执行结论分为：

  -------------------------------------------------------------------------------------
  结论                                含义
  ----------------------------------- -------------------------------------------------
  Streaming Feasible                  存在合法流式方案，且工作集满足预算

  Materialization Feasible            需要物化，但物化工作集满足预算

  Infeasible / Unsupported            已证明当前预算不可行，或缺少必要实现/合法性信息

  Unknown / PlanningFailed            Planner 未找到方案，但没有证明不存在方案
  -------------------------------------------------------------------------------------

不能把启发式搜索失败直接称为数学上不可行。

------------------------------------------------------------------------

# 6. Logical Storage Model：对象、版本和分页

## 6.1 对象层次

``` text
MemoryObject
  └── ObjectGeneration
       └── RootManifest
            └── SegmentVersion
                 └── LogicalPageVersion
                      └── Replica
                           └── PhysicalAllocation
```

## 6.2 身份定义

  --------------------------------------------------------------------------
  对象                    身份                    含义
  ----------------------- ----------------------- --------------------------
  MemoryObject            Handle                  稳定的矩阵记忆对象

  ObjectGeneration        (Handle, Generation)    整个对象的一致内容版本

  RootManifest            ManifestID + Generation 某版本的根描述

  Segment                 SegmentID               逻辑分区标识

  SegmentVersion          (SegmentID, Version)    分区在某内容版本下的状态

  LogicalPageKey          (SegmentID,             逻辑 Page 坐标身份
                          LayoutEpoch, PageCoord) 

  LogicalPageVersion      (LogicalPageKey,        逻辑区域的特定内容版本
                          ContentVersion)         

  PhysicalAllocation      (PoolID, AllocationID,  实际物理分配
                          AllocationGeneration)   

  Replica                 (LogicalPageVersion,    某位置上的物理副本
                          Location,               
                          AllocationRef)          
  --------------------------------------------------------------------------

## 6.3 三种 Generation 必须分开

-   Content Generation：内容版本变化；
-   Layout Epoch：逻辑坐标到 Page 的布局映射变化；
-   Allocation Generation：物理分配被释放并复用时递增。

三者不能混用。

内容变化不一定改变 Layout Epoch；Shape 或坐标映射变化可能需要新的 Layout
Epoch；物理地址复用不改变逻辑内容版本。

## 6.4 Segment 的定位

Segment 是逻辑分区和版本管理单元，不是：

-   物理连续内存；
-   Kernel 执行范围；
-   一次 DMA 传输；
-   必然独占一组 Page；
-   必然等于一次事务。

一个 MemoryObject 可以有多个 Segment；一个 Segment 可以包含多个 Logical
Page；Root Manifest 统一引用所有 SegmentVersion。

## 6.5 Page 的定位

Page 是存储分配、驻留、迁移和校验的基本单位。

Page 的逻辑坐标由 LayoutDescriptor 和 Page Mapping 决定。Page
形状不能全局写死为某一种记忆的数学结构。

Page Size 需要综合考虑：

-   逻辑布局；
-   更新局部性；
-   Kernel 访问模式；
-   DMA 粒度；
-   对齐；
-   传输提交开销；
-   Page 表和校验成本；
-   最小驻留要求。

Page Size 不应与 Execution Tile 强制相等。

## 6.6 MemT 只是一个 Adapter 案例

MemT 的状态递推对 K 维进行归约、对 V 维具有可分块结构，因此其专用
Adapter 可以声明特定的 V 方向分块，并保留完整 K 维的数学依赖。

此前讨论过的 `(layer, head, :, v_block)` 是 MemT
特定计算语义下的布局选择，不是所有矩阵记忆的通用 Page 形状。

通用 GMMR 必须根据各 Adapter 的 Layout 和 Access Contract 建立 Page
Mapping，而不能把 MemT 的 head/V 分块硬编码为全局机制。

------------------------------------------------------------------------

# 7. 更新语义：Read / Write / Preserve / Allocation

## 7.1 AccessPlan

\[ AccessPlan=(R,W,P,A,D) \]

  集合   含义
  ------ -----------------------------------------------
  R      Read Set：计算读取区域
  W      Write Set：本次生成区域
  P      Preserve Set：新版本必须保留的旧内容
  A      Allocation Set：新增逻辑或物理空间
  D      Delete / Invalidate Set：新版本删除或失效区域

新 Page 的有效逻辑区域必须被完整构造：

\[
ValidExtent(NewPage)=W`\cup `{=tex}P`\cup `{=tex}A\_{`\mathrm{initialized}`{=tex}}
\]

所有有效区域必须有确定内容，不能留下未初始化数据空洞。若区域重叠，必须声明写入优先级或冲突规则。

## 7.2 更新类型统一表达

  更新行为         通用语义
  ---------------- -------------------------------------------------
  Full Overwrite   完整覆盖目标区域，可不读取旧内容
  Partial Update   写入 W，未修改区域从旧版本 Preserve
  Sparse Update    只生成受影响区域，但输出逻辑内容必须完整
  Append           扩展逻辑 Shape，必要时重建尾 Page
  Resize Grow      新区域必须按契约初始化
  Resize Shrink    新 Manifest 删除越界区域，旧版本仍可引用旧 Page
  Delete           从新 Manifest 移除引用，物理回收延后到 GC

## 7.3 局部更新与 COW

若一个 Physical Page 包含 64 KiB，而本次只修改其中 4 KiB：

-   不能丢失其余 60 KiB；
-   不能原地覆盖 Published Page；
-   必须生成 Candidate Page；
-   未修改部分从旧版本保留、复制或等价重建；
-   修改部分写入新结果；
-   完整验证后才纳入 Candidate Manifest。

Full Page Overwrite 可以跳过旧 Page 读取。Partial Page Update 必须满足
Preserve。

COW 是版本隔离机制，不要求复制整个矩阵；复制范围应限制在受影响 Page
或后端支持的更细原子单元。

------------------------------------------------------------------------

# 8. Semantic Execution Graph 与正确性

## 8.1 计算图

计算图描述算子之间的数据依赖和执行约束。

每个节点需要表达：

-   Operator；
-   输入和输出逻辑区域；
-   Read / Write 依赖；
-   Tile 分解约束；
-   Reduce 规则；
-   Recurrence 规则；
-   Atomic 边界；
-   Numerical Policy；
-   Workspace 和资源需求。

## 8.2 三类合法性

1.  Semantic Legality：分解是否保持算子定义；
2.  Numerical Legality：分解和重排是否满足数值策略；
3.  Resource Feasibility：工作集是否满足预算。

性能优化只能在合法且可行的方案中进行。

## 8.3 组合正确性

如果一个计算图由多个算子组合而成，必须检查：

-   各算子输入输出区域是否匹配；
-   中间状态版本是否一致；
-   Reduce / Recurrence 的依赖是否保持；
-   分块边界是否覆盖完整；
-   中间结果是否存在未初始化区域；
-   组合后的数值策略是否满足要求。

GMMR 不自动证明任意用户 Kernel 的数学等价性。Adapter
必须提供必要的算子语义、实现和合法分解信息。

------------------------------------------------------------------------

# 9. Resource Inference 与 Working Set Planner

## 9.1 预算边界

定义：

-   (B\_{device})：设备可用预算估计；
-   (B\_{external})：不受管理器控制的外部使用或保留；
-   (B\_{guard})：安全余量；
-   (B\_{pool})：GMMR 可控制的 GPU Pool 预算。

\[ B\_{pool}`\leq `{=tex}B\_{device}-B\_{external}-B\_{guard} \]

如果外部框架可以绕过统一 Pool 任意分配 GPU 内存，GMMR 只能保证自己管理的
Pool 不超预算，不能承诺整个进程绝不 OOM。

## 9.2 资源账本

\[ B\_{managed}(t)=
B\_{pages}(t)+B\_{workspace}(t)+B\_{buffers}(t)+B\_{runtime}(t) \]

要求：

\[ B\_{managed}(t)`\leq `{=tex}B\_{pool} \]

共享分配只计数一次。真实分配粒度、对齐和内部碎片需要纳入预算。

Pinned Host Staging 使用独立预算，不计入 HBM。

## 9.3 三种工作集指标

  指标                       含义
  -------------------------- ------------------------------------
  Minimum Working Set        合法执行语义下不可再降低的资源下界
  Planned Peak Working Set   当前计划预计峰值
  Recommended Working Set    性能与资源折中的选择

Minimum Working Set 如果只是下界，必须标注 Lower
Bound，不能冒充精确最小值。

若已证明：

\[ W\_{min}\>B\_{pool} \]

当前配置不可行。

如果 Planner 没有找到计划但未证明下界超预算，应返回 PlanningFailed 或
Unknown。

## 9.4 Planner 输入与输出

输入：

\[
`\mathcal `{=tex}I=(G,`\mathcal `{=tex}K,`\mathcal `{=tex}R,`\mathcal `{=tex}M,`\mathcal `{=tex}B)
\]

-   G：Semantic Execution Graph；
-   K：合法分解和组合正确性约束；
-   R：Resource Inference；
-   M：Manifest、Page Mapping、Generation、Layout Epoch；
-   B：HBM、Host、Pinned Staging 预算。

输出：

\[
`\Pi`{=tex}=(`\Theta`{=tex},`\Sigma`{=tex},`\Lambda`{=tex},`\Delta`{=tex},`\Gamma`{=tex},`\Tau`{=tex})
\]

-   Θ：Tile 和合法分解参数；
-   Σ：任务顺序、并发关系和同步依赖；
-   Λ：Page 分配、驻留、回收和迁移计划；
-   Δ：H2D、D2H、预取和写回计划；
-   Γ：GPU Buffer、Scratch、Staging 分配；
-   Τ：Candidate、Commit、Rollback 和事务屏障。

## 9.5 Plan Compiler 与 Runtime Dispatcher 分离

Plan Compiler 只生成计划，不提交 Kernel，不等待 CUDA
Event，也不把任务标记为完成。

Runtime Dispatcher 负责真实执行、监听事件、更新账本和推进任务状态。

运行中发生资源压力时，Runtime 可以请求 Planner
重新规划尚未提交的任务，但不能擅自改变正在执行任务的语义。

## 9.6 V1 调度策略

采用：

**依赖感知的确定性列表调度 + 原子资源 Admission + 有界预取。**

暂不使用学习型或预测型调度。

优先级考虑：

1.  必须满足的 Recurrence / Reduce 依赖；
2.  输入 Page 已驻留；
3.  能释放更多中间数据；
4.  能解锁更多后继任务；
5.  其他 Ready Tasks。

局部性不能违反依赖或数值顺序。

------------------------------------------------------------------------

# 10. Execution Runtime 与异步协议

## 10.1 Task Descriptor

``` text
TaskDescriptor:
    task_id
    transaction_id
    operator_id
    input_regions
    output_regions
    input_generation
    candidate_generation
    dependency_ids
    decomposition_constraints
    numerical_policy
    resource_profile
    side_effect_and_recompute_policy
```

Task Descriptor 描述逻辑任务，创建后不因物理布局改变而修改。

## 10.2 Execution Binding

``` text
ExecutionBinding:
    task_id
    resolved_page_versions
    physical_allocation_refs
    page_leases
    transfer_ticket_ids
    buffer_slot_refs
    cuda_event_refs
    runtime_status
```

同一个 Task 可以因不同物理布局和资源配置产生不同 Execution Binding。

## 10.3 Page Lease

Lease 至少区分 READ 和 WRITE：

  当前 Lease   新 READ   新 WRITE
  ------------ --------- ----------
  READ         允许      冲突
  WRITE        冲突      冲突

Published Page 不允许原地 WRITE。Candidate Page 的 WRITE 必须独占。

Lease 绑定完整 PageRef 和 AllocationGeneration，防止 ABA。

Lease 释放由真实完成事件和引用状态决定，不由 CPU 函数返回决定。

禁止 READ Lease 原地升级 WRITE；需要写入时先释放，再重新申请。

## 10.4 Transfer Ticket

``` text
TransferTicket:
    ticket_id
    attempt_id
    direction          # H2D / D2H
    source_replica
    destination_replica
    page_version
    source_lease
    destination_lease
    stream_id
    completion_event
    status
```

状态：

``` text
CREATED -> RESERVED -> SUBMITTED -> COMPLETED
                                  -> FAILED
```

提交前可以取消。提交后只能请求取消并安全排空，不能假设 CUDA DMA
可以立即撤销。

目标 Replica 只有在 Event 完成且验证成功后才能标记 Valid。

重试使用新的 Attempt ID。旧的迟到回调不得修改新 Attempt 或新
Allocation。

## 10.5 Buffer Protocol

``` text
BufferSlot:
    slot_id
    slot_generation
    state
    owner_task
    active_leases
    completion_events
```

输入 Buffer：

``` text
FREE -> RESERVED -> FILLING -> READY -> CONSUMING -> FREE
```

输出 Buffer：

``` text
FREE -> RESERVED -> PRODUCING -> PRODUCED -> WRITEBACK -> FREE
```

只有 Event、Lease 和引用全部清空后才能复用 Slot。

## 10.6 DMA 与 Kernel 协同

顺序 Tile 可以使用有界双缓冲，但双缓冲不是强制策略。

只有依赖、Buffer 容量、资源预算和带宽条件允许时，才重叠 DMA 与 Kernel。

Recurrence、Reduce 屏障、Fan-out 和完整输入要求可能限制重叠。

------------------------------------------------------------------------

# 11. Page 驻留、Replica 与回收

## 11.1 Replica 状态

Replica 状态必须绑定 LogicalPageVersion：

-   Valid：内容与 PageVersion 匹配并已验证；
-   Loading：正在接收数据；
-   Writing：正在写入；
-   Invalid：不可读取；
-   Pending：操作尚未完成。

不能仅使用 Clean / Dirty 两个标志表示完整有效性。

## 11.2 权威性

Manifest 决定逻辑版本身份。Replica 是该版本的物理副本。

系统需要知道：

-   哪些副本对应同一 PageVersion；
-   哪些副本 Valid；
-   哪些副本可作为恢复来源；
-   哪些副本只是临时目标。

Host 内存中存在一块数据，不代表它自动是有效副本；必须验证
Generation、内容和传输完成状态。

## 11.3 HBM 驻留状态

建议基础路径：

``` text
Host Valid
   |
   v
H2D Loading
   |
   v
HBM Valid Clean
   |
   v
Candidate Write
   |
   v
HBM Candidate Valid
   |
   v
D2H Writeback
   |
   v
Host Candidate Valid
```

还需要表示 Failed、Evicting、活动 Lease 和 Pending Transfer。

## 11.4 Eviction、Deletion、Allocation Reuse 分离

-   Evict HBM Replica：释放 HBM 副本，逻辑 Page 仍然存在；
-   Delete Logical Page：新版本不再引用逻辑内容，旧 Snapshot /
    Transaction 仍可能保留引用；
-   Reuse Physical
    Allocation：所有旧异步访问和引用结束后，才允许地址重新分配。

Page 可以 Evict 的基本条件：

1.  无活动 Kernel / DMA Lease；
2.  不存在未完成的异步访问；
3.  存在其他有效恢复副本，或已完成必要写回；
4.  不违反 Candidate 和 Transaction 的生命周期要求。

逻辑 Page 删除和物理 Allocation 复用还需要检查
Manifest、Snapshot、Reader、Transaction 和引用状态。

## 11.5 Host 与 Pinned Staging

V1 建议：

-   Pageable Host Memory 保存主体状态；
-   有界 Pinned Staging 承担 DMA；
-   Pinned Staging 有独立预算；
-   不将全部 Host 状态无限锁页。

SSD / mmap 可作为后续持久化后端，不应与 V1 的 Host-resident 保证混淆。

------------------------------------------------------------------------

# 12. Transaction、Commit、Rollback 与 GC

## 12.1 事务模型

V1 采用：

-   每个 MemoryObject 同一时刻最多一个写事务；
-   事务开始时固定 Base Generation；
-   旧 Generation 可以继续提供只读服务；
-   Candidate 使用独立 PageVersion；
-   多 Segment 更新由 Candidate Root Manifest 统一组织；
-   完整验证后一次性发布 Root Manifest；
-   旧版本在引用全部释放后 GC。

## 12.2 Candidate 流程

``` text
CREATED
  -> BASE_PINNED
  -> CANDIDATE_BUILDING
  -> QUIESCING
  -> VALIDATING
  -> READY_TO_PUBLISH
  -> COMMITTED
```

失败路径：

``` text
ABORTING -> DRAINING -> ABORTED
```

## 12.3 Commit Barrier

发布前检查：

-   必要 Task 全部完成；
-   Candidate 输出覆盖完整；
-   Generation 和 Layout Epoch 一致；
-   必要 Replica Valid；
-   必要 DMA 完成；
-   Candidate 写 Lease 已释放；
-   Manifest 引用有效；
-   达到事务要求的持久化等级。

原子切换：

\[ CAS(CurrentRoot,M_g,M\_{g+1}) \]

该切换是新 ObjectGeneration 对外可见的线性化点。

旧版本读者可以继续读取旧 Manifest。旧版本只有在
Snapshot、Reader、Transaction 和 Manifest 引用全部释放后才能 GC。

## 12.4 Rollback

Rollback 不能只删除 Candidate Manifest。

必须：

1.  停止启动新的 Candidate Task；
2.  对已提交 Kernel / DMA 请求安全排空；
3.  等待或确认所有异步访问进入终态；
4.  将不完整目标 Replica 标记 Invalid；
5.  保留有效 Base Generation；
6.  释放仅属于 Candidate 的资源；
7.  释放 Lease 和 Buffer；
8.  记录失败原因和恢复状态。

------------------------------------------------------------------------

# 13. Failure Model 与持久化边界

## 13.1 Host-resident

数据在进程运行期间保存在 Host 内存，可应对 HBM Eviction 和部分 GPU
任务/设备故障。

Pageable Host Memory 不保证进程崩溃后保留。

## 13.2 Process-durable

需要数据、Manifest
和提交记录写入持久化介质，并具备明确的写入顺序、Journal 和恢复扫描协议。

没有这些机制，不得宣称 Process Crash Recovery。

## 13.3 V1 故障模型

V1 至少支持：

-   Kernel 失败后 Candidate 输出失效；
-   H2D 失败时保留有效源副本；
-   D2H 失败时目标副本无效，保留有效 HBM Candidate；
-   HBM 分配失败时停止或重规划；
-   HBM 副本回收时保留有效恢复来源；
-   GPU Device Lost 后，若 Published Generation 有有效 Host-resident
    副本，可重建 HBM 副本。

如果唯一有效副本丢失，必须报告不可恢复，不能伪造成功。

Process Crash Recovery 暂不承诺，除非持久化后端和 Journal 同步实现。

------------------------------------------------------------------------

# 14. Fan-out、Consumer Tracking 与资源死锁

## 14.1 Consumer Tracking

对中间结果或 Page 建立消费者集合：

\[ Consumers(x)={T_1,T_2,`\ldots`{=tex},T_n} \]

只有所有必要消费者完成，且不存在异步 Lease，才能释放中间结果的驻留引用。

引用尽可能按 Page 或逻辑区域跟踪，不只按整个矩阵粗粒度保留。

## 14.2 Fan-out 策略

  策略        适用条件
  ----------- -----------------------------------------------------
  Retain      数据较小，消费者近期可执行
  Spill       数据较大，Host 容量允许
  Recompute   算子声明纯函数/可重算，输入仍可获取，重算成本可接受

不得对有副作用、非确定性或状态推进语义的操作擅自 Recompute。

## 14.3 原子资源 Admission

采用 all-or-none Admission：

1.  计算任务资源向量；
2.  一次性预留 HBM、Workspace、Buffer 和必要 Staging；
3.  批量申请 Page Lease；
4.  全部成功才提交任务；
5.  任一步失败，释放本次所有临时预留；
6.  不持有部分资源无限等待。

## 14.4 禁止的等待行为

-   不持有部分 Lease 等待剩余 Lease；
-   不持有部分资源无限等待其他资源；
-   不在持有 CPU 全局锁时同步等待 CUDA Event；
-   不在 DMA / Kernel 未完成时释放资源；
-   不允许旧 Event 操作已经重新分配的 Buffer Slot。

------------------------------------------------------------------------

# 15. 对外 API 与独立使用目标

以下是目标 API 示意，不代表当前代码已经实现这些函数。

``` python
from gmmr import Runtime

runtime = Runtime(
    backend="cuda",
    hbm_budget="1GiB",
    host_storage=True,
)

memory = runtime.create_matrix(
    shape=(4096, 4096),
    dtype="float32",
    layout=layout_descriptor,
)

memory.write(region, data)
result = memory.read(region)

with memory.transaction() as txn:
    txn.update(region, update_data)

memory.append(data)
memory.resize(new_shape)
snapshot = memory.snapshot()
memory.commit()
```

实际 API 需要在 Interface Freeze
阶段根据对象模型、异步语义和事务边界最终确定。

## 15.1 API 必须表达的操作

-   Runtime 创建和关闭；
-   MemoryObject 创建和销毁；
-   Read；
-   Full / Partial / Sparse Update；
-   Append；
-   Resize；
-   Snapshot；
-   Begin Transaction；
-   Commit；
-   Rollback；
-   Query Resource Usage；
-   Query Page / Replica State；
-   Flush / Synchronize；
-   Adapter 注册。

同步 API 可以作为便利封装，但底层必须保留异步执行和完成状态语义。

## 15.2 独立 Library 优先

V1 优先：

-   Python Package；
-   C++ Core；
-   CUDA Backend；
-   Python / C++ Bindings；
-   配置和安装文档；
-   最小示例；
-   单元测试和 GPU 集成测试。

未来可扩展：

-   独立 Service；
-   RPC / IPC；
-   多进程共享；
-   多 GPU；
-   持久化存储服务。

不要在 V1 因 Service 化引入跨进程 GPU 内存和 RPC 复杂度。

------------------------------------------------------------------------

# 16. 与 SGLang / MemT 的关系

## 16.1 GMMR 与 SGLang

SGLang 是大模型推理和服务框架；GMMR 是矩阵记忆管理运行时。

GMMR 不替代 SGLang 的请求调度、模型执行和 KV Cache 管理。

GMMR 可以作为独立 Library 被 SGLang 或其他框架调用。

## 16.2 GMMR 与 MemT

MemT 是验证 GMMR 的一个矩阵记忆 Adapter / Workload。

MemT 可以继续提供自身的数学计算和 Kernel；GMMR
负责通用对象管理、分页、驻留、工作集规划、迁移和事务。

MemT 不应成为 GMMR 核心代码的前提。

## 16.3 接入原则

-   GMMR Core 不硬编码 MemT 的层、头、K/V 维度；
-   MemT Adapter 声明自己的矩阵布局和合法分解；
-   MemT Kernel 保持原有计算语义；
-   MemT 的 Page 映射由通用 Contract 和 Layout 决定；
-   其他矩阵记忆不需要继承 MemT 的状态结构。

------------------------------------------------------------------------

# 17. A / B / C 通用性验收工作负载

A/B/C 是验证统一管理器的三类工作负载，不是三种专用架构。

三者必须共用：

-   同一套 MemoryObject；
-   同一套 Segment / Manifest / Page 管理；
-   同一套 Working Set Planner；
-   同一套 Runtime Dispatcher；
-   同一套 DMA / Lease / Buffer；
-   同一套 Transaction / Commit / Rollback。

## A：固定 Shape、全量更新

特征：

-   Shape 固定；
-   一次更新覆盖完整目标区域；
-   可测试 Full Overwrite；
-   可验证 Candidate 和整版本发布。

目标：证明基础矩阵能通过通用管理器完成创建、读写、分页和版本更新。

## B：增长 Shape、Append 与 Resize

特征：

-   Shape 随时间增长；
-   Append 可能命中不完整尾 Page；
-   可能需要新增 Page 和新的 Layout Epoch；
-   Resize Grow 必须初始化新增区域。

目标：证明逻辑布局变化不要求重写底层 Manager。

## C：稀疏或局部更新

特征：

-   只修改部分逻辑区域；
-   需要 Preserve 未修改数据；
-   可能触发 COW；
-   需要验证 Page 边界与逻辑更新边界不一致时的正确性。

目标：证明局部更新、Preserve、COW 和 Manifest 版本共享正确。

## 附加案例：Recurrence / Reduction

使用 MemT 或其他具有 Recurrence / Reduction 的工作负载验证：

-   合法分解；
-   数值策略；
-   依赖保持；
-   Streaming 约束；
-   不把特定算子数学结构硬编码进通用 Manager。

------------------------------------------------------------------------

# 18. 正确性与性能验收指标

## 18.1 正确性

-   输出数值误差；
-   最终矩阵状态；
-   Full / Partial / Sparse / Append / Resize 语义；
-   Generation 隔离；
-   Candidate 完整性；
-   Rollback 后 Published State；
-   DMA 失败后的 Replica 有效性；
-   Page 回收与异步引用安全；
-   多 Segment 原子发布。

## 18.2 资源

-   HBM Peak；
-   Host Memory；
-   Pinned Staging Peak；
-   Page Pool 占用；
-   Workspace；
-   Buffer 占用；
-   Allocation Fragmentation；
-   Minimum / Planned Peak Working Set；
-   Admission 失败次数。

## 18.3 数据迁移

-   H2D Bytes；
-   D2H Bytes；
-   DMA Ticket 数量；
-   传输合并率；
-   Page Load / Eviction 次数；
-   重复迁移量；
-   Staging 使用量。

## 18.4 性能

-   Read / Update Latency；
-   End-to-End Latency；
-   Kernel Time；
-   Transfer Time；
-   Synchronization Time；
-   Planner Overhead；
-   Runtime Management Overhead；
-   Throughput；
-   相比完整 HBM 驻留方案的性能差距。

## 18.5 通用性

-   A/B/C 是否使用同一 Manager；
-   新 Adapter 是否需要修改 GMMR Core；
-   新矩阵形式是否需要重新实现 Page / DMA / Transaction；
-   不同 Layout 和 Page Size 是否可以共存；
-   计算 Tile 与物理 Page 是否真正解耦。

------------------------------------------------------------------------

# 19. 代码组织与项目可读性要求

项目必须保持清晰、可维护，不能让 smoke
test、临时调试和实验探针污染核心代码。

建议目录职责：

``` text
gmmr/
  core/
  contract/
  storage/
  page/
  planner/
  runtime/
  transaction/
  backends/
    cpu/
    cuda/
  adapters/
  api/

tests/
  unit/
  integration/
  gpu/
  conformance/

benchmarks/
  workloads/
  reports/

tools/
  diagnostics/
  capacity_report/
  profiling/

examples/
  basic_matrix/
  append_matrix/
  partial_update/

docs/
  architecture/
  design/
  implementation/
  experiments/
```

具体目录可根据当前仓库调整，但职责必须清晰。

## 19.1 测试与调试文件管理

-   正式单元测试放 `tests/unit/`；
-   GPU 集成测试放 `tests/gpu/` 或 `tests/integration/`；
-   Smoke Test 作为正式测试入口维护，不能散落在仓库根目录；
-   性能实验放 `benchmarks/`；
-   可复用诊断脚本放 `tools/diagnostics/`；
-   一次性探针和临时脚本完成后删除；
-   临时快照和中间产物不进入正式源码；
-   `__pycache__`、`.pytest_cache`、构建目录和临时输出应通过
    `.gitignore` 管理；
-   不要删除用户已有的实验或未提交修改；
-   代码清理前检查 Git 状态，区分已有修改和本轮产生文件；
-   实验结果、环境、命令和 commit 信息写入报告，保证可复现。

## 19.2 代码实现原则

-   Core 不依赖 MemT；
-   Adapter 不复制 Page Manager；
-   不为 A/B/C 分别实现管理器；
-   物理 Page、逻辑 Page 和 Execution Tile 不混为一谈；
-   不允许未登记的 GPU 内存分配绕过资源账本；
-   所有异步资源使用必须可追踪；
-   每增加一个模块，必须说明解决的问题、现有机制为何不足、引入的成本和验证方法。

------------------------------------------------------------------------

# 20. 当前项目状态与事实边界

## 20.1 已确定的方向

-   目标从 MemT 专用分页扩展为通用矩阵记忆管理；
-   GMMR 应能够独立使用，优先 Library；
-   MemT 是 Adapter 和验证工作负载，不是核心架构；
-   多用户公平性属于另一位同学的任务，不在本项目范围；
-   矩阵可增长、可全量更新、可局部更新、可稀疏更新；
-   不同矩阵形式共用同一套管理器；
-   正确性优先于性能；
-   Page / Segment 需要独立设计，不能照搬 KV Cache
    的前缀追加和共享假设；
-   smoke、debug 和临时实验文件需要统一管理，保持项目可读性；
-   用户已报告 GPU 驱动问题修复、GPU 应该可用，但实际 GPU
    集成测试仍需重新验证。

## 20.2 已形成的设计基线

-   Memory Contract；
-   Semantic Execution Graph；
-   Logical Storage Model；
-   Working Set Planner；
-   Unified Execution Protocol；
-   Manifest / Generation / COW / Commit；
-   HBM Budget / Minimum Working Set；
-   Lease / Ticket / Buffer / Event；
-   Host-resident 与 Process-durable 区分；
-   A/B/C 通用性验收工作负载。

## 20.3 尚不能宣称完成的事项

-   不能宣称 GMMR 已经独立部署；
-   不能宣称所有接口已经冻结；
-   不能宣称所有 A/B/C 工作负载已经通过；
-   不能宣称任意矩阵计算都可 Streaming；
-   不能宣称 Process Crash Recovery 已实现；
-   不能宣称 HBM 有界执行已在真实 GPU 上完整验证；
-   不能宣称 GMMR 已经达到 SGLang 级别的工程成熟度。

## 20.4 代码状态提醒

此前 Agent 报告过一个 Git 基线：

-   Branch：`main`；
-   Commit：`9ce3ec6`；
-   当时工作区存在大量已有修改和未跟踪文件；
-   Agent 声明保存过修改前快照。

这些信息是历史检查记录，不应被当作当前仓库状态。下一次进入代码实现前，必须重新检查真实
Checkout、Git Status、Commit 和已有修改。

当前代码由另一个 Agent
执行时，本对话中的架构工作不应擅自覆盖或重置代码。

------------------------------------------------------------------------

# 21. 尚待冻结与验证的问题

这些是需要在接口冻结和实现中解决的明确事项，不应通过继续增加抽象来回避。

  ---------------------------------------------------------------------------------------
  问题                    必须得到的结果                          阶段
  ----------------------- --------------------------------------- -----------------------
  Object / Segment / Page 完整字段、身份和引用关系                Interface Freeze
  字段                                                            

  Manifest 结构           根 Manifest 与 Segment/Page Manifest    Interface Freeze
                          关系                                    

  Layout Epoch 变化       Shape/Stride/Layout                     Interface Freeze
                          变化时的迁移和兼容规则                  

  Page Size 策略          逻辑布局、I/O 和更新局部性的选择规则    Interface Freeze

  AccessPlan 完整性       Read/Write/Preserve/Allocation/Delete   Interface Freeze
                          的冲突和覆盖规则                        

  Decomposition Contract  合法分解的声明、验证和失败语义          Interface Freeze

  Minimum Working Set     下界推导与 Unknown 分类                 Planner

  Resource Admission      HBM/Workspace/Buffer/Staging 原子预留   Runtime

  Replica Authority       多副本有效性和恢复来源规则              Storage

  Lease 生命周期          CUDA Event、DMA、Kernel 与回收关系      Runtime

  Fan-out                 Consumer Tracking 与                    Planner/Runtime
                          Retain/Spill/Recompute                  

  Commit 与 GC            多 Segment 发布和旧版本引用回收         Transaction

  Persistence             V1 Host-resident 边界和未来 Durable     Storage
                          Backend                                 

  Adapter SDK             新矩阵接入需要实现的最小接口            API

  Packaging               Python/C++/CUDA 安装和版本兼容          Deployment
  ---------------------------------------------------------------------------------------

------------------------------------------------------------------------

# 22. 推荐实施路线

## Phase 0：主备份与接口冻结

-   以本文件作为项目主备份；
-   对照现有代码和 v2.0 架构；
-   冻结 Object / Segment / Generation / Manifest / Page / Replica；
-   冻结 Memory Contract；
-   冻结更新语义和执行协议；
-   形成接口表和状态机。

交付：Interface Specification。

## Phase 1：独立 Runtime Core

-   独立 MemoryObject；
-   Segment / Manifest；
-   Logical Page Mapping；
-   Physical Allocation；
-   Host Backend；
-   基础事务；
-   不依赖 MemT 的最小 API。

交付：可独立创建、读取、更新矩阵的 CPU/Host 基础 Runtime。

## Phase 2：GPU 与有界工作集

-   HBM Pool；
-   Resource Inference；
-   Working Set Planner；
-   Page Admission；
-   DMA Ticket；
-   Page Lease；
-   Buffer Protocol；
-   Kernel Backend；
-   HBM 有界执行。

交付：可在受控 HBM 预算下执行合法的矩阵任务。

## Phase 3：通用矩阵 Conformance

-   A：固定 Shape、全量更新；
-   B：增长 Shape、Append/Resize；
-   C：稀疏/局部更新、Preserve/COW；
-   Recurrence/Reduction 案例；
-   共用同一套 Manager；
-   不修改 Core 即可增加 Adapter。

交付：通用性和正确性测试报告。

## Phase 4：独立 Library Packaging

-   Python Package；
-   C++ Core；
-   CUDA Backend；
-   API 文档；
-   配置；
-   示例；
-   单元和 GPU 集成测试；
-   安装与运行指南。

交付：独立安装和使用的 GMMR Library。

## Phase 5：MemT / SGLang Integration

-   实现 MemT Adapter；
-   保留 MemT 数学计算和 Kernel；
-   替换或旁路原有专用状态管理路径；
-   对比输出、最终状态、资源占用、迁移量和延迟；
-   确认没有破坏原有推理语义。

交付：现有系统集成报告。

## Phase 6：论文实验与优化

在通用性和正确性通过后再做：

-   Page Size 与 Tile Size 消融；
-   工作集规划策略对比；
-   HBM 预算变化；
-   不同矩阵形态；
-   不同更新模式；
-   DMA/Kernel overlap；
-   管理开销；
-   专用实现与通用 Runtime 对比。

------------------------------------------------------------------------

# 23. 论文研究价值与贡献边界

当前可以形成的候选贡献：

1.  **Capability-based Matrix Memory Contract：**
    通过计算、访问、更新和资源能力声明，让不同矩阵记忆复用统一底层管理层。
2.  **Logical/Execution/Physical Decoupling：** 将逻辑计算区域、Kernel
    执行区域和物理分页粒度分离。
3.  **Semantics-aware Working Set Planning：**
    在合法计算依赖和数值约束下联合规划矩阵工作集与数据迁移。
4.  **Versioned Matrix Storage and Transaction：** 通过
    Manifest、PageVersion、COW 和原子发布管理持续更新的矩阵状态。
5.  **Bounded GPU Execution：** 在完整矩阵状态大于 HBM
    时，针对存在合法流式分解的计算使用有限工作集执行。

这些目前是研究主张和候选贡献，不是已被实验验证的论文创新结论。

要支撑高水平论文，需要证明：

-   现有矩阵/张量存储和 GPU 内存管理系统的具体缺口；
-   GMMR 的统一接口不是简单包装已有库；
-   A/B/C 确实共用同一管理器；
-   通用机制没有引入不可接受的管理开销；
-   HBM 峰值和迁移成本有可量化收益；
-   正确性、更新和版本机制经受故障与边界测试。

不能仅凭架构复杂度或模块数量宣称达到顶会标准。

------------------------------------------------------------------------

# 24. 每次 Agent 交接必须提供的信息

任何 Agent 开始工作前，必须先读取本文件，并提供：

1.  当前真实 Checkout 路径；
2.  Branch / Commit / Git Status；
3.  当前实现对应本文件哪些模块；
4.  哪些接口已经实现；
5.  哪些只是 Stub 或文档；
6.  已有测试及其真实结果；
7.  本轮准备修改的文件；
8.  不会覆盖哪些用户已有修改；
9.  预计新增的资源、复杂度和兼容性成本。

每次 Agent 完成后，必须报告：

-   实际修改文件；
-   新增接口和状态机；
-   测试命令与结果；
-   GPU 测试是否真实执行；
-   资源峰值和性能数据；
-   未完成项；
-   对本文件的设计变更建议。

不能只报告"已完成"或"测试通过"，必须提供可核查的证据。

------------------------------------------------------------------------

# 25. 设计决策记录

  决策                                            当前结论
  ----------------------------------------------- ---------------------------------------------------------
  项目定位                                        通用矩阵记忆管理 Runtime
  最终形态                                        独立 Library 优先，Service 后置
  通用性方法                                      Capability-based Contract，不按记忆类型分类实现 Manager
  MemT 定位                                       Adapter / 验证案例，不是 Core 依赖
  Page 与 Segment                                 分离设计，职责不同
  Logical Tile / Execution Tile / Physical Page   必须解耦
  更新机制                                        Read / Write / Preserve / Allocation / Delete
  版本管理                                        Generation + Manifest + COW + 原子发布
  计算分解                                        必须由算子声明并满足语义与数值约束
  资源管理                                        Minimum Working Set + HBM Pool + 原子 Admission
  异步执行                                        Lease + Ticket + Buffer + CUDA Event
  失败恢复                                        V1 明确 Host-resident；Durable Recovery 后置
  多用户公平性                                    不属于本项目
  工程策略                                        先冻结接口，再实现最小 Runtime，最后做优化
  正确性原则                                      正确性优先于性能

------------------------------------------------------------------------

# 26. 变更记录

## v1.0

-   汇总项目目标、研究问题和明确范围；
-   统一 Architecture v2.0 的核心设计；
-   加入独立 Library 的最终产品目标；
-   加入 A/B/C 通用性验收；
-   加入代码组织、测试和调试文件管理要求；
-   加入当前状态、未完成事项和 Agent 交接规范；
-   明确区分已确定设计、待实现功能和待验证研究主张。

------------------------------------------------------------------------

# 27. 最终项目主张

GMMR 的最终目标是：

> 建立一套独立、可复用的通用矩阵记忆管理运行时。不同矩阵记忆算法通过统一
> Contract
> 声明其逻辑布局、访问区域、更新语义、合法计算分解、数值约束和资源需求；运行时统一负责逻辑分页、物理驻留、工作集规划、GPU/Host
> 数据迁移、异步执行和版本事务。只要计算本身存在合法分解且最低工作集满足资源预算，就可以在有限
> GPU 内存下执行；否则系统明确采用物化或报告不可行，而不牺牲计算正确性。

最终交付不是一份设计文档，而是一个能够独立安装、独立创建和管理矩阵记忆、能够接入不同记忆算法，并经过正确性与资源实验验证的软件
Library。

**本文件是项目的主备份。后续所有设计、实现、实验和 Agent
交接都应以本文件为基础更新。**
