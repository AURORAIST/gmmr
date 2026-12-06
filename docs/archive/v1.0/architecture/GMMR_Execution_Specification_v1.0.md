# General Matrix Memory Runtime（GMMR）

# Execution Specification：执行协议规范 v1.0

**所属项目：** General Matrix Memory Runtime\
**上位文档：**《项目完整需求与设计备份 v1.0》\
**接口规范：**《GMMR Interface Specification v1.0》\
**数据模型：**《GMMR Core Data Model v1.0》\
**实施架构：**《GMMR MVP Architecture v1.0》\
**文档类型：** Execution Specification / Runtime Protocol\
**版本：** 1.0\
**状态：** 执行语义基线候选\
**范围：**
Read、Update、Streaming、DMA、Kernel、Buffer、Event、Commit、Rollback\
**明确排除：** 多用户公平性、租户配额、复杂预测调度

------------------------------------------------------------------------

# 0. 本文目的

前面的文档已经确定：

-   GMMR 要管理什么对象；
-   Page、Manifest、Replica 和 Allocation 如何区分；
-   Adapter 如何描述矩阵和算子；
-   Runtime 由哪些模块组成；
-   如何实现独立 Library。

本文件进一步定义实际执行过程：

1.  一个 Read 请求如何变成 Page 访问和 Kernel 执行；
2.  一个 Update 请求如何构建 Candidate；
3.  当完整矩阵超过 HBM 时，如何按合法计算单元流式执行；
4.  DMA、Kernel、Buffer、Lease 和 Event 如何协同；
5.  预取和计算如何重叠；
6.  输入、输出和工作区何时可以释放；
7.  事务何时允许 Commit；
8.  DMA、Kernel、设备和取消操作失败时如何处理。

本规范定义的是执行语义和资源生命周期，不是特定 CUDA Kernel 的实现代码。

## 0.1 核心结论

GMMR 的执行过程必须分成三个层次：

-   **逻辑访问层：** 根据 Snapshot / Transaction 确定需要读取和写入哪些
    PageVersion；
-   **执行计划层：** 根据 Adapter 的数学约束，将操作组织成合法 Execution
    Task，并计算工作集；
-   **物理执行层：** 通过有限 HBM、DMA、Buffer、Kernel 和 Event
    执行任务。

``` text
Logical Operation
       |
       v
AccessPlan / UpdatePlan
       |
       v
Legal Execution Graph
       |
       v
Working Set Plan
       |
       v
Runtime Dispatcher
       |
       +--> Page Residency
       +--> DMA Transfer
       +--> Buffer Binding
       +--> Kernel Execution
       +--> Completion Events
       |
       v
Candidate Validation
       |
       v
Atomic Commit
```

## 0.2 最重要的边界

**Page 是存储和驻留管理单位，Execution Tile 是计算单位。**

两者不要求一一对应：

-   一个 Execution Tile 可以访问多个 Page；
-   一个 Page 可以服务多个 Execution Tile；
-   一个 Page 可以跨多个 Kernel 使用；
-   一次 DMA 可以合并多个物理连续的 Page Slice；
-   一个 Kernel 不得因为 Page 边界而改变数学计算语义。

GMMR 不允许把"能分页"直接等同于"能独立分块计算"。

------------------------------------------------------------------------

# 1. 执行模型与对象

## 1.1 三种执行上下文

### Read Context

Read 固定一个 Snapshot：

``` text
ReadContext:
    snapshot_id
    manifest_id
    generation
    requested_region
    access_plan
```

Read 只能读取该 Snapshot 对应的逻辑内容。

### Update Context

Update 固定一个 Base Manifest，并创建 Candidate：

``` text
UpdateContext:
    transaction_id
    base_manifest_id
    base_generation
    candidate_generation
    update_plan
    candidate_state
```

所有写入都发生在 Candidate 私有资源中，不能修改 Published PageVersion。

### Execution Context

Execution Context 描述一次实际执行：

``` text
ExecutionContext:
    plan_id
    task_id
    snapshot_or_transaction_id
    input_page_versions
    output_page_builds
    execution_bindings
    resource_reservations
    completion_events
```

Execution Context 绑定逻辑 PageVersion 和物理
Allocation，但不改变逻辑身份。

## 1.2 执行对象关系

``` text
Snapshot / Transaction
          |
          v
     ExecutionPlan
          |
          v
      ScheduledTask
          |
          +--> Input PageVersion
          |
          +--> Output PageBuild
          |
          +--> Workspace
          |
          v
    Execution Binding
          |
          +--> Page Lease
          +--> Physical Slice
          +--> Buffer Slot
          +--> Stream
          +--> Completion Event
```

## 1.3 ExecutionPlan 与 Runtime Cursor

`ExecutionPlan` 是不可变计划，描述任务、依赖、资源估计和传输顺序。

`ExecutionCursor` 是运行时可变状态，记录：

-   当前已完成任务；
-   当前等待的依赖；
-   已提交的 DMA；
-   已提交的 Kernel；
-   活动 Lease；
-   活动 Buffer；
-   尚未完成的 Event；
-   已产生的 Candidate 输出。

不得在执行过程中通过修改 ExecutionPlan 来偷偷改变算子语义。

若资源条件变化，需要创建新的剩余任务计划或明确失败。

------------------------------------------------------------------------

# 2. 从逻辑请求到 Execution Task

## 2.1 输入

Planner 接收：

``` text
PlanRequest:
    Snapshot or Transaction
    AccessPlan or UpdatePlan
    OperatorDescriptor
    HardwareCapabilities
    ResourceBudget
```

## 2.2 处理步骤

1.  固定输入版本；
2.  解析 Read / Write / Preserve 区域；
3.  映射逻辑 Region 到 LogicalPageKey；
4.  获取对应 PageVersion；
5.  调用 Adapter 验证计算分解；
6.  构建 Semantic Execution Graph；
7.  将 Graph 分解为 Execution Task；
8.  估计每个 Task 的输入、输出、Workspace 和 Staging 需求；
9.  分析依赖与数据生命周期；
10. 生成 Working Set Plan。

## 2.3 ExecutionTask

``` text
ExecutionTask:
    task_id: TaskId
    operator_id: OperatorId
    dependency_ids: Set<TaskId>
    input_bindings: List<InputBinding>
    output_bindings: List<OutputBinding>
    workspace_requirement: ResourceRequirement
    numerical_policy: NumericalPolicy
    execution_tile: Optional<ExecutionTile>
    completion_policy: CompletionPolicy
```

## 2.4 InputBinding

``` text
InputBinding:
    logical_region: Region
    page_version_refs: List<PageVersionRef>
    access_mode: READ
    last_consumer_task: Optional<TaskId>
```

## 2.5 OutputBinding

``` text
OutputBinding:
    logical_region: Region
    target_page_build_id: PageBuildId
    construction_mode: FULL_OVERWRITE | PRESERVE_AND_UPDATE
    output_coverage: Region
```

OutputBinding 指向 Candidate PageBuild，而不是已发布 PageVersion。

------------------------------------------------------------------------

# 3. 计算合法性与分块约束

这是 GMMR 通用性最重要的限制条件。

## 3.1 存储可分页不代表计算可分块

一个矩阵可以被划分成许多 Page，但对应算子可能：

-   需要完整某个维度的归约；
-   需要多个 Tile 之间交换中间结果；
-   存在跨 Tile 的递推依赖；
-   需要全局归一化；
-   对浮点累加顺序敏感；
-   只能在完整状态驻留时执行。

因此，Planner 必须先检查计算合法性，再选择执行 Tile。

## 3.2 Decomposition Legality

Adapter 对候选分解返回：

``` text
LEGAL
ILLEGAL
UNKNOWN
```

规则：

-   LEGAL：可以生成该分解的执行计划；
-   ILLEGAL：禁止执行该分解；
-   UNKNOWN：不能假定合法，需要其他分解或拒绝计划。

Planner 不得将 UNKNOWN 自动升级为 LEGAL。

## 3.3 归约依赖

若一个输出需要多个 Tile 的部分结果：

``` text
Tile 0 ----\
Tile 1 -----+--> Reduction Task --> Output
Tile 2 -----+
Tile 3 ----/
```

必须显式建立 Reduction Task。

不得把部分归约结果当作完整输出 Page。

## 3.4 递推依赖

若 Tile i 依赖 Tile i-1：

``` text
Tile 0 -> Tile 1 -> Tile 2 -> Tile 3
```

必须保留该顺序。

可以预取下一 Tile 的独立输入，但不得在前驱结果尚未完成时执行依赖
Kernel。

## 3.5 数值策略

计划必须绑定 NumericalPolicy：

-   Exact / Bitwise；
-   Deterministic；
-   Tolerance-based；
-   Accumulation dtype；
-   Reduction order；
-   Absolute / Relative tolerance。

改变 Tile 顺序、归约树或累加精度可能改变结果。任何变化必须通过 Adapter
声明并经过数值验证。

------------------------------------------------------------------------

# 4. Working Set Plan

## 4.1 目标

Working Set Plan 决定：

-   某个 Task 同时需要哪些 Page；
-   哪些 Page 必须驻留 HBM；
-   哪些输入可以预取；
-   哪些输出需要保留；
-   哪些 Workspace 必须分配；
-   哪些资源在 Task 完成后可以释放；
-   多个 Task 是否可以安全重叠。

## 4.2 WorkingSetEntry

``` text
WorkingSetEntry:
    task_id: TaskId
    input_page_versions: Set<PageVersionId>
    output_page_builds: Set<PageBuildId>
    workspace_bytes: UInt64
    input_buffer_bytes: UInt64
    output_buffer_bytes: UInt64
    staging_bytes: UInt64
    earliest_use: SchedulePosition
    last_use: SchedulePosition
```

## 4.3 生命周期分析

Planner 应当根据任务依赖计算 Page 的最后消费者：

-   Page 在第一次使用前必须准备好；
-   Page 在最后一个消费者完成前不能释放；
-   多个消费者可以共享同一只读副本；
-   输出 Page 在生产者完成前不能作为有效输入；
-   Candidate Page 在 Commit 前必须完成封存和验证。

## 4.4 最低工作集

最低工作集不是所有矩阵 Page
的总和，而是完成一个合法执行步骤所必须同时存在的资源。

\[ W\_{`\min`{=tex}} = B\_{`\mathrm{required\ input}`{=tex}} +
B\_{`\mathrm{required\ output}`{=tex}} +
B\_{`\mathrm{workspace}`{=tex}} +
B\_{`\mathrm{mandatory\ scratch}`{=tex}} \]

如果算子需要完整矩阵参与一次不可分解的计算，那么该矩阵可能属于最低工作集。

## 4.5 峰值工作集

实际计划的峰值还取决于预取和任务重叠：

\[ W\_{`\mathrm{peak}`{=tex}} = `\max`{=tex}*t `\left`{=tex}(
B*{`\mathrm{live\ input}`{=tex}}(t) +
B\_{`\mathrm{live\ output}`{=tex}}(t) +
B\_{`\mathrm{workspace}`{=tex}}(t) +
B\_{`\mathrm{other\ managed}`{=tex}}(t) `\right`{=tex}) \]

Planner 必须同时计算：

-   顺序执行工作集；
-   可选重叠执行工作集。

不能为了提高吞吐量而生成超过 HBM 预算的预取计划。

## 4.6 资源预算

\[ B\_{`\mathrm{managed\ HBM}`{=tex}} `\leq`{=tex}
B\_{`\mathrm{HBM\ pool}`{=tex}} \]

其中：

\[ B\_{`\mathrm{managed\ HBM}`{=tex}} =
B\_{`\mathrm{resident\ pages}`{=tex}} +
B\_{`\mathrm{input/output\ buffers}`{=tex}} +
B\_{`\mathrm{workspace}`{=tex}} +
B\_{`\mathrm{runtime\ allocations}`{=tex}} \]

同一 PhysicalAllocation 只能计数一次。

Pinned Staging 单独计入 Host Pinned Budget，不计入 HBM Pool。

设备上其他未由 GMMR 管理的显存占用必须通过保守预留或运行时查询处理。

## 4.7 资源不可行

如果最低合法工作集超过可用预算：

-   不得通过超额分配伪装成功；
-   不得静默改变数学分解；
-   不得无限等待资源；
-   返回 INFEASIBLE_PROVEN 或 UNKNOWN；
-   提供所需最低资源和失败原因。

------------------------------------------------------------------------

# 5. Page Residency 与物理加载

## 5.1 逻辑查询

输入 PageVersion 后，Storage Manager 查询：

``` text
PageVersionId
      |
      v
Replica Catalog
      |
      +--> Valid HBM Replica?
      |
      +--> Valid Host Replica?
      |
      +--> Other Supported Replica?
```

Replica 查询必须验证：

-   PageVersionId；
-   Replica Validity；
-   AllocationGeneration；
-   物理范围；
-   Checksum 状态；
-   当前资源生命周期。

## 5.2 Page Replica 状态

内容状态：

``` text
UNKNOWN
  |
  v
LOADING / WRITING
  |
  +--> VALID
  |
  +--> INVALID
```

物理生命周期：

``` text
ACTIVE -> RELEASING -> RELEASED
```

内容有效性和物理生命周期是两个维度，不应合并成一个状态字段。

## 5.3 HBM Load Pipeline

``` text
Resolve PageVersion
       |
       v
Find Valid Host Replica
       |
       v
Reserve HBM Allocation
       |
       v
Create Destination Replica
       |
       v
Acquire Source / Destination Leases
       |
       v
Submit H2D
       |
       v
Record Completion Event
       |
       v
Wait / Query Event
       |
       v
Validate Version and Generation
       |
       v
Mark HBM Replica VALID
       |
       v
Release Transfer Leases
       |
       v
Page Ready for Kernel
```

在 Event 成功前，目标 Replica 不能标记 VALID。

## 5.4 已驻留 Page

如果 HBM 已存在匹配的有效 Replica：

-   不重复加载；
-   获取对应 READ Lease；
-   绑定物理 Slice；
-   直接进入执行依赖检查。

## 5.5 HBM Eviction

Eviction 只能选择：

-   没有活动 Kernel Reader 的 Page；
-   没有活动 DMA Reader / Writer 的 Page；
-   有其他有效副本可恢复的 Page；
-   不处于 Candidate 写入中的 Page；
-   不被固定 Residency 要求锁定的 Page。

Eviction 流程：

``` text
Select Eviction Candidate
        |
        v
Check Lease / Event References
        |
        v
Check Alternative Valid Replica
        |
        v
Mark RELEASING
        |
        v
Release HBM Replica
        |
        v
Release Allocation Slice
```

如果 HBM 是该 PageVersion 唯一有效副本，不能直接
Evict。必须先生成并验证另一个满足持久化要求的副本，或者拒绝此次回收。

------------------------------------------------------------------------

# 6. Transfer Engine 与 DMA Protocol

## 6.1 单个 Transfer

``` text
TransferOperation:
    ticket_id: TicketId
    attempt_id: AttemptId
    page_version_id: PageVersionId
    source_replica_id: ReplicaId
    destination_replica_id: ReplicaId
    source_allocation_ref: AllocationRef
    destination_allocation_ref: AllocationRef
    direction: H2D | D2H | H2H
    stream_id: StreamId
    completion_event_id: EventId
```

## 6.2 Transfer 状态机

``` text
CREATED
   |
   v
RESERVED
   |
   v
SUBMITTED
   |
   +--> COMPLETED
   |
   +--> FAILED
```

FAILED 后重试必须使用新的 AttemptId。

旧 Attempt 的迟到回调不得覆盖新 Attempt 状态。

## 6.3 Transfer Batch

多个物理连续或适合合并的 Slice 可以组成一个 Transfer Batch：

``` text
TransferBatch
   |
   +--> Ticket A: PageVersion A
   +--> Ticket B: PageVersion B
   +--> Ticket C: PageVersion C
```

Batch 只是提交优化：

-   每个 PageVersion 仍保留独立身份；
-   每个目标 Replica 仍独立验证；
-   Batch 完成不能替代各子 Ticket 的状态确认；
-   一个子项失败时，其他成功子项可以保留有效状态；
-   不允许因批量提交而扩大 Lease 生命周期到不必要的范围。

## 6.4 DMA 前置条件

提交 DMA 前必须：

1.  Source Replica 有效；
2.  Destination Allocation 已预留；
3.  Source / Destination AllocationGeneration 匹配；
4.  Source / Destination Lease 已取得；
5.  Buffer 生命周期合法；
6.  Transfer 参数和字节范围合法；
7.  Stream / Event 可用。

## 6.5 DMA 完成条件

只有真实完成且校验通过后，才允许：

-   目标 Replica 标记 VALID；
-   释放 DMA 专用 Buffer；
-   释放 Transfer Lease；
-   激活依赖该 Page 的 Kernel Task。

------------------------------------------------------------------------

# 7. Buffer Pool 与双缓冲

## 7.1 Buffer 的职责

Buffer 是短期执行资源，不是逻辑 Page，也不是长期副本。

V1 区分：

-   Input Buffer；
-   Output Buffer；
-   Workspace Buffer；
-   Pinned Staging Buffer。

Buffer 可以承载 Page 的一部分或一个 Execution Tile，不要求等于一个
Page。

## 7.2 BufferSlot 状态

输入 Buffer：

``` text
FREE
  |
  v
RESERVED
  |
  v
FILLING
  |
  v
READY
  |
  v
CONSUMING
  |
  v
DRAINING
  |
  v
FREE
```

输出 Buffer：

``` text
FREE
  |
  v
RESERVED
  |
  v
PRODUCING
  |
  v
PRODUCED
  |
  v
WRITEBACK
  |
  v
DRAINING
  |
  v
FREE
```

Buffer 只有在所有相关 Event 终态、Lease 释放后才能回到 FREE。

## 7.3 双缓冲基本流程

``` text
Time ---------------------------------------------------->

Buffer A: [Load Tile 0][Kernel Tile 0][Write/Release]
Buffer B:               [Load Tile 1][Kernel Tile 1][Write/Release]
```

实际重叠目标：

``` text
DMA Stream:   Load T0 ---- Load T1 ---- Load T2 ----
Compute:                 Kernel T0 --- Kernel T1 ---
Writeback:                              Store T0 ----
```

但这种重叠只有在依赖和资源都允许时才成立。

## 7.4 双缓冲不是正确性前提

如果预算只允许一个 Buffer：

``` text
Load T0 -> Kernel T0 -> Release T0
Load T1 -> Kernel T1 -> Release T1
```

仍然可以正确执行，只是 DMA 与计算重叠减少。

Planner
必须先保证单缓冲或最低合法工作集可行，再根据额外预算决定是否启用双缓冲。

## 7.5 双缓冲的必要条件

-   Tile 之间不存在阻止重叠的依赖；
-   当前 Kernel 不再使用即将复用的 Buffer；
-   下一 Tile 的输入可提前读取；
-   两个 Buffer 加 Workspace 不超过预算；
-   DMA 和 Kernel 使用正确的 Stream / Event 依赖；
-   不会对同一 Candidate 输出产生未定义并发写入。

------------------------------------------------------------------------

# 8. Kernel Execution Protocol

## 8.1 KernelBinding

``` text
KernelBinding:
    task_id: TaskId
    input_slices: List<PhysicalSlice>
    output_slices: List<PhysicalSlice>
    workspace_slice: Optional<PhysicalSlice>
    execution_tile: Optional<ExecutionTile>
    stream_id: StreamId
    dependency_event_ids: Set<EventId>
    completion_event_id: EventId
```

Kernel 不应直接通过逻辑 PageKey 查找裸 GPU 指针。Runtime
先将逻辑输入解析为受控 Execution Binding。

## 8.2 Kernel 前置条件

Kernel Launch 前：

1.  所有输入 PageVersion 已解析；
2.  输入 Replica 有效；
3.  输入 Lease 已取得；
4.  依赖 DMA Event 已完成，或已通过合法 Stream Wait 建立设备侧依赖；
5.  输出 Candidate Buffer 已预留；
6.  输出 Write Lease 已取得；
7.  Workspace 已分配；
8.  数值和 Tile 参数已经过验证。

## 8.3 Kernel 提交与完成

Kernel Launch 返回只表示提交成功，不代表计算完成。

``` text
READY
  |
  v
ADMITTED
  |
  v
SUBMITTED
  |
  v
EVENT_PENDING
  |
  +--> COMPLETED
  |
  +--> FAILED
```

只有 Event 成功后：

-   输出 Buffer 才标记 PRODUCED；
-   输出内容才可以进入下一依赖任务；
-   输入 Page 才可能释放；
-   Workspace 才可能复用。

## 8.4 多 Stream 依赖

跨 Stream 的生产者与消费者必须通过 Event 或等价的设备同步机制建立
happens-before。

不能依赖 CPU 侧提交调用的先后顺序推断不同 Stream 上的执行顺序。

## 8.5 Candidate 输出

Kernel 只能写入 Candidate 私有 Buffer / PageBuild。

不允许 Kernel 直接覆盖 Published PageVersion 的物理内容。

Candidate 中的中间状态可以在事务内部受控复用，但必须满足：

-   只有当前事务可写；
-   不被 Snapshot 读取；
-   写入依赖明确；
-   失败后整体失效；
-   Commit 前完成封存。

------------------------------------------------------------------------

# 9. Read Pipeline

## 9.1 完整流程

``` text
Application Read(region)
          |
          v
Pin Snapshot
          |
          v
Resolve RootManifest
          |
          v
Resolve SegmentVersion / PageMap
          |
          v
Map Region -> LogicalPageKeys
          |
          v
Resolve PageVersions
          |
          v
Planner Builds Read Tasks
          |
          v
Working Set Admission
          |
          v
Find / Load Valid Replicas
          |
          v
Acquire Read Leases
          |
          v
Build Kernel / Copy Bindings
          |
          v
Execute
          |
          v
Wait Completion
          |
          v
Copy / Return Result
          |
          v
Release Leases and Buffers
          |
          v
Unpin Snapshot
```

## 9.2 Read 结果大小超过 HBM

如果请求结果本身大于 HBM：

-   不要求把完整结果一次性物化到 HBM；
-   可以按合法输出 Tile 写入 Host 输出 Buffer；
-   可以提供分块迭代读取接口；
-   如果调用方要求一次性返回完整 GPU
    Tensor，则必须将其显存需求计入预算；
-   不允许把调用方外部 Tensor 的显存占用隐去。

## 9.3 Read 错误

如果某个 HBM Replica 无效但 Host Replica 有效，可以重新加载。

如果所有受支持的有效副本都丢失，返回 DATA_UNRECOVERABLE。

不能把缺失数据当作零值继续计算，除非 Contract 明确声明了相应初始化语义。

------------------------------------------------------------------------

# 10. Update Pipeline

## 10.1 完整流程

``` text
begin_transaction()
          |
          v
Pin Base Manifest
          |
          v
Build UpdatePlan
          |
          v
Validate Write / Preserve Coverage
          |
          v
Create Candidate PageBuilds
          |
          v
Plan Execution Tasks
          |
          v
Reserve Working Set
          |
          v
Load Required Base Pages
          |
          v
Execute Candidate Updates
          |
          v
Seal Candidate PageVersions
          |
          v
Build Candidate PageMap / SegmentVersion
          |
          v
Build Candidate RootManifest
          |
          v
Validate Candidate
          |
          v
Commit
```

## 10.2 Full Overwrite

Full Overwrite 的目标 Page 所有有效区域都由新数据构造：

-   不需要读取旧 Page；
-   分配 Candidate 输出资源；
-   执行写入；
-   完成 Event；
-   验证完整覆盖；
-   Seal 为新 PageVersion。

## 10.3 Partial Update

Partial Update 必须保留未修改区域：

``` text
Base PageVersion
       |
       v
Load / Copy to Candidate
       |
       +--> Preserve Region
       |
       +--> Apply Updated Region
       |
       v
Validate Full Coverage
       |
       v
Seal New PageVersion
```

可以采用：

-   旧 Page 读入 Candidate Buffer 后局部修改；
-   由合法 Kernel 直接构造完整 Candidate；
-   对不连续区域使用多个输入 Slice 合并。

不能只写入局部区域，却把未初始化区域标记为有效。

## 10.4 Append

Append 分为两类：

**追加位置落在新 Page：**

-   保留所有旧 PageVersion；
-   创建新增 Page；
-   更新 PageMap；
-   更新 Shape。

**追加位置落在已有尾 Page：**

-   读取旧尾 Page；
-   构造新尾 PageVersion；
-   保留旧有效区域；
-   写入新增区域；
-   必要时创建后续 Page。

只有坐标映射变化时才递增 LayoutEpoch。

## 10.5 Candidate Seal

Candidate Page 只有在：

-   所有 Writer Task 完成；
-   Write Lease 释放；
-   有效区域覆盖完整；
-   数值验证通过（如要求）；
-   至少一个符合事务持久化等级的副本有效；

之后才能 Seal。

Seal 后逻辑内容不可变。

------------------------------------------------------------------------

# 11. Commit Pipeline

## 11.1 Commit 前检查

Commit 必须确认：

1.  所有 Candidate Task 已完成；
2.  所有输出 PageBuild 已 Seal；
3.  没有 Candidate WRITE Lease；
4.  所有必要 DMA / Kernel Event 进入成功终态；
5.  所有 PageVersion 引用有效；
6.  Candidate PageMap 和 SegmentVersion 完整；
7.  Candidate RootManifest 校验通过；
8.  PersistenceRequirement 已满足；
9.  Base Root 仍然是当前 Published Root。

## 11.2 Commit 状态机

``` text
CANDIDATE_BUILDING
       |
       v
QUIESCING
       |
       v
VALIDATING
       |
       v
READY_TO_PUBLISH
       |
       v
CAS(BaseRoot, CandidateRoot)
       |
       +--> COMMITTED
       |
       +--> TRANSACTION_CONFLICT
```

## 11.3 原子发布

唯一对外可见的版本切换：

\[ CAS(PublishedRoot, BaseRoot, CandidateRoot) \]

成功后，新 Snapshot 可以看到 Candidate Generation。

旧 Snapshot 仍然看到旧 Manifest。

## 11.4 Commit 与物理回收分离

Commit 成功不代表旧 Page 立即释放。

旧版本是否可回收由 Snapshot、Manifest、Transaction 和物理活动引用决定。

Commit 不能同步等待所有旧版本 GC 完成。

------------------------------------------------------------------------

# 12. Rollback 与失败恢复

## 12.1 通用失败流程

``` text
Failure Detected
       |
       v
Stop New Task Submission
       |
       v
Mark Transaction ABORTING
       |
       v
Cancel Not-yet-submitted Tasks
       |
       v
Drain Submitted DMA / Kernels
       |
       v
Wait All Relevant Events
       |
       v
Invalidate Incomplete Candidate Outputs
       |
       v
Release Candidate Leases / Buffers
       |
       v
Discard Candidate Root References
       |
       v
Keep Base Root Published
       |
       v
ABORTED
```

## 12.2 DMA 失败

-   源 Replica 保持原状态；
-   目标 Replica 标记 INVALID；
-   未完成的目标数据不得作为输入；
-   如果源仍有效，可以使用新 AttemptId 重试；
-   重试前检查 AllocationGeneration；
-   失败目标 Allocation 在所有 DMA 引用终止后释放。

## 12.3 Kernel 失败

-   当前 Task 标记 FAILED；
-   该 Task 的输出 Candidate Buffer / PageBuild 标记无效；
-   依赖该输出的 Task 不得执行；
-   事务进入 Rollback；
-   Base Published 数据不受影响。

## 12.4 GPU Device Lost

-   受影响的 HBM Replica 标记不可用；
-   不得继续使用失效设备上的地址；
-   如果 Host 有有效副本，可在设备恢复或新设备上重新建立 Replica；
-   如果 Candidate 中间状态没有有效副本，当前事务可能无法恢复，必须
    Rollback；
-   是否能恢复取决于实际存在的有效副本，不能作无条件承诺。

## 12.5 Process Crash

V1 的 Host-resident 保证只覆盖进程运行期间的 HBM Eviction / Reload。

没有 Journal、持久化数据和 Commit Record 协议时，不得声称支持 Process
Crash Recovery。

## 12.6 Cancel

取消语义分为：

-   尚未提交的 Task：可以直接取消；
-   已提交但尚未执行的任务：按 Backend 能力安全取消；
-   已提交 DMA / Kernel：请求排空，不能立即释放资源；
-   Transaction Cancel：停止新提交，等待已提交操作终止，再 Rollback。

API 返回 Cancel Requested 不代表资源已经释放。

------------------------------------------------------------------------

# 13. Lease 与资源释放时序

## 13.1 Input Page

``` text
Acquire Read Lease
       |
       v
DMA / Residency Ready
       |
       v
Kernel Submitted
       |
       v
Kernel Event Complete
       |
       v
Last Consumer Complete
       |
       v
Release Read Lease
       |
       v
Eligible for Eviction
```

## 13.2 Output Page

``` text
Reserve Candidate Output
       |
       v
Acquire Write Lease
       |
       v
Kernel Writes
       |
       v
Kernel Event Complete
       |
       v
Optional D2H / Validation
       |
       v
Release Write Lease
       |
       v
Seal PageVersion
```

## 13.3 Buffer

Buffer 释放必须满足：

-   所有引用该 Buffer 的 DMA 已完成；
-   所有引用该 Buffer 的 Kernel 已完成；
-   相关 Lease 已释放；
-   不再有异步回调可能写入状态。

## 13.4 Allocation

Allocation 释放必须满足：

-   不再被任何 PhysicalSlice 使用；
-   不再被 Replica 引用；
-   不存在活动 Lease；
-   不存在活动 Ticket；
-   不存在未完成 Event；
-   Backend 确认释放安全。

物理释放和逻辑 GC 必须分开。

------------------------------------------------------------------------

# 14. Prefetch 与执行重叠

## 14.1 V1 预取原则

V1 采用确定性、依赖感知的预取：

-   只预取已知后续 Task 的输入；
-   不预取超过预算的 Page；
-   不预取尚未满足版本依赖的 Candidate 输出；
-   不为了预取而驱逐当前 Task 仍在使用的 Page；
-   资源不足时退化为顺序执行。

## 14.2 可重叠的操作

在满足依赖和资源约束时，可以重叠：

-   下一 Tile 的 H2D 与当前 Tile Kernel；
-   当前 Tile D2H 与下一 Tile Kernel；
-   不同独立 Page 的传输；
-   无依赖的独立 Task。

## 14.3 不可重叠或必须同步的操作

-   同一 Candidate Page 的冲突写入；
-   依赖前一 Tile 输出的递推 Kernel；
-   未完成 DMA 的输入消费；
-   未完成 Kernel 的输出消费；
-   尚未完成写入的 Page Seal；
-   Commit 与 Candidate 写入并发。

## 14.4 预取窗口

预取窗口由预算决定，不固定为 2。

Planner 可以选择：

-   0：完全顺序执行；
-   1：一个前瞻 Tile；
-   N：多个前瞻 Tile。

选择 N 必须重新计算峰值工作集。

------------------------------------------------------------------------

# 15. 多 Page Kernel Binding

## 15.1 Page 与 Kernel 参数

一个 Execution Tile 可能覆盖：

-   一个 Page 的一部分；
-   多个连续 Page；
-   多个不连续 Page；
-   一个 Page 的多个区域。

因此 Runtime 必须提供逻辑 Region 到 Physical Slice 的绑定表。

## 15.2 ExecutionBinding

``` text
ExecutionBinding:
    execution_tile: ExecutionTile
    input_region_bindings: List<RegionToSlice>
    output_region_bindings: List<RegionToSlice>
    workspace: Optional<PhysicalSlice>
    numerical_policy: NumericalPolicy
```

## 15.3 Gather / Scatter

若 Kernel 不能直接处理不连续 Slice，可以通过 Buffer 完成：

``` text
Multiple Page Slices
        |
        v
   Gather Buffer
        |
        v
      Kernel
        |
        v
   Scatter Buffer
        |
        v
Candidate Page Builds
```

Gather / Scatter 的额外内存和传输必须计入 Working Set。

不能把这些成本排除在 HBM 峰值之外。

------------------------------------------------------------------------

# 16. Read / Update 的完整状态机

## 16.1 Task 状态

``` text
PLANNED
   |
   v
ADMITTED
   |
   v
WAITING_INPUT
   |
   v
READY
   |
   v
SUBMITTED
   |
   v
EVENT_PENDING
   |
   +--> COMPLETED
   |
   +--> FAILED
   |
   +--> CANCELLING -> CANCELLED
```

## 16.2 Transaction 状态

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
QUIESCING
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
ABORTING -> DRAINING -> ABORTED
```

## 16.3 Runtime 状态

``` text
INITIALIZING
      |
      v
READY
      |
      v
DRAINING
      |
      v
CLOSED
```

Runtime 进入 DRAINING 后：

-   不接受新任务；
-   允许已提交任务完成或安全取消；
-   等待 Event；
-   释放资源；
-   再关闭 Backend。

------------------------------------------------------------------------

# 17. V1 的最小执行模式

为了避免一次实现太多复杂度，V1 按以下顺序增加执行能力。

## Mode 0：Materialized CPU

-   完整数据在 Host；
-   CPU 直接执行；
-   验证逻辑 Page、Snapshot、Transaction；
-   不涉及 GPU 异步资源。

## Mode 1：Materialized GPU

-   输入和必要状态整体驻留 HBM；
-   使用 GPU Kernel；
-   验证 CUDA Backend、Event 和 Lease；
-   不声称支持超过 HBM 的完整矩阵。

## Mode 2：Sequential Streaming

-   只驻留一个合法 Execution Working Set；
-   每个 Tile 顺序加载、执行、写回；
-   先证明有限 HBM 下的正确性；
-   不要求 DMA 与 Kernel 重叠。

## Mode 3：Overlapped Streaming

-   增加双缓冲；
-   增加确定性预取；
-   增加 DMA / Kernel 重叠；
-   验证额外资源不会超过预算；
-   比较顺序执行与重叠执行的端到端收益。

**Mode 2 是证明有限 HBM 执行能力的关键；Mode 3
是性能优化，不应成为正确性前提。**

------------------------------------------------------------------------

# 18. 正确性验收

## 18.1 Read

-   [ ] Read 固定 Snapshot；
-   [ ] 多 Page Read 结果正确；
-   [ ] HBM 命中和 Host Reload 结果一致；
-   [ ] Page Eviction 后仍能从有效 Host Replica 恢复；
-   [ ] 读取过程中不能看到新 Generation。

## 18.2 Update

-   [ ] Full Overwrite 不依赖旧 Page；
-   [ ] Partial Update 正确 Preserve；
-   [ ] Sparse Update 只影响指定逻辑区域；
-   [ ] Append 新 Page 正确；
-   [ ] Append 尾 Page 正确；
-   [ ] Resize Grow 初始化正确；
-   [ ] Resize Shrink 不暴露越界数据。

## 18.3 Streaming

-   [ ] 完整状态大于 HBM Pool 时可执行合法分块操作；
-   [ ] 最低工作集可行时不会因为尝试全量加载而失败；
-   [ ] Tile 之间的数据依赖正确；
-   [ ] Reduction 结果正确；
-   [ ] Recurrence 顺序正确；
-   [ ] 不同合法 Tile 大小符合 NumericalPolicy；
-   [ ] 单 Buffer 顺序模式正确；
-   [ ] 双 Buffer 模式与顺序模式结果一致。

## 18.4 异步生命周期

-   [ ] DMA Event 未完成不能释放源 / 目标资源；
-   [ ] Kernel Event 未完成不能释放输入 / 输出；
-   [ ] Buffer 不会被提前复用；
-   [ ] 旧 Event 不会操作新 Allocation；
-   [ ] 跨 Stream 依赖正确；
-   [ ] 取消操作先排空再释放。

## 18.5 Commit / Rollback

-   [ ] 所有 Task 完成后才能 Commit；
-   [ ] Candidate Seal 前不能发布；
-   [ ] Commit 原子切换 Root；
-   [ ] Rollback 不影响 Base；
-   [ ] DMA 失败后不误标目标 Replica 有效；
-   [ ] Kernel 失败后不发布部分结果；
-   [ ] 旧 Snapshot 仍能读取旧版本。

------------------------------------------------------------------------

# 19. 性能与资源验收

每次执行至少记录：

  指标                   说明
  ---------------------- ------------------------
  Logical Matrix Bytes   逻辑矩阵总大小
  Logical Page Count     逻辑 Page 数量
  Resident HBM Bytes     当前驻留 Page
  Peak Managed HBM       GMMR 管理的 HBM 峰值
  External HBM           未纳入 GMMR 管理的显存
  Workspace Peak         Kernel 工作区峰值
  Buffer Peak            输入输出 Buffer 峰值
  Pinned Staging Peak    锁页传输缓冲区峰值
  H2D Bytes              Host 到 GPU 字节数
  D2H Bytes              GPU 到 Host 字节数
  DMA Batch Count        DMA 提交批次数
  Kernel Count           Kernel 提交数量
  Transfer Wait Time     等待传输时间
  Kernel Time            计算时间
  Planning Overhead      计划生成开销
  Runtime Overhead       管理器执行开销
  End-to-End Latency     端到端延迟

## 19.1 必须比较的模式

-   Materialized GPU；
-   Sequential Streaming；
-   Overlapped Streaming。

比较：

-   正确性；
-   HBM 峰值；
-   传输字节数；
-   DMA 次数；
-   Kernel 次数；
-   端到端时间；
-   管理开销。

不能只展示 HBM 峰值下降，而忽略传输和额外计算成本。

## 19.2 关键验收

当完整矩阵状态超过 HBM Pool，且存在合法分解、最低工作集可容纳时：

\[ PeakManagedHBM `\leq `{=tex}B\_{`\mathrm{HBM\ pool}`{=tex}} \]

并且最终结果满足 Adapter 的 NumericalPolicy。

这是 GMMR GPU Runtime 最重要的系统级验收。

------------------------------------------------------------------------

# 20. 与 MemT 的执行关系

MemT 作为真实工作负载，必须明确哪些计算能够分块，哪些数据必须保留完整。

MemT Adapter 至少提供：

-   状态矩阵的 Logical Shape / Layout；
-   Query 的输入区域；
-   Commit 的读取和写入区域；
-   K / V 轴的计算约束；
-   跨 Tile 归约要求；
-   递推依赖；
-   输出向量的完整性要求；
-   NumericalPolicy；
-   Workspace 估计。

例如，如果某个状态更新对完整 K 维有归约依赖，那么不能直接把 K 切成独立
Page 后分别更新。必须由合法 Kernel 或显式归约任务处理该依赖。

如果输出归一化需要完整 head 的 V
维统计量，则可以先按合法方式构造分块中间结果，再汇齐必要统计量和输出，不能对每个
V Block 独立执行完整归一化并假定等价。

MemT 专用 Kernel 可以存在，但 Page Manager、Replica Catalog、Transfer
Engine 和 Transaction Manager 必须保持通用。

------------------------------------------------------------------------

# 21. 实施顺序与退出条件

## Step 1：CPU Read / Update Pipeline

实现：

-   Snapshot；
-   PageMap 查询；
-   Read；
-   Full / Partial Update；
-   Candidate；
-   Commit / Rollback。

退出条件：A/B/C 的逻辑结果和版本行为正确。

## Step 2：GPU Materialized Pipeline

实现：

-   HBM Pool；
-   CUDA Binding；
-   Lease；
-   Event；
-   Kernel Backend。

退出条件：完整驻留 GPU 时，异步生命周期正确。

## Step 3：Sequential Streaming

实现：

-   Execution Tile；
-   Working Set Plan；
-   H2D / D2H；
-   单 Buffer；
-   顺序 Kernel；
-   Candidate PageBuild。

退出条件：超过 HBM Pool 的矩阵，在合法最低工作集可行时正确执行。

## Step 4：Overlapped Streaming

实现：

-   多 Buffer；
-   Prefetch Window；
-   Transfer Batch；
-   多 Stream；
-   Event Dependencies。

退出条件：结果与顺序模式一致，HBM 和 Staging
均不超预算，并有可测量的端到端收益或明确的适用边界。

## Step 5：MemT Adapter

实现：

-   MemT Contract；
-   合法分解；
-   Query / Commit；
-   数值对比；
-   真实工作集数据。

退出条件：不修改 GMMR 通用 Core 即可接入。

------------------------------------------------------------------------

# 22. 本规范的最终执行原则

GMMR 的执行协议归纳为：

``` text
Pin Logical Version
        |
        v
Resolve Logical Pages
        |
        v
Validate Computation
        |
        v
Plan Legal Execution Tiles
        |
        v
Estimate Working Set
        |
        v
Reserve Resources
        |
        v
Load Inputs
        |
        v
Execute Kernel
        |
        v
Complete Events
        |
        v
Seal Outputs
        |
        v
Validate Candidate
        |
        v
Atomic Commit
        |
        v
Deferred GC
```

必须始终遵守：

1.  先验证数学合法性，再分块执行；
2.  先预留资源，再提交异步任务；
3.  先确认 DMA 完成，再消费输入；
4.  先确认 Kernel 完成，再复用 Buffer；
5.  先 Seal Candidate，再 Commit；
6.  先排空异步访问，再释放 Allocation；
7.  HBM Eviction 不改变逻辑 PageVersion；
8.  失败事务不改变 Published Root；
9.  顺序 Streaming 是正确性基线；
10. 重叠 Streaming 只能在正确性和资源预算不变的前提下优化性能。

**最终目标：** 让不同矩阵记忆在同一套 GMMR Core 上，通过各自的 Contract
描述计算语义，由统一 Runtime
完成逻辑分页、物理驻留、有限工作集执行、版本发布和资源回收。

**当前状态：** Execution Specification v1.0
已形成执行语义基线候选。它定义了执行协议，但不代表
DMA、Kernel、Streaming 或 Commit
路径已经实现。下一阶段应进入最小执行原型和状态机验证，不再扩展顶层架构。
