# General Matrix Memory Runtime（GMMR）

# 统一接口规范与冻结基线（Interface Specification v1.0）

**文档类型：** Interface Freeze / 软件接口规范\
**所属项目：** General Matrix Memory Runtime\
**上位主文档：**《项目完整需求与设计备份 v1.0》\
**架构基线：** General Matrix Memory Runtime Architecture v2.0\
**规范版本：** 1.0\
**状态：** 语义接口冻结候选（Semantic Freeze Candidate）\
**目标交付：** 可独立使用的 Python/C++ Library；Service 模式后置\
**范围：** 通用矩阵记忆管理、分页、工作集规划、异步执行、事务和版本管理\
**明确排除：** 多用户公平性、租户配额和多租户公平调度

------------------------------------------------------------------------

# 0. 本规范解决什么问题

项目主备份已经定义了 GMMR
的目标、总体架构、正确性原则和实施路线。本规范进一步把架构转化为可实现的软件接口：

-   对象有哪些；
-   每个对象的身份是什么；
-   对象之间如何引用；
-   Adapter 必须提供什么；
-   Runtime 对外提供什么；
-   Planner 输入和输出什么；
-   Page、Replica、Allocation 如何区分；
-   DMA、Kernel、Lease、Buffer 如何协作；
-   事务如何提交和回滚；
-   错误如何表达；
-   哪些语义必须稳定，哪些实现细节可以继续调整。

本规范不声称这些接口已经存在于当前代码中。它是后续实现和代码审查的规范基线。

## 0.1 术语与规范用词

-   **MUST / 必须：** 实现必须满足，否则不符合本规范。
-   **MUST NOT / 禁止：** 实现不得违反。
-   **SHOULD / 应当：** 默认应遵守；偏离时必须说明原因。
-   **MAY / 可以：** 可选能力。
-   **V1：** 第一版独立 Library 的目标范围。
-   **SPI：** Service Provider Interface，供 Adapter 或 Backend
    实现的扩展接口。
-   **API：** Application Programming Interface，供应用调用的公共接口。

## 0.2 冻结范围

本轮冻结的是**语义接口和生命周期协议**，包括：

1.  核心对象身份；
2.  版本与 Manifest 引用关系；
3.  Contract 和 Operator 描述；
4.  AccessPlan / UpdatePlan；
5.  Planner 输入输出；
6.  Lease / Ticket / Buffer / Event 生命周期；
7.  Transaction 和 Commit 语义；
8.  错误类别和能力边界。

以下内容暂不冻结为 ABI：

-   Python 方法的最终命名和参数顺序；
-   C++ 类的内存布局；
-   二进制序列化格式；
-   CUDA Stream 数量和具体调度启发式；
-   Page Size 的全局默认值；
-   未来 SSD / Service 后端的协议。

这些内容可以在实现阶段调整，但不能破坏本规范冻结的语义。

------------------------------------------------------------------------

# 1. 系统边界与模块依赖

## 1.1 模块分层

``` text
Application / Memory Algorithm
             |
             v
       Public API Layer
             |
             v
    Memory Contract / Adapter SPI
             |
             v
      Semantic Execution Graph
             |
             v
        Plan Compiler
             |
             v
      Immutable Execution Plan
             |
             v
      Runtime Dispatcher
       /      |       \
      v       v        v
 Page Manager DMA Engine Kernel Backend
      |       |        |
      +-------+--------+
              |
        Completion Events
              |
              v
       Transaction Manager
              |
              v
       Logical Storage Model
              |
              v
       HBM / Host / Durable Backend
```

## 1.2 模块职责

  ----------------------------------------------------------------------------------
  模块                    负责                              不负责
  ----------------------- --------------------------------- ------------------------
  Public API              创建对象、读写、事务、查询        决定具体 GPU 调度

  Adapter SPI             描述矩阵和算子语义                自己实现 Page Manager

  Semantic Layer          校验依赖、分解和组合约束          负责物理内存分配

  Logical Storage         Object、Manifest、PageVersion     记录易变的 GPU
                          身份                              地址作为逻辑身份

  Plan Compiler           生成合法且资源可行的计划          提交 Kernel
                                                            或提前标记任务完成

  Runtime Dispatcher      异步推进计划和资源生命周期        擅自改变计算语义

  Page Manager            Page                              决定矩阵算法
                          映射、驻留、Lease、Allocation     

  DMA Engine              传输和 Ticket 生命周期            决定逻辑版本

  Kernel Backend          按绑定执行算子                    绕过 Contract 修改状态

  Transaction Manager     Candidate、Commit、Rollback、GC   把未完成任务当作已完成
  ----------------------------------------------------------------------------------

## 1.3 依赖方向

-   Core 不得依赖 MemT 或某个特定记忆算法。
-   Adapter 可以依赖 GMMR 定义的公共类型。
-   Backend 实现 GMMR 定义的 SPI。
-   Runtime 可以调用 Page Manager、DMA Engine 和 Kernel Backend。
-   Page Manager 不得调用上层记忆算法。
-   Transaction Manager 以逻辑版本和完成状态为依据，不直接假设某个 GPU
    地址永久有效。

------------------------------------------------------------------------

# 2. 核心身份类型

所有身份类型必须显式区分，不允许使用裸整数或 GPU 指针相互替代。

## 2.1 基础 ID

  类型                     语义                       生命周期
  ------------------------ -------------------------- ----------------------
  `RuntimeId`              一次 Runtime 实例          Runtime 生命周期
  `MemoryObjectId`         稳定矩阵对象身份           对象销毁前
  `SegmentId`              稳定逻辑分区身份           分区生命周期
  `ObjectGeneration`       对象已发布内容版本序号     单对象单调递增
  `SegmentVersionId`       不可变 Segment 版本身份    被引用期间
  `LayoutEpoch`            Segment 坐标映射版本       对应布局版本
  `ManifestId`             不可变 Manifest 身份       被引用期间
  `PageVersionId`          不可变逻辑 Page 内容版本   被引用期间
  `AllocationId`           一次物理分配身份           分配生命周期
  `AllocationGeneration`   分配槽位复用代数           每次复用递增
  `ReplicaId`              某逻辑版本的物理副本身份   副本生命周期
  `TransactionId`          一次写事务                 事务生命周期
  `SnapshotId`             固定读取版本的句柄         Snapshot 生命周期
  `TaskId`                 执行图任务身份             Plan 生命周期
  `LeaseId`                Page 访问租约身份          Lease 生命周期
  `TicketId`               一次传输身份               Transfer 生命周期
  `AttemptId`              某 Ticket 的一次执行尝试   Attempt 生命周期
  `BufferSlotId`           Runtime Buffer 槽位身份    Buffer Pool 生命周期
  `EventId`                异步完成事件身份           Event 生命周期

ID 在逻辑上应当不可混淆。实现可以使用 UUID、64/128
位整数或带类型的结构，但不得仅依赖"数值恰好不同"。

## 2.2 三种版本必须分开

### Content Generation

`ObjectGeneration` 表示 MemoryObject 对外发布的完整内容版本。

-   每次成功 Commit 单调递增；
-   Rollback 不增加已发布 Generation；
-   事务开始时固定 Base Generation；
-   事务提交时生成新的 Published Generation。

### Layout Epoch

`LayoutEpoch` 表示一个 Segment 的逻辑坐标到 Logical Page 映射版本。

-   仅当该 Segment 的 Shape、Stride、坐标映射或 Page Mapping
    发生变化时递增；
-   单纯修改矩阵数值不要求改变 Layout Epoch；
-   不变的 Segment 可以在新 ObjectGeneration 中继续引用旧
    SegmentVersion。

LayoutEpoch 的作用域是 Segment，而不是整个进程，也不应因为一个 Segment
扩展就强制改变所有无关 Segment 的 PageKey。

### Allocation Generation

`AllocationGeneration` 表示物理分配槽位的复用代数。

-   每次 Allocation 被释放并重新用于其他内容时递增；
-   防止旧 Lease、旧 Event 或迟到回调访问新分配；
-   不代表矩阵内容变化。

------------------------------------------------------------------------

# 3. Logical Storage Model 接口

## 3.1 MemoryObject

`MemoryObject` 是应用可见的稳定矩阵记忆对象。

``` text
MemoryObject:
    object_id: MemoryObjectId
    contract_id: ContractId
    schema_version: SchemaVersion
    current_generation: ObjectGeneration
    current_root_manifest: ManifestId
    object_metadata: Metadata
    lifecycle_state: ObjectLifecycleState
```

生命周期：

``` text
CREATING -> ACTIVE -> CLOSING -> CLOSED
                    -> DELETING -> DELETED
```

约束：

-   ObjectId 在对象生命周期内稳定；
-   对象的已发布数据由 Root Manifest 定义；
-   物理地址不属于 MemoryObject 的身份；
-   对象销毁前必须处理 Snapshot、Transaction 和异步任务引用。

## 3.2 Segment

Segment 是对象内部的逻辑分区。

``` text
Segment:
    segment_id: SegmentId
    object_id: MemoryObjectId
    logical_region: Region
    segment_metadata: Metadata
```

Segment 是逻辑组织单元，不是物理连续内存，不要求对应单个 Kernel 或单次
DMA。

Segment 的创建、拆分、合并由新 Manifest 表达。旧 SegmentVersion
只要仍被旧 Snapshot 引用，就不能被物理回收。

## 3.3 SegmentVersion

``` text
SegmentVersion:
    segment_version_id: SegmentVersionId
    segment_id: SegmentId
    layout_epoch: LayoutEpoch
    logical_shape: Shape
    dtype: DType
    layout_descriptor: LayoutDescriptor
    page_map: Map<PageCoord, PageVersionRef>
    metadata: Metadata
```

SegmentVersion 不可变。

数值更新可以创建新的 PageVersion，但不必创建新的 LayoutEpoch。Shape
或坐标映射改变时，创建新的 SegmentVersion 和相应 LayoutEpoch。

## 3.4 LogicalPageKey

``` text
LogicalPageKey:
    segment_id: SegmentId
    layout_epoch: LayoutEpoch
    page_coord: PageCoord
```

PageCoord 是逻辑坐标，不是 GPU 指针、Host 地址或分配槽位。

PageKey 只能在对应 LayoutEpoch 的坐标体系下解释。

## 3.5 LogicalPageVersion

``` text
LogicalPageVersion:
    page_version_id: PageVersionId
    page_key: LogicalPageKey
    created_in_generation: ObjectGeneration
    logical_extent: Region
    dtype: DType
    payload_bytes: UInt64
    checksum: Optional<Checksum>
    content_metadata: Metadata
```

PageVersion 表示不可变的逻辑内容版本。

-   同一个 PageKey 可以在不同 Generation 对应不同 PageVersion；
-   未修改 Page 可以在新 Manifest 中复用旧 PageVersion；
-   PageVersion 不包含固定 GPU 地址；
-   PageVersion 不要求与一个物理 Allocation 一一对应。

## 3.6 Root Manifest

``` text
RootManifest:
    manifest_id: ManifestId
    object_id: MemoryObjectId
    generation: ObjectGeneration
    parent_manifest: Optional<ManifestId>
    object_shape: Shape
    segment_refs: Map<SegmentId, SegmentVersionRef>
    metadata: Metadata
```

Root Manifest 不可变。

Root Manifest 定义某个 ObjectGeneration 的逻辑内容。它引用
SegmentVersion，而 SegmentVersion 引用 LogicalPageVersion。

**Manifest 不保存易变的 HBM 地址和 DMA 状态。**

物理驻留信息由 Replica Catalog 独立管理。这样，Page 迁移、Eviction
和物理分配复用不会改变 Manifest 的逻辑身份。

## 3.7 Replica Catalog

``` text
ReplicaRecord:
    replica_id: ReplicaId
    page_version_id: PageVersionId
    location: ReplicaLocation
    physical_slices: List<PhysicalSlice>
    validity: ReplicaValidity
    checksum_verified: Boolean
    last_completed_ticket: Optional<TicketId>
```

Replica Catalog 将逻辑 PageVersion 映射到一个或多个物理副本。

一个 PageVersion 可以有：

-   一个 Host 副本；
-   一个 HBM 副本；
-   多个不同设备上的副本（未来扩展）。

同一 PageVersion 的多个 Valid Replica
必须表示相同逻辑内容，并通过版本和校验检查。

## 3.8 PhysicalAllocation 与 PhysicalSlice

``` text
PhysicalAllocation:
    allocation_id: AllocationId
    allocation_generation: AllocationGeneration
    pool_id: PoolId
    memory_tier: MemoryTier
    device_id: Optional<DeviceId>
    base_handle: BackendOpaqueHandle
    capacity_bytes: UInt64
    alignment_bytes: UInt64
    allocation_state: AllocationState

PhysicalSlice:
    allocation_ref: AllocationRef
    offset_bytes: UInt64
    length_bytes: UInt64
```

规则：

-   PhysicalAllocation 是实际物理分配；
-   PhysicalSlice 是 Allocation 内的一段范围；
-   一个 Replica 可以由一个或多个 PhysicalSlice 表示；
-   一个 Allocation 可以承载多个 Page；
-   Allocation 的释放和复用必须等待所有 Lease、Ticket、Kernel Event
    和其他引用结束；
-   `base_handle` 只能由对应 Backend 解释，不能暴露为逻辑 Page 身份。

------------------------------------------------------------------------

# 4. Layout 与 Page Mapping 接口

## 4.1 LayoutDescriptor

``` text
LayoutDescriptor:
    logical_shape: Shape
    dtype: DType
    strides: Strides
    storage_order: StorageOrder
    coordinate_system: CoordinateSystem
    page_mapping_policy: PageMappingPolicy
    alignment_constraints: AlignmentConstraints
    layout_metadata: Metadata
```

LayoutDescriptor 描述逻辑坐标如何映射到逻辑 Page。

它不负责决定某个 Page 当前位于 HBM 还是 Host。

## 4.2 PageMappingPolicy

必须支持：

-   将逻辑 Region 映射到一个或多个 LogicalPageKey；
-   从 PageKey 计算有效边界区域；
-   处理尾部不完整 Page；
-   描述对齐和 Padding；
-   在 LayoutEpoch 变化时创建新的映射版本。

接口语义：

``` text
map_region(region, layout) -> Set<LogicalPageKey>
page_extent(page_key, layout) -> Region
validate_page_key(page_key, layout) -> ValidationResult
```

Page Mapping 必须是确定性的：相同 LayoutDescriptor 和 Region
得到相同映射。

## 4.3 三种粒度

``` text
Logical Region / Logical Tile
             |
             v
       Execution Tile
             |
             v
       Logical Page Set
             |
             v
     Physical Slice / Extent
```

三者不能强制相等：

-   Logical Tile 是语义上的计算区域；
-   Execution Tile 是一次 Kernel 的工作区域；
-   Logical Page 是存储和驻留管理区域；
-   Physical Slice 是实际内存范围。

一个 Execution Tile 可以访问多个 Logical Page；一个 Logical Page
可以被多个 Execution Tile 使用。

## 4.4 Page Size 选择

Page Size 由 Layout、更新局部性、Kernel 访问、DMA
粒度、校验和分配器成本共同决定。

V1 不冻结一个适用于所有矩阵的全局 Page Size。

Adapter 可以提供合法布局约束；Planner / Page Policy
在这些约束内选择物理组织。任何 Page Size
调整都不能改变逻辑内容和计算语义。

------------------------------------------------------------------------

# 5. Memory Contract 与 Adapter SPI

## 5.1 Contract 的目标

Adapter 描述矩阵和计算能力，不实现专用的分页、驻留、迁移和事务管理器。

新增矩阵记忆时，原则上只需要：

1.  描述矩阵对象；
2.  描述逻辑布局；
3.  注册必要算子；
4.  声明访问和更新区域；
5.  声明合法分解及数值约束；
6.  提供 CPU / GPU 算子实现或 Backend 可调用的实现入口。

## 5.2 MemoryDescriptor

``` text
MemoryDescriptor:
    contract_id: ContractId
    contract_version: Version
    logical_shape: Shape
    dtype: DType
    layout: LayoutDescriptor
    segment_schema: SegmentSchema
    default_persistence: PersistenceRequirement
    metadata: Metadata
```

MemoryDescriptor 描述矩阵的逻辑结构，不携带当前 GPU 地址。

## 5.3 OperatorDescriptor

``` text
OperatorDescriptor:
    operator_id: OperatorId
    operator_version: Version
    input_ports: List<PortDescriptor>
    output_ports: List<PortDescriptor>
    access_semantics: AccessSemantics
    update_semantics: UpdateSemantics
    decomposition_policy: DecompositionPolicy
    numerical_policy: NumericalPolicy
    resource_estimator: ResourceEstimator
    recompute_policy: RecomputePolicy
    side_effect_policy: SideEffectPolicy
    implementation_key: ImplementationKey
```

每个算子必须声明输入输出和必要的依赖约束。

## 5.4 DecompositionPolicy

``` text
DecompositionPolicy:
    partitionable_axes: Set<Axis>
    tile_constraints: TileConstraints
    halo_requirements: HaloRequirements
    reduction_policy: Optional<ReductionPolicy>
    recurrence_policy: Optional<RecurrencePolicy>
    merge_policy: OutputMergePolicy
    legality_validator: ValidatorKey
```

合法性验证结果：

``` text
LEGAL
ILLEGAL
UNKNOWN
```

Adapter 可以提供合法性验证器，但不得把"能够运行"直接当作"数学上合法"。

若无法证明某种分解合法，返回 UNKNOWN。Planner 不得把 UNKNOWN 当作
LEGAL。

## 5.5 NumericalPolicy

``` text
NumericalPolicy:
    storage_dtype: DType
    compute_dtype: DType
    accumulation_dtype: DType
    reduction_order: ReductionOrder
    deterministic: Boolean
    absolute_tolerance: Float
    relative_tolerance: Float
    exactness_mode: ExactnessMode
    overflow_policy: OverflowPolicy
```

策略必须明确：

-   是否要求逐位一致；
-   是否允许浮点归约顺序变化；
-   是否允许混合精度；
-   如何判定数值误差；
-   溢出和 NaN 如何处理。

## 5.6 ResourceProfile

``` text
ResourceProfile:
    minimum_input_residency: ResourceRequirement
    minimum_output_residency: ResourceRequirement
    workspace_estimator: EstimatorKey
    scratch_estimator: EstimatorKey
    concurrency_constraints: ConcurrencyConstraints
    staging_requirements: StagingRequirements
    estimate_quality: EXACT | LOWER_BOUND | UNKNOWN
```

资源估计必须说明质量。不能把下界误报为精确峰值。

## 5.7 MemoryAdapter SPI

语义接口：

``` text
interface MemoryAdapter:
    describe_memory() -> MemoryDescriptor

    list_operators() -> List<OperatorDescriptor>

    build_access_plan(
        request: OperationRequest,
        snapshot: SnapshotView
    ) -> AccessPlan

    build_update_plan(
        request: OperationRequest,
        snapshot: SnapshotView
    ) -> UpdatePlan

    validate_decomposition(
        operator: OperatorDescriptor,
        candidate: Decomposition
    ) -> LegalityResult
```

其中 `build_access_plan` 和 `build_update_plan` 可以由 GMMR
的通用规则生成；Adapter 只需在默认规则不足时提供特定描述。

Adapter 不得直接：

-   分配 GMMR Page Pool；
-   修改 Manifest；
-   绕过 Transaction Manager 发布版本；
-   释放其他任务仍在使用的 Buffer；
-   在未声明的情况下重排有依赖的计算。

------------------------------------------------------------------------

# 6. AccessPlan 与 UpdatePlan

## 6.1 AccessPlan

``` text
AccessPlan:
    read_set: RegionSet
    write_set: RegionSet
    preserve_set: RegionSet
    allocation_set: RegionSet
    delete_set: RegionSet
    read_generation: ObjectGeneration
    target_layout_epochs: Map<SegmentId, LayoutEpoch>
    conflict_policy: ConflictPolicy
```

含义：

  集合             含义
  ---------------- --------------------------
  Read Set         计算需要读取的逻辑区域
  Write Set        本次实际生成的逻辑区域
  Preserve Set     新版本必须保留的旧内容
  Allocation Set   新增逻辑空间或物理容量
  Delete Set       新版本中删除或失效的区域

## 6.2 覆盖完整性

对每个输出 Page，系统必须验证有效逻辑区域完整构造：

\[
ValidExtent(NewPage)=W`\cup `{=tex}P`\cup `{=tex}A\_{`\mathrm{initialized}`{=tex}}
\]

要求：

-   所有有效位置都有确定数据；
-   不允许未初始化空洞；
-   Write / Preserve 的重叠必须有明确优先级；
-   Delete 后的区域不得继续被新 Manifest 引用；
-   尾 Page 的 Padding 不得被误认为有效逻辑数据。

## 6.3 UpdatePlan

``` text
UpdatePlan:
    base_generation: ObjectGeneration
    output_regions: RegionSet
    page_build_plans: List<PageBuildPlan>
    shape_change: Optional<ShapeChange>
    layout_changes: List<LayoutChange>
    initialization_policy: InitializationPolicy
    publish_scope: OBJECT_ATOMIC
```

`PageBuildPlan`：

``` text
PageBuildPlan:
    target_page_key: LogicalPageKey
    write_regions: RegionSet
    preserve_sources: List<PageVersionRef>
    initialized_regions: RegionSet
    output_coverage: Region
    construction_mode: FULL_OVERWRITE | COW | REBUILD
```

## 6.4 更新类型

  操作             规则
  ---------------- --------------------------------------------------
  Full Overwrite   目标有效区域完整覆盖，可不读取旧 Page
  Partial Update   未修改区域必须 Preserve
  Sparse Update    只构建受影响 Page，但每个新 Page 必须完整
  Append           扩展 Shape；尾 Page 可能需要 COW / Rebuild
  Resize Grow      新区域必须按 InitializationPolicy 初始化
  Resize Shrink    新 Manifest 移除越界区域，旧 Snapshot 保留旧版本
  Delete           只移除新版本引用；物理回收延后到 GC

------------------------------------------------------------------------

# 7. Semantic Execution Graph 接口

## 7.1 Graph

``` text
ExecutionGraph:
    graph_id: GraphId
    transaction_id: TransactionId
    base_generation: ObjectGeneration
    nodes: List<TaskDescriptor>
    edges: List<DependencyEdge>
    graph_constraints: GraphConstraints
```

## 7.2 TaskDescriptor

``` text
TaskDescriptor:
    task_id: TaskId
    operator_id: OperatorId
    input_regions: List<RegionBinding>
    output_regions: List<RegionBinding>
    dependency_ids: Set<TaskId>
    decomposition: Optional<Decomposition>
    numerical_policy: NumericalPolicy
    resource_profile: ResourceProfile
    recompute_policy: RecomputePolicy
    side_effect_policy: SideEffectPolicy
```

## 7.3 DependencyEdge

``` text
DependencyEdge:
    predecessor: TaskId
    successor: TaskId
    dependency_type: DATA | ORDER | REDUCTION | RECURRENCE | COMMIT
    region: Optional<Region>
```

## 7.4 Graph 合法性

Graph Validator 必须检查：

-   无非法循环；
-   所有输入有来源；
-   输出覆盖和区域边界合法；
-   PageVersion 和 Generation 一致；
-   Reduce / Recurrence 依赖被保留；
-   不存在未声明的写写冲突；
-   Recompute 不违反副作用约束。

Recurrence
可以通过显式有序依赖表示，不要求将其强行转换为无依赖并行任务。

------------------------------------------------------------------------

# 8. Resource Model 与 Working Set Planner SPI

## 8.1 ResourceBudget

``` text
ResourceBudget:
    hbm_pool_bytes: UInt64
    host_pool_bytes: UInt64
    pinned_staging_bytes: UInt64
    workspace_budget_bytes: UInt64
    runtime_reserve_bytes: UInt64
    safety_guard_bytes: UInt64
```

HBM 账本按真实 PhysicalAllocation 计数一次，不能对同一分配在
Page、Buffer 和 Workspace 分类中重复计数。

## 8.2 ResourceEstimate

``` text
ResourceEstimate:
    minimum_working_set_bytes: UInt64
    minimum_quality: EXACT | LOWER_BOUND | UNKNOWN
    planned_peak_bytes: UInt64
    page_bytes: UInt64
    workspace_bytes: UInt64
    buffer_bytes: UInt64
    runtime_bytes: UInt64
    staging_bytes: UInt64
    external_unmanaged_bytes: UInt64
```

Pinned Staging 使用独立预算，不计入 HBM Pool。

外部未管理分配必须从可用预算中扣除或通过安全余量保守预留。GMMR
不得承诺控制自己无法观察或约束的外部分配。

## 8.3 PlanRequest

``` text
PlanRequest:
    graph: ExecutionGraph
    snapshot: SnapshotHandle
    resource_budget: ResourceBudget
    hardware_capabilities: HardwareCapabilities
    planner_policy: PlannerPolicy
```

## 8.4 ExecutionPlan

``` text
ExecutionPlan:
    plan_id: PlanId
    graph_id: GraphId
    object_id: MemoryObjectId
    base_generation: ObjectGeneration
    manifest_id: ManifestId
    layout_epochs: Map<SegmentId, LayoutEpoch>
    task_schedule: List<ScheduledTask>
    transfer_schedule: List<TransferOperation>
    allocation_schedule: List<AllocationOperation>
    resource_estimate: ResourceEstimate
    plan_digest: Digest
```

Plan 必须绑定输入 Snapshot 和相关 LayoutEpoch。

如果执行前发现 Generation 或 LayoutEpoch 不匹配，Plan
必须失效或重新验证，不能静默使用旧映射。

## 8.5 Planner SPI

``` text
interface Planner:
    compile(request: PlanRequest) -> PlanResult

    replan_remaining(
        old_plan: ExecutionPlan,
        runtime_state: RuntimeSnapshot,
        new_budget: ResourceBudget
    ) -> PlanResult
```

PlanResult：

``` text
FEASIBLE_STREAMING
FEASIBLE_MATERIALIZED
INFEASIBLE_PROVEN
UNSUPPORTED
UNKNOWN
PLANNING_FAILED
```

只有在有可靠下界证明时才返回 INFEASIBLE_PROVEN。启发式搜索失败应返回
UNKNOWN 或 PLANNING_FAILED。

## 8.6 V1 Planner 策略

V1 使用：

-   依赖感知的确定性列表调度；
-   原子资源 Admission；
-   有界预取；
-   明确的 Page 生命周期；
-   基于合法性约束的 Tile 选择。

不使用学习型预取或预测型调度作为 V1 前提。

------------------------------------------------------------------------

# 9. Runtime、Admission 与资源接口

## 9.1 RuntimeConfig

``` text
RuntimeConfig:
    backend: BackendConfig
    resource_budget: ResourceBudget
    persistence_default: PersistenceRequirement
    stream_count: UInt32
    max_inflight_transfers: UInt32
    max_inflight_kernels: UInt32
    staging_policy: StagingPolicy
    error_policy: ErrorPolicy
```

## 9.2 AdmissionRequest

``` text
AdmissionRequest:
    task_id: TaskId
    resource_vector: ResourceVector
    page_lease_requests: List<PageLeaseRequest>
    buffer_requests: List<BufferRequest>
    priority_class: PriorityClass
```

## 9.3 Admission 规则

Admission 必须 all-or-none：

1.  计算任务所需 HBM、Workspace、Buffer 和 Staging；
2.  检查资源预算；
3.  原子预留资源；
4.  批量申请所需 Page Lease；
5.  全部成功后允许提交；
6.  任一步失败，撤销本次所有临时预留。

禁止持有部分资源无限等待其余资源。

## 9.4 AllocationLedger

``` text
AllocationLedgerEntry:
    allocation_ref: AllocationRef
    owner_component: ComponentId
    accounted_bytes: UInt64
    memory_tier: MemoryTier
    state: AllocationState
    reference_count: UInt64
```

规则：

-   同一 PhysicalAllocation 只计数一次；
-   多个 Page Slice 引用同一 Allocation 时不能重复统计容量；
-   释放必须检查 AllocationGeneration 和引用；
-   对齐和内部碎片必须按实际 Pool 占用计数。

------------------------------------------------------------------------

# 10. Page Lease、Transfer Ticket 与 Buffer Protocol

## 10.1 PageLease

``` text
PageLease:
    lease_id: LeaseId
    page_version_id: PageVersionId
    replica_id: Optional<ReplicaId>
    allocation_ref: AllocationRef
    owner_task: TaskId
    access_mode: READ | WRITE
    executor_type: CPU | DMA | KERNEL
    completion_event: Optional<EventId>
    state: LeaseState
```

Lease 规则：

  当前 Lease   新 READ   新 WRITE
  ------------ --------- ----------
  READ         允许      冲突
  WRITE        冲突      冲突

-   Published PageVersion 不允许原地 WRITE；
-   Candidate PageVersion 的 WRITE 必须独占；
-   READ Lease 不允许原地升级为 WRITE；
-   Lease 绑定 PageVersion 和 AllocationGeneration；
-   释放必须等待相关异步操作终止。

## 10.2 TransferTicket

``` text
TransferTicket:
    ticket_id: TicketId
    attempt_id: AttemptId
    direction: H2D | D2H | H2H
    page_version_id: PageVersionId
    source_replica: ReplicaId
    destination_replica: ReplicaId
    source_lease_id: LeaseId
    destination_lease_id: LeaseId
    stream_id: StreamId
    completion_event_id: EventId
    state: TransferState
```

状态：

``` text
CREATED -> RESERVED -> SUBMITTED -> COMPLETED
                                  -> FAILED
```

规则：

-   目标 Replica 在 Event 完成且验证通过前不能标记 Valid；
-   Ticket 提交后不能假设传输可立即撤销；
-   失败重试使用新的 AttemptId；
-   迟到回调必须验证 Ticket、Attempt、AllocationGeneration；
-   旧 Attempt 不得修改新 Attempt 的状态。

## 10.3 BufferSlot

``` text
BufferSlot:
    slot_id: BufferSlotId
    slot_generation: UInt64
    capacity_bytes: UInt64
    owner_task: Optional<TaskId>
    state: BufferState
    active_lease_ids: Set<LeaseId>
    pending_event_ids: Set<EventId>
```

输入 Buffer：

``` text
FREE -> RESERVED -> FILLING -> READY -> CONSUMING -> FREE
```

输出 Buffer：

``` text
FREE -> RESERVED -> PRODUCING -> PRODUCED -> WRITEBACK -> FREE
```

只有 Lease 和 Event 全部结束后才能复用 BufferSlot。SlotGeneration
用于防止旧 Event 操作复用后的 Buffer。

## 10.4 CompletionEvent

完成事件表示异步操作的真实完成，不等同于 CPU 提交函数返回。

Runtime 只有在 Event 进入终态后才能：

-   释放相关 Lease；
-   更新 Replica Validity；
-   释放 Buffer；
-   标记 Task Completed；
-   激活依赖任务；
-   更新资源账本。

------------------------------------------------------------------------

# 11. Transaction API 与状态机

## 11.1 Transaction

``` text
Transaction:
    transaction_id: TransactionId
    object_id: MemoryObjectId
    base_generation: ObjectGeneration
    base_manifest_id: ManifestId
    candidate_manifest_id: Optional<ManifestId>
    state: TransactionState
    persistence_requirement: PersistenceRequirement
```

V1 采用每个 MemoryObject
同一时刻最多一个写事务。并发读取可以继续使用已发布 Snapshot。

## 11.2 状态机

``` text
CREATED
  -> BASE_PINNED
  -> CANDIDATE_BUILDING
  -> QUIESCING
  -> VALIDATING
  -> READY_TO_PUBLISH
  -> COMMITTED
```

失败：

``` text
ABORTING -> DRAINING -> ABORTED
```

## 11.3 Commit 线性化点

提交前必须验证：

-   所有必要 Task 已完成；
-   Candidate 输出覆盖完整；
-   Generation / LayoutEpoch 一致；
-   所需 Replica Valid；
-   必要 DMA 完成；
-   Candidate 写 Lease 释放；
-   Manifest 引用有效；
-   满足事务要求的持久化等级。

发布使用逻辑上的原子比较交换：

\[ CAS(CurrentRootManifest, BaseManifest, CandidateManifest) \]

成功切换是新 ObjectGeneration 对外可见的线性化点。

若 Base Manifest 已变化，返回事务冲突，不得覆盖新版本。

## 11.4 Rollback

Rollback 必须：

1.  停止提交新的 Candidate Task；
2.  请求排空已提交的 Kernel / DMA；
3.  等待相关异步操作进入终态；
4.  将不完整目标 Replica 标记 Invalid；
5.  保留有效 Base Generation；
6.  释放 Candidate 专属资源；
7.  释放 Lease 和 Buffer；
8.  记录失败原因。

不得在异步访问仍可能发生时释放物理 Allocation。

## 11.5 Garbage Collection

GC 只允许回收没有任何有效引用的对象：

-   不被当前 Root Manifest 引用；
-   不被 Snapshot 引用；
-   不被活动 Transaction 引用；
-   不被 Reader 引用；
-   不被活动 Lease / Ticket / Event 引用。

逻辑版本 GC 与物理 Allocation 复用是两个阶段。逻辑 Page
无引用，不代表所有异步访问已经结束。

------------------------------------------------------------------------

# 12. Public API：独立 Library 的目标接口

以下是语义接口示例。最终 Python 命名可以在实现时微调，但不得改变语义。

## 12.1 Runtime

``` python
runtime = Runtime.open(config)

memory = runtime.create_matrix(
    descriptor=memory_descriptor,
    adapter=adapter,
    initial_data=optional_data,
)

memory = runtime.open_matrix(object_id)

runtime.close()
```

Runtime API 必须提供：

-   初始化和关闭；
-   Backend 注册；
-   Adapter 注册；
-   MemoryObject 创建和打开；
-   资源状态查询；
-   运行时同步与错误查询。

## 12.2 MemoryObject

``` python
memory.descriptor()
memory.current_generation()
memory.snapshot()

result = memory.read(region)

txn = memory.begin_transaction()
```

`read()` 默认读取一个固定 Snapshot。读取开始时必须 pin 对应
Generation，不能在读取过程中悄悄切换版本。

## 12.3 Snapshot

``` python
snapshot = memory.snapshot()

data = snapshot.read(region)
snapshot.close()
```

Snapshot 是固定 Generation 的只读视图。Snapshot
未关闭前，其引用的逻辑版本不能 GC。

## 12.4 Transaction

``` python
with memory.begin_transaction() as txn:
    txn.write(region, data)
    txn.execute(operator_id, bindings)
    txn.append(axis, data)
    txn.resize(new_shape, initialization_policy)
    commit_result = txn.commit()
```

语义：

-   `write` 表示写入指定逻辑区域；
-   `execute` 表示按已注册 Operator 构建计算任务；
-   `append` 和 `resize` 是带明确初始化和布局变化语义的更新；
-   `commit` 是原子发布；
-   异常退出默认 Rollback；
-   Transaction 不得直接修改 Published Page。

## 12.5 异步 API

底层操作必须支持异步状态：

``` python
handle = txn.execute_async(operator_id, bindings)

handle.query()
handle.wait()
handle.cancel()  # 仅在操作尚可安全取消时生效

commit_handle = txn.commit_async()
commit_handle.wait()
```

同步 API 可以封装异步 API，但不得改变完成语义。

取消规则：

-   尚未提交的任务可以取消；
-   已提交的 DMA / Kernel 只能请求安全排空；
-   不得因为 API 返回 Cancelled 就立即释放仍被设备访问的资源。

## 12.6 查询 API

``` python
runtime.resource_usage()
memory.page_status(region)
memory.replica_status(region)
txn.status()
handle.status()
```

这些 API 用于可观测性，不得暴露可被应用任意修改的内部状态对象。

------------------------------------------------------------------------

# 13. Backend SPI

## 13.1 Memory Pool Backend

``` text
interface MemoryPoolBackend:
    allocate(bytes, alignment, memory_tier) -> PhysicalAllocation
    release(allocation_ref) -> ReleaseResult
    query_capacity() -> CapacityInfo
    query_usage() -> UsageInfo
```

Backend 必须报告真实分配容量和对齐要求。

## 13.2 Transfer Backend

``` text
interface TransferBackend:
    submit_copy(
        source,
        destination,
        bytes,
        stream
    ) -> TransferSubmission

    query_event(event_id) -> EventStatus
    synchronize(event_id) -> CompletionResult
```

## 13.3 Kernel Backend

``` text
interface KernelBackend:
    supports(operator_descriptor, hardware) -> SupportResult

    launch(
        operator_descriptor,
        execution_binding,
        stream
    ) -> KernelSubmission
```

Kernel Backend 只能使用 Execution Binding
提供的合法资源，不能自行持有未登记的 Page Allocation。

## 13.4 Durability Backend

V1 可以不提供 Process-durable Backend。

未来接口：

``` text
interface DurabilityBackend:
    write_page(page_version, data) -> DurableWriteResult
    write_manifest(manifest) -> DurableWriteResult
    append_commit_record(record) -> DurableWriteResult
    recover() -> RecoveryResult
```

只有实现数据、Manifest、Commit Record 的写入顺序和恢复协议后，才能声明
Process Crash Recovery。

------------------------------------------------------------------------

# 14. Replica Validity 与 Persistence Contract

## 14.1 ReplicaValidity

``` text
VALID
LOADING
WRITING
INVALID
PENDING
```

状态转换必须由真实传输完成、校验和版本验证驱动。

## 14.2 PersistenceRequirement

``` text
VOLATILE
HOST_RESIDENT
PROCESS_DURABLE
```

含义：

  --------------------------------------------------------------------------------------------
  等级                                保证
  ----------------------------------- --------------------------------------------------------
  VOLATILE                            至少存在一个有效的运行期副本；不承诺设备或进程故障恢复

  HOST_RESIDENT                       Published Page 在进程运行期间有有效 Host 副本，可在 HBM
                                      Eviction 后恢复

  PROCESS_DURABLE                     数据、Manifest 和提交记录满足持久化后端的崩溃恢复协议
  --------------------------------------------------------------------------------------------

V1 必须实现并明确区分 VOLATILE 与 HOST_RESIDENT。PROCESS_DURABLE
未实现时必须返回 Unsupported。

## 14.3 Host 与 Pinned Staging

V1 默认：

-   Pageable Host Memory 保存主体状态；
-   有界 Pinned Host Staging 承担 DMA；
-   Pinned Staging 独立预算；
-   不能把全部 Host 数据无限锁页。

------------------------------------------------------------------------

# 15. Error Model

错误必须有稳定类别，不能只返回字符串或吞掉异常。

  --------------------------------------------------------------------------------------
  错误类别                         含义                         默认处理
  -------------------------------- ---------------------------- ------------------------
  `INVALID_CONTRACT`               Contract 字段或能力声明非法  不重试

  `UNSUPPORTED_OPERATOR`           Backend 不支持算子           更换实现或拒绝

  `ILLEGAL_DECOMPOSITION`          分解违反语义约束             不重试该分解

  `NUMERICAL_POLICY_VIOLATION`     数值策略无法满足             拒绝计划

  `RESOURCE_INFEASIBLE`            已证明最低工作集超过预算     调整预算或算子

  `PLANNING_UNKNOWN`               未找到计划但不能证明不可行   可尝试其他策略

  `ADMISSION_FAILED`               当前资源暂不可授予           可重试或重规划

  `STALE_GENERATION`               读取或计划绑定的版本已失效   重新 Snapshot / Plan

  `LAYOUT_MISMATCH`                LayoutEpoch 不匹配           重新解析布局

  `LEASE_CONFLICT`                 Page 访问冲突                等待或重试

  `TRANSFER_FAILED`                DMA 失败                     保留有效源，按策略重试

  `KERNEL_FAILED`                  Kernel 执行失败              Candidate 输出失效

  `CHECKSUM_MISMATCH`              副本校验失败                 标记
                                                                Invalid，寻找其他副本

  `TRANSACTION_CONFLICT`           Base Manifest                重新开始事务
                                   与当前版本不匹配             

  `COMMIT_VALIDATION_FAILED`       Candidate 未满足发布条件     修复或 Rollback

  `PERSISTENCE_UNAVAILABLE`        所需持久化等级不支持         降级须由调用方显式允许

  `DEVICE_LOST`                    GPU 设备不可用               根据有效 Host 副本恢复

  `DATA_UNRECOVERABLE`             所有有效副本均丢失           明确失败，不伪造恢复

  `CANCELLED`                      操作已安全取消或进入排空     按最终状态处理

  `INTERNAL_INVARIANT_VIOLATION`   违反内部正确性不变量         停止相关对象并报告
  --------------------------------------------------------------------------------------

错误对象至少包含：

``` text
GMMRError:
    code
    message
    operation_id
    object_id
    generation
    retryable
    recovery_hint
    diagnostic_context
```

诊断上下文不得包含认证密钥或敏感数据。

------------------------------------------------------------------------

# 16. 并发与生命周期规则

## 16.1 读取

-   Read 固定一个 Snapshot / Generation；
-   读取期间不切换版本；
-   Snapshot 存活期间其逻辑版本不能 GC；
-   同一 PageVersion 可以有多个 READ Lease。

## 16.2 写入

-   V1 每个对象最多一个活动写事务；
-   Published PageVersion 不原地修改；
-   Candidate PageVersion 的写入必须独占；
-   写事务提交失败不改变 Published Root Manifest。

## 16.3 资源获取

-   Admission all-or-none；
-   Page Lease 批量申请；
-   如果无法取得完整资源集合，释放本次临时预留；
-   不持有部分资源无限等待；
-   不在持有 CPU 全局锁时同步等待 CUDA Event。

## 16.4 异步释放

Page、Buffer 和 Allocation 的释放必须等待：

-   所有相关 Lease 结束；
-   所有 Transfer Ticket 进入终态；
-   所有 Kernel Event 完成；
-   所有 Consumer Reference 释放；
-   所有 Manifest / Snapshot / Transaction 引用满足 GC 条件。

## 16.5 Fan-out

每个中间 Page 或区域需要可追踪的 Consumer Reference。

允许策略：

-   Retain；
-   Spill；
-   Recompute（必须由算子明确声明可重算）。

不得对有副作用、非确定性或状态推进语义的操作擅自重算。

------------------------------------------------------------------------

# 17. V1 最小一致性测试

接口冻结后，以下测试是实现符合规范的最低门槛。

  测试                   必须证明
  ---------------------- ------------------------------------
  Object 创建和销毁      身份和生命周期正确
  多 Segment Manifest    Root 引用关系正确
  Generation 递增        Commit 才发布新版本
  LayoutEpoch 变化       坐标映射版本隔离
  Allocation 复用        AllocationGeneration 防 ABA
  Page 迁移              逻辑 Page 身份不变
  多 Tile 访问           Execution Tile 与 Page 解耦
  Full Overwrite         不依赖旧 Page 数据
  Partial Update         Preserve 未修改数据
  Append 尾 Page         边界 Page 正确重建
  Resize Grow            新增区域按规则初始化
  Resize Shrink          新版本不引用越界区域
  Snapshot 读取          固定 Generation
  多 Segment Commit      Root Manifest 原子发布
  DMA 故障注入           源副本保留，目标不误标 Valid
  Kernel 故障注入        Candidate 输出失效
  Event 延迟             未完成前不释放 Page / Buffer
  Fan-out                最后消费者完成前不回收
  Admission 不足         不持有部分资源等待
  HBM 预算               受管理 Pool 不超预算
  Host-resident          HBM Evict 后可从有效 Host 副本恢复
  Process-durable 请求   未实现时明确 Unsupported

## 17.1 通用性 Conformance

至少三个工作负载必须共用同一套 Core：

-   A：固定 Shape、全量更新；
-   B：增长 Shape、Append / Resize；
-   C：稀疏或局部更新、Preserve / COW。

必须记录：

-   使用了哪些 Adapter；
-   是否修改 GMMR Core；
-   是否重新实现 Page Manager；
-   是否重新实现 DMA / Transaction；
-   每种工作负载的正确性和资源数据。

A/B/C 是验收案例，不是三套架构。

------------------------------------------------------------------------

# 18. 接口冻结检查表

只有满足以下条件，才可以将 Interface Freeze 标记为完成。

## 18.1 语义冻结

-   [ ] Object / Segment / Page 身份不混淆；
-   [ ] Content Generation / LayoutEpoch / AllocationGeneration 分离；
-   [ ] Root Manifest 与 Replica Catalog 分离；
-   [ ] Logical Tile / Execution Tile / Physical Page 解耦；
-   [ ] Adapter Contract 字段完整；
-   [ ] AccessPlan / UpdatePlan 覆盖完整；
-   [ ] NumericalPolicy 明确；
-   [ ] ResourceProfile 明确；
-   [ ] Planner 的 Feasible / Infeasible / Unknown 语义明确；
-   [ ] Runtime 与 Planner 职责分离；
-   [ ] Lease / Ticket / Buffer / Event 生命周期明确；
-   [ ] Commit / Rollback / GC 条件明确；
-   [ ] PersistenceRequirement 能力边界明确；
-   [ ] Error Model 完整。

## 18.2 实现冻结

-   [ ] 公共 API 有最小可运行原型；
-   [ ] Python 类型定义和 C++ 类型映射一致；
-   [ ] Adapter 示例可以通过 Contract Validation；
-   [ ] CPU / Host Backend 至少有一个可运行实现；
-   [ ] 状态机有单元测试；
-   [ ] 关键不变量有测试覆盖；
-   [ ] API 文档和示例同步。

注意：语义冻结可以先于完整 GPU 实现；GPU 后端的具体 ABI
不应阻止核心语义接口冻结。

------------------------------------------------------------------------

# 19. 仍然允许调整的实现细节

下列内容可以在不破坏语义的情况下调整：

1.  Page Size 默认值和启发式；
2.  Tile Size 选择策略；
3.  LRU 或其他基础回收策略；
4.  DMA Batch 大小；
5.  CUDA Stream 数量；
6.  双缓冲或多缓冲深度；
7.  内部类名和文件拆分；
8.  Python API 的便利封装；
9.  C++ ABI 和序列化格式；
10. Host Pool 的具体分配器。

任何调整都必须保证身份、版本、更新、资源和异步生命周期语义不变。

------------------------------------------------------------------------

# 20. 接口冻结后的实施顺序

## Step 1：类型与对象模型

先实现：

-   ID 类型；
-   MemoryObject；
-   Segment / SegmentVersion；
-   Root Manifest；
-   LogicalPageKey / PageVersion；
-   Replica Catalog；
-   PhysicalAllocation / PhysicalSlice。

验收：逻辑身份不依赖物理地址；迁移和复用不改变 PageVersion。

## Step 2：Contract 与更新计划

实现：

-   MemoryDescriptor；
-   LayoutDescriptor；
-   OperatorDescriptor；
-   DecompositionPolicy；
-   NumericalPolicy；
-   ResourceProfile；
-   AccessPlan；
-   UpdatePlan。

验收：A/B/C 可以用同一 Contract 表达。

## Step 3：CPU / Host 最小 Runtime

实现：

-   创建对象；
-   Read；
-   Full / Partial Update；
-   Append / Resize；
-   Snapshot；
-   Candidate；
-   Commit / Rollback；
-   GC。

验收：不需要 GPU 就能验证逻辑版本和更新正确性。

## Step 4：Planner 与资源模型

实现：

-   ExecutionGraph；
-   ResourceEstimate；
-   Minimum Working Set；
-   PlanResult；
-   确定性调度；
-   Admission。

验收：合法性、资源可行性和性能选择分开。

## Step 5：GPU Runtime

实现：

-   HBM Pool；
-   Page Lease；
-   Transfer Ticket；
-   Buffer Protocol；
-   CUDA Event；
-   Kernel Backend；
-   有界工作集。

验收：真实 GPU 上 HBM 受管理预算约束，异步操作未完成时不释放资源。

## Step 6：独立 Library

实现：

-   Python Package；
-   C++ Core；
-   CUDA Backend；
-   示例；
-   文档；
-   安装脚本；
-   Conformance Test。

验收：不启动 SGLang 或 MemT，也能独立创建和管理矩阵。

------------------------------------------------------------------------

# 21. 本规范的最终冻结结论

GMMR 的核心接口应当围绕以下链条组织：

``` text
Memory Contract
      |
      v
Semantic Execution Graph
      |
      v
Logical Storage Model
      |
      v
Working Set Planner
      |
      v
Execution Runtime
      |
      v
Transaction & Recovery
```

其关键原则是：

1.  不按矩阵记忆类型创建专用 Manager；
2.  通过能力和语义声明表达差异；
3.  逻辑身份不依赖物理地址；
4.  计算 Tile、执行 Tile 和物理 Page 解耦；
5.  所有更新都必须明确 Write 与 Preserve；
6.  只有合法且资源可行的计划才能执行；
7.  异步资源只能在真实完成后释放；
8.  新版本通过 Root Manifest 原子发布；
9.  持久化能力必须与真实后端一致；
10. 新矩阵接入时不应重新实现底层分页、迁移和事务。

**最终交付目标：**
一个可独立安装、可独立创建和管理矩阵记忆、可接入不同矩阵记忆算法的通用
Runtime Library。

**当前状态：**
本文定义了语义接口冻结候选。只有完成类型定义、状态机测试、A/B/C
Conformance 和 GPU 生命周期验证后，才能宣称接口与实现整体冻结。
