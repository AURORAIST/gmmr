# General Matrix Memory Runtime（GMMR）

# Core Data Model：核心数据模型规范 v1.0

**所属项目：** General Matrix Memory Runtime\
**上位文档：**《项目完整需求与设计备份 v1.0》\
**接口基线：**《GMMR Interface Specification v1.0》\
**文档类型：** Core Data Model / Object Model / Lifecycle Specification\
**版本：** 1.0\
**状态：** 设计基线候选，待进入实现验证\
**范围：** 通用矩阵记忆对象、逻辑分页、物理副本、版本、引用与回收\
**明确排除：** 多用户公平性、Tenant 配额和多租户调度

------------------------------------------------------------------------

# 0. 本文目的

Interface Specification 已经定义了 GMMR
对外接口和模块职责。本文件进一步回答一个更底层的问题：

> GMMR
> 内部究竟需要保存哪些对象？这些对象如何关联？哪些对象不可变，哪些对象会变化？一个矩阵更新、迁移、提交、回滚和回收时，数据结构如何变化？

本文件是后续 Core
实现的对象模型依据。它不代表这些结构已经写入当前代码，也不代表 GPU
后端已经验证。

本文件重点冻结：

1.  逻辑对象身份；
2.  Segment 与 SegmentVersion 的关系；
3.  Root Manifest 与 Page Map 的组织；
4.  Logical Page 与 PageVersion 的关系；
5.  PageVersion 与物理 Replica 的关系；
6.  Physical Allocation 与 Physical Slice 的关系；
7.  Snapshot / Transaction 对版本的引用；
8.  逻辑回收与物理回收的条件；
9.  对象状态转换和关键不变量。

## 0.1 设计原则

-   **逻辑身份不依赖物理地址。**
-   **已发布内容不可变。**
-   **新版本通过新 Manifest 原子发布。**
-   **未修改内容可以跨版本共享。**
-   **Page 是逻辑数据管理单位，不等于一次物理分配。**
-   **Segment 是逻辑组织单位，不等于连续内存。**
-   **物理副本状态不能写进不可变 Manifest。**
-   **逻辑引用释放与物理内存释放是两个不同阶段。**
-   **任何 Allocation 复用都必须防止旧异步操作访问新内容。**

## 0.2 规范用词

-   MUST：必须满足；
-   MUST NOT：禁止；
-   SHOULD：默认应遵守，偏离时需要解释；
-   MAY：可选；
-   V1：第一版独立 Library 的范围。

------------------------------------------------------------------------

# 1. 总体对象模型

GMMR 将数据模型分成四个相互关联、但生命周期不同的层次：

1.  **Logical Object Layer：** 描述应用看到的矩阵记忆及其逻辑版本；
2.  **Logical Page Layer：**
    描述矩阵逻辑区域如何分页，以及每个区域对应什么内容版本；
3.  **Physical Replica Layer：**
    描述逻辑内容当前在哪些存储层有有效副本；
4.  **Execution Lifetime Layer：** 描述运行中的 Task、Lease、DMA、Buffer
    和 Event 对物理资源的临时占用。

``` text
Application
    |
    v
MemoryObject
    |
    v
PublishedRoot (atomic reference)
    |
    v
RootManifest [immutable]
    |
    +-----------------------------+
    |                             |
    v                             v
SegmentVersion A             SegmentVersion B
[immutable]                  [immutable]
    |                             |
    v                             v
Persistent PageMap            Persistent PageMap
    |                             |
    v                             v
PageVersion P1                PageVersion P8
PageVersion P2                PageVersion P9
PageVersion P3
    |                             |
    +---------------+-------------+
                    |
                    v
              Replica Catalog
              [mutable runtime]
                    |
          +---------+---------+
          |                   |
          v                   v
       HBM Replica         Host Replica
          |                   |
          v                   v
    PhysicalSlice(s)     PhysicalSlice(s)
          |                   |
          +---------+---------+
                    |
                    v
             PhysicalAllocation
                    |
                    v
             Pool / Backend
```

运行中的 Snapshot、Transaction、Lease、Ticket 和 Event
分别持有逻辑引用或物理生命周期引用，但不改变已发布逻辑内容的身份。

## 1.1 四层之间的边界

  -----------------------------------------------------------------------------------------------------
  层次                    回答的问题                             典型对象
  ----------------------- -------------------------------------- --------------------------------------
  Logical Object          这是哪个矩阵？当前发布到哪个版本？     MemoryObject、RootManifest

  Logical Page            矩阵的哪个逻辑区域？内容版本是什么？   SegmentVersion、PageMap、PageVersion

  Physical Replica        这份内容现在存在哪里？是否有效？       ReplicaRecord、PhysicalSlice

  Execution Lifetime      哪个异步任务仍在使用这块物理内存？     Lease、Ticket、Buffer、Event
  -----------------------------------------------------------------------------------------------------

不得将四层合并成一个"Page
对象"，否则逻辑版本、物理驻留和异步生命周期会相互污染。

------------------------------------------------------------------------

# 2. 不可变对象与可变对象

这是整个模型最重要的划分。

## 2.1 不可变对象

创建后不允许原地修改：

-   `SegmentDescriptor`
-   `LayoutDescriptor`
-   `RootManifest`
-   `SegmentVersion`
-   `PageMapNode`
-   `LogicalPageVersion`
-   已发布的 `SnapshotView`

内容变化必须创建新对象或新版本。

## 2.2 可变控制对象

用于指向当前状态或维护运行时信息：

-   `MemoryObjectControl`
-   `ReplicaCatalog`
-   `PhysicalAllocationRecord`
-   `TransactionRecord`
-   `SnapshotPin`
-   `PageLeaseRecord`
-   `TransferTicketRecord`
-   `BufferSlotRecord`
-   `EventRecord`
-   `AllocationLedger`

这些对象可以改变状态，但不得改变其所引用的不可变逻辑内容。

## 2.3 为什么必须分离

例如，一个逻辑 Page 从 HBM 迁移到 Host：

-   `MemoryObject` 不变；
-   `RootManifest` 不变；
-   `SegmentVersion` 不变；
-   `PageVersion` 不变；
-   HBM Replica 状态发生变化；
-   Host Replica 被创建并验证；
-   物理 Allocation 发生变化。

因此，迁移不需要产生新的内容 Generation，也不需要发布新的 Root
Manifest。

------------------------------------------------------------------------

# 3. 核心身份与版本体系

## 3.1 身份关系

``` text
MemoryObjectId
    |
    +-- ObjectGeneration
    |       |
    |       +-- RootManifestId
    |
    +-- SegmentId
            |
            +-- LayoutEpoch
            |
            +-- SegmentVersionId
                    |
                    +-- PageCoord
                    |       |
                    |       +-- PageVersionId
                    |
                    +-- PageMapRootId
                            |
                            +-- PageVersionId
                                    |
                                    +-- ReplicaId
                                            |
                                            +-- AllocationRef
```

## 3.2 ID 定义

  ID                     表示什么                     是否随数据迁移改变
  ---------------------- ---------------------------- --------------------
  MemoryObjectId         稳定矩阵对象                 否
  SegmentId              稳定逻辑分区                 否
  ObjectGeneration       已发布对象版本               不因迁移改变
  RootManifestId         不可变根清单                 不因迁移改变
  SegmentVersionId       某一分区的逻辑版本           不因迁移改变
  LayoutEpoch            坐标到 Page 的映射版本       不因迁移改变
  PageCoord              Segment 内逻辑 Page 坐标     不因迁移改变
  PageVersionId          某逻辑区域的不可变内容版本   不因迁移改变
  ReplicaId              一份物理副本                 迁移时可能新增
  AllocationId           一次物理分配身份             迁移时可能新增
  AllocationGeneration   分配槽位复用代数             物理槽位复用时改变

## 3.3 三种 Generation 的严格区别

### ObjectGeneration

表示整个 MemoryObject 的已发布内容版本。

-   每次成功 Commit 递增；
-   失败事务不改变已发布 Generation；
-   Snapshot 固定一个 ObjectGeneration；
-   多个 Generation 可以引用相同 PageVersion。

### LayoutEpoch

表示 Segment 的坐标解释和 Page Mapping 版本。

-   坐标到 Page 的映射规则改变时必须递增；
-   Stride、轴顺序或 Page 边界改变且影响坐标解释时必须递增；
-   纯数值更新不递增；
-   单纯逻辑 Shape 扩展，如果原有坐标到 Page 的映射保持不变，可以保留
    LayoutEpoch；
-   如果 Shape 变化导致 Page 坐标或边界解释发生变化，则必须创建新
    LayoutEpoch。

**重要澄清：Shape Version 与 Layout Epoch 不是同一个概念。** Shape 是
SegmentVersion 的内容元数据；LayoutEpoch
只用于标识坐标映射语义。这样可以让 Append 在不改变既有 Page 映射时复用旧
PageVersion。

### AllocationGeneration

表示物理分配槽位被复用的代数。

-   每次槽位释放并重新分配时递增；
-   旧 Lease / Event / Ticket 必须携带旧代数；
-   旧异步回调发现代数不匹配时必须拒绝更新状态。

## 3.4 PageVersion 的创建 Generation

`created_in_generation` 只记录该 PageVersion 首次进入某个 Candidate /
Published Generation 的来源信息，不表示 PageVersion 只能被该 Generation
使用。

一个未修改的 PageVersion 可以被后续多个 Manifest 共享。

------------------------------------------------------------------------

# 4. MemoryObject 与 Object Control

## 4.1 MemoryObjectDescriptor

描述对象的稳定逻辑属性。

``` text
MemoryObjectDescriptor:
    object_id: MemoryObjectId
    contract_id: ContractId
    contract_version: Version
    schema_version: Version
    creation_metadata: Metadata
```

对象的当前 Shape 不应只保存在稳定 Descriptor 中，因为 Shape 可能随
Append / Resize 改变。当前逻辑 Shape 由 Published Root Manifest 给出。

## 4.2 MemoryObjectControl

``` text
MemoryObjectControl:
    descriptor: MemoryObjectDescriptor
    published_root: PublishedRootRef
    next_generation: UInt64
    lifecycle_state: ObjectLifecycleState
    active_writer: Optional<TransactionId>
    control_lock_or_cas: ControlSynchronization
```

`PublishedRootRef`：

``` text
PublishedRootRef:
    manifest_id: ManifestId
    generation: ObjectGeneration
```

`manifest_id` 和 `generation`
必须作为一个一致的发布引用读取和更新，不能让读者观察到来自两个不同版本的组合。

## 4.3 Object 生命周期

``` text
CREATING -> ACTIVE -> CLOSING -> CLOSED
                    |
                    v
                 DELETING -> DELETED
```

-   CREATING：对象尚未发布初始 Manifest；
-   ACTIVE：允许 Snapshot、Read 和 Transaction；
-   CLOSING：拒绝新操作，等待现有操作结束；
-   CLOSED：运行时句柄关闭，但逻辑对象可以仍然存在；
-   DELETING：删除逻辑对象并等待引用回收；
-   DELETED：逻辑对象已删除，相关物理资源在 GC 后释放。

`close()` 不等于 `delete()`。关闭 Runtime
句柄不得隐式删除持久存在的逻辑对象。

## 4.4 V1 约束

-   一个 MemoryObject 同一时刻最多一个活动写事务；
-   多个只读 Snapshot 可以并存；
-   Read 必须固定 Snapshot；
-   Published Root 只能通过 Commit 原子切换；
-   对象关闭时必须等待或安全排空相关异步任务。

------------------------------------------------------------------------

# 5. Segment 与 SegmentVersion

## 5.1 SegmentDescriptor

Segment 是对象内部的稳定逻辑分区身份。

``` text
SegmentDescriptor:
    segment_id: SegmentId
    object_id: MemoryObjectId
    semantic_role: Optional<String>
    coordinate_domain: CoordinateDomain
    creation_metadata: Metadata
```

`semantic_role` 是可选描述信息，不应被用来按算法类型分配专用 Manager。

Segment
可以代表一个矩阵、矩阵的一个逻辑区域，或某种具有独立布局生命周期的状态部分。

V1 默认可以使用单 Segment 表示一个普通矩阵，不强制拆成很多 Segment。

## 5.2 SegmentVersion

``` text
SegmentVersion:
    segment_version_id: SegmentVersionId
    segment_id: SegmentId
    layout_epoch: LayoutEpoch
    logical_shape: Shape
    dtype: DType
    layout_descriptor: LayoutDescriptor
    page_map_root: PageMapRootId
    metadata: Metadata
```

SegmentVersion 不可变。

数值更新但 Shape / Layout 不变时：

-   可以创建新的 PageVersion；
-   可以创建新的 PageMap Root；
-   可以创建新的 SegmentVersion；
-   LayoutEpoch 可以保持不变。

布局变化时：

-   创建新的 LayoutEpoch；
-   创建新的 SegmentVersion；
-   根据映射兼容性重建 PageMap；
-   只有经过明确映射验证的旧内容才能复用。

## 5.3 Segment 拆分和合并

拆分 / 合并不是修改旧 SegmentDescriptor：

-   创建新的 SegmentId；
-   在新 Root Manifest 中引用新的 SegmentVersion；
-   旧 Manifest 仍然引用旧 SegmentVersion；
-   旧 Snapshot 结束前旧逻辑内容不能 GC。

V1 不要求实现动态 Segment 拆分与合并；数据模型保留这一扩展能力。

------------------------------------------------------------------------

# 6. LayoutDescriptor 与 Logical Page Mapping

## 6.1 LayoutDescriptor

``` text
LayoutDescriptor:
    logical_shape: Shape
    dtype: DType
    strides: Strides
    axis_order: AxisOrder
    coordinate_system: CoordinateSystem
    page_mapping_policy_id: PolicyId
    page_shape: LogicalPageShape
    alignment_constraints: AlignmentConstraints
    layout_metadata: Metadata
```

LayoutDescriptor 描述逻辑坐标解释和 Page 切分规则，不描述 HBM / Host
位置。

## 6.2 LogicalPageKey

``` text
LogicalPageKey:
    segment_id: SegmentId
    layout_epoch: LayoutEpoch
    page_coord: PageCoord
```

PageCoord 是多维坐标或经确定性编码后的坐标，不是物理地址。

## 6.3 Page Mapping

必须提供确定性映射：

``` text
map_region(region, layout) -> Set<LogicalPageKey>

page_extent(page_key, layout) -> Region

validate_page_key(page_key, layout) -> ValidationResult
```

相同 LayoutDescriptor 和 Region 必须产生相同 PageKey 集合。

边界 Page 必须保存真实有效区域，Padding 不得被误认为有效矩阵内容。

## 6.4 Logical Tile、Execution Tile、Logical Page

``` text
Logical Region
      |
      +------> Logical Tile(s)
      |
      +------> Logical Page(s)
                    ^
                    |
             Execution Tile
```

-   Logical Tile：算法表达的计算子区域；
-   Execution Tile：一次 Kernel 实际处理的区域；
-   Logical Page：管理器使用的逻辑存储区域。

一个 Execution Tile 可以访问多个 Logical Page；一个 Logical Page
可以被多个 Execution Tile 读取。

**三者不要求相同形状或相同大小。**

## 6.5 Shape 扩展与 LayoutEpoch

为避免 Append 导致所有旧 Page 无谓失效，采用以下规则：

-   只扩展逻辑有效范围，且原有坐标到 Page 的映射不变：LayoutEpoch 保持；
-   追加内容落在新的 Page 坐标：只新增对应 PageVersion；
-   追加内容落在已有尾 Page：为尾 Page 创建新的
    PageVersion，保留未修改区域；
-   Shape 改变同时导致 Page 坐标解释、Stride 或映射变化：LayoutEpoch
    递增；
-   不能证明旧 Page 映射兼容时，不得直接复用旧 PageVersion。

这是通用矩阵增长场景下的重要约束。

------------------------------------------------------------------------

# 7. PageMap：逻辑 Page 索引结构

## 7.1 PageMapRoot

SegmentVersion 不直接保存可变 Page 字典，而是引用一个不可变 PageMap
Root。

``` text
PageMapRoot:
    page_map_root_id: PageMapRootId
    segment_id: SegmentId
    layout_epoch: LayoutEpoch
    index_format: PageMapFormat
    root_node_ref: PageMapNodeRef
    entry_count: UInt64
```

PageMap 映射：

``` text
PageCoord -> PageVersionId
```

它不保存：

-   GPU 地址；
-   Host 指针；
-   Replica 当前状态；
-   DMA Ticket；
-   Lease；
-   Buffer Slot。

## 7.2 PageMapNode

``` text
PageMapNode:
    node_id: PageMapNodeId
    node_type: INTERNAL | LEAF
    key_range: PageCoordRange
    entries_or_children: ImmutableEntries
    checksum: Optional<Checksum>
```

PageMapNode 不可变。

更新单个 Page 时，创建从叶子到根的新节点路径，未修改的子树继续共享。

## 7.3 V1 索引选择

V1 采用**支持结构共享的持久化 PageMap**。

实现可使用 Persistent B-Tree 或 Persistent Radix Tree，但必须满足：

1.  单 Page 更新不需要复制整个 PageMap；
2.  新旧 PageMap Root 可以同时存在；
3.  未修改子树可以共享；
4.  节点不可变；
5.  PageCoord 查询和范围遍历具有确定语义；
6.  旧 Root 在引用释放前不能回收。

具体树结构属于内部实现细节，可在性能验证后替换。

## 7.4 为什么不使用普通可变 HashMap 作为唯一权威结构

普通可变 HashMap 原地更新会破坏旧 Snapshot 的 Page 映射。

可以使用 HashMap 做运行时缓存，但权威 PageMap
必须支持不可变版本和结构共享。

------------------------------------------------------------------------

# 8. LogicalPageVersion：逻辑内容版本

## 8.1 结构定义

``` text
LogicalPageVersion:
    page_version_id: PageVersionId
    page_key: LogicalPageKey
    logical_extent: Region
    dtype: DType
    payload_format: PayloadFormat
    payload_bytes: UInt64
    checksum: Optional<Checksum>
    created_in_generation: ObjectGeneration
    content_metadata: Metadata
```

## 8.2 PageVersion 的语义

PageVersion 表示某个逻辑 Page 在某个内容版本下的不可变数据。

它不表示：

-   一块固定 HBM 内存；
-   一次 DMA；
-   一次 Kernel；
-   一个永久 Host 指针；
-   一个必须独占的物理 Slab。

## 8.3 PageVersion 与 PageKey

同一个 PageKey 可以对应多个 PageVersion：

``` text
PageKey K
   |
   +--> PageVersion V1  (旧内容)
   |
   +--> PageVersion V2  (新内容)
   |
   +--> PageVersion V3  (再次更新)
```

不同 Manifest 可以分别引用 V1、V2 或 V3。

## 8.4 PageVersion 共享

如果一次更新没有修改某个 Page：

-   新 PageMap 可以继续引用原 PageVersion；
-   不创建重复数据；
-   不要求复制物理内容；
-   旧 Manifest 和新 Manifest 可以共同引用它。

这构成逻辑版本共享的基础。

## 8.5 PageVersion 内容完整性

每个 PageVersion 必须具有完整的逻辑有效区域：

-   Full Overwrite：新数据覆盖全部有效区域；
-   Partial Update：未修改区域必须从有效旧版本 Preserve；
-   Append：新增区域必须初始化，尾 Page 必须正确合并；
-   Resize Grow：新区域按 InitializationPolicy 初始化；
-   Resize Shrink：新 PageMap 不得引用逻辑范围之外的数据。

PageVersion 创建后不得原地修改。

------------------------------------------------------------------------

# 9. RootManifest：对象版本根

## 9.1 结构定义

``` text
RootManifest:
    manifest_id: ManifestId
    object_id: MemoryObjectId
    generation: ObjectGeneration
    parent_manifest_id: Optional<ManifestId>
    object_shape: Optional<Shape>
    segment_refs: Map<SegmentId, SegmentVersionId>
    metadata: Metadata
    manifest_checksum: Optional<Checksum>
```

## 9.2 RootManifest 的职责

RootManifest 定义一个完整、可读的 MemoryObject 版本。

它只引用逻辑对象：

``` text
RootManifest
   -> SegmentVersion
       -> PageMapRoot
           -> PageVersion
```

它不引用易变的物理地址或 Replica 状态。

## 9.3 Manifest 不可变

一旦创建：

-   不允许修改 Segment 引用；
-   不允许修改 PageMap Root；
-   不允许修改 Generation；
-   不允许替换 PageVersion；
-   任何更新都必须创建新的 RootManifest。

## 9.4 多 Segment 原子性

一个对象可以由多个 Segment 组成。

更新其中一个或多个 Segment 时：

1.  创建受影响 SegmentVersion；
2.  未修改 SegmentVersion 继续复用；
3.  创建新的 RootManifest；
4.  完成全部验证；
5.  一次性切换 MemoryObjectControl 的 PublishedRoot。

因此，对外发布单位始终是整个 MemoryObject，而不是单个 Page 或单个
Segment。

------------------------------------------------------------------------

# 10. Replica Catalog：逻辑内容与物理副本

## 10.1 为什么单独建立 Replica Catalog

Manifest 描述"逻辑上是什么"。

Replica Catalog 描述"物理上在哪里"。

两者分离后：

-   HBM Eviction 不改变内容版本；
-   H2D / D2H 不改变 Manifest；
-   同一 PageVersion 可以有多个副本；
-   物理副本可以独立校验和失效；
-   PageVersion 可以在不同存储层之间迁移。

## 10.2 ReplicaRecord

``` text
ReplicaRecord:
    replica_id: ReplicaId
    page_version_id: PageVersionId
    location: ReplicaLocation
    physical_slices: List<PhysicalSlice>
    content_state: VALID | INVALID | UNKNOWN
    lifecycle_state: ACTIVE | RELEASING | RELEASED
    checksum_verified: Boolean
    creation_ticket_id: Optional<TicketId>
    last_access_epoch: Optional<UInt64>
    metadata: Metadata
```

`content_state` 表示内容是否可用；`lifecycle_state`
表示物理副本是否正在被管理或释放。两者不能合并成一个含义不清的 Dirty
标志。

## 10.3 ReplicaLocation

V1 至少区分：

``` text
HBM(device_id)
HOST_PAGEABLE(node_id)
HOST_PINNED_STAGING(node_id, staging_pool_id)
```

注意：Pinned Staging
通常是有界、短生命周期的传输缓冲区，不应自动视为长期权威副本。

未来可扩展：

``` text
SSD(storage_id)
REMOTE(storage_id)
```

## 10.4 Replica 有效性

Replica 只有在以下条件都满足后才可标记 VALID：

1.  传输或写入已真实完成；
2.  对应 Event 已进入成功终态；
3.  PageVersion 身份匹配；
4.  AllocationGeneration 匹配；
5.  必要校验通过；
6.  内容覆盖完整。

仅仅成功分配内存或提交 DMA 不代表 Replica 有效。

## 10.5 Replica Catalog 索引

至少支持：

``` text
PageVersionId -> Set<ReplicaId>

ReplicaId -> ReplicaRecord

AllocationRef -> Set<ReplicaId>
```

这些索引可以是派生缓存，但权威记录必须保证版本和 Allocation 引用一致。

------------------------------------------------------------------------

# 11. PhysicalAllocation 与 PhysicalSlice

## 11.1 PhysicalAllocation

``` text
PhysicalAllocation:
    allocation_id: AllocationId
    allocation_generation: AllocationGeneration
    pool_id: PoolId
    memory_tier: MemoryTier
    device_id: Optional<DeviceId>
    backend_handle: BackendOpaqueHandle
    capacity_bytes: UInt64
    alignment_bytes: UInt64
    allocation_state: RESERVED | ACTIVE | RETIRING | RELEASED
```

`backend_handle` 只能由相应 Backend 使用，不能作为跨模块逻辑身份。

## 11.2 AllocationRef

``` text
AllocationRef:
    allocation_id: AllocationId
    allocation_generation: AllocationGeneration
```

任何 Lease、Ticket、PhysicalSlice 对 Allocation 的引用都必须携带
AllocationGeneration。

## 11.3 PhysicalSlice

``` text
PhysicalSlice:
    allocation_ref: AllocationRef
    offset_bytes: UInt64
    length_bytes: UInt64
```

## 11.4 多对多关系

不允许假设：

``` text
1 Logical Page = 1 Physical Allocation
```

正确关系可以是：

-   一个 Allocation 承载多个 Page 的 Slice；
-   一个 Replica 由多个 Slice 组成；
-   一个 PageVersion 在 HBM 和 Host 各有一个 Replica；
-   一个 PageVersion 在 HBM 迁移期间同时存在源和目标副本。

## 11.5 Allocation 回收

Allocation 进入 RETIRING 前必须确认：

-   无有效 Page Lease；
-   无活动 DMA Ticket；
-   无未完成 Kernel Event；
-   无 Buffer / Replica 仍引用；
-   无其他后端操作仍可能访问；
-   AllocationGeneration 与待释放引用一致。

释放后再复用槽位时必须增加 AllocationGeneration。

------------------------------------------------------------------------

# 12. Snapshot 与引用模型

## 12.1 SnapshotRecord

``` text
SnapshotRecord:
    snapshot_id: SnapshotId
    object_id: MemoryObjectId
    generation: ObjectGeneration
    manifest_id: ManifestId
    lifecycle_state: ACTIVE | CLOSING | CLOSED
    created_at_epoch: UInt64
```

Snapshot 固定一个 RootManifest，不跟随当前 PublishedRoot 变化。

## 12.2 Snapshot 引用

Snapshot 至少持有：

-   RootManifest 引用；
-   该 Manifest 可达的 SegmentVersion / PageMap / PageVersion
    的逻辑可达性。

Snapshot 不需要为每个 Page 单独复制数据。

## 12.3 Snapshot 释放

Snapshot 关闭后：

-   释放对 RootManifest 的 Pin；
-   允许 GC 重新计算可达对象；
-   不代表相关 Page 的物理副本立即释放；
-   如果还有其他 Manifest 或 Transaction 引用，逻辑数据继续保留。

------------------------------------------------------------------------

# 13. Transaction 与 Candidate 数据模型

## 13.1 TransactionRecord

``` text
TransactionRecord:
    transaction_id: TransactionId
    object_id: MemoryObjectId
    base_generation: ObjectGeneration
    base_manifest_id: ManifestId
    candidate_generation: ObjectGeneration
    candidate_manifest_id: Optional<ManifestId>
    transaction_state: TransactionState
    write_set: RegionSet
    preserve_set: RegionSet
    allocation_set: RegionSet
    delete_set: RegionSet
    active_task_ids: Set<TaskId>
    candidate_page_versions: Set<PageVersionId>
    error: Optional<GMMRError>
```

## 13.2 Candidate 构建

Candidate 不修改 Base：

``` text
Base RootManifest (immutable)
          |
          v
    Candidate Builder
          |
          +--> 新 PageVersion
          |
          +--> 新 PageMap Path
          |
          +--> 新 SegmentVersion
          |
          +--> Candidate RootManifest
```

未修改的 PageMap 子树、SegmentVersion 和 PageVersion 可以共享。

## 13.3 Candidate Generation

V1 单写事务下：

\[ CandidateGeneration = BaseGeneration + 1 \]

Candidate 未发布前，对普通 Snapshot 不可见。

Rollback 后 Published Generation 不变。下一个成功事务仍从当前 Published
Generation 递增。

## 13.4 Commit 的必要条件

-   所有必要 Task 完成；
-   所有输出 PageVersion 覆盖完整；
-   Candidate Manifest 引用有效；
-   必要 Replica 达到 PersistenceRequirement；
-   所有 Candidate WRITE Lease 释放；
-   相关 DMA / Kernel Event 终态成功；
-   Base Manifest 仍是当前 Published Root；
-   Manifest 校验通过。

## 13.5 原子发布

唯一对外发布动作是：

``` text
CAS(
    expected = BasePublishedRoot,
    desired  = CandidatePublishedRoot
)
```

成功后新 Root 可见。

失败时不得覆盖其他已发布版本，返回 TRANSACTION_CONFLICT。

## 13.6 Rollback

Rollback 只处理 Candidate：

-   停止新任务提交；
-   排空已提交异步操作；
-   失效不完整 Candidate Replica；
-   释放 Candidate Lease 和 Buffer；
-   删除 Candidate Root 的逻辑引用；
-   保留 Base Root；
-   将无引用 Candidate 数据交给 GC。

------------------------------------------------------------------------

# 14. Task、Lease、Ticket、Buffer 和 Event 的引用

这些对象属于执行生命周期，不属于长期逻辑存储模型。

## 14.1 TaskRecord

``` text
TaskRecord:
    task_id: TaskId
    transaction_id: TransactionId
    input_page_versions: Set<PageVersionId>
    output_page_versions: Set<PageVersionId>
    dependency_ids: Set<TaskId>
    task_state: READY | ADMITTED | SUBMITTED | COMPLETED | FAILED | CANCELLED
```

Task 绑定逻辑 PageVersion；真正执行时再创建物理 Execution Binding。

## 14.2 PageLeaseRecord

``` text
PageLeaseRecord:
    lease_id: LeaseId
    page_version_id: PageVersionId
    replica_id: ReplicaId
    allocation_ref: AllocationRef
    owner_task_id: TaskId
    access_mode: READ | WRITE
    executor_type: CPU | DMA | KERNEL
    state: ACTIVE | RELEASING | RELEASED
    completion_event_ids: Set<EventId>
```

## 14.3 TransferTicketRecord

``` text
TransferTicketRecord:
    ticket_id: TicketId
    attempt_id: AttemptId
    page_version_id: PageVersionId
    source_replica_id: ReplicaId
    destination_replica_id: ReplicaId
    source_allocation_ref: AllocationRef
    destination_allocation_ref: AllocationRef
    completion_event_id: EventId
    state: CREATED | RESERVED | SUBMITTED | COMPLETED | FAILED
```

## 14.4 BufferSlotRecord

``` text
BufferSlotRecord:
    slot_id: BufferSlotId
    slot_generation: UInt64
    allocation_ref: AllocationRef
    capacity_bytes: UInt64
    owner_task_id: Optional<TaskId>
    active_lease_ids: Set<LeaseId>
    pending_event_ids: Set<EventId>
    state: FREE | RESERVED | FILLING | READY | CONSUMING | PRODUCING | WRITEBACK
```

## 14.5 EventRecord

``` text
EventRecord:
    event_id: EventId
    operation_id: OperationId
    allocation_refs: Set<AllocationRef>
    related_ticket_id: Optional<TicketId>
    related_task_id: Optional<TaskId>
    state: PENDING | SUCCEEDED | FAILED
```

## 14.6 释放原则

CPU 侧函数返回、DMA 提交成功或 Kernel Launch
返回，都不代表设备已停止访问资源。

只有 Event 进入终态并且相关引用释放后，才能回收 Allocation 或 Buffer。

------------------------------------------------------------------------

# 15. 引用图与垃圾回收

## 15.1 两种不同的引用

GMMR 必须区分：

### Logical References

决定逻辑内容是否仍然需要保留：

-   当前 Published Root；
-   活动 Snapshot；
-   活动 Transaction Base；
-   Candidate Root；
-   其他被显式保留的版本引用。

### Physical Pins

决定物理副本或 Allocation 是否仍然能被释放：

-   Page Lease；
-   DMA Ticket；
-   Kernel Event；
-   Buffer 引用；
-   Backend 正在执行的操作。

逻辑引用和物理 Pin 不能用一个计数器代替。

## 15.2 逻辑可达性

从以下 Root 开始：

``` text
Current Published Root
Active Snapshot Roots
Active Transaction Base Roots
Active Candidate Roots
Explicitly Retained Roots
```

遍历：

``` text
RootManifest
  -> SegmentVersion
      -> PageMap Nodes
          -> PageVersion
```

不可达的逻辑对象可以进入 Logical GC 候选集合。

## 15.3 Physical GC

某个 PageVersion 逻辑上不可达后：

1.  检查是否还有活动 Lease / Ticket / Event；
2.  检查 Replica 是否仍被其他运行时任务使用；
3.  检查 PersistenceRequirement 是否已满足；
4.  释放或标记 Replica；
5.  等待 Allocation 不再被任何 Slice 引用；
6.  释放 PhysicalAllocation；
7.  增加后续槽位复用的 AllocationGeneration。

## 15.4 两阶段回收

``` text
LOGICAL UNREACHABLE
        |
        v
   GC CANDIDATE
        |
        v
CHECK PHYSICAL PINS
        |
   +----+----+
   |         |
   v         v
PINNED     UNPINNED
   |         |
   v         v
DEFER      RELEASE REPLICA
             |
             v
      RELEASE ALLOCATION
             |
             v
       SLOT REUSABLE
```

## 15.5 禁止的错误

-   Snapshot 仍引用时删除 PageVersion；
-   DMA 未完成时释放目标 Allocation；
-   Kernel 未完成时回收输入 Page；
-   只因为 Page 不在当前 Manifest 就立即释放；
-   仅根据 Host 指针存在就认为 Host Replica 有效；
-   只根据引用计数缓存而不验证 Generation / AllocationRef。

------------------------------------------------------------------------

# 16. 对象关系与数据流示例

## 16.1 初次创建矩阵

``` text
Create MemoryObject
       |
       v
Create SegmentDescriptor
       |
       v
Create initial PageVersions
       |
       v
Create PageMapRoot
       |
       v
Create SegmentVersion
       |
       v
Create RootManifest G0
       |
       v
Publish Root G0
```

## 16.2 修改一个 Page

假设矩阵有四个 Page，只有 Page 2 被修改：

``` text
Manifest G0
  |
  +-- Page 1 -> V1
  +-- Page 2 -> V2
  +-- Page 3 -> V3
  +-- Page 4 -> V4

Update Page 2

Manifest G1
  |
  +-- Page 1 -> V1   (共享)
  +-- Page 2 -> V5   (新版本)
  +-- Page 3 -> V3   (共享)
  +-- Page 4 -> V4   (共享)
```

G0 和 G1 同时存在时，V1、V3、V4 被两个版本共享；V2 只被 G0 引用；V5 被
G1 引用。

## 16.3 HBM 到 Host 迁移

``` text
PageVersion V5
       |
       v
Replica Catalog
       |
       +--> HBM Replica R1
       |
       +--> Host Replica R2
```

迁移成功后可以释放 HBM Replica R1，但 V5、Manifest G1 和 PageMap
均不改变。

## 16.4 Append 跨越尾 Page

假设原 Shape 末尾落在 Page 3 的中间：

-   Page 1、Page 2 不变；
-   Page 3 创建新 PageVersion，保留原有有效区域并追加新数据；
-   Page 4 作为新 Page 创建；
-   PageMap 新 Root 只修改 Page 3 和 Page 4 的映射；
-   新 SegmentVersion 更新 Shape；
-   如果坐标映射未变，LayoutEpoch 保持；
-   新 Root Manifest 原子发布。

## 16.5 Rollback

``` text
Published G0
    |
    +---- Candidate G1
              |
              +--> New PageVersion V5
              +--> New PageVersion V6
              +--> Candidate Manifest M1
              |
              +--> Kernel Failure
              |
              v
           Rollback
              |
              +--> G0 remains Published
              +--> V5/V6 become GC candidates
              +--> unfinished replicas invalidated
```

------------------------------------------------------------------------

# 17. 必须维持的不变量

这些不变量是后续单元测试和 GPU 集成测试的依据。

## 17.1 逻辑身份不变量

1.  MemoryObjectId 在对象生命周期内稳定；
2.  PageVersionId 唯一标识不可变逻辑内容；
3.  PageVersion 不包含永久物理地址；
4.  HBM / Host 迁移不改变 PageVersionId；
5.  Allocation 复用不改变逻辑 Page 身份。

## 17.2 版本不变量

6.  已发布 RootManifest 不可变；
7.  已发布 PageVersion 不可变；
8.  新版本通过新的 RootManifest 发布；
9.  Snapshot 固定一个 Manifest；
10. 未修改 Page 可以跨 Manifest 共享；
11. 失败事务不能改变 PublishedRoot。

## 17.3 布局不变量

12. PageCoord 只能在指定 LayoutEpoch 下解释；
13. Page Mapping 必须确定；
14. 逻辑有效区域必须完整覆盖；
15. Padding 不属于逻辑有效内容；
16. 未证明映射兼容时不得跨 LayoutEpoch 直接复用 PageKey。

## 17.4 物理资源不变量

17. Replica 必须指向有效 PageVersion；
18. Replica VALID 必须有完成和校验依据；
19. AllocationRef 必须包含 AllocationGeneration；
20. 一个 Allocation 的容量只能在资源账本计数一次；
21. Allocation 释放前必须没有活动物理 Pin；
22. 旧 Event 不得更新新 Allocation 的状态。

## 17.5 事务不变量

23. 每个 Object V1 最多一个写事务；
24. Published Page 不允许原地写；
25. Candidate 输出必须完整；
26. Commit 必须检查 Base Root；
27. 多 Segment 更新通过单个 Root 原子发布；
28. Rollback 必须保留 Base Published Root。

## 17.6 回收不变量

29. 逻辑不可达不代表物理可立即释放；
30. 逻辑 GC 与物理 GC 分离；
31. Snapshot / Transaction / Reader 引用释放前不能删除逻辑版本；
32. Lease / Ticket / Event 终态前不能复用物理资源。

------------------------------------------------------------------------

# 18. V1 最小实现对象清单

不应一次性实现所有未来扩展。V1 最小对象如下。

  优先级   对象                          V1 是否必须    原因
  -------- ----------------------------- -------------- -------------------------------
  P0       MemoryObjectControl           必须           管理稳定身份和 Published Root
  P0       SegmentDescriptor             必须           定义逻辑分区
  P0       RootManifest                  必须           定义完整发布版本
  P0       SegmentVersion                必须           保存 Shape / Layout / PageMap
  P0       PageMapRoot / Node            必须           支持 Page 映射和版本共享
  P0       LogicalPageVersion            必须           表示不可变逻辑内容
  P0       ReplicaRecord                 必须           区分逻辑数据与物理副本
  P0       PhysicalAllocation / Slice    必须           真实内存管理
  P0       SnapshotRecord                必须           固定读取版本
  P0       TransactionRecord             必须           Candidate / Commit / Rollback
  P0       AllocationLedger              必须           预算和资源核算
  P1       PageLeaseRecord               GPU 阶段必须   保护异步访问
  P1       TransferTicketRecord          GPU 阶段必须   管理 DMA 生命周期
  P1       BufferSlotRecord              GPU 阶段必须   有界缓冲和安全复用
  P1       EventRecord                   GPU 阶段必须   真实完成状态
  P2       Durable Journal Record        暂不要求       Process Crash Recovery 后置
  P2       Remote Replica                暂不要求       远程存储后置
  P2       Multi-GPU Replica             暂不要求       多 GPU 后置
  P2       Dynamic Segment Split/Merge   暂不要求       V1 可使用固定逻辑分区

------------------------------------------------------------------------

# 19. 关键设计决策与需要特别防止的过度设计

## 19.1 不要把每个概念都实现成独立服务

上面的对象是语义边界，不代表必须创建大量独立进程或 Manager。

V1 可以是一个 Library 内部的若干模块和结构体。

## 19.2 不要过早实现 SSD 和远程副本

先完成 HBM + Pageable Host + 有界 Pinned Staging。

在 Host-resident 语义正确之前，不要宣称持久化或崩溃恢复。

## 19.3 不要为了 Page 共享引入复杂内容寻址

V1 的共享依据是 Manifest 复用同一个 PageVersionId。

内容哈希去重属于可选优化，不是版本共享的前提。

## 19.4 不要为每个 Segment 建立独立物理 Pool

Segment 是逻辑对象。物理 Pool 由 Runtime / Backend 管理。

## 19.5 不要把 PageMap 更新做成全量复制

局部更新应支持持久化索引的结构共享，否则 Page 数量增大后，更新一个 Page
也可能需要复制大量元数据。

## 19.6 不要让引用计数成为唯一正确性依据

可以使用引用计数加速 GC，但必须能根据 Manifest、Snapshot、Transaction
和物理活动引用验证安全性。

## 19.7 不要把 Shape 变化等同于 LayoutEpoch 必然变化

只有坐标解释或 Page Mapping 改变时才递增
LayoutEpoch。纯逻辑范围扩展可以在映射保持兼容时复用既有 Page。

------------------------------------------------------------------------

# 20. Core Data Model 验收测试

## 20.1 对象与版本

-   [ ] 创建一个 MemoryObject；
-   [ ] 创建一个 Segment 和初始 Manifest；
-   [ ] Commit 后 ObjectGeneration 正确递增；
-   [ ] Snapshot 固定旧 Manifest；
-   [ ] 新 Manifest 发布后旧 Snapshot 仍能读取旧内容；
-   [ ] 失败事务不改变 PublishedRoot。

## 20.2 PageMap 与共享

-   [ ] 一个 Segment 可以映射多个 Page；
-   [ ] 修改单 Page 产生新 PageVersion；
-   [ ] 未修改 PageVersion 在新旧 Manifest 间共享；
-   [ ] PageMap 通过结构共享创建新 Root；
-   [ ] 旧 PageMap Root 在旧 Snapshot 结束前保留。

## 20.3 Shape 与 Layout

-   [ ] 固定 Shape 全量更新；
-   [ ] Append 新 Page；
-   [ ] Append 修改尾 Page；
-   [ ] 纯 Shape 扩展且映射不变时 LayoutEpoch 保持；
-   [ ] Layout 改变时 LayoutEpoch 递增；
-   [ ] Resize Shrink 后新 Manifest 不引用越界 Page；
-   [ ] Padding 不被读取为有效矩阵数据。

## 20.4 Replica 与 Allocation

-   [ ] 一个 PageVersion 可有 HBM 和 Host 两个 Replica；
-   [ ] HBM Eviction 不改变 Manifest；
-   [ ] 未完成 DMA 的目标 Replica 不标记 VALID；
-   [ ] Allocation 可承载多个 PhysicalSlice；
-   [ ] 一个 Replica 可跨多个 Slice；
-   [ ] Allocation 复用后 Generation 递增；
-   [ ] 旧 Event 无法修改复用后的 Allocation 状态。

## 20.5 Transaction 与 GC

-   [ ] Partial Update 保留未修改数据；
-   [ ] Candidate Rollback 保留 Base；
-   [ ] 多 Segment Commit 只发布一个 Root；
-   [ ] Snapshot 引用阻止旧版本 GC；
-   [ ] Lease / Ticket / Event 阻止物理 Allocation 回收；
-   [ ] 逻辑 GC 和物理 GC 分阶段执行。

------------------------------------------------------------------------

# 21. 尚待实现时确定的细节

以下内容不应阻止核心模型冻结，但必须在对应模块实现前明确：

  项目                需要确定的内容
  ------------------- --------------------------------------------
  PageMap 实现        Persistent B-Tree 或 Radix Tree 的具体选择
  ID 编码             UUID、整数或复合类型
  Manifest 序列化     内存结构与未来持久化格式
  Checksum            CRC、xxHash 或其他校验策略
  Replica Catalog     哈希索引、分层索引和并发保护
  Allocation Pool     Slab / Buddy / 自定义分配器
  GC 调度             同步回收还是后台批量回收
  Snapshot 生命周期   显式 close 与 RAII / context manager
  元数据缓存          Manifest / PageMap / Replica 的缓存策略
  Page Size           按 Adapter、Layout 和硬件选择的策略

任何实现选择都不能破坏第 17 节的不变量。

------------------------------------------------------------------------

# 22. 与前两份主文档的关系

-   《项目完整需求与设计备份
    v1.0》定义项目目标、研究范围和完整系统设计；
-   《GMMR Interface Specification
    v1.0》定义模块职责、公共接口和执行协议；
-   本文件《Core Data Model
    v1.0》定义核心对象、字段、引用、生命周期和回收不变量。

三份文档的关系：

``` text
Project Master Backup
          |
          v
Interface Specification
          |
          v
Core Data Model
          |
          v
Implementation / Conformance Tests
```

若本文件与 Interface Specification 在 Shape / LayoutEpoch
的细节表述上存在差异，以本文件的精确定义作为后续修订依据，并同步修订
Interface Specification：

**LayoutEpoch 只在坐标解释或 Page Mapping 语义改变时递增；纯逻辑 Shape
扩展若不改变既有映射，可以保留 LayoutEpoch。**

------------------------------------------------------------------------

# 23. 最终结论

GMMR 的核心数据模型必须严格分离：

1.  MemoryObject 的稳定身份；
2.  RootManifest 的已发布版本；
3.  SegmentVersion 的逻辑布局版本；
4.  PageVersion 的不可变逻辑内容；
5.  Replica 的物理副本状态；
6.  PhysicalAllocation 的实际内存分配；
7.  Lease / Ticket / Event 的异步生命周期。

其中最重要的关系是：

``` text
MemoryObject
    |
    v
Published RootManifest
    |
    v
SegmentVersion
    |
    v
Persistent PageMap
    |
    v
LogicalPageVersion
    |
    v
Replica Catalog
    |
    v
PhysicalSlice
    |
    v
PhysicalAllocation
```

这个模型使 GMMR
可以在不改变逻辑矩阵身份的前提下，执行分页、迁移、版本共享、局部更新、事务发布和物理回收。

**最终目标仍然不变：不同矩阵记忆通过统一 Contract
接入同一套管理器，不需要为每一种矩阵重新实现分页、物理驻留、数据迁移和版本事务。**

**当前状态：** Core Data Model v1.0
已形成设计基线候选。只有通过对象模型单测、A/B/C
Conformance、异步生命周期测试和真实 GPU
资源测试后，才能宣称模型与实现完整成立。
