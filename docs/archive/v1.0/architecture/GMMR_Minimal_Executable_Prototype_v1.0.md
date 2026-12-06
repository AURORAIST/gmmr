# General Matrix Memory Runtime（GMMR）

# Minimal Executable Prototype：最小可运行原型规范 v1.0

**所属项目：** General Matrix Memory Runtime\
**上位文档：**《项目完整需求与设计备份》\
**接口规范：**《GMMR Interface Specification》\
**数据模型：**《GMMR Core Data Model》\
**实施架构：**《GMMR MVP Architecture》\
**执行规范：**《GMMR Execution Specification》\
**文档类型：** Minimal Executable Prototype / Implementation Blueprint\
**版本：** 1.0\
**状态：** 原型实施基线候选\
**范围：** 最小数据结构、模块 API、CPU Reference Runtime、A/B/C
Conformance、有限工作集模拟\
**明确排除：**
多用户公平性、租户配额、分布式存储、SSD、Multi-GPU、学习型调度

------------------------------------------------------------------------

# 0. 本文目的

前四份文档已经定义了 GMMR
的需求、接口、数据模型、模块架构和执行协议。本文件不再扩展顶层设计，而是将其收敛为可以交给实现
Agent 的最小实施规范。

本阶段要解决的问题是：

> 用一套尽可能小、职责清楚、能够被测试的实现，证明不同矩阵记忆形式可以共用同一套逻辑分页、版本、事务和资源管理机制。

本文件明确：

1.  V0 原型需要实现哪些类；
2.  每个类拥有和不拥有的职责；
3.  模块之间的 API；
4.  Create / Read / Update / Append / Commit / Rollback 的伪代码；
5.  A/B/C 三类矩阵如何共用同一个 Runtime；
6.  如何用 CPU Reference 验证数据语义；
7.  如何模拟有界 GPU 工作集；
8.  通过什么测试后才进入真实 CUDA 实现。

**本文是实现规范，不代表这些功能已经写入代码或通过测试。**

------------------------------------------------------------------------

# 1. 原型范围与实现策略

## 1.1 原型分两层

### V0-A：Logical Reference Runtime

首先实现：

-   MemoryObject；
-   Descriptor / Layout；
-   Logical Page；
-   PageVersion；
-   PageMap；
-   Manifest；
-   Snapshot；
-   Transaction；
-   Host Storage；
-   CPU Read / Update；
-   Commit / Rollback；
-   Append / Resize；
-   Garbage Collection。

目标是证明逻辑数据和版本生命周期正确。

### V0-B：Bounded Working-Set Simulator

在 V0-A 之上增加：

-   ExecutionTile；
-   WorkingSetPlan；
-   有界 DeviceBufferPool；
-   Tile Load / Execute / Writeback；
-   单 Buffer Sequential Streaming；
-   峰值资源统计；
-   故障注入。

目标是证明执行调度遵守给定的设备内存预算。

**V0-B 使用 CPU 计算，但用一个有容量上限的 DeviceBufferPool
模拟设备工作集。它验证计划和生命周期，不等于真实 GPU HBM / DMA 验收。**

### 后续阶段

-   V1：真实 CUDA Materialized Execution；
-   V2：真实 CUDA Sequential Streaming；
-   V3：异步 DMA、双缓冲和重叠执行；
-   V4：MemT Adapter 与真实 Kernel。

不在 V0 中提前实现所有 CUDA 优化。

## 1.2 语言策略

原型首先以 Python + NumPy 实现 Reference
Semantics，目的是快速验证对象关系、事务和执行行为。

这不冻结最终生产 Core 的语言或
ABI。待语义和接口稳定后，再决定将哪些路径移入 C++ /
CUDA。不要为了提前确定语言而同时维护两套不一致的核心实现。

## 1.3 V0 明确不做

-   不实现多用户调度、公平性和 Tenant 配额；
-   不实现 SSD、Remote Storage；
-   不实现进程崩溃恢复；
-   不实现多 GPU；
-   不实现预测型预取；
-   不实现复杂 LRU；
-   不实现 Delta Chain / 多层差分合并；
-   不自动推导任意算法的数学分解；
-   不在一个阶段同时实现完整 C++ Core、Python Core 和 CUDA Core。

------------------------------------------------------------------------

# 2. V0 的核心设计边界

## 2.1 一个 Core，多个 Adapter

A/B/C 不是三种 Manager，而是三种工作负载：

``` text
A: Fixed Shape + Full Overwrite
B: Growing Shape + Append / Resize
C: Sparse / Partial Update
             |
             v
      Different Adapter
             |
             v
       Same GMMR Core
             |
     +-------+-------+
     |       |       |
   Page    Version Transaction
   Manager Manager  Manager
     |       |       |
     +-------+-------+
             |
         Storage
             |
        CPU Runtime
```

Adapter 可以不同，Core 不得按工作负载复制。

## 2.2 三种粒度必须分离

  概念                        负责什么                     是否绑定物理地址
  --------------------------- ---------------------------- ------------------
  Logical Page                逻辑数据组织和版本映射       否
  Physical Extent / Replica   数据实际存放位置             是
  Execution Tile              一次合法计算需要处理的区域   否

一个 Page 可以被多个 Execution Tile 分批处理；一个 Execution Tile
也可以读取多个 Page。

## 2.3 通用性边界

GMMR 通用管理：

-   对象与逻辑布局；
-   Page Mapping；
-   版本与 Snapshot；
-   物理副本和驻留；
-   更新事务；
-   工作集预算；
-   执行资源生命周期。

Adapter 提供：

-   算子输入和输出区域；
-   Read / Write / Preserve 集合；
-   合法 Tile 分解；
-   跨 Tile 依赖；
-   归约和递推约束；
-   数值正确性策略；
-   CPU Reference Operator。

GMMR 不承诺自动把任意算法变成可流式算法。若 Adapter
无法给出合法分解，Runtime 必须拒绝该 Streaming Plan 或选择完整驻留模式。

------------------------------------------------------------------------

# 3. V0 数据模型

V0 支持 rank-N Dense Array。二维矩阵是 rank-2 的常见情况；MemT
的状态可表示为 rank-3 Array。V0 暂不承诺稀疏物理格式、压缩格式或任意
Ragged Tensor。

## 3.1 MatrixDescriptor

``` python
@dataclass(frozen=True)
class MatrixDescriptor:
    dtype: DType
    shape: tuple[int, ...]
    page_shape: tuple[int, ...]
    layout: LayoutDescriptor
    fill_value: object | None = None
```

约束：

-   `len(shape) == len(page_shape) == rank`；
-   所有维度非负；
-   Page Shape 的每一维必须为正数；
-   dtype、维度乘积和字节数计算必须检查溢出；
-   边界 Page 使用有效区域描述，不得把 Padding 当成有效数据。

## 3.2 LayoutDescriptor

``` python
@dataclass(frozen=True)
class LayoutDescriptor:
    layout_id: LayoutId
    axis_order: tuple[int, ...]
    page_shape: tuple[int, ...]
    layout_epoch: int
```

V0 只实现确定性的规则网格映射。逻辑 Page 由坐标元组标识：

``` text
PageKey = (ObjectId, SegmentId, PageCoordinate)
```

例如 rank-2 矩阵，Page 坐标 `(2, 1)` 表示逻辑网格中的第三行、第二列
Page。

Shape 扩展时，如果旧坐标到旧数据的映射不变，则可以保持
LayoutEpoch；若坐标解释或数据映射改变，则必须递增 LayoutEpoch。

## 3.3 MemoryObject

``` python
class MemoryObject:
    object_id: ObjectId
    descriptor: MatrixDescriptor
    published_manifest_id: ManifestId
    state: ObjectState
```

职责：

-   持有对象身份；
-   提供当前 Published Root；
-   管理对象级单写事务入口。

不负责：

-   直接保存 GPU Pointer；
-   执行矩阵算法；
-   自己实现 DMA；
-   自己管理物理 Pool。

V0 每个 MemoryObject 默认包含一个 Segment。保留 Segment 抽象，但不在 V0
实现复杂多 Segment 编排。

## 3.4 PageVersion

``` python
@dataclass(frozen=True)
class PageVersion:
    page_version_id: PageVersionId
    page_key: PageKey
    content_generation: int
    valid_region: Region
    dtype: DType
    content_checksum: str | None
```

PageVersion 表示不可变逻辑内容身份，不包含 GPU 地址。

## 3.5 PageMap

逻辑映射：

``` text
PageKey -> PageVersionId
```

V0 可以用不可变 Mapping / Copy-on-Write Dictionary
实现语义。不要在原型阶段为了持久化树结构引入复杂平衡树。

后续性能版本可以替换成 Persistent Trie / Radix Tree，但必须保持 PageMap
API 和 Snapshot 语义不变。

## 3.6 SegmentVersion

``` python
@dataclass(frozen=True)
class SegmentVersion:
    segment_version_id: SegmentVersionId
    shape: tuple[int, ...]
    layout_epoch: int
    page_map_root: PageMapRoot
```

它描述某个 Generation 下 Segment 的逻辑形状和 Page 映射。

## 3.7 Manifest

``` python
@dataclass(frozen=True)
class Manifest:
    manifest_id: ManifestId
    object_id: ObjectId
    generation: int
    parent_manifest_id: ManifestId | None
    segment_version_id: SegmentVersionId
```

Manifest 是不可变的发布版本。

V0 采用一个 SegmentVersion；未来需要多 Segment 时可以扩展 Manifest
的引用表，不改变 PageVersion 的身份语义。

## 3.8 Physical Replica 与 Host Allocation

``` python
@dataclass
class Replica:
    replica_id: ReplicaId
    page_version_id: PageVersionId
    tier: MemoryTier
    allocation_id: AllocationId
    byte_offset: int
    byte_length: int
    validity: ReplicaValidity
```

``` python
@dataclass
class Allocation:
    allocation_id: AllocationId
    allocation_generation: int
    tier: MemoryTier
    capacity_bytes: int
    state: AllocationState
```

V0 只实现 Host Replica。Replica Catalog 的接口保留 HBM 扩展能力。

## 3.9 Snapshot

``` python
class Snapshot:
    snapshot_id: SnapshotId
    manifest_id: ManifestId
    generation: int
    closed: bool
```

Snapshot 固定一个 Manifest。后续 Commit 不得改变它读取到的内容。

## 3.10 Transaction

``` python
class Transaction:
    transaction_id: TransactionId
    base_manifest_id: ManifestId
    base_generation: int
    candidate_segment_version: SegmentVersion
    state: TransactionState
```

事务拥有 Candidate PageBuild 和 Candidate Manifest，不得直接修改
Published PageVersion。

------------------------------------------------------------------------

# 4. V0 最小模块与类

V0 只实现以下九个核心组件。它们可以在少量 Python
文件中组织，不要求每个类独立一个文件。

  ------------------------------------------------------------------------
  组件                    核心类                  职责
  ----------------------- ----------------------- ------------------------
  Public API              `Runtime`,              对外接口
                          `MemoryHandle`          

  Metadata Core           `ObjectStore`,          逻辑对象和版本
                          `ManifestStore`,        
                          `PageMap`               

  Page Manager            `PageResolver`          Region 到 Page 的映射

  Storage Manager         `HostStore`,            Host 内容和副本
                          `ReplicaCatalog`        

  Transaction Manager     `TransactionManager`    Candidate / Commit /
                                                  Rollback

  Contract Layer          `MatrixAdapter`         工作负载语义和合法分解

  Planner                 `ExecutionPlanner`      Tile、依赖、工作集

  Executor                `CPUExecutor`           Reference 计算

  Resource Pool           `BoundedBufferPool`     模拟有界设备工作集
  ------------------------------------------------------------------------

V0 不需要独立服务进程，不需要 RPC，不需要 Metadata Server。

------------------------------------------------------------------------

# 5. 模块 API

## 5.1 Runtime

``` python
class Runtime:
    def create_matrix(self, descriptor, adapter, initial_data=None) -> MemoryHandle: ...
    def open_matrix(self, object_id) -> MemoryHandle: ...
    def close(self) -> None: ...
    def stats(self) -> RuntimeStats: ...
```

## 5.2 MemoryHandle

``` python
class MemoryHandle:
    def snapshot(self) -> Snapshot: ...
    def read(self, region=None, snapshot=None): ...
    def iter_tiles(self, region=None, snapshot=None): ...
    def begin_transaction(self) -> TransactionHandle: ...
    def descriptor(self) -> MatrixDescriptor: ...
    def close(self) -> None: ...
```

## 5.3 TransactionHandle

``` python
class TransactionHandle:
    def write(self, region, data) -> None: ...
    def append(self, axis, data) -> None: ...
    def resize(self, new_shape, fill_value=None) -> None: ...
    def execute(self, operator_id, bindings) -> ExecutionResult: ...
    def commit(self) -> ManifestId: ...
    def rollback(self) -> None: ...
```

V0 可以先实现同步接口。内部接口仍应保留 ExecutionResult
和状态信息，为后续异步 Backend 做准备。

## 5.4 MatrixAdapter

``` python
class MatrixAdapter:
    def validate_descriptor(self, descriptor) -> ValidationResult: ...
    def plan_update(self, base_descriptor, update_request) -> UpdatePlan: ...
    def plan_read(self, descriptor, region) -> AccessPlan: ...
    def decompose(self, operation, budget) -> DecompositionResult: ...
    def execute_cpu(self, task, inputs, outputs, workspace) -> None: ...
    def numerical_policy(self) -> NumericalPolicy: ...
```

Adapter 不得访问 Runtime 私有 Pool，也不得自行分配长期 Page。

## 5.5 StorageManager

``` python
class StorageManager:
    def create_host_replica(self, page_version, data) -> ReplicaId: ...
    def read_host_region(self, replica_id, region): ...
    def write_host_region(self, replica_id, region, data) -> None: ...
    def clone_host_replica(self, source_replica_id) -> ReplicaId: ...
    def invalidate_replica(self, replica_id) -> None: ...
    def release_replica(self, replica_id) -> None: ...
```

## 5.6 TransactionManager

``` python
class TransactionManager:
    def begin(self, memory_object) -> TransactionHandle: ...
    def prepare_candidate(self, transaction, update_plan) -> None: ...
    def seal_candidate_pages(self, transaction) -> None: ...
    def validate_candidate(self, transaction) -> ValidationResult: ...
    def commit(self, transaction) -> ManifestId: ...
    def rollback(self, transaction) -> None: ...
```

## 5.7 ExecutionPlanner

``` python
class ExecutionPlanner:
    def build_plan(self, operation, adapter, budget) -> ExecutionPlan: ...
    def estimate_working_set(self, plan) -> WorkingSetEstimate: ...
    def validate_plan(self, plan) -> ValidationResult: ...
```

## 5.8 CPUExecutor

``` python
class CPUExecutor:
    def execute_materialized(self, plan, storage) -> ExecutionResult: ...
    def execute_streaming(self, plan, storage, buffer_pool) -> ExecutionResult: ...
```

## 5.9 BoundedBufferPool

``` python
class BoundedBufferPool:
    def reserve(self, size_bytes) -> BufferLease: ...
    def release(self, lease) -> None: ...
    def used_bytes(self) -> int: ...
    def peak_bytes(self) -> int: ...
```

V0 的 BufferLease 是同步模拟资源；真实 CUDA 版本必须扩展为 Event-aware
Lease，不能直接复用同步释放语义。

------------------------------------------------------------------------

# 6. 逻辑 Page 映射

## 6.1 Shape 到 Page Grid

对于 rank-N 矩阵：

\[ Grid_i =
`\left`{=tex}`\lceil `{=tex}`\frac{Shape_i}{PageShape_i}`{=tex}
`\right`{=tex}`\rceil`{=tex} \]

逻辑 Page 坐标：

\[ p_i = `\left`{=tex}`\lfloor `{=tex}`\frac{x_i}{PageShape_i}`{=tex}
`\right`{=tex}`\rfloor`{=tex} \]

Page 内坐标：

\[ o_i = x_i `\bmod `{=tex}PageShape_i \]

边界 Page 的有效尺寸：

\[ Valid_i = `\min`{=tex}(PageShape_i, Shape_i-p_i PageShape_i) \]

V0 使用规则网格，不根据物理地址决定逻辑 Page 坐标。

## 6.2 Region 映射

`PageResolver.resolve(region, descriptor)` 返回：

-   涉及的 PageKey；
-   每个 Page 内的局部 Region；
-   请求区域与 Page 局部区域的映射关系。

若 Region 不连续，返回多个映射片段，不强制合并成一个连续 Buffer。

## 6.3 Page Shape 与 Execution Tile Shape

两者分开配置：

-   Page Shape：逻辑管理、版本和持久化粒度；
-   Execution Tile Shape：一次计算处理的逻辑区域；
-   Transfer Batch：一次传输提交合并的物理范围。

不得把三者绑定成同一个尺寸。

------------------------------------------------------------------------

# 7. Create Matrix 伪代码

``` python
def create_matrix(descriptor, adapter, initial_data):
    adapter.validate_descriptor(descriptor).require_valid()

    object_id = new_object_id()
    segment_id = new_segment_id()

    page_map = {}
    for page_key, valid_region in enumerate_logical_pages(
        object_id, segment_id, descriptor
    ):
        page_data = initialize_page(
            descriptor, valid_region, initial_data
        )

        page_version = create_immutable_page_version(
            page_key=page_key,
            valid_region=valid_region,
            content=page_data,
        )

        replica_id = storage.create_host_replica(
            page_version, page_data
        )

        page_map[page_key] = page_version.id

    segment_version = create_segment_version(
        shape=descriptor.shape,
        layout_epoch=descriptor.layout.layout_epoch,
        page_map=page_map,
    )

    manifest = create_manifest(
        object_id=object_id,
        generation=0,
        segment_version=segment_version,
    )

    publish_initial_manifest(object_id, manifest)
    return MemoryHandle(object_id)
```

要求：

-   所有逻辑 Page 都有明确有效区域；
-   初始数据未覆盖的区域必须按约定初始化；
-   Manifest 发布前所有 PageVersion 和 Host Replica 必须有效；
-   初始化失败时清理未发布 Candidate，不留下半初始化对象。

------------------------------------------------------------------------

# 8. Read 伪代码

``` python
def read(memory, region, snapshot=None):
    snapshot = snapshot or memory.snapshot()
    manifest = manifest_store.get(snapshot.manifest_id)

    descriptor = resolve_descriptor(manifest)
    page_fragments = page_resolver.resolve(region, descriptor)

    output = allocate_host_output(region.shape, descriptor.dtype)

    for fragment in page_fragments:
        page_version_id = manifest.page_map.lookup(fragment.page_key)
        replica = storage.find_valid_host_replica(page_version_id)

        if replica is None:
            raise DataUnavailable(page_version_id)

        page_data = storage.read_host_region(
            replica.id, fragment.local_region
        )
        copy_into_output(output, fragment.output_region, page_data)

    return output
```

Read 不得读取 MemoryObject 的"最新版本"替代 Snapshot 指定版本。

大结果可以通过 `iter_tiles()` 分批返回，避免一次性物化完整输出。

------------------------------------------------------------------------

# 9. Update 统一模型

V0 将更新统一表达为三个区域集合：

``` text
ReadSet      : 计算需要读取的旧数据
WriteSet     : 计算将要产生的新数据
PreserveSet  : Candidate 中必须保留的旧数据
```

对于 Full Overwrite：

``` text
ReadSet     = {}
WriteSet    = EntireTarget
PreserveSet = {}
```

对于 Partial Update：

``` text
ReadSet     = RequiredOldRegions
WriteSet    = ModifiedRegions
PreserveSet = UnmodifiedRegions
```

对于 Append：

``` text
ReadSet     = OldTailRegion（如果追加进入旧尾 Page）
WriteSet    = AppendedRegion + RebuiltTailRegion
PreserveSet = AllOtherOldRegions
```

Adapter 必须给出完整且无歧义的区域语义。

------------------------------------------------------------------------

# 10. Full Overwrite 伪代码

``` python
def full_overwrite(transaction, region, new_data):
    affected_pages = resolve_pages(region)

    for page_key in affected_pages:
        candidate_data = allocate_candidate_page(page_key)

        write_region_into_candidate(
            candidate_data,
            region,
            new_data,
            page_key,
        )

        require_full_valid_coverage(candidate_data)

        page_version = seal_new_page_version(
            page_key, candidate_data
        )

        transaction.candidate_page_map[page_key] = page_version.id
```

Full Overwrite 不读取旧 Page
内容。未被本次更新覆盖的有效区域不得被误认为已初始化。

如果更新区域只覆盖 Page 的一部分，它就不是该 Page 的 Full Overwrite。

------------------------------------------------------------------------

# 11. Partial / Sparse Update 伪代码

V0 采用最简单可靠的 Page-level COW：

``` python
def partial_update(transaction, page_key, update_region, update_data):
    base_page_version = transaction.base_page_map[page_key]

    candidate_data = storage.clone_to_host_candidate(
        base_page_version
    )

    apply_update(
        candidate_data,
        update_region,
        update_data,
    )

    validate_page_coverage(candidate_data)

    new_page_version = seal_new_page_version(
        page_key, candidate_data
    )

    transaction.candidate_page_map[page_key] = new_page_version.id
```

规则：

-   不修改 Base PageVersion；
-   不修改旧 Snapshot 可见数据；
-   只对受影响 Page 创建新版本；
-   未受影响 PageVersion 直接共享；
-   V0 不引入 Delta Chain；
-   稀疏更新先按受影响 Page 分组，再在 Page 内执行局部更新。

这可能产生 Page 内部复制成本，但能建立正确、可测量的基线。

------------------------------------------------------------------------

# 12. Append / Resize 伪代码

``` python
def append(transaction, axis, appended_data):
    old_shape = transaction.candidate_shape
    new_shape = shape_after_append(old_shape, axis, appended_data.shape)

    affected_pages = resolve_append_affected_pages(
        old_shape, new_shape, axis, page_shape
    )

    for page_key in affected_pages:
        if page_key intersects old valid region:
            candidate = clone_old_page_to_host(page_key)
        else:
            candidate = allocate_initialized_page(page_key)

        apply_appended_data_to_candidate(
            candidate, page_key, appended_data
        )

        new_page_version = seal_new_page_version(page_key, candidate)
        transaction.candidate_page_map[page_key] = new_page_version.id

    transaction.candidate_shape = new_shape

    if old_coordinate_mapping_is_unchanged(old_shape, new_shape):
        transaction.layout_epoch = transaction.base_layout_epoch
    else:
        transaction.layout_epoch = transaction.base_layout_epoch + 1
```

V0 的 Append 只支持规则网格布局和明确的追加轴。

Resize Shrink 必须：

-   更新 Shape；
-   删除超出新有效区域的 Page Mapping；
-   对边界 Page 重新构造有效区域；
-   不暴露 Shrink 后越界的数据。

Resize Grow 必须初始化新暴露区域，不能读取未初始化 Host 内存。

------------------------------------------------------------------------

# 13. Commit / Rollback

## 13.1 Commit

``` python
def commit(transaction):
    require(transaction.state == EXECUTING or
            transaction.state == CANDIDATE_BUILDING)

    require_all_candidate_writes_completed(transaction)
    require_all_candidate_pages_sealed(transaction)
    require_no_active_candidate_writer(transaction)

    candidate_segment = build_candidate_segment_version(transaction)
    candidate_manifest = build_candidate_manifest(
        generation=transaction.base_generation + 1,
        parent=transaction.base_manifest_id,
        segment=candidate_segment,
    )

    validate_all_manifest_references(candidate_manifest)

    success = compare_and_swap_published_root(
        expected=transaction.base_manifest_id,
        new=candidate_manifest.id,
    )

    if not success:
        rollback(transaction)
        raise TransactionConflict()

    transaction.state = COMMITTED
    return candidate_manifest.id
```

V0 使用单对象单写事务。CAS 失败必须返回
Conflict，不允许静默覆盖另一个事务的提交。

## 13.2 Rollback

``` python
def rollback(transaction):
    stop_new_candidate_tasks(transaction)
    wait_all_submitted_operations(transaction)

    invalidate_unsealed_candidate_pages(transaction)
    release_candidate_host_replicas(transaction)
    discard_candidate_manifest_references(transaction)

    transaction.state = ABORTED
```

Rollback 不得删除 Base Manifest 或 Base PageVersion。

## 13.3 Snapshot 隔离测试

``` text
Snapshot S0 -> Manifest G0
Transaction T1 builds G1
Commit T1
Snapshot S1 -> Manifest G1

S0.read() must still return G0
S1.read() must return G1
```

------------------------------------------------------------------------

# 14. Sequential Streaming 原型

## 14.1 原型目标

证明：

> 完整逻辑矩阵可以大于模拟设备内存容量；只要 Adapter
> 提供合法分解，且单个最低工作集能够容纳，Runtime 就能在有界 Buffer Pool
> 内完成计算。

## 14.2 关键区别

Streaming 不要求整个 Logical Page 一次性放入模拟设备 Buffer。

Runtime 可以从 Host Replica 读取 Page 的一个 Execution Tile，装入有界
Buffer，再交给 CPU Reference Operator 执行。

## 14.3 ExecutionTile

``` python
@dataclass(frozen=True)
class ExecutionTile:
    tile_id: TileId
    logical_region: Region
    input_regions: tuple[Region, ...]
    output_regions: tuple[Region, ...]
    dependencies: tuple[TileId, ...]
    minimum_working_set_bytes: int
```

## 14.4 Sequential Streaming 伪代码

``` python
def execute_sequential_streaming(plan, host_store, buffer_pool, adapter):
    plan.validate_legal()

    require(
        plan.minimum_working_set_bytes <= buffer_pool.capacity_bytes,
        "Minimum legal working set exceeds budget",
    )

    for task in plan.topological_order():
        wait_for_dependencies(task)

        for input_tile in task.input_tiles:
            buffer = buffer_pool.reserve(input_tile.byte_size)
            host_store.load_region(
                input_tile.page_versions,
                input_tile.logical_region,
                buffer,
            )

            mark_input_ready(buffer)
            task.bind_input(input_tile, buffer)

        output_buffers = reserve_candidate_output_buffers(
            task, buffer_pool
        )

        adapter.execute_cpu(
            task,
            inputs=task.bound_inputs,
            outputs=output_buffers,
            workspace=task.workspace,
        )

        validate_task_outputs(task, output_buffers)

        write_outputs_to_candidate_host_pages(
            task, output_buffers
        )

        release_all_task_buffers(task, buffer_pool)

    return ExecutionResult(success=True)
```

上面的流程是语义伪代码。实现时需要支持输入 Buffer 复用，避免将整个 Task
的所有输入无条件同时装入 Buffer Pool。

如果一个 Task 本身需要多个输入 Tile 同时驻留，Planner
必须把这些输入、输出和 Workspace 一并计入最低工作集。

## 14.5 有界资源不变量

每次 Reserve 前后：

\[ UsedBytes `\leq `{=tex}CapacityBytes \]

每次 Release 后：

\[ UsedBytes `\geq 0`{=tex} \]

任务结束时：

\[ ActiveBufferLeases = 0 \]

执行结束时：

\[ PeakBufferBytes `\leq `{=tex}CapacityBytes \]

## 14.6 不可行计划

如果最低工作集超过 Buffer Pool：

-   在执行前拒绝；
-   返回所需最低字节数；
-   返回当前预算；
-   不得先执行一部分再因资源不足失败；
-   不得把 ILLEGAL / UNKNOWN 分解当作可执行分解。

------------------------------------------------------------------------

# 15. A/B/C 三类 Conformance Adapter

三个 Adapter 只描述不同更新语义，不拥有自己的 Page / Storage /
Transaction Manager。

## 15.1 A：Fixed Matrix + Full Overwrite

工作负载：

-   固定 Shape；
-   固定 Page Layout；
-   全量覆盖更新；
-   普通 Region Read。

验证：

-   Create；
-   Full Overwrite；
-   新旧版本隔离；
-   未修改对象的 Page 共享；
-   Commit / Rollback。

## 15.2 B：Growing Matrix + Append

工作负载：

-   初始 Shape 较小；
-   沿指定轴追加数据；
-   可能重建旧尾 Page；
-   可能创建新 Page；
-   Shape 随 Generation 改变。

验证：

-   Append；
-   尾 Page Preserve；
-   新 Page 初始化；
-   LayoutEpoch；
-   Resize Grow / Shrink；
-   旧 Snapshot 仍看到旧 Shape。

## 15.3 C：Sparse / Partial Update

工作负载：

-   固定或可变 Shape；
-   只修改少量坐标或 Region；
-   同一个 Page 内可能同时存在 Preserve 和 Write。

验证：

-   受影响 Page COW；
-   未受影响 Page 共享；
-   Sparse Index 到 Page 的映射；
-   局部更新正确性；
-   Rollback。

## 15.4 统一性检查

A/B/C 必须使用同一个：

-   Runtime；
-   ObjectStore；
-   PageResolver；
-   PageMap；
-   StorageManager；
-   TransactionManager；
-   Snapshot 实现；
-   Commit / Rollback 实现。

允许不同：

-   Adapter；
-   UpdatePlan；
-   ExecutionPlan；
-   CPU Reference Operator。

如果新增工作负载必须复制一个
Manager，必须先证明现有通用接口缺少什么能力，并优先扩展接口，而不是复制实现。

------------------------------------------------------------------------

# 16. 测试矩阵

## 16.1 Unit Tests

  测试                验证内容
  ------------------- ----------------------------
  Shape / Page Grid   逻辑 Page 数量和边界
  Region Resolver     Region 到 Page 的映射
  PageMap             插入、替换、删除和版本读取
  Manifest            不可变引用
  Snapshot            固定版本
  BufferPool          容量上限和 Lease
  Transaction State   合法状态转换

## 16.2 Conformance Tests

  测试                      A        B          C
  -------------------- ------ -------- ----------
  Create                    ✓        ✓          ✓
  Read                      ✓        ✓          ✓
  Update                 Full   Append    Partial
  Commit                    ✓        ✓          ✓
  Rollback                  ✓        ✓          ✓
  Snapshot Isolation        ✓        ✓          ✓
  Page Sharing              ✓        ✓          ✓
  Resize                  ---        ✓   Optional

## 16.3 Fault Injection

至少注入：

-   Host Page 写入失败；
-   Candidate Page Seal 失败；
-   Manifest 校验失败；
-   Commit CAS 冲突；
-   Buffer Reserve 失败；
-   CPU Operator 抛出异常；
-   中途取消 Transaction。

验证失败后：

-   Base Root 不变；
-   不产生可见的半提交数据；
-   Candidate 资源可释放；
-   Buffer 使用量归零；
-   旧 Snapshot 仍可读。

## 16.4 数值验证

对 A/B/C：

-   与 NumPy 直接计算结果比较；
-   检查边界 Page；
-   检查非整除 Shape；
-   检查零长度和最小维度边界；
-   检查不同 Page Shape；
-   检查不同 Execution Tile Shape。

------------------------------------------------------------------------

# 17. 最小实验设置

V0 先用小规模、可手工检查的数据：

  工作负载   示例 Shape       Page Shape    更新
  ---------- ---------------- ------------- ------------------
  A          512 × 384        128 × 128     全量覆盖
  B          256 × 256 起始   128 × 128     追加 64 行
  C          512 × 512        128 × 128     稀疏修改若干区域
  N-D        8 × 64 × 128     1 × 64 × 32   局部更新

这些只是第一轮正确性用例，不是最终性能参数。

## 17.1 有界 Buffer 实验

设置多个 Buffer Pool 容量：

-   足够容纳完整矩阵；
-   只能容纳一个 Execution Tile；
-   能容纳一个 Tile 加 Workspace；
-   小于最低合法工作集。

验证：

1.  完整矩阵超过 Pool 时，合法顺序 Streaming 可以成功；
2.  Pool 小于最低工作集时，执行前拒绝；
3.  Peak Buffer Bytes 不超过 Pool；
4.  Streaming 结果与 Materialized CPU 结果一致；
5.  Buffer Lease 在每个任务结束后全部释放。

## 17.2 必须记录

-   Logical Matrix Bytes；
-   Logical Page Count；
-   Page Shape；
-   Execution Tile Shape；
-   Buffer Pool Capacity；
-   Peak Buffer Bytes；
-   Host Read / Write Bytes；
-   Page COW 数量；
-   新建 PageVersion 数量；
-   共享 PageVersion 数量；
-   Commit / Rollback 次数；
-   执行时间。

V0 不用这些数据宣称 GPU 性能提升。

------------------------------------------------------------------------

# 18. 代码目录与文件职责

建议原型目录：

``` text
gmmr/
  __init__.py
  runtime.py
  object_store.py
  metadata.py
  page_resolver.py
  storage.py
  transaction.py
  planner.py
  executor.py
  buffer_pool.py
  adapters/
    base.py
    fixed_full.py
    growing_append.py
    sparse_update.py

tests/
  unit/
  conformance/
  fault_injection/
  smoke/

examples/
  fixed_matrix.py
  append_matrix.py
  sparse_update.py
  bounded_streaming.py

tools/
  runtime_inspect.py
  capacity_report.py

docs/
  PROJECT_MASTER.md
  INTERFACE_SPEC.md
  CORE_DATA_MODEL.md
  MVP_ARCHITECTURE.md
  EXECUTION_SPEC.md
  MINIMAL_PROTOTYPE.md

artifacts/
  test-results/
  profiles/
  traces/
```

目录规则：

-   测试代码只放 `tests/`；
-   可重复运行的示例只放 `examples/`；
-   长期诊断工具只放 `tools/`；
-   测试结果、Trace、Profile 放 `artifacts/` 或指定外部目录；
-   临时探针不得留在源码根目录；
-   不把自动生成的快照、缓存和日志提交到源码；
-   `.gitignore` 必须覆盖 Python Cache、pytest
    Cache、临时输出和本地构建产物；
-   清理操作不得删除用户已有数据或未提交源码。

------------------------------------------------------------------------

# 19. V0 实施顺序

## Step 1：Metadata + Page Resolver

实现：

-   ID 类型；
-   MatrixDescriptor；
-   LayoutDescriptor；
-   PageKey；
-   PageVersion；
-   PageMap；
-   SegmentVersion；
-   Manifest；
-   Region Resolver。

退出条件：二维和三维数组的 Page 映射、边界 Region 测试通过。

## Step 2：Host Storage + Snapshot

实现：

-   HostStore；
-   ReplicaCatalog；
-   MemoryObject；
-   Snapshot；
-   Read；
-   PageVersion 不可变。

退出条件：多个 Snapshot 可以稳定读取不同 Generation。

## Step 3：Transaction + A/B/C

实现：

-   Candidate PageBuild；
-   Full Overwrite；
-   Partial Update；
-   Append；
-   Resize；
-   Commit；
-   Rollback；
-   CAS Conflict。

退出条件：A/B/C 在同一 Core 上通过 Conformance Suite。

## Step 4：CPU Sequential Executor

实现：

-   ExecutionTask；
-   Dependency Graph；
-   ExecutionTile；
-   Planner；
-   CPU Reference Operator；
-   Sequential Streaming。

退出条件：完整逻辑矩阵大于 Buffer Pool
时，只要最低合法工作集可容纳，仍可正确执行。

## Step 5：Fault Injection + Engineering Cleanup

实现：

-   故障注入；
-   资源泄漏检查；
-   Smoke 入口；
-   Capacity Report；
-   日志与产物目录规范。

退出条件：重复运行结果稳定，工作区不会被临时产物污染。

## Step 6：真实 GPU Backend 入口审查

在 V0 通过后，再确定：

-   哪些 Storage API 需要 CUDA 实现；
-   BufferLease 如何关联 CUDA Event；
-   Transfer Ticket 如何异步完成；
-   Kernel Binding 如何映射 Physical Slice；
-   哪些接口必须调整，哪些保持不变。

不要在 CPU 原型尚未通过时提前写大量 CUDA 代码。

------------------------------------------------------------------------

# 20. V0 完成标准

只有同时满足以下条件，才能宣布 V0 完成。

## 数据模型

-   [ ] rank-2 / rank-3 Shape 正确；
-   [ ] Page Grid 正确；
-   [ ] 边界 Page 有效区域正确；
-   [ ] PageMap 映射正确；
-   [ ] Manifest 不可变；
-   [ ] PageVersion 不可变。

## 版本与事务

-   [ ] Snapshot 固定 Generation；
-   [ ] Full Overwrite 正确；
-   [ ] Partial Update 正确 Preserve；
-   [ ] Append 正确处理尾 Page；
-   [ ] Resize Grow 初始化新区域；
-   [ ] Resize Shrink 不暴露旧越界数据；
-   [ ] Commit 原子发布；
-   [ ] CAS 冲突可检测；
-   [ ] Rollback 不影响 Base。

## 通用性

-   [ ] A/B/C 共用同一套 Core；
-   [ ] A/B/C 共用同一套 Page Resolver；
-   [ ] A/B/C 共用同一套 Storage；
-   [ ] A/B/C 共用同一套 Transaction；
-   [ ] Adapter 不管理长期 Page Pool；
-   [ ] 新增工作负载只需实现 Contract，或提出可证明必要的 Core
    接口扩展。

## 有界执行

-   [ ] Buffer Pool 有硬容量上限；
-   [ ] Reserve 超预算时拒绝；
-   [ ] 最低工作集可行时 Streaming 成功；
-   [ ] 不可行时执行前拒绝；
-   [ ] Peak Buffer Bytes 不超过容量；
-   [ ] 执行结束后活动 Lease 为零；
-   [ ] Streaming 结果与 Materialized CPU 结果一致。

## 工程质量

-   [ ] Unit / Conformance / Fault Injection 分层；
-   [ ] Smoke 可重复执行；
-   [ ] Debug 和 Profile 输出有固定目录；
-   [ ] 临时文件不污染源码；
-   [ ] README 可独立运行示例；
-   [ ] 不依赖 SGLang / MemT 服务。

------------------------------------------------------------------------

# 21. 交给实现 Agent 的执行要求

实施时必须遵守：

1.  先检查真实 Checkout、分支、Commit 和工作区状态；
2.  不覆盖或清理用户已有修改；
3.  先实现 Step 1，不要一次性生成所有模块；
4.  每个 Step 完成后运行对应测试；
5.  报告新增、修改和删除的文件；
6.  报告测试命令、通过数、失败数和未运行项；
7.  不把 CPU Simulator 的结果描述为真实 GPU HBM 验证；
8.  不把 A/B/C 测试通过描述为支持所有矩阵算法；
9.  如果发现接口矛盾，先报告具体反例和最小修正，不自行扩展一套新架构；
10. 所有 Smoke、Debug、Profile、临时探针统一归档或清理，不污染项目结构；
11. 未经确认不执行破坏性 Git 操作；
12. 每阶段保留可复现的测试结果和实现记录。

------------------------------------------------------------------------

# 22. 本阶段最终结论

V0 的最小目标不是建成完整的高性能 GPU Runtime，而是证明以下闭环：

``` text
Create Matrix
      |
      v
Logical Page Mapping
      |
      v
Host Storage
      |
      v
Snapshot Read
      |
      v
Candidate Update
      |
      v
PageVersion Creation
      |
      v
Atomic Commit
      |
      v
Bounded Sequential Execution
      |
      v
A / B / C Conformance
```

必须坚持：

-   一个 Core，不按矩阵类型复制 Manager；
-   一个逻辑 Page 模型，不绑定物理地址；
-   Page、Physical Extent 和 Execution Tile 分离；
-   一个版本与事务协议；
-   Adapter 描述计算语义，Core 管理数据和资源；
-   CPU Reference 先证明逻辑正确；
-   有界工作集模拟先证明调度约束；
-   真实 CUDA 再证明 HBM、DMA 和异步生命周期；
-   不把尚未实现的能力写成已完成能力。

**V0 的决定性验收：** A/B/C 三类工作负载使用同一个 GMMR Core；在有界
Buffer Pool 下，合法的 Sequential Streaming 能正确执行超过 Pool
容量的逻辑矩阵操作；资源峰值不超预算，事务失败不破坏已发布版本。

**当前状态：** Minimal Executable Prototype v1.0 已形成可交给实现 Agent
的实施规范候选。下一步应按 Step 1 开始实现 Metadata + Page
Resolver，并以测试结果决定是否进入下一步，不再增加宏观架构。
