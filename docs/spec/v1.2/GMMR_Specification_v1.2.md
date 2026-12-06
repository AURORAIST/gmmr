# GMMR Specification v1.2（契约层）

**状态：** Draft，待评审冻结
**适用实现：** `gmmr` 1.1.0 → 1.2.0
**规范用语：** **必须**（MUST）、**应当**（SHOULD）、**可以**（MAY）、**不得**（MUST NOT），按 RFC 2119 解释。
**文档层级：** 本文件是 L1 契约层，只定义跨里程碑稳定的合同。具体算法、数据结构选型和分步实施写在 `docs/ROADMAP.md` 对应的里程碑设计里。

**状态标记：**

- `[现状]` 当前 1.1.0 代码已满足，回归测试覆盖。
- `[待修]` 当前实现不符合本规范，已列入 M1/M2。
- `[目标]` 本规范新增、当前未实现，按里程碑交付。

**与历史文档的关系：** v1.0 的 Interface / Execution / Core Data Model / MVP / Prototype 五份规格已归档到 [`docs/archive/`](../../archive/README.md)。凡与本文件冲突，以本文件为准。

---

## 1. 范围

### 1.1 本规范定义什么

1. 逻辑身份与版本体系，以及哪些对象不可变。
2. 必须始终成立的不变量，以及每条不变量的强制点。
3. 公开 API 的稳定性分级、签名语义、所有权与生命周期规则。
4. 资源预算的计量口径与超限行为。
5. 执行模型的能力矩阵与选择规则。
6. 并发、GC、Lease、Event 的保证与不保证。
7. 存储分层、校验与持久化边界。
8. 验收判据与"完成"的定义。

### 1.2 本规范不定义什么

- 单个里程碑的内部设计（如持久化文件格式、Transfer Batch 合并策略、Adapter SPI 的具体接口形状）。
- 具体记忆算法（MemT 等）的数学语义。
- 跨进程、多租户、多 GPU 调度。
- 性能目标数值（由基准测试记录，不作为契约）。

### 1.3 非目标（v1.2 明确不承诺）

- 崩溃一致性（见 §8.4，M4 才引入）。
- 跨进程共享一个 Runtime 或跨进程发布可见性。
- 任意自定义算子的自动分块；未声明分块合法性的算子必须显式失败。
- 对用户自行分配的 GPU/Host 内存记账。

---

## 2. 术语与身份

### 2.1 对象层级

```text
Runtime
└── MemoryObject（对外表现为 MemoryHandle）
    └── Segment（稳定逻辑身份 segment_id）
        └── SegmentVersion（不可变；含 PageMap 与 MatrixDescriptor）
            └── PageVersion（不可变；逻辑 Page 的一份内容）
                └── Replica（物理副本：SSD / HOST / DEVICE）
```

- **Manifest** 是一个可原子发布的版本根，指向一个 `SegmentVersion`，并带单调递增的 `generation`。
- **Snapshot** 是对某个已发布 Manifest 的稳定引用，是 GC 根。
- **Transaction** 针对一个基线 Snapshot 做 COW 更新，提交时切换对象根。

### 2.2 四种"版本/代"必须区分

| 名称 | 归属 | 语义 | 何时变化 |
|---|---|---|---|
| `content_generation` | PageVersion | 内容版本号 | 每次生成新 PageVersion |
| `layout_epoch` | LayoutDescriptor / SegmentVersion | 布局纪元 | 显式重布局时 |
| `allocation generation` | DevicePool `_Allocation` | 物理分配代号 | 同一偏移被重新分配时 |
| Manifest `generation` | Manifest | 对象版本号 | 每次成功提交 +1 |

ID 一律为字符串、非空、进程内唯一；坐标与形状一律为非负整数元组；`page_shape` 各维必须为正。

### 2.3 状态词

| 状态机 | 取值 | 含义 |
|---|---|---|
| PageVersion 生命周期 | `UNREGISTERED` / `LIVE` / `PENDING` / `RETIRING` / `RECLAIMING` / `RECLAIMED` | 见 §7.4 |
| Device 副本 | `UPLOADING` / `VALID` / `INVALID` / `RELEASED` | `UPLOADING` 期间同步读者必须等待上传 Event |
| Replica 有效性 | `VALID` / `INVALID` / `RELEASED` | `INVALID` 表示校验失败，不得再读 |

---

## 3. 不变量

以下不变量在任何里程碑都不得被破坏。每条给出强制点与验收编号。

| ID | 不变量 | 强制点 | 验收 |
|---|---|---|---|
| I-01 | 已发布 PageVersion 内容不可变；任何更新都产生新 PageVersion | `transaction.py` 提交路径、`PageVersion` 无 setter | C-05, C-08..C-12 |
| I-02 | 提交是单点切换：CAS 之前失败不得改变对象根；CAS 之后不得回退 | `ObjectStore.compare_and_swap_root`、`transaction.py:517-523` | C-13, C-14 |
| I-03 | Snapshot 存续期间读取固定版本；GC 不得回收其可达数据 | `Runtime.collect_garbage`、`SnapshotManager.active_manifest_ids` | C-06, C-07, C-24 |
| I-04 | 未提交的候选数据对外不可见，失败后必须回收 | `Transaction._commit_locked` 异常路径、`PackedStagingStore` | C-14, C-46 |
| I-05 | 预算只覆盖 GMMR 管理的分配；外部分配不在报告内 | `ResourceBudget`、各 stats 定义 | C-44 |
| I-06 | DevicePool 容量固定；分配由 generation 校验，释放后旧句柄失效 | `DevicePool._validate_buffer`、`_finalize_allocation_locked` | C-26, C-27 |
| I-07 | Device 副本只是缓存；逻辑 PageVersion 必须等 PageLease 与其登记 Event 全部完成后才可回收 | `PageDeviceLease.close`、`PageResidencyManager.retire_page_version`、`PageLifecycleManager._claim_reclamation_locked` | C-24, C-30, C-34 |
| I-08 | 同一 Runtime 同一时刻只准入一个计算任务；多个 Runtime 彼此独立 | `Runtime._execution_lock`、`Runtime.map/reduce/create_matrix` | C-44 |
| I-09 | 失败路径必须回滚；CAS 之后的清理失败只能记录，不得让调用方认为未发布 | `CommitResult.cleanup_errors` | C-14 |
| I-10 | 所有读接口返回调用方独占的副本，不得与存储别名 | `HostStore.read_page`、`DiskStore.read_page`、`MemoryHandle.read/iter_pages` | C-17, C-48 |
| I-11 | PageVersion 的 dtype / valid_region / 校验和必须与其内容一致，不一致按损坏处理 | `MemoryHandle._resolve_page_version`、`MemoryHandle.iter_pages`、`DiskStore.adopt_extent` | C-18 |
| I-12 | Host 缓存是 best-effort；权威数据在后备存储，缓存缺失/损坏必须可恢复 | `PageStore.read_page`、`PageCache` | C-17 |
| I-13 | 进程内原子发布 ≠ 崩溃持久化；M4 之前不得对外宣称后者 | 本规范 §8.4 | C-21 |
| I-14 | 预算不足必须显式失败，不得静默降级或部分发布 | `ResourceBudgetExceeded`、`StreamingPlanError`、`DeviceOutOfMemory` | C-44, C-46 |

**已知违反项（M1 修复）：**

- `[待修]` I-12：`PageCache.read_if_resident` 的兼容分支在"所有常驻页都被 pin"时无法前进，会持有缓存锁无限循环。已用最小场景复现。
- `[待修]` I-05/I-14：`_check_metadata_room` 把 PageMap 条目与 PageVersion 各计一次，预算被高估约一倍，导致过早拒绝。
- `[待修]` I-14：`DiskStore.create_disk_replica` 不检查 `capacity_bytes`，非 packed 路径的存储上限只靠调用方事前估算。

---

## 4. 公开 API 契约

### 4.1 稳定性分级

| 级别 | 范围 | 承诺 |
|---|---|---|
| **Stable** | `Runtime`、`MemoryHandle`、`Snapshot`、`Transaction`、`CommitResult`、`MatrixDescriptor`、`LayoutDescriptor`、`Region`、`ResourceBudget`、`RuntimeStats`、`GCReport`、`StreamingExecutor`、`OverlappedStreamingExecutor`、`AffineOperation`、`AddOperation`、`SumReducer`、`StreamingResult`、`StreamingReductionResult`、`StreamingExecutionReport`、`AccessPlan`、`PageMap/PageVersion/SegmentVersion/Manifest`、错误类型 | 1.x 内不删除、不改签名；破坏性变更走 2.0 |
| **Experimental** | `DevicePool`、`DeviceBuffer`、`DeviceLease`、`TorchCudaBackend`、`BytearrayDeviceBackend`、`ManualDeviceEvent`、`CompletedDeviceEvent`、`TorchCudaEvent`、`PinnedHostStagingPool`、`PinnedStagingLease`、`PageResidencyManager`、`PageDeviceLease`、`PageLifecycleManager`、`PageLease`、`HostStore`、`DiskStore`、`PageStore`、`PageCache`、`Replica`、`ReplicaCatalog`、`content_checksum` | 可用于内核开发与调试；小版本内可能调整，调整必须在 CHANGELOG 声明 |
| **Private** | 所有 `_` 前缀成员、`_RegionExecutor`、`_PagePack`、`PackExtent`、`_Allocation`、`runtime._host_window` 等 | 无兼容承诺；跨模块使用属于技术债，见 §4.12 |

### 4.2 `Runtime`

| 接口 | 语义 |
|---|---|
| `Runtime.open(*, device="auto", budget=None)` | 推荐入口。`auto` 选择 `cuda:0`（可用时）否则 `cpu`；自动创建并拥有 DevicePool；Host 工作集取 `(host_payload_bytes - pinned_bytes) // 2` |
| `Runtime(working_set_bytes=..., device_pool=..., owns_device_pool=..., budget=...)` | 低层入口，用于可复现对照；`budget=None` 时关闭受管模式（无 chunk 导入、无 Region 降级） |
| `create_matrix(descriptor_or_array, initial_data=None, *, chunks=None)` | 受管模式下按描述符或数组建矩阵；`chunks` 为 `(Region, array)` 且每项恰好一个逻辑 Page |
| `map(operation, *sources, destination=None, output_descriptor=None, execution="auto", tile_shape=None)` | 单次准入、单次原子发布；返回 `StreamingResult` |
| `reduce(source, reducer=None)` | 默认 `SumReducer`；返回 `StreamingReductionResult` |
| `delete_matrix(handle_or_object_id)` | 删除当前根；被 Snapshot/Lease 引用的数据继续有效 |
| `open_matrix(object_id)` | 取回句柄；不校验是否已删除以外的语义 |
| `attach_device_pool(pool, *, capacity_bytes=None, owns_pool=False)` | 挂接外部池；每个 Runtime 最多一个 |
| `stats()` | 观测快照；只读，不触发回收 `[待修: 需在 M2 纳入 _metadata_lock]` |
| `collect_garbage()` | 以当前根 + 活跃 Snapshot 为根做标记清除 |
| `close(*, wait=False)` | 有活跃 Snapshot / PageLease / 未完成创建时**不得**成功关闭 |

上下文管理器：`Runtime.__exit__` 调用 `close(wait=True)`。`[待修 M2]` 关闭失败不得覆盖 with 块内的原始异常。

### 4.3 `MemoryHandle`

`descriptor()`、`snapshot()`、`begin_transaction()`、`read(region=None, snapshot=None)`、`iter_pages(region=None, snapshot=None)`、`lease_page()`、`prefetch_device_page()`、`lease_device_page()`、`lease_device_page_async()`、`read_device_page()`、`evict_device_page()`、`close()`。

规则：

- 未显式传 `snapshot` 时，方法自行开启并在结束（或生成器耗尽/关闭）时关闭 Snapshot。
- 读取一律返回副本（I-10）；`iter_pages` 的每个 payload 由调用方拥有。
- 整矩阵 `read()` 在受管模式下必须先做 Host 窗口准入，超出则抛 `ResourceBudgetExceeded`，不得部分返回。

### 4.4 `Transaction`

`overwrite(data)`、`append(axis, data)`、`resize(shape, fill_value=0)`、`write(region, data)`、`write_sparse(coordinates, values)`、`read(region=None)`、`commit()`、`rollback()`。

规则：

- `write` 的 `data` 形状必须等于 Region 形状；稀疏坐标必须整型、(nnz, rank)、拒绝重复与越界。
- `append` 只改变一个轴，其余维必须一致；边界 Page 允许重建。
- `resize` 保持秩、保留交集、新增区域用 `fill_value` 填充；收缩时丢弃越界坐标的暂存内容。
- `commit()` 无变更时返回 `committed=False` 且不增加 generation。
- 上下文管理器在未提交时 `rollback()`。
- 提交成功后清理异常记录在 `CommitResult.cleanup_errors`，调用方**不得**因该字段非空而重试写操作。
- `[待修 M2]` 构造期间若 Snapshot 已开而元数据查询失败，必须关闭 Snapshot，不得泄漏根。

### 4.5 `Snapshot`

`close()`；属性 `closed`、`manifest_id`、`generation`、`runtime_id`、`object_id`。关闭后任何读取必须抛 `SnapshotClosed`；跨 Runtime / 跨对象使用必须抛 `SnapshotObjectMismatch`。

### 4.6 执行器

**`StreamingExecutor`**（正确性基线，单 Stream）：`transform(sources, operation, *, destination=None, output_descriptor=None)`、`reduce(source, reducer=None)`。

**`OverlappedStreamingExecutor`**（固定双槽）：同样的两个入口；`reduce()` 明确降级为顺序路径。

算子协议（Experimental）：

- map：`process_tile(inputs, output, workspace, tile, stream) -> None`，必须写入 `output`；
- reduce：`consume_tile(input, workspace, tile, stream) -> Any`，并实现 `combine` / `finalize` / `initial`；
- 自定义算子不得分配未声明的整 Tile 临时区，否则有界保证失效（§5.3）。

### 4.7 设备层（Experimental）

`DevicePool`：`allocate/lease/acquire_lease/release/stats/reap/close/has_lease/has_allocation`；容量固定，首次适配 + 对齐；`DeviceOutOfMemory` 必须带 `requested/free/largest_free_block`。

`DeviceLease`：`view`、`copy_from_host_async`、`copy_to_host_async`、`use_on`、`record_stream`、`track_event`、`retain_until_complete`、`wait_on`、`synchronize`、`close(wait=)`。

`PinnedHostStagingPool`：固定槽数与槽大小；`acquire(timeout=)` 返回 `PinnedStagingLease`；Event 完成前槽位不得复用。

### 4.8 Residency（Experimental）

`PageResidencyManager`：`prefetch/ensure_resident/lease_page/lease_page_async/readback/evict/retire_page_version/stats/reap/close/allocate_workspace_buffer`。

`PageDeviceLease`：`view`（只读）、`use_on`、`wait_ready_on`、`synchronize`、`close(wait=)`；`UPLOADING` 期间同步读者必须先等待上传 Event。

### 4.9 错误模型

| 异常 | 触发条件 |
|---|---|
| `GMMRError` | 基类 |
| `ManifestNotFound` / `PageVersionNotFound` / `ObjectNotFound` / `ReplicaNotFound` | 身份不存在 |
| `DataUnavailable` | 无有效副本或后备文件缺失 |
| `DataCorruption` | 校验和/形状/几何/覆盖率不一致 |
| `SnapshotClosed` / `SnapshotObjectMismatch` / `RuntimeClosed` | 生命周期误用 |
| `ResourceBudgetExceeded` | 预算准入失败 |
| `TransactionConflict` | 基线根已变化 |
| `StreamingPlanError` / `StreamingExecutionError` | 计划不可行 / Tile 执行失败并已回滚 |
| `DevicePoolError` 子类 | 设备层容量、代际、事件、租约状态错误 |

约定：所有错误必须在**分配之前**（可行时）或**发布之前**抛出；已发布后的清理问题只进 `cleanup_errors`。

### 4.10 生命周期规则

- "谁创建谁关闭"：`Runtime.open` 创建的池由 Runtime 关闭；外部注入的池默认不由 Runtime 关闭。
- 关闭顺序：Snapshot → Transaction → PageLease/PageDeviceLease → DeviceBuffer → DevicePool → Runtime。
- `close()` 必须幂等；重复关闭不得抛错。
- 阻塞型关闭（`wait=True`）必须等待已登记 Event；非阻塞关闭只能请求释放。

### 4.11 已废弃用法

无。`[目标 M2]` 引入弃用流程后，任何标注 `Deprecated` 的符号至少保留两个小版本。

### 4.12 分层与私有访问（技术债，M2 收敛）

当前存在跨模块私有访问：`managed.py` 调用 `executor._build_map_plan`、`region_execution.py` 访问 `tx._staged_pages`、`transaction.py` 读 `runtime._host_window`。这些必须收敛为显式内部接口（`gmmr/_internal.py` 或 `__all__` 之外的命名空间），不得出现在 Stable 文档中。

---

## 5. 预算合同

### 5.1 `ResourceBudget`

| 字段 | 默认 | 含义 |
|---|---|---|
| `device_bytes` | 16 MiB | DevicePool 总容量 |
| `host_payload_bytes` | 64 MiB | Host 侧 payload 总预算（= pinned + pageable） |
| `pinned_bytes` | 8 MiB | Pinned staging 子预算；必须小于 `host_payload_bytes` |
| `storage_bytes` | 16 GiB | 本地后备存储总容量（含候选区段） |
| `cached_metadata_entries` | 65,536 | 内存元数据条目上限 |

### 5.2 计量口径

| 资源 | 计入 | 不计入 | 超限行为 |
|---|---|---|---|
| DevicePool | 输入/输出/workspace 的常驻副本与在途缓冲，含对齐空隙 | CUDA context、模型权重、算子内部未声明分配 | `DeviceOutOfMemory` 或 `StreamingPlanError`（规划阶段） |
| Host payload | 缓存 Page、页片段、候选组装、区域 Tile 的 Host 缓冲 | 用户持有的数组、Python 对象开销 | `ResourceBudgetExceeded` |
| Pinned | staging 槽位 | 普通 pageable 内存 | `StreamingPlanError`（双槽预检） |
| 存储 | 已发布 Page、候选区段（含中间区段） | 用户自带文件 | `ResourceBudgetExceeded`，事务中止 |
| 元数据 | Manifest/Segment/PageVersion/PageMap 条目 | 字符串对象的 Python 开销 | `ResourceBudgetExceeded` |

### 5.3 有界性前提

有界保证只在以下条件成立时有效：

1. 算子只写入提供的输出 view，且只使用声明的 `workspace_bytes`；
2. 不绕过 `Runtime`/`DiskStore` 直接向 GPU/Host 分配；
3. 设备端保活由 `DeviceLease` 与其 Event 承担，不由 Python GC 承担。

### 5.4 已知计量缺陷（M1 必须修复）

| 缺陷 | 影响 | 处理 |
|---|---|---|
| 元数据条目重复计数 | 有效预算约为标称值一半 | 改为"PageVersion 数 + Manifest 数 + Segment 数"，PageMap 条目不再单独计 |
| `create_disk_replica` 未检查容量 | 非 packed 路径可越过 `storage_bytes` | 写入前检查，超限抛 `ResourceBudgetExceeded` |
| `PackedStagingStore.used_bytes` 只统计存活条目 | 报告低估实际占用（pack 内中间区段仍占磁盘） | 报告改用 `disk_store.used_bytes` 或单列 `pack_bytes` |
| `PageCache` 兼容分支 | 可能持有缓存锁无限循环 | 参照 `insert()` 检查 `_evict_one()` 返回值；或删除该兼容分支 |

---

## 6. 执行模型

### 6.1 路径选择（受管模式）

```text
map(op, ...):
  1. execution 非法 → ValueError
  2. tile_shape 显式给出 或 输入/输出 page_shape 不一致 → Region 路径（仅内置 affine/add）
  3. execution == "overlapped" 或 (auto 且存在 CUDA 池) → 尝试双槽
     双槽计划失败：显式 overlapped 则报错；auto 则回退
  4. 顺序路径：计划失败则进入 Region 路径
```

**能力矩阵：**

| 场景 | 顺序 | 双槽 | Region | 状态 |
|---|---|---|---|---|
| 对齐完整 Page 的 unary map | ✓ | ✓ | — | `[现状]` |
| 对齐完整 Page 的多输入 map | ✓ | ✓（≤2 输入，tile 内） | — | `[现状]` |
| 不同分页布局的输入 | — | ✗ | ✓ | `[现状]`（仅 affine/add） |
| 单个逻辑 Page 大于 DevicePool | — | ✗ | ✓（子页 + 有界组装） | `[现状]` |
| 分组 Tile（多 Page 合成一个 Tile） | — | ✗ | ✓ | `[现状]` |
| 归约 | ✓ | 降级为顺序 | ✓（仅 SumReducer） | `[现状]` |
| 自定义算子 | ✓（协议） | ✓（协议） | ✗ | `[现状]` |
| halo / 跨 Page 依赖 / gather / 稀疏流式 / 流式 append | ✗ | ✗ | ✗ | `[目标 M6]` |
| 传输批次合并（多区间一次 DMA） | ✗ | ✗ | ✗ | `[目标 M6]` |

### 6.2 Page 与 Tile

- 逻辑 Page 是版本映射与 COW 的单位；执行 Tile 是可调度单位；二者可以不等。
- 分组 Tile 的每个轴必须是 Page 尺寸的整数倍；否则 `StreamingPlanError`。
- 子页 Tile 允许任意正尺寸；输出按完整候选 Page 在有界 Host 窗口内组装。

### 6.3 双槽流水线

固定深度 2：H2D Stream → compute Stream → D2H Stream；同一时刻最多两份在途 Tile 上下文；第三个 Tile 启动前必须完成最老输出。提交仍是单次 Manifest CAS。

### 6.4 数值策略

- 输入/输出 dtype 可以不同；计算在公共 dtype 中进行，写回时只做一次收窄转换。
- 整数仿射保持低位、按 dtype 回绕；整数求和必须精确（不经过 float）。
- 浮点归约使用 float64（复数 float128/128 位实部）部分和，按 Page 顺序合并。
- 改变 Tile 形状、Stream 数或流水线深度不得改变声明的数值规则。

### 6.5 计划产物

`AccessPlan` 必须惰性生成 Tile（不物化全量列表），并给出：`tile_count`、`max_input_page_bytes`、`max_output_page_bytes`、`workspace_bytes`、`minimum_pool_bytes`、`pipeline_depth`。计划不可行必须在创建输出矩阵之前失败。

---

## 7. 并发与所有权

### 7.1 锁层级

| 锁 | 保护对象 | 规则 |
|---|---|---|
| `Runtime._execution_lock` | 一个运行时内的计算准入门 | 长临界区；不得在持有时等待用户回调 |
| `Runtime._metadata_lock` | Object/Manifest/PageVersion 元数据与发布 | 不得在里面做大块 I/O |
| `PageLifecycleManager._lock` | lease/pending/retiring 计数 | 回调在锁外执行 |
| `PageCache._lock` | Host 驻留表与字节计数 | 不得在里面调用可能阻塞的回收 |
| `DevicePool._lock` | 分配表、free ranges、lease、event | Event 查询/同步必须在锁外 |

锁顺序固定为：`_execution_lock` → `_metadata_lock` → 生命周期/缓存/设备锁。**禁止**反向获取。

### 7.2 保证

- 单 Runtime 多线程：一个计算任务与任意多个只读 Snapshot 读取可以并发；计算任务之间串行。
- 多 Runtime：完全独立，无共享全局状态。
- 所有 `close()` 幂等。
- GC 与提交并发时必须保持 I-02、I-03、I-07。

### 7.3 不保证

- 未加锁直接操作内部 store（`PageVersionStore` 等）的线程安全。
- 同一 DevicePool 上多个 Compute Stream 的调度顺序与公平性。
- Python 信号/中断期间的资源回收完整性（`BaseException` 路径只保证尽力而为）。
- `[待修 M2]` `stats()` 与 `MemoryHandle.descriptor()` 的弱一致读；修复前不得宣称强一致。

### 7.4 PageVersion 生命周期

```text
UNREGISTERED --register--> LIVE --retire--> RETIRING --最后一个 lease 关闭--> RECLAIMING --> (回收成功) 移除
                                          \--存在 pending--> 保持 RETIRING，由 GC 重试
PENDING：事务已登记但未发布；此时 GC 不得回收
DEFERRED：仍有活跃 lease 或 Event；记录 reclaim_callback，最后一次释放时执行
```

`retire_page_version` 返回 `RECLAIMED` / `DEFERRED` / `PENDING`；回收回调抛错时必须回退到 `RETIRING` 以便重试，不得静默丢弃。

### 7.5 Device 所有权

- `PageDeviceLease` 同时持有逻辑 PageLease 与物理 DeviceLease；只有当两者都释放且登记 Event 完成后，设备分配才可回收。
- Event 记录失败时必须走保守路径：设备级同步（`synchronize_device`）或保持分配隔离；不得直接释放。
- `PinnedStagingLease` 在上传 Event 完成前不得复用。

---

## 8. 存储与持久化

### 8.1 分层

| 层 | 角色 | 权威性 |
|---|---|---|
| `DiskStore` | 文件后备 | **权威**。已发布 Page 的完整内容 |
| `HostStore` + `PageCache` | 有界 LRU 缓存 | 可丢弃、可恢复 |
| `DevicePool` + Residency | 设备缓存 | 可丢弃；受 Lease/Event 保护 |

### 8.2 校验

- 校验算法：SHA-256，覆盖 Page payload 的全部字节。
- 写入时计算并记录；读取时按需校验，损坏的副本标 `INVALID` 并优先从后备恢复。
- `[待修 M3]` Page 级读取每次重算校验和，全矩阵扫描时 CPU 开销显著；应复用 `verified` 缓存或按代次缓存校验结果。

### 8.3 候选区段与发布

- 每个暂存候选 Page 的 payload 只写入一次；提交时直接引用偏移与校验值，不重读、不复制。
- 发布校验：形状、dtype、校验和、偏移边界必须与 PageVersion 一致，否则 `DataCorruption`。
- 同一候选 Page 被反复改写会产生中间区段；最终只有最后一个内容被发布，中间区段随 pack 释放。
- `[目标 M6]` pack 合并/压缩：在独立预算下合并活跃数据后回收旧 pack。

### 8.4 持久化边界

当前 `DiskStore` 默认使用临时目录，**不 fsync、不写元数据、不提供重启恢复**。任何文档、README、发布说明都不得暗示崩溃一致性。M4 引入显式持久模式后，本规范升级为 v1.3 并新增：

- 候选内容与元数据根的落盘顺序；
- 恢复时允许的状态与丢弃规则；
- 目标文件系统上的崩溃注入验收。

### 8.5 进程内原子性

单矩阵一次提交的可见性切换是原子的；跨对象的多笔提交各自独立，不构成组提交。`[目标 M5]` 组提交根。

---

## 9. 可观测性

四组报告必须自描述口径，不得让调用方猜测：

| 报告 | 必须说明 |
|---|---|
| `RuntimeStats` | 对象/Manifest/PageVersion/副本计数、Host 与磁盘字节、缓存命中、GC 次数、活跃 lease/pending/retiring |
| `DevicePoolStats` | 容量、已分配、峰值、碎片、free block 数、活跃 lease、在途 event、延迟释放量、对齐、后端、设备、关闭状态 |
| `DeviceResidencyStats` | 容量、驻留字节、峰值、上传/回读次数与字节、LRU 命中/淘汰、退休计数 |
| `StreamingExecutionReport` | 算子、Tile 数、输入/输出字节、workspace、最小池需求、峰值池占用、H2D/D2H 字节、staging 峰值、耗时、提交代次、`cleanup_errors`、候选/已发布 payload 字节 |

规则：报告只读、可重复获取、不触发回收；字段口径变化必须在 CHANGELOG 记录。`[目标 M3]` 增加统一 `metrics()` 导出与日志钩子，但不引入常驻后台线程。

---

## 10. 兼容性与发布

1. **语义化版本**：`MAJOR.MINOR.PATCH`。
2. **Stable API**：1.x 内只增不改不删；破坏性变更必须 2.0。
3. **Experimental API**：小版本可调整，但必须写 CHANGELOG 并给迁移示例。
4. **弃用**：标注 → 至少保留两个小版本 → 移除。
5. **版本单一来源**：`pyproject.toml` 的项目版本为唯一权威；`gmmr.__version__` 与根目录 `VERSION` 必须由构建脚本或单一常量生成，不得三处手写。`[待修 M2]`
6. **发布产物**：sdist + wheel；Python 3.10–3.13；Windows 与 Linux；CPU 安装不依赖 torch，CUDA 通过可选依赖组安装。`[目标 M2]`

---

## 11. 验收

### 11.1 验收矩阵

每条能力在 [`Acceptance_Matrix.md`](Acceptance_Matrix.md) 有一行，包含：编号、能力、状态、实现位置、验证用例、目标里程碑。规范条款与矩阵行必须一一对应。

### 11.2 Definition of Done

一个里程碑只有同时满足以下条件才算完成：

1. 该里程碑涉及的规范条款全部有对应实现；
2. 每个新增/修改行为至少有一个回归测试，且失败路径有覆盖；
3. 验收矩阵对应行状态更新，并写明测试名；
4. 文档（规范、README、CHANGELOG）同步更新；
5. CI 在 Windows + Linux、Python 3.10–3.13 上全绿；
6. 无新增 `except Exception: pass`，无未记录的技术债。

### 11.3 环境矩阵

| 环境 | 用途 | 门禁 |
|---|---|---|
| CPU（`BytearrayDeviceBackend`） | 语义、记账、回滚、并发 | 必须全绿 |
| CUDA（真实 GPU） | 异步、pinned、Event、物理重叠 | 发布前必须跑通并记录；本地缺失时跳过但要在 CI 标记 `cuda-pending` |
| Windows / Linux | 文件语义、临时目录、路径 | 必须全绿 |

---

## 12. 未决问题（需在各里程碑设计评审时定案）

| 编号 | 问题 | 归属 |
|---|---|---|
| Q1 | 是否保留 `HostStore.create_host_replica` 兼容分支？保留则必须修死循环，删除则简化缓存不变量 | M1 |
| Q2 | 元数据预算的最终计量口径（条目数 vs 字节数） | M1 |
| Q3 | `Runtime.close` 在仍有资源时的行为：抛错并保留、还是标记 `closing` 延迟回收 | M2 |
| Q4 | 持久化目录布局、元数据格式、恢复策略 | M4 |
| Q5 | 多对象统一发布根的 API 形状（`commit_group` / `Runtime.publish`） | M5 |
| Q6 | Transfer Batch 的合并判据与完成语义 | M6 |
| Q7 | Page 重布局 API（是否暴露 `relayout(descriptor)`）与 `layout_epoch` 语义 | M6 |
| Q8 | Adapter SPI 公开面：`MemoryContract` / `OperatorDescriptor` / `DecompositionPolicy` 是否原样落地 | M7 |
| Q9 | 是否提供异步/重叠 reduce | 待基准证明收益后决定 |
| Q10 | 英文文档与 API 参考的生成方式（手写 vs docstring 抽取） | M2 |

**决议登记：** Q1、Q2 见 [`milestones/M1-stability.md`](milestones/M1-stability.md)；Q3、Q10 见 [`milestones/M2-publication.md`](milestones/M2-publication.md)；Q4 见 [`../v1.3/milestones/M4-durability.md`](../v1.3/milestones/M4-durability.md)；Q5 见 [`../v1.3/milestones/M5-group-commit.md`](../v1.3/milestones/M5-group-commit.md)；Q6、Q7 见 [`../v1.4/milestones/M6-data-movement.md`](../v1.4/milestones/M6-data-movement.md)；Q8 见 [`../v1.5/milestones/M7-adapter.md`](../v1.5/milestones/M7-adapter.md)。Q9 保持开放，由 M6 基准结果决定。
