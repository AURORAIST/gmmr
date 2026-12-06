# GMMR 项目总设计与进度备份

**项目名称：** Generic Matrix Memory Runtime (GMMR)  
**备份版本：** v1.0.0  
**记录范围：** Step 1 至 Step 4（Overlapped GPU Streaming）  
**文档用途：** 项目总设计、实现状态、验证边界与后续开发的唯一入口备份  
**当前定位：** 通用矩阵 CPU 参考运行时 + 有界 Host 存储 + DevicePool/Lease + Page Residency + 顺序 Streaming + 双缓冲重叠 Map/Update

---

## 0. 当前结论

本备份保留原始设计和初次 CPU 验收记录。RTX 4060 硬件复验、拷贝提交顺序修正、v0.9.1 正确性回归和端到端性能数据见 [VALIDATION.md](VALIDATION.md)。

GMMR 的目标是建立一个独立于具体记忆算法的矩阵记忆管理层。它管理矩阵记忆的逻辑描述、分页、版本、更新、持久化、工作集和物理资源生命周期，而不是把某一种记忆算法的状态结构写死在 Runtime 中。

截至 v1.0.0，已经实现：

1. 通用 rank-N 矩阵描述、逻辑 Page/Tiling、Region/PageResolver 和布局元数据。
2. PageVersion、PageMap、SegmentVersion、Manifest 和 Snapshot。
3. Copy-on-Write 事务、全量覆盖、局部区域写入、稀疏写入、追加和原子 Manifest 发布。
4. 文件后备存储、有界 Host PageCache 和磁盘后备事务 staging。
5. PageLease、Pending Publication、Snapshot-aware GC、延迟回收和 LRU 淘汰保护。
6. 固定容量 DevicePool、对齐子分配、Allocation Generation 和碎片统计。
7. DeviceLease、多 Stream Event 跟踪、跨 Stream 等待和延迟释放。
8. PageVersion -> DeviceReplica 映射、Device LRU、PageDeviceLease 和 GC 联动。
9. 惰性 AccessPlan、单 Stream Sequential Streaming、Page-local map/reduce 和事务写回。
10. 固定容量 PinnedHostStagingPool、异步 H2D/D2H copy API、`UPLOADING -> VALID` 状态转换和上传 Event 生命周期。
11. 双槽 AccessPlan 预算、独立 H2D/Compute/D2H Streams 和 OverlappedStreamingExecutor。
12. 输出仍写入磁盘后备事务 staging，所有 Tile 成功后通过一次 Manifest 原子发布。

但必须区分“实现了重叠执行代码”与“已在真实 GPU 上证明了物理重叠”。当前开发环境是 PyTorch 2.10.0+cpu，CUDA 不可用。因此 v1.0 的 CPU 测试证明了有界 staging 所有权、事件 API、双槽调度、事务正确性和资源记账；**真实 pinned memory、CUDA Stream/Event 顺序、物理 H2D/Compute/D2H overlap 和性能收益仍待 GPU 硬件验收。**

准确描述：

> GMMR v1.0.0 是具备通用矩阵逻辑管理、版本事务、CPU 后备存储、固定容量 DevicePool、Page Residency、顺序 GPU Streaming，以及双槽异步重叠 Map/Update 实现的独立软件包。它已通过 CPU 参考回归，但真实 CUDA 硬件验证尚未完成。它还不是接入 MemT 等生产记忆算法后的最终系统。

---

# 1. 研究目标与范围

## 1.1 要解决的问题

矩阵形式的长期记忆或动态状态不能简单照搬传统 KV Cache 的管理方式。

KV Cache 通常具有较明确的 token/block 追加、前缀复用和生命周期特征；矩阵记忆则可能具有：

- 固定形状或动态增长的形状；
- 全量覆盖、局部区域更新、稀疏更新或追加；
- 多维逻辑坐标与不同物理布局；
- 不同更新范围和更新频率；
- 多个版本同时存在（例如旧 Snapshot 仍在读取，新版本已经提交）；
- 不同物理存储层之间的迁移和驻留；
- 更新失败、并发访问、延迟释放等生命周期问题。

如果直接把某一种算法的状态形式（例如固定的 layer/head/K/V 结构）写入分页管理器，得到的仍然只是该算法的专用实现。

因此，GMMR 的目标是将**记忆内容的数学语义**与**矩阵数据的管理机制**分离。

## 1.2 通用性边界

当前通用核心围绕以下抽象构建：

- Matrix：一个逻辑多维数组；
- Descriptor：矩阵形状、数据类型、Page 形状和布局描述；
- Page：矩阵在逻辑坐标空间中的矩形 Tile；
- PageVersion：某个逻辑 Page 的不可变内容版本；
- SegmentVersion：一个矩阵版本所引用的一组 Page；
- Manifest：一个可原子发布的矩阵内容根；
- Snapshot：对某一 Manifest 版本的稳定读取视图；
- Transaction：对矩阵执行一组更新并提交新版本；
- Storage/Residency：管理 PageVersion 在不同物理层的副本；
- DevicePool：管理固定容量的设备内存区域。

当前 `MatrixDescriptor` 支持 rank >= 1 的多维矩阵，而不是只支持二维矩阵。Page 形状由 `page_shape` 指定，各维可独立分块。已验证 rank-2 和 rank-3 使用路径。

通用性不意味着“任何记忆形式都能不经适配直接使用”。适用对象是能够表示为矩阵/多维数组，并能将读写语义映射到当前事务接口或未来扩展接口的记忆状态。

如果某种记忆不是矩阵、需要复杂对象图、指针追踪、非规则稀疏结构，或者更新具有特殊原子语义，则需要相应 Adapter 或扩展，而不是假设现有矩阵核心自动覆盖。

## 1.3 当前支持的更新模式

A/B/C 三类代表性使用模式通过同一套 Matrix / Page / Transaction Core：

| 类型 | 语义 | 当前实现 |
|---|---|---|
| A | 固定形状全量覆盖 | `overwrite()` |
| B | 沿指定轴追加，可能重建边界 Page | `append()` |
| C | 稀疏点更新和稠密区域更新 | `write_sparse()`、`write(Region, data)` |

这些模式用于证明管理层不依赖某一种更新模式。它们不是对所有可能矩阵更新算法的穷举。当前 GPU Streaming 已支持 page-local map/update；append、sparse 和 cross-Page 更新还没有接入异步重叠执行路径。

---

# 2. 核心设计原则

1. **算法无关：** Runtime 不应把 MemT 的层、头、K/V 维度写死。
2. **逻辑与物理分离：** Page 的逻辑坐标不等于 Host/HBM 中的物理地址。
3. **版本不可变：** 已发布 PageVersion 不应被后续事务原地改写。
4. **事务原子发布：** 新版本准备完整后，再通过 Manifest 切换逻辑根。
5. **按字节管理工作集：** 不能假设 Page 数量等于资源消耗。
6. **正确性优先：** 先保证 Snapshot、回滚、并发和生命周期，再优化传输与 Kernel。
7. **渐进式实现：** CPU 参考语义先行，设备内存和异步 GPU 执行逐层接入。
8. **不重造算法 Kernel：** GMMR 负责记忆数据管理；具体记忆计算由 Adapter/调用方负责。

---

# 3. 总体架构

```text
             Matrix Memory Consumer / Algorithm Adapter
                       (MemT or another matrix memory)
                                    |
                                    v
                         Generic Matrix Runtime
                                    |
        +---------------------------+--------------------------+
        |                           |                          |
        v                           v                          v
 Matrix Descriptor             Transaction Engine           Snapshot
 shape/dtype/page/layout       COW/write/append/sparse       stable root
        |                           |                          |
        +---------------------------+--------------------------+
                                    |
                                    v
                            Logical Page Layer
                                    |
                                    v
                 PageVersion / SegmentVersion / Manifest
                                    |
                                    v
                         Host PageStore / PageCache
                                    |
                                    v
                           PageResidencyManager
                                    |
                                    v
                              DevicePool
                                    |
                                    v
                   DeviceLease / PageDeviceLease / Events
                                    |
                                    v
                    +---------------+---------------+
                    |                               |
                    v                               v
                H2D Stream                      Compute Stream
                    |                               |
                    +---------- Event --------------+
                                    |
                                    v
                              D2H Stream
                                    |
                                    v
                      Pinned Host Staging (bounded)
                                    |
                                    v
                       Disk-backed Transaction Staging
                                    |
                                    v
                         Atomic Manifest Publication
```

图中的 OverlappedStreamingExecutor 当前只覆盖 page-local unary 和 aligned multi-input map/update。Reducer 仍走 v0.9 Sequential 路径。

---

# 4. 逻辑矩阵与分页机制

## 4.1 MatrixDescriptor

当前矩阵描述由以下字段构成：

- `dtype`：数据类型；
- `shape`：逻辑矩阵形状；
- `page_shape`：每个逻辑 Page 在各维的尺寸；
- `layout`：逻辑到布局的元数据，包括 `layout_id`、`axis_order` 和 `layout_epoch`。

逻辑 Page 网格按每维向上取整：

\[
G_i = \left\lceil \frac{S_i}{P_i} \right\rceil
\]

其中 \(S_i\) 是矩阵该维长度，\(P_i\) 是 Page 该维长度。

边界 Page 可以小于标准 Page 尺寸；其有效区域由 `page_valid_region()` 描述。

## 4.2 PageResolver

`PageResolver` 将一个逻辑 Region 解析为一个或多个 Page Fragment，提供：

- 逻辑区域跨 Page 切分；
- Page 坐标定位；
- Page 内局部区域与全局区域的对应；
- 延迟枚举 Fragment，避免必须先物化完整列表。

## 4.3 Page 与 Segment 的区别

- **Page** 是矩阵的逻辑分块与数据访问粒度。
- **SegmentVersion** 是某个矩阵内容版本所引用的一组 PageVersion。
- **Manifest** 是当前可见矩阵版本的发布根。

Page 不负责决定整个矩阵版本是否可见；版本可见性由 Manifest 控制。

---

# 5. 版本、快照与事务

## 5.1 关键元数据

| 对象 | 职责 |
|---|---|
| `PageKey` | 标识一个对象、Segment 和逻辑 Page 坐标 |
| `PageVersion` | 标识不可变 Page 内容版本、校验和及有效区域 |
| `PageMap` | 将 PageKey 映射到 PageVersion ID |
| `SegmentVersion` | 保存矩阵形状、布局版本和 PageMap |
| `Manifest` | 保存对象当前发布版本及其 SegmentVersion |
| `Snapshot` | 固定读取某一个 Manifest 版本 |

PageMap 是不可变映射；更新会生成新的映射版本，而不是原地改写已发布映射。

## 5.2 事务提交

事务主要流程：

1. 读取事务基线 Manifest。
2. 根据更新操作解析受影响的 Page。
3. 对全覆盖 Page 可直接生成新内容；对部分覆盖 Page 读取旧版本并生成新内容。
4. 为候选内容创建新的 PageVersion。
5. 为候选版本创建 SegmentVersion 和 Manifest。
6. 通过对象根版本检查/切换发布新 Manifest。
7. 发布成功后，新 Manifest 成为对象当前根；未修改 Page 可继续引用原 PageVersion。
8. 失败时清理未发布候选，不改变旧根。

## 5.3 Snapshot

Snapshot 固定一个 Manifest ID。即使对象提交了新版本，旧 Snapshot 仍然可以读取旧版本内容。

Snapshot 是逻辑可达性保护，不等于物理 GPU pin。物理访问必须使用 Lease 机制保护。

## 5.4 更新操作

当前事务接口覆盖：

- 固定形状全量覆盖；
- 指定 Region 的稠密写入；
- 稀疏坐标写入；
- 沿指定轴追加；
- 回滚、空操作提交和并发提交冲突处理。

---

# 6. CPU 参考存储与工作集管理

## 6.1 当前层次

```text
              PageStore
                 |
          +------+------+
          |             |
          v             v
       PageCache     DiskStore
       byte-bounded  immutable files
       LRU
          |
          v
       HostStore
       resident NumPy Page payloads
```

- `DiskStore`：CPU 参考实现的不可变 PageVersion 后备存储。
- `HostStore`：管理当前驻留的 Host Page 副本。
- `PageCache`：按字节预算执行 LRU 驻留与淘汰。
- `PageStore`：协调读取、缓存恢复、持久化与副本管理。
- `StagingWorkspace`：事务更新的临时数据工作区，避免把所有 dirty Page 长期堆在 Python 字典中。

## 6.2 已实现的工作集行为

- Host PageCache 有显式字节预算。
- 超预算时按 LRU 淘汰 Host 副本。
- 淘汰不删除 DiskStore 的权威 PageVersion。
- 缓存缺失时从后备存储重新读取并校验 checksum。
- 大于 Cache 容量的 Page 不进入缓存。
- 事务 staging 可使用文件后备，避免更新数据整体堆积在 RAM。
- `iter_pages()` 提供流式 Page 读取接口。

## 6.3 边界

当前 DiskStore 是本地临时文件后备，不是崩溃可恢复的数据库或跨进程持久化元数据服务。Host working-set 字节预算约束的是 PageCache 驻留 Page payload，不等于限制整个 Python 进程 RSS。

---

# 7. Page 生命周期、Lease 与 GC

## 7.1 三种保护

1. **逻辑可达性：** 当前对象根或活跃 Snapshot 是否引用该版本。
2. **Pending Publication：** 新 PageVersion 是否仍属于尚未提交的创建/事务。
3. **物理使用：** 是否存在正在使用 PageVersion 的 PageLease / DeviceLease。

## 7.2 PageLease 与 DeviceLease

- PageLease 保护逻辑 PageVersion，防止后备数据被 GC。
- DeviceLease 保护 DeviceBuffer，防止物理显存分配在 Event 完成前被复用。
- PageDeviceLease 将二者耦合，使逻辑 PageVersion 的释放等待物理 GPU 操作完成。
- `use_on(stream)` 在退出时记录 Event，即使 Python 代码抛异常，也保护已经提交的 GPU 工作。
- Event 记录失败时采用保守设备同步；无法证明完成时保留资源，不冒险回收。

## 7.3 Snapshot-aware tracing GC

强根包括当前 Manifest、活跃 Snapshot 和 Pending Publication。GC 根据 Manifest -> SegmentVersion -> PageMap -> PageVersion 可达性回收不可达版本。

有活动 Lease 的不可达版本进入 RETIRING，拒绝新 Lease，等最后一个物理使用 Event 完成后再回收。

## 7.4 LRU 与 GC 不同

- LRU 淘汰 Host/Device Cache 副本，不改变 PageVersion 的权威后备数据和逻辑身份。
- GC 回收的是已经不可达的 PageVersion 及其后备数据。
- Lease 保护当前正在使用的逻辑版本和物理副本。

---

# 8. DevicePool、Page Residency 与 GPU Streaming

## 8.1 DevicePool

`DevicePool` 在真实 CUDA 后端申请一个连续的 `torch.uint8` backing tensor，再进行内部对齐子分配。

- First-Fit aligned suballocation；
- free range split/coalesce；
- Allocation ID + Generation 防止 stale handle；
- DevicePoolStats 记录容量、峰值、碎片和 deferred release；
- BytearrayDeviceBackend 仅用于确定性 CPU 测试。

## 8.2 DeviceLease 与 CUDA Event

DeviceLease 保护单个 DeviceBuffer。可以跟踪多个 Stream 的 completion Events，支持跨 Stream wait 和延迟释放。

## 8.3 PageVersion Device Residency

PageResidencyManager 维护 PageVersion -> DeviceBuffer 副本映射，提供：

- 字节预算 Device LRU；
- 上传、读回和 checksum 校验；
- PageDeviceLease；
- 与 Snapshot-aware GC 的退休联动；
- 同步 `lease_page()` 和异步 `lease_page_async()`。

异步上传时，replica 先处于 `UPLOADING` 状态；PageResidencyManager 将 H2D staging lease 保留在 replica record 中，直到 upload Event 完成，再将 replica 转为 `VALID`。同步读者遇到正在上传的 replica 必须等待 Event，不能读取未完整数据。

## 8.4 Sequential GPU Streaming（v0.9）

`StreamingExecutor` 以单 Stream 按 Page 顺序执行：

1. AccessPlan 惰性生成 tile 顺序和资源预算。
2. 加载输入 Page 并获取 PageDeviceLease。
3. 从 DevicePool 分配 output/workspace。
4. 执行 page-local operation。
5. 等待 Event 完成后读回 output tile。
6. 将 tile 写入磁盘后备事务 staging。
7. 全部 tile 成功后原子提交 Manifest。

支持 page-local unary map、aligned multi-input map 和 reduction。矩阵完整大小可以超过 DevicePool，但自定义 operation 不得分配未计入预算的 GPU 临时张量。

## 8.5 Overlapped GPU Streaming（v1.0）

`OverlappedStreamingExecutor` 使用固定两槽 pipeline 和三个独立 Stream：

- H2D Stream：从 pinned staging 上传下一 Page；
- Compute Stream：等待上传 Event，执行当前 Tile；
- D2H Stream：等待计算 Event，读回上一 Tile 输出。

最大同时在途 Tile 数固定为 2。启动第三个 Tile 前，必须完成最早的 D2H、把输出写入事务 staging，并回收最早一槽资源。

`PinnedHostStagingPool` 使用固定大小 slots：
- H2D staging slots = `2 * number_of_inputs`；
- D2H staging slots = `2`；
- CUDA 模式使用 pinned CPU `torch.uint8`；
- CPU 测试模式使用 bytearray，只验证有界 slot 所有权，不模拟真实重叠。

AccessPlan 以 pipeline_depth=2 重新计算 DevicePool 与 PageResidency 预算。预算不足时，在创建输出对象或事务前拒绝执行。

## 8.6 v1.0 的明确限制

- OverlappedStreamingExecutor 当前支持 page-local unary map 和 aligned multi-input map/update。
- `reduce()` 仍委托给 v0.9 的顺序实现。
- Halo/cross-Page、global normalization、arbitrary gather、dynamic append 和 sparse streaming 尚未纳入 overlapped path。
- DevicePool 预算不包括 CUDA Context、模型权重、外部应用分配和自定义 operation 的未声明临时张量。
- CPU tests 不证明真实 CUDA overlap 或 speedup。

---

# 9. 当前代码结构

```text
GMMR v1.0.0/
|
+-- gmmr/
|   +-- descriptor.py       # MatrixDescriptor / LayoutDescriptor
|   +-- region.py           # 逻辑 Region
|   +-- page_resolver.py    # Region -> PageFragment
|   +-- metadata.py         # PageKey / PageVersion / PageMap / Manifest
|   +-- metadata_store.py   # 元数据存储
|   +-- snapshot.py         # Snapshot 生命周期
|   +-- transaction.py     # 更新事务、提交、回滚
|   +-- lifecycle.py        # PageLease / PageLifecycleManager
|   +-- storage.py          # HostStore / DiskStore / PageCache / PageStore
|   +-- staging.py          # 文件后备事务 staging
|   +-- pinned_staging.py   # 固定 slot 的 Host pinned staging
|   +-- runtime.py          # Runtime / MemoryHandle / GC / Stats
|   +-- device_pool.py      # DevicePool / DeviceBuffer / CUDA async copy
|   +-- device_lease.py     # DeviceLease / async H2D/D2H / stream-use scopes
|   +-- device_events.py    # CUDA / manual / completed Event abstractions
|   +-- residency.py        # PageResidencyManager / PageDeviceLease
|   +-- streaming.py        # AccessPlan / StreamingExecutor / map / reduce
|   +-- overlap.py          # OverlappedStreamingExecutor
|   +-- errors.py           # 统一异常类型
|
+-- tests/
|   +-- test_step1.py ... test_step9_streaming.py
|   +-- test_step10_overlap.py
|
+-- examples/
|   +-- abcs_quickstart.py
|   +-- bounded_working_set.py
|   +-- page_lifecycle.py
|   +-- device_pool.py
|   +-- device_lease.py
|   +-- page_residency.py
|   +-- sequential_streaming.py
|   +-- sequential_streaming_cuda.py
|   +-- overlapped_streaming.py
|   +-- overlapped_streaming_cuda.py
|
+-- GMMR_PROJECT_BACKUP_v1.0.0.md
+-- STEP4_DESIGN.md ... STEP10_OVERLAPPED_STREAMING_DESIGN.md
+-- MILESTONE_STATUS.md
+-- VALIDATION.md
+-- CHANGELOG.md
+-- README.md
+-- pyproject.toml
+-- VERSION
```

---

# 10. 已完成里程碑

| 阶段 | 交付内容 | 当前状态 |
|---|---|---|
| Step 1 | 通用矩阵描述、逻辑 Page、PageResolver、基础元数据 | 已实现并测试 |
| Step 2（CPU 存储基础） | Page 存储、读取、Snapshot | 已实现并测试 |
| Step 3 | COW 事务、全量覆盖、局部更新、稀疏更新、追加、原子提交 | 已实现并测试 |
| Step 4 | 文件后备、Byte-bounded Host Cache、流式读取和 staging | 已实现并测试 |
| Step 2.1 | Page 生命周期与 Pending Publication | 已实现并测试 |
| Step 2.2 | PageLease、Pin、LRU eviction race protection | 已实现并测试 |
| Step 2.3 | Snapshot-aware GC、延迟回收 | 已实现并测试 |
| Step 2.4 | 固定容量 DevicePool 和 DeviceBuffer 子分配 | 已实现；CPU 测试通过，CUDA 硬件待验收 |
| Step 2.5 | DeviceLease、多 Stream Event、延迟释放和回收 | 已实现；CPU 事件语义通过测试，CUDA 硬件待验收 |
| Step 2.6 | PageVersion Device Residency、Device LRU、PageDeviceLease、GC 联动 | v0.8.0 已实现；CPU 测试通过，CUDA 硬件待验收 |
| Step 3 | AccessPlan、单 Stream Sequential GPU Streaming、map/reduce、事务写回 | v0.9.0 已实现；CPU 测试通过，CUDA 硬件待验收 |
| Step 4 | Pinned staging、异步 H2D/D2H、双槽 Overlapped map/update | v1.0.0 已实现；CPU 协议测试通过，真实 CUDA overlap 待验收 |

---

# 11. 验证记录

## 11.1 v1.0.0 当前环境

- Python：3.13.5
- PyTorch：2.10.0+cpu
- CUDA availability：false
- CUDA device count：0
- CPU backend：BytearrayDeviceBackend
- CPU staging：bytearray fixed slots

## 11.2 当前已执行结果

- Python compile check：PASS
- 完整 unittest：177 tests，PASS
- A/B/C quickstart：PASS
- Bounded working set：PASS
- Page lifecycle：PASS
- DevicePool：PASS
- DeviceLease：PASS
- Page residency：PASS
- Sequential streaming CPU：PASS
- Overlapped streaming CPU：PASS
- Wheel build/install：PASS（独立安装后 overlapped transform smoke PASS）
- ZIP extraction/regression：PASS（177 tests，解压后 CPU 示例 PASS）
- CUDA overlapped example：SKIP（当前环境没有 CUDA）

## 11.3 CPU 测试能证明什么

测试证明了 CPU 参考语义、矩阵版本事务、双槽预算预检、固定 staging slot 所有权、DeviceLease 异步复制接口、CPU 端 H2D/D2H copy contract、输出数值、COW、回滚、Snapshot 稳定性和 DevicePool 资源记账。

## 11.4 CPU 测试不能证明什么

不能证明：
- 真实 pinned Host allocation；
- 真实 non-blocking H2D/D2H；
- 三条 CUDA Stream 的物理调度；
- Event 依赖在硬件上的正确执行；
- H2D/Compute/D2H 实际重叠；
- 性能提升或 GPU 利用率改善；
- DevicePool 以外的全部进程显存受控。

CUDA 验收必须在可用 NVIDIA GPU 上运行：

```bash
python -m pip install -e .
python -m examples.overlapped_streaming_cuda
```

该例使用 2048 x 2048 float32 矩阵（16 MiB）、64 x 64 Page（16 KiB）和 64 KiB DevicePool，对比顺序和重叠执行，检查输出、池峰值和传输指标。它是待执行的硬件验收，不是当前已测得的性能结果。

---

# 12. 当前尚未解决的问题

## 12.1 真实 GPU 硬件验收

首先在用户可用 GPU 上运行 `examples.overlapped_streaming_cuda`，确认：
- CUDA DevicePool allocation；
- pinned staging；
- H2D/Compute/D2H Stream Event 顺序；
- 数值输出；
- DevicePool 和 PageResidency 峰值；
- profiler 中是否真的发生传输/计算重叠。

## 12.2 更丰富的矩阵访问计划

当前 map 只支持相同 shape/page_shape 的对齐多输入 page-local map。尚未覆盖：
- 跨 Page halo/邻域读取；
- 任意 gather/scatter 或非对齐多矩阵访问；
- 需要全局统计量的多阶段归一化；
- append / 动态增长的流式写入；
- 必须让完整矩阵同时参与的算法。

这些情况需要扩展 AccessPlan/Reducer，或由算法 Adapter 提供额外阶段、累积状态或重计算机制。不能为了“通用”而假设任意矩阵算法都天然可分块。

## 12.3 异步 Reduction

v1.0 的 `reduce()` 仍走顺序路径。若后续有明确收益，再定义异步 partial result 和 host/device accumulator 语义。

## 12.4 自定义 Kernel 的资源约束

StreamingOperation 必须使用传入的 output/workspace 视图。若自定义操作在 DevicePool 之外分配整 Tile GPU 临时张量，实际 HBM 使用会超过 AccessPlan 的预算。

## 12.5 算法适配

GMMR 核心不应实现 MemT 专属计算。后续需要一个 Adapter 描述具体记忆状态、读写集合、计算分块合法性和事务提交边界，并复用原有 Kernel。

---

# 13. 后续开发路线

## Step 4 — Overlapped GPU Streaming（已实现，v1.0.0）

已交付：
1. 固定容量 PinnedHostStagingPool；
2. DeviceLease async H2D/D2H；
3. PageResidencyManager.lease_page_async；
4. H2D、Compute、D2H 三 Stream；
5. pipeline_depth=2 的 AccessPlan 双槽预算；
6. 双槽 map/update 和 Event-based deferred release；
7. 输出逐 Page 写入事务 staging，最后原子发布；
8. CPU 示例、CUDA sequential-vs-overlap benchmark、回归测试。

边界：真实 GPU 验收尚未执行；reduction 仍是 sequential；halo/global/append/sparse streaming 不在此版本范围。

## 下一阶段 — GPU Hardware Validation & Profile

不先增加新的抽象模块。先在真实 GPU 上执行 v1.0 的 CUDA benchmark，记录设备、驱动、PyTorch/CUDA 版本、矩阵大小、Page 大小、DevicePool、Pinned staging、顺序/重叠耗时、H2D/D2H bytes 和 profiler 时间线。

若确认 overlap 正常，再依据瓶颈决定是否调整 transfer batching、slot 数、Page 大小或增加异步 reduction。

## 后续 — Rich AccessPlan / Memory Adapter

待基础 GPU 路径经硬件验证后，再支持 halo/cross-Page/global dependencies、动态 append/sparse update 计划，并接入 MemT 或其他矩阵记忆算法。

---

# 14. 阶段交付与验收原则

以后每个阶段必须同时交付：

1. **设计：** 解决什么具体问题，为什么现有机制不够。
2. **接口：** 新模块的输入、输出、所有权和错误语义。
3. **实现：** 可运行源码，不只给伪代码。
4. **测试：** 正常、边界、失败、并发和生命周期测试。
5. **示例：** 最小可复现使用方式。
6. **验证记录：** 明确哪些在 CPU 测过、哪些在真实 GPU 测过。
7. **文档：** 更新本总备份、README、里程碑和 CHANGELOG。
8. **清理：** smoke、debug、临时探针和构建产物统一放置或清理，不污染主代码结构。

没有实际执行的测试不能标记为 PASS；没有真实 GPU 的验证不能标记为 CUDA 验收通过。

---

# 15. 运行与复现

在项目目录下：

```bash
python -m pip install -e .
python -m unittest discover -s tests -v

python -m examples.abcs_quickstart
python -m examples.bounded_working_set
python -m examples.page_lifecycle
python -m examples.device_pool
python -m examples.device_lease
python -m examples.page_residency
python -m examples.sequential_streaming
python -m examples.overlapped_streaming
```

真实 CUDA 验收：

```bash
python -m examples.device_lease_cuda
python -m examples.page_residency_cuda
python -m examples.sequential_streaming_cuda
python -m examples.overlapped_streaming_cuda
```

CUDA 使用要求：
- 安装 CUDA-enabled PyTorch；
- 确认 `torch.cuda.is_available()` 为 True；
- 明确使用目标设备，例如 `cuda:0`；
- 异步 H2D/D2H 必须使用 PinnedHostStagingPool；
- GPU 使用中的 Page/Buffer 必须持有 PageDeviceLease/DeviceLease；
- 不得在 Event 完成前复用 pinned staging slot 或 DevicePool allocation。

---

# 16. 本项目当前最重要的判断

GMMR 已经从“某一种矩阵记忆的分页实现”发展为一个具有独立矩阵描述、逻辑分页、版本事务、CPU 工作集、生命周期、固定容量 DevicePool、Page Residency、Sequential Streaming 和 Overlapped Map/Update 的通用管理层。

v1.0 的 CPU 测试证明了双槽 pipeline 的资源所有权、事务正确性、失败回滚和预算预检；它没有证明真实 CUDA overlap 或性能提升。下一步应先做真实 GPU 硬件验收，而不是继续堆叠更多抽象。

核心发展路径：

**Matrix/Page/Segment → Version/Transaction → Host Working Set → DevicePool/Lease → Page Residency → Sequential Streaming → Overlapped Streaming → Hardware Profile → Rich AccessPlan / Memory Adapter。**

---

**备份结束：GMMR v1.0.0**
