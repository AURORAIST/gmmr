# M6 详细设计：大数据与依赖算子

**目标版本：** 1.4.0
**关闭验收行：** C-30、C-54、C-55，新增 C-77（重布局）
**关闭规范问题：** Q6、Q7
**前置：** M1（存储计量）、M3（基准与校验缓存）、M4（若开启持久化则 pack 变更必须写日志）
**约束：** 所有新能力都必须保持"计划阶段失败、不产生部分发布"的既有语义。

---

## 0. 决策

| 编号 | 问题 | 决议 |
|---|---|---|
| Q6 | Transfer Batch 合并判据 | 同方向、同 Stream、同 DeviceBuffer、区间相邻、单条 ≤ 1 MiB、批总量 ≤ `min(device_bytes/8, 64 MiB)`；不满足就单独提交 |
| Q7 | 重布局 API 与 `layout_epoch` | `Transaction.relayout(descriptor)`：形状与 dtype 不变，只改 `page_shape`/`layout`，`layout_epoch += 1`；重分页在有界窗口内逐页完成，提交后原子发布 |

---

## 1. Transfer Batch

### 1.1 动机

当前每个 Page 一次 H2D 与一次 D2H，小 Page 时提交开销占比高；`DevicePool` 也没有"批"的概念。目标是把多个连续区间合并为一次 DMA 提交与一个 Event，同时保留每条区间的独立内容身份与失败归属。

### 1.2 数据结构

```python
class TransferEntry:
    direction: Literal["H2D", "D2H"]
    lease_id: str
    device_offset: int
    host_ref: object          # PinnedStagingLease 或 bytearray 视图
    length: int
    status: Literal["PENDING", "SUBMITTED", "DONE", "FAILED"]

class TransferBatch:
    batch_id: str
    stream: object
    entries: list[TransferEntry]
    state: Literal["OPEN", "SUBMITTED", "COMPLETED", "FAILED"]
    event: DeviceEvent | None
```

### 1.3 API（Experimental）

```python
batch = pool.begin_transfer_batch(stream=copy_stream)
batch.copy_to_device(lease, host_view, *, device_offset=0, length=None)
batch.copy_to_host(lease, host_view, *, device_offset=0, length=None)
event = batch.submit()          # 一次性提交；返回完成 Event
batch.status() -> tuple[TransferEntry, ...]
```

- 只有 `OPEN` 状态可以追加条目；`submit()` 之后不可追加。
- 预算：提交前校验 `sum(length) <= batch_limit`，并与 `DevicePool` 空闲字节对照；超限抛 `ResourceBudgetExceeded`。
- 合并：`submit()` 时按 DeviceBuffer 分组，组内按 `device_offset` 排序，相邻且方向相同的条目合并为一次区间拷贝；合并只影响提交次数，不改变 `entries` 的逻辑身份。

### 1.4 失败语义

| 时点 | 行为 |
|---|---|
| 追加条目时越界/已提交 | 立即抛错，批保持 `OPEN`，不产生任何提交 |
| `submit()` 校验失败 | 整批拒绝（`DevicePoolError`），所有条目 `FAILED`，不记录 Event |
| 提交后设备错误 | Event 记录失败 → 走保守同步；相关分配隔离，条目 `FAILED`，不得释放 |
| Event 完成 | 全部条目 `DONE`；上层再释放 staging 与 lease |

- 不做"部分成功"语义：批是提交单位，不是事务单位。

### 1.5 测试

| 用例 | 断言 |
|---|---|
| `test_batch_merges_adjacent_regions` | 3 个相邻区间 → 后端记录 1 次拷贝调用、3 条 entry |
| `test_batch_rejects_non_adjacent_or_cross_buffer` | 不相邻 / 跨 buffer 不合并，提交次数等于条目数 |
| `test_batch_budget_is_enforced_before_submit` | 超限抛 `ResourceBudgetExceeded`，无提交 |
| `test_batch_submit_failure_marks_all_entries_failed` | 注入提交错误，条目全 `FAILED`，分配未释放 |
| `test_batch_event_completion_releases_staging` | Event 完成后 staging 可复用，lease 可关闭 |

---

## 2. 重布局（Relayout）

### 2.1 语义

`Transaction.relayout(descriptor)` 在**不改变逻辑形状与 dtype** 的前提下，把矩阵重新分页：

- 允许改：`page_shape`、`layout.axis_order`、`layout.layout_id`；
- 必须改：`layout_epoch = 旧值 + 1`；
- 不允许：`shape`、`dtype` 变化（分别用 `resize` / 新建矩阵表达）。

### 2.2 算法

```text
1. 预算准入：3 × 新逻辑 Page 最大字节 + scratch ≤ Host 窗口；元数据条目按新 page_count 预估
2. 枚举新网格的每个逻辑 Page（按固定顺序）
3. 对每个新 Page：
     a. 用 PageResolver 把新 Page 区域映射回旧 Segment 的若干片段
     b. 有界缓冲区逐片段读取旧内容（复用 read_into）
     c. 组装完整新 Page，写入事务暂存（packed 或逐页）
4. 新 descriptor（layout_epoch+1）写入新 SegmentVersion
5. commit 原子发布
```

- 旧 PageVersion 不被修改；旧版本由 Snapshot 保留，关闭后 GC 回收。
- 内存上界：同一时刻只持有一个新 Page 的组装缓冲 + 一个读片段。

### 2.3 失败与边界

| 场景 | 行为 |
|---|---|
| 新 `page_shape` 使某个 Page 超过 Host 窗口 | 计划阶段 `StreamingPlanError` |
| 中途读取失败/组装失败 | 事务回滚，旧根不变，候选数据回收 |
| 与 `append`/`resize` 同一事务 | 允许，但 `relayout` 必须最后执行（前置校验：`descriptor.shape` 已定） |
| 元数据条目超预算 | 发布前 `ResourceBudgetExceeded` |

### 2.4 测试

| 用例 | 断言 |
|---|---|
| `test_relayout_preserves_values` | 重布局后全矩阵读取与旧值逐元素相等 |
| `test_relayout_increments_layout_epoch_only` | epoch +1，shape/dtype 不变 |
| `test_relayout_old_snapshot_remains_readable` | 旧 Snapshot 仍按旧分页可读 |
| `test_relayout_rejects_shape_and_dtype_change` | 抛 `ValueError` |
| `test_relayout_failure_keeps_old_root` | 注入读取失败，旧根与旧分页不变 |
| `test_relayout_page_larger_than_pool` | 新 Page 大于池时按计划失败或走子页路径（按实现声明） |

---

## 3. pack 合并与压缩

### 3.1 动机

同一候选 Page 反复改写会在 pack 内留下死区段（M1 已把真实占用暴露为 `staging_disk_bytes`）。长期运行的写入型负载会让 pack 的"死字节比"持续上升。

### 3.2 触发与判据

- 在 `collect_garbage()` 末尾评估；
- 条件：`dead_bytes / pack.size > 0.5` 且 `dead_bytes > 4 MiB`；
- 需要 `2 × live_bytes` 的剩余存储预算，否则跳过并在 stats 记录 `compaction_skipped_count`。

### 3.3 算法

```text
对每个候选 pack（持 _pack_lock 逐 pack 处理，不跨 pack 持锁）：
1. 统计 live extents（被任一可达 PageVersion 引用的 (offset,length)）
2. 新建 pack，按原顺序流式复制 live 区段（scratch 上限 1 MiB）
3. 构建新的 extent 映射与 ReplicaCatalog 条目（偏移更新）
4. durable 模式：fsync 新 pack → 写 journal 检查点 → 再切换内存映射
5. 原子替换 _extents / catalog / _paths
6. 旧 pack 的 published_refs 归零后 unlink
```

- 崩溃恢复：新 pack 若未被检查点引用，启动时按孤儿删除；旧映射仍有效。
- 复制期间读取旧 pack 的并发读者：`_pack_lock` 保护映射；读文件本身在锁外进行，旧文件在引用归零前不删除。

### 3.4 测试

| 用例 | 断言 |
|---|---|
| `test_compaction_reclaims_dead_extents` | 死字节比 > 0.5 时，pack 文件数减少、总字节下降 |
| `test_compaction_preserves_reads_during_copy` | 并发读者全程可读且校验通过 |
| `test_compaction_skips_without_double_space` | 预算不足时跳过并计数 |
| `test_compaction_is_crash_safe_in_durable_mode` | 复制中途崩溃，重启后旧映射完整、新 pack 被清理 |

---

## 4. 依赖型算子

### 4.1 算子协议扩展

```python
class StreamingOperation(Protocol):
    def process_tile(self, inputs, output, workspace, tile, stream) -> None: ...
    def dependencies(self, tile: TileAccess) -> Sequence[Region]: return ()
    def dependency_mode(self) -> Literal["snapshot-input", "previous-output"]:
        return "snapshot-input"
```

- `dependencies(tile)` 返回该 Tile 需要额外读取的**输入区域**（halo/邻居）。
- `dependency_mode="previous-output"` 表示需要同一次执行中已产出的输出（递推型），仅允许在双槽路径使用。
- 未实现这两个方法的算子行为不变（等价于无依赖）。

### 4.2 规划与可行性

```text
1. 生成 Tile 序列（沿用现有惰性迭代）
2. 对每个 Tile 计算依赖闭包：额外 Region 的字节数 + 本 Tile 输入输出 + workspace
3. 可行性：
     - 闭包字节 ≤ PageResidency 容量
     - 任一依赖 Region 必须落在已捕获的 Snapshot 内
     - 依赖图必须无环（构建时检测，发现环直接 StreamingPlanError）
4. 执行：按序列提交；依赖若来自"已产出输出"，要求仍在双槽窗口内，否则失败
```

- 不满足可行性时在创建输出矩阵**之前**失败。
- 跨矩阵依赖、任意 DAG、跨 Tile 全局依赖不在本里程碑。

### 4.3 参考实现：`StencilOperation`

- 3×3 均值/卷积模板，声明 1 像素 halo；
- Tile 形状必须 ≥ 3（否则 `StreamingPlanError`）；
- halo 通过 `MemoryHandle.read(region)` 的有界区域读取获得；
- 边界像素按"截断窗口"处理（`mode="constant"`，常数 0），并在算子文档声明。

### 4.4 测试

| 用例 | 断言 |
|---|---|
| `test_stencil_matches_numpy_reference` | 与 NumPy 直接实现逐元素相等 |
| `test_stencil_halo_works_across_page_boundaries` | 跨 Page 边界的 halo 正确 |
| `test_dependency_closure_rejected_when_too_large` | 闭包超预算，计划阶段失败且未创建输出 |
| `test_cycle_in_dependencies_is_rejected` | 抛 `StreamingPlanError` |
| `test_previous_output_dependency_outside_window_is_rejected` | 双槽窗口外的递推依赖被拒绝 |
| `test_dependent_tile_failure_rolls_back` | 任一 Tile 失败，输出不发布、源不变 |

---

## 5. 验收矩阵更新

| ID | 能力 | M6 后状态 |
|---|---|---|
| C-30 | pack 合并/压缩 | ✅ |
| C-54 | halo／跨 Page 依赖（halo 部分）；gather、稀疏流式、流式 append 仍不在本里程碑 | 🟡（按子项拆行） |
| C-55 | Transfer Batch 合并提交 | ✅ |
| C-77（新增） | 重布局 | ✅ |

> 实施时把 C-54 拆成 C-54a（halo/跨 Page）、C-54b（gather）、C-54c（稀疏流式）、C-54d（流式 append），逐项关闭。

## 6. 非目标

- 任意 DAG 调度、自动依赖推断、跨矩阵依赖。
- gather/稀疏流式/流式 append（若 C-54 子项排期，另写补充设计）。
- 重布局期间的 dtype 转换、形状变化。
- 在线压缩（compaction 只在 GC 或显式调用时执行）。

## 7. 风险

| 风险 | 应对 |
|---|---|
| 批次合并降低错误定位精度 | 保留每条 entry 身份与状态，报告中逐条可查 |
| 重布局的 Host 峰值 | 逐页组装 + 计划阶段字节准入；加入 1 GiB 重布局基准 |
| 压缩与读取并发 | 映射在锁内切换，文件在引用归零后删除；并发读取用例必测 |
| halo 边界语义分歧 | 参考实现明确 `constant/0`，并在 API 文档写明 |

## 8. 退出标准

- C-30、C-55、C-77 转 ✅；C-54 按子项更新。
- 基准新增 `relayout_1gib`、`transfer_batch_16mib`、`compaction_after_rewrites`。
- 所有新能力都有失败路径用例，且计划阶段失败不产生输出。
