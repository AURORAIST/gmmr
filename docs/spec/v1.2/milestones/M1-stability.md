# M1 详细设计：稳定性修复

**目标版本：** 1.1.1
**关闭验收行：** C-27、C-28、C-29、C-62
**关闭规范问题：** Q1、Q2
**前置：** 无（不依赖其他里程碑）
**约束：** 不新增公开 API、不改任何 Stable 签名、不改执行模型。

---

## 0. 决策

| 编号 | 问题 | 决议 | 理由 |
|---|---|---|---|
| Q1 | 是否保留 `PageCache` 的"外部直接创建副本"兼容分支 | **删除** `PageCache.read_if_resident` 中的兼容分支；`HostStore.create_host_replica` 保留为 Experimental 原语 | 该分支无内部调用方，且是无法前进的循环来源；缓存只服务自己管理的副本，不变量更简单 |
| Q2 | 元数据预算按条目还是字节 | **条目**，公式改为 `PageVersion + Manifest + Segment + ObjectRecord` | 字节口径需要精确估算 Python 对象开销，误差更大且不稳定；条目数可解释、可复现 |

两个决议都写进 CHANGELOG 的 1.1.1 条目；Q1 影响 Experimental 行为，需要迁移说明（若外部确实依赖，改为调用 `PageCache.insert`）。

---

## 1. PageCache 死循环

### 1.1 现状

`storage.py` 的 `PageCache.read_if_resident`：命中路径正常；未命中时进入"兼容分支"，扫描 `host_store.catalog` 找同类副本，然后在

```python
while self._resident and self._resident_bytes + replica.byte_length > self.capacity_bytes:
    self._evict_one()
```

中等待腾出空间。`_evict_one()` 在所有常驻页都被 pin 时返回 `False`，循环条件不变 → 持锁自旋。已用最小场景复现（2 秒不返回）。

### 1.2 设计

1. 删除兼容分支（从 `if replica is not None:` 到该分支结束）。未命中一律 `miss_count += 1; return None`。
2. `PageStore.read_page` 的既有回退逻辑不变：缓存未命中 → 从 `DiskStore` 读 → `cache.insert`（`insert` 内部已正确处理"全部 pin"的情况：直接放弃缓存并返回）。
3. `insert` 的容量循环增加显式不变量：`_evict_one()` 返回 `False` 时立即 `return None`，并在调试断言中断言 `_resident_bytes <= capacity_bytes or 未发生淘汰`。

### 1.3 失败路径

- 外部副本存在但不在缓存：不失败，按未命中处理。
- 磁盘也没有该 PageVersion：由 `DiskStore.read_page` 抛 `DataUnavailable`（既有行为）。

### 1.4 测试

| 用例 | 断言 |
|---|---|
| `test_external_host_replica_is_not_served_by_cache` | 直接 `host_store.create_host_replica` 后，`cache.read_if_resident` 立即返回 `None`，不进入循环 |
| `test_all_pinned_cache_read_returns_miss_without_spinning` | `_evict_one` 被替换为计数桩并返回 `False`；调用返回 `None`，且桩调用次数为 0（兼容分支已删除）或 1（若保留探测） |
| `test_insert_gives_up_when_everything_is_pinned` | 既有行为回归：`insert` 返回 `None`，`used_bytes` 不超容量 |

回归：`test_step4_working_set` 全量必须通过；若有用例依赖兼容分支，改写为通过 `PageCache.insert` 构造驻留状态。

---

## 2. 元数据预算重复计数

### 2.1 现状

`runtime.py::_check_metadata_room`：

```python
entries = page_version_store.count() + manifest_store.manifest_count() \
        + sum(1 + len(segment.page_map) for segment in manifest_store.all_segments())
```

`segment.page_map` 的每个条目就是一个 PageVersion，已被 `page_version_store.count()` 计过，导致约 2 倍高估。

### 2.2 设计

```python
def _metadata_entry_count(self) -> int:
    return (self.page_version_store.count()
            + self.manifest_store.manifest_count()
            + self.manifest_store.segment_count()
            + self.object_store.count())
```

- 口径写进规范 §5.2：一个 PageVersion 计 1，一个 Manifest 计 1，一个 SegmentVersion 计 1，一个 ObjectRecord 计 1；PageMap 条目不重复计。
- 准入流程不变：先尝试 `collect_garbage()`，仍不满足才抛 `ResourceBudgetExceeded`。
- 清理分支（`_check_metadata_room` 在 `_metadata_lock` 内）保持；`collect_garbage` 会重新取同一把 RLock。

### 2.3 兼容性

预算变得更宽松，属于"以前被错误拒绝的操作现在成功"，不破坏已有调用方。需要在 CHANGELOG 说明"有效容量约为旧版本的 2 倍"。

### 2.4 测试

| 用例 | 断言 |
|---|---|
| `test_metadata_budget_counts_each_identity_once` | 构造 `cached_metadata_entries = pages + 1` 的预算，能创建 1 页矩阵；`pages` 个 Page 时成功，超过时抛 `ResourceBudgetExceeded` |
| `test_metadata_budget_still_rejects_unbounded_growth` | 反复提交产生新 Manifest，最终被拒绝且旧版本仍可读 |

---

## 3. DiskStore 容量检查

### 3.1 设计

`DiskStore.create_disk_replica` 在写文件前，持 `_pack_lock` 计算 `self.used_bytes + array.nbytes`（`used_bytes` 是 RLock 可重入属性），超过 `capacity_bytes` 抛 `ResourceBudgetExceeded`。

- 检查必须在临时文件创建之前，避免留下半成品。
- `used_bytes` 已包含 `_pack_bytes` 与逐页文件大小，口径与 packed 路径一致。
- 临时文件写入失败仍走既有 `finally: temporary_path.unlink`。

### 3.2 测试

| 用例 | 断言 |
|---|---|
| `test_disk_replica_respects_storage_capacity` | 容量 1 页，写 2 页 → 第二次 `ResourceBudgetExceeded`，无残留文件 |
| `test_disk_capacity_released_after_discard` | 丢弃后同等大小可再次写入 |

---

## 4. staging 用量口径

### 4.1 设计

- `PackedStagingStore` 增加只读属性 `disk_bytes`：`self._disk.used_bytes`（或 pack 大小之和，取实现上更便宜者）。
- `StreamingExecutionReport` 增加带默认值的字段 `staging_disk_bytes: int = 0`（Stable 类型只增不改，允许）。
- `region_execution._RegionExecutor.report` 与 `streaming.py` 的报告构造都填该字段。
- `docs/standalone.md` 的"重复改写产生中间区段"说明补一句：报告中的 `staging_disk_bytes` 反映包含中间区段的真实占用。

### 4.2 测试

| 用例 | 断言 |
|---|---|
| `test_staging_disk_bytes_includes_intermediate_extents` | 同一 Page 两次 partial write 后，`report.staging_disk_bytes >= 2 * page_bytes`，而 `staging.used_bytes == page_bytes` |
| `test_staging_disk_bytes_zero_for_sequential_store` | 非 packed 路径字段为 0 或与暂存文件总量一致 |

---

## 5. 异常收敛

### 5.1 规则

1. `except Exception: pass` 在库代码中**禁止**。
2. 允许的三种形态：
   - 清理失败必须汇总为字符串，进入 `cleanup_errors`（提交路径）或报告字段（执行路径）；
   - Event 查询失败必须走保守路径（设备同步或隔离），并把失败原因记入统计或报告；
   - 错误链转换：`raise NewError(...) from exc`。
3. `except BaseException` 仅允许在"必须释放临时资源再原样重抛"的位置，且必须在 `finally` 中完成释放。

### 5.2 具体修改点

| 位置 | 现状 | 改为 |
|---|---|---|
| `overlap.py::_launch_tile` 的清理块 | 三层 `except Exception: pass` | 收集到 `self._cleanup_errors: list[str]`，每条形如 `f"{stage}: {type(exc).__name__}: {exc}"` |
| `overlap.py` 主失败路径 | 忽略 `_release_failed_readbacks` 返回值 | 把返回值与清理异常并入 `_cleanup_errors`，随 `StreamingResult.report.cleanup_errors` 返回 |
| `residency.py::PageDeviceLease.close` | 捕获后 `raise` | 保持重抛，但在重抛前把原因附加到 `manager` 的最近错误计数/日志 |
| `lifecycle.py::_run_reclamation` | `except Exception` 回退状态后重抛 | 保持；补一句注释说明这是"回退到可重试状态"的显式语义 |
| `storage.py::PageStore.read_page` 的 `MemoryError` | `pass` | 保留（缓存是 best-effort），但改为 `logger.debug` 并计入 `cache_insert_skip_count` |

### 5.3 测试

| 用例 | 断言 |
|---|---|
| `test_overlap_cleanup_failure_is_reported` | 注入关闭失败，`result.report.cleanup_errors` 非空且包含失败阶段名 |
| `test_no_silent_pass_remains` | 静态检查脚本（M2 接入 ruff 后由 `BLE001`/自定义规则承担；M1 先用 grep 断言无 `except Exception:\n\s*pass`） |

---

## 6. 逐文件变更清单

| 文件 | 变更 |
|---|---|
| `gmmr/storage.py` | 删除兼容分支；`insert` 循环加显式退出；`create_disk_replica` 容量检查；`PageStore.read_page` 增加统计 |
| `gmmr/runtime.py` | `_metadata_entry_count` 新口径 |
| `gmmr/staging.py` | `PackedStagingStore.disk_bytes` |
| `gmmr/streaming.py` | `StreamingExecutionReport.staging_disk_bytes` 字段与填充 |
| `gmmr/region_execution.py` | 报告填充新字段 |
| `gmmr/overlap.py` | 清理错误汇总到报告 |
| `tests/test_step4_working_set.py` 等 | 新增用例；如依赖旧兼容分支则改写 |
| `CHANGELOG.md` | 1.1.1 条目 |

## 7. 测试计划

1. 新增 10 条用例（见各节表格）。
2. 全量 `python -m unittest discover -s tests` 必须 211 + 10 通过、跳过数不变。
3. 用最小复现脚本确认兼容分支删除后不再挂起。

## 8. 风险

| 风险 | 应对 |
|---|---|
| 外部调用方依赖缓存兼容分支 | Experimental 语义，CHANGELOG 给迁移示例：改用 `PageCache.insert` |
| 元数据预算放宽导致内存实际增长 | 条目口径本就是近似；在 M3 的基准中记录峰值 RSS |
| 报告新增字段影响下游 dataclass 比较 | 新增字段带默认值，保留位置参数兼容 |

## 9. 退出标准

- C-27、C-28、C-29、C-62 转 ✅ 并写明测试名。
- 无公开签名变化（`StreamingExecutionReport` 仅新增带默认值字段）。
- 测试全绿；`grep` 检查无新增 `except Exception: pass`。
