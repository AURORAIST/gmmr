# M3 详细设计：性能与可观测性

**目标版本：** 1.2.x
**关闭验收行：** C-76
**前置：** M2（需要 CI 与文档通道）
**约束：** 不改变数值语义、不改变预算口径、不引入后台线程。

---

## 1. 问题

1. Page 级读取每次重算整页 SHA-256：`HostStore.read_page` 与 `DiskStore.read_page` 无条件校验。全矩阵扫描（`read()` / `reduce()` / GC 后重载）时 CPU 成为瓶颈。
2. 只有 `DiskStore.read_region_into` 有 16 条 `verified` LRU，且作用域是单个执行器，跨操作不复用。
3. 性能数字靠人工写入 `VALIDATION.md`，不可在 CI 复现。
4. 观测只有 `stats()`，没有统一的机器可读导出。

---

## 2. 校验缓存

### 2.1 设计

新增 `gmmr/storage.py::VerificationCache`：

```python
class VerificationCache:
    """PageVersion 内容不可变，因此校验结果可以按 page_version_id 复用。"""
    def __init__(self, capacity: int): ...
    def is_verified(self, page_version_id: str) -> bool: ...
    def mark_verified(self, page_version_id: str) -> None: ...   # LRU 提升
    def invalidate(self, page_version_id: str) -> None: ...
    def stats(self) -> tuple[int, int]: ...                     # (verified, skipped)
```

- 容量：`min(budget.cached_metadata_entries, 65_536)`；`budget=None` 时默认 4_096。
- 归属：`PageStore` 持有唯一实例，注入给 `HostStore` / `DiskStore` 的读取路径。
- Host 侧：`HostStore.read_page(replica_id, expected_checksum)` 在缓存命中时跳过 `content_checksum`，仍返回副本；`discard_replica`/`release_replica` 时 `invalidate`。
- Disk 侧：`DiskStore.read_page` 与 `read_region_into` 共用该缓存；`discard_page_version` 时 `invalidate`。
- 执行器本地的 16 条 `verified` 字典删除，避免两套口径。

### 2.2 正确性论证

- 已发布 PageVersion 不可变（I-01），内容校验和在其生命周期内不变。
- 缓存键只用 `page_version_id`，不掺入路径：同一 PageVersion 的所有副本内容必须一致（发布时校验）。
- 任何 `discard` 必须同步失效，防止 id 复用（当前 id 全局唯一，仍做防御）。

### 2.3 计数

`RuntimeStats` 新增（带默认值）：
- `checksum_verified_count`：实际计算次数；
- `checksum_skipped_count`：命中跳过次数；
- `verified_cache_entries`：当前条目数。

### 2.4 测试

| 用例 | 断言 |
|---|---|
| `test_checksum_verified_once_per_page_version` | 同一 Page 连续读 3 次，`checksum_verified_count` 增量为 1 |
| `test_checksum_recomputed_after_invalidate` | 手动失效后再读，计数 +1 |
| `test_corruption_still_detected_before_cache_warm` | 首次读损坏页仍抛 `DataCorruption`，副本标 `INVALID` |
| `test_cache_capacity_is_bounded` | 写入超过容量，条目数与 `verified_cache_entries` 一致且不增长 |

---

## 3. 基准套件

### 3.1 结构

```text
benchmarks/
  __init__.py
  __main__.py          # python -m benchmarks
  runner.py            # 计时、重复、交替顺序、JSON 输出
  workloads.py         # 工作负载定义
  schema.json          # 结果 schema
```

### 3.2 命令行

```text
python -m benchmarks --list
python -m benchmarks --run scan_cpu_1gib --repeats 5 --out results/scan.json
python -m benchmarks --run map_cuda_16mib --repeats 3 --out results/map.json
```

### 3.3 结果格式（`schema.json`）

```json
{
  "schema": 1,
  "gmmr_version": "1.2.0",
  "python": "3.12.4",
  "platform": "Windows-11",
  "backend": "cuda",
  "device": "RTX 4060 Laptop GPU",
  "torch": "2.0.1+cu118",
  "workload": {"name": "scan_cpu_1gib", "shape": [16384, 16384], "dtype": "float32",
               "page_shape": [256, 256], "pool_bytes": 67108864},
  "samples": [{"transform_seconds": 1.23, "commit_seconds": 0.04, "peak_pool_bytes": 1024}],
  "summary": {"median_transform_seconds": 1.24, "median_commit_seconds": 0.04,
              "median_throughput_mib_s": 812.5},
  "environment": {"cpu": "...", "ram_bytes": 34359738368}
}
```

- 结果文件提交到 `benchmarks/results/<date>-<name>.json`，由 CI 归档为 artifact，不再手改 `VALIDATION.md`。
- `VALIDATION.md` 只保留"如何复现 + 最新一次 CI artifact 链接"。

### 3.4 默认工作负载

| 名称 | 形状 | 设备 | 目的 |
|---|---|---|---|
| `scan_cpu_1gib` | 16384×16384 f32 | CPU | 校验缓存收益 |
| `map_cpu_1gib` | 同上 | CPU | 顺序路径吞吐 |
| `map_cuda_16mib` | 2048×2048 f32 | CUDA | 双槽与顺序对照 |
| `map_cuda_4gib` | 32768×32768 f32 | CUDA | 超池执行 |
| `commit_packed_1gib` | 同上 | CPU/CUDA | 候选发布路径 |

---

## 4. 统一观测导出

### 4.1 `Runtime.metrics()`

新增方法（Stable，只增）：返回 JSON 可序列化的扁平 `dict`，键名稳定，禁止重命名：

```python
{
  "runtime.objects": 3,
  "runtime.manifests": 12,
  "runtime.page_versions": 4096,
  "runtime.disk_bytes": 4294967296,
  "runtime.host_bytes": 67108864,
  "runtime.snapshots_active": 1,
  "runtime.page_leases_active": 0,
  "runtime.checksum_verified": 4096,
  "runtime.checksum_skipped": 12288,
  "device.allocated_bytes": 67108864,
  "device.peak_allocated_bytes": 67108864,
  "device.residency_resident_bytes": 33554432,
  "device.pending_events": 2,
  "gc.runs": 7,
  "gc.reclaimed_page_versions": 1024,
}
```

- 实现：由 `stats()` 派生，不新增锁；字段清单写入 API 参考。
- `device.*` 在无池时省略，不填 0（避免误读）。

### 4.2 日志

- 统一 `logging.getLogger("gmmr")`，默认无 handler（`NullHandler`）。
- 级别：`DEBUG` 记录每次提交/回收/淘汰的关键 id；`INFO` 记录 Runtime 打开/关闭与恢复结果；`WARNING` 记录清理失败、缓存放弃、事件查询失败。
- 通过 `logging.config` 由调用方启用；库内不调用 `basicConfig`。

### 4.3 测试

| 用例 | 断言 |
|---|---|
| `test_metrics_is_json_serializable_and_stable_keys` | `json.dumps(runtime.metrics())` 成功；键集合与文档清单一致 |
| `test_metrics_omits_device_keys_without_pool` | 无池时无 `device.*` 键 |
| `test_logging_does_not_configure_root` | 导入 `gmmr` 后 root logger 的 handler 数不变 |

---

## 5. 性能目标（工程目标，不是契约）

| 场景 | 目标 |
|---|---|
| `scan_cpu_1gib` | 相对 1.1.0 中位耗时改善 ≥ 2× |
| `map_cpu_1gib` | 不劣于 1.1.0 ±10% |
| `commit_packed_1gib` | 不劣于 1.1.0 ±10% |
| 峰值 RSS | 不超过预算口径 + 固定 64 MiB 容忍 |

未达标不阻塞发布，但必须在结果文件中记录原因。

---

## 6. 逐文件变更清单

| 文件 | 变更 |
|---|---|
| `gmmr/storage.py` | `VerificationCache`；Host/Disk 读取接入；`PageStore` 持有；失效钩子 |
| `gmmr/runtime.py` | `RuntimeStats` 新字段；`metrics()` |
| `gmmr/streaming.py`、`region_execution.py` | 删除执行器本地 `verified` |
| `benchmarks/*` | 新增 |
| `pyproject.toml` | `benchmarks` 不打进 wheel（`exclude`） |
| `.github/workflows/ci.yml` | 新增 `benchmark` job（CPU，允许 advisory） |
| `VALIDATION.md` | 改为复现说明 + artifact 链接 |

## 7. 风险

| 风险 | 应对 |
|---|---|
| 校验缓存掩盖真实损坏 | 仅在副本创建时校验通过后标记；`discard` 必失效；崩溃恢复（M4）重新全量校验 |
| 缓存容量本身占内存 | 容量与 `cached_metadata_entries` 挂钩，条目为短字符串；实测 RSS 纳入基准 |
| 基准在不同机器不可比 | 只与同机、同 workload 的基线比较；JSON 内记录环境 |

## 8. 退出标准

- C-76 转 ✅：CPU 基准可在 CI 生成 JSON，GPU 基准有手动运行记录。
- `Runtime.metrics()` 键清单进入 API 参考。
- 校验缓存用例全绿，扫描性能达到目标或记录未达标原因。
