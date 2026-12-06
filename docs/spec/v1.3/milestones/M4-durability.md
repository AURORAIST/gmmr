# M4 详细设计：持久化与恢复

**目标版本：** 1.3.0（同时把契约规范升到 v1.3）
**关闭验收行：** C-31
**关闭规范问题：** Q4
**前置：** M1（存储计量修复）、M2（打包/CI）、M3（校验缓存，恢复时需要全量校验入口）
**约束：** 默认行为不变（临时目录、无持久化）；只有显式开启才承诺崩溃恢复。

---

## 0. 决策（Q4）

| 问题 | 决议 |
|---|---|
| 目录布局 | `objects/` 逻辑根、`packs/` 数据、`journal/` 元数据日志、`state.json` 检查点 |
| 元数据格式 | 追加式 JSON Lines 日志（每行一条记录 + CRC），检查点用单文件 JSON |
| 恢复策略 | 只恢复已提交根；丢弃尾部不完整记录；未引用数据文件删除；引用缺失则 fail closed |
| API 形状 | `Runtime.open(..., storage=StorageConfig | Path | None)`；默认 `None` = 现有临时目录行为 |

写入 `docs/spec/v1.3/` 的规范修订在 M4 开始前完成，只新增持久化章节，不改动既有不变量。

---

## 1. 目录布局

```text
<root>/
  state.json                 # 检查点：完整元数据 + last_seq + schema
  journal/
    log                      # 追加式 JSONL，每条记录一行
  packs/
    <pack_id>.pack           # 候选/已发布数据区段（M1 后含 staging_disk_bytes 口径）
  pages/
    <sha256(page_version_id)>.page   # 非 packed 路径的单页文件
  objects/
    <object_id>.json         # 可选的根镜像（便于人工排查，非权威）
```

- 权威顺序：`journal` + `state.json` 决定元数据；`packs/`、`pages/` 是数据。
- `objects/` 只用于诊断，恢复时不读取，损坏不影响正确性。

## 2. 配置

```python
@dataclass(frozen=True)
class StorageConfig:
    directory: Path | None = None      # None → 临时目录
    durable: bool = False              # True 时启用 journal + fsync
    fsync: bool = True                 # durable 模式下是否真正落盘（测试可关）
    checkpoint_bytes: int = 64 << 20   # 日志超过该大小触发检查点
    remove_orphans: bool = True        # 恢复时删除未被引用的数据文件
    fault_hook: Callable[[str], None] | None = None   # 仅测试使用，CI 禁止生产传入
```

`Runtime.open(..., storage=...)` 接受 `StorageConfig`、`Path`（等价于 `durable=True`）或 `None`。

## 3. journal 记录

每行一个 JSON：

```json
{"seq": 42, "type": "page", "crc": "sha256:...", "body": { ... }}
```

`crc` 计算方式：对 `{"seq","type","body"}` 的规范化 JSON（键排序、无空格）做 SHA-256。

记录类型：

| type | body | 何时写 |
|---|---|---|
| `page` | `page_version_id`、`page_key`、`valid_region`、`dtype`、`content_checksum`、`storage`（`pack`/`file`、偏移、长度） | 新 PageVersion 发布时，每页一条 |
| `segment` | `segment_version_id`、`shape`、`layout_epoch`、`segment_id`、`descriptor`、`page_map` | 新 SegmentVersion 时 |
| `manifest` | `manifest_id`、`object_id`、`generation`、`parent_manifest_id`、`segment_version_id` | 每次成功提交 |
| `root` | `object_id`、`manifest_id` | 根切换（与 manifest 同批） |
| `group` | 预留，M5 组提交使用 | — |

- 已存在的 PageVersion 不重复记录（事务复用旧页时不写 `page`）。
- `retire` 不单独记录：回收由检查点时按可达性重算，避免日志无限增长。

## 4. 提交协议

durable 模式下 `Transaction.commit()`：

```text
1. 候选数据已写入 pack / page 文件
2. fsync(数据文件)                       # 点 A 之后
3. 组装本事务的 journal 行（segment + page*N + manifest + root）
4. 单次 write 到 journal/log
5. flush + fsync(journal/log)            # ← 提交点
6. 更新内存元数据与对象根
7. 触发检查点（若超过阈值）
```

- 第 5 步成功即视为提交成功；第 6 步失败只会影响进程内可见性，重启后以日志为准。
- 第 3–5 步之间崩溃：日志尾部不完整 → 恢复时丢弃，旧根仍有效。
- 非 durable 模式完全跳过 2、5、7 与 journal 写入。

## 5. 检查点

触发：`journal/log` 大小超过 `checkpoint_bytes`，或 `Runtime.close()`。

```text
1. 序列化 {schema, last_seq, objects, manifests, segments, pages} 到 state.json.tmp
2. fsync(state.json.tmp)
3. rename → state.json
4. fsync(目录)
5. 以 "w" 打开 journal/log 并 fsync（清空已检查点的记录）
```

崩溃点：

- 步骤 1–2 崩溃：`state.json.tmp` 残留，启动时删除；日志完整，正常重放。
- 步骤 3 后崩溃：`state.json` 已是新检查点，日志仍含旧记录；重放时按 `seq > last_seq` 过滤。
- 步骤 5 崩溃：日志可能仍含已检查点记录，同样按 `seq` 过滤。

## 6. 恢复算法

```text
load(root):
  1. 读 state.json（若存在）：校验 schema 与 crc；失败 → 丢弃并全量重放日志
  2. 逐行读 journal/log：
       - 校验 crc 与 seq 连续；首个失败处停止，记录 discarded_records
       - 只应用 seq > checkpoint.last_seq 的记录
  3. 重建 ObjectStore / ManifestStore / PageVersionStore（复用现有类）
  4. 校验每个可达 PageVersion 的数据定位存在
       缺失 → 抛 DataCorruption（fail closed），并给出缺失清单
  5. 若 remove_orphans：删除未被任何可达 PageVersion 引用的 pack / page 文件
  6. 返回 RecoveryReport(replayed, discarded, orphans_removed, last_seq)
```

- 恢复后所有 PageVersion 视为"未校验内容"：首次读取时按 M3 的规则校验。
- Snapshot / Lease / Transaction 都是进程内对象，不恢复；恢复后从根重新开始。
- 单写者假设：不对并发进程做保护；检测到相同目录被第二个进程打开时，用 `flock`/`msvcrt.locking` 尝试加锁，失败抛 `StorageInUse`（新错误）。

## 7. 失败矩阵

| 崩溃点 | 恢复结果 | 用户可见 |
|---|---|---|
| 数据写入 pack 中途 | 尾部区段被丢弃，pack 保留前段 | 旧根可读 |
| 数据 fsync 后、journal 前 | 孤儿 pack | 旧根可读；恢复删除孤儿 |
| journal 写入中途 | 尾部残缺行被丢弃 | 旧根可读 |
| journal fsync 后、内存切换前 | 新根生效 | 重启后是新版本 |
| 检查点写入中途 | `state.json.tmp` 丢弃，重放全量日志 | 与崩溃前一致 |
| 检查点 rename 后、清空日志前 | `seq` 过滤重复记录 | 一致 |
| 恢复时数据缺失 | `DataCorruption` + 缺失清单 | fail closed，不返回部分数据 |

## 8. API 增量

| 符号 | 说明 |
|---|---|
| `StorageConfig` | 新增（Stable） |
| `Runtime.open(..., storage=...)` | 新增参数（带默认值） |
| `Runtime.recovery_report` | 恢复摘要；非 durable 模式为 `None` |
| `StorageInUse` | 新错误（`GMMRError`） |
| `RuntimeStats.storage_mode` / `journal_bytes` / `recovery_discarded_records` | 新增带默认值字段 |

## 9. 测试计划

故障注入：测试通过 `StorageConfig.fault_hook` 在命名点抛 `InjectedCrash`，随后关闭并重新打开同一目录。

| 用例 | 断言 |
|---|---|
| `test_crash_before_journal_keeps_old_root` | 重新打开后读旧版本；新内容不可见 |
| `test_crash_after_journal_fsync_keeps_new_root` | 重新打开后读新版本 |
| `test_partial_trailing_record_is_discarded` | 手工截断日志末行，恢复成功且 `discarded_records == 1` |
| `test_checkpoint_then_replay_matches` | 检查点前后数据一致，`replayed` 只含新增记录 |
| `test_missing_referenced_data_fails_closed` | 删除一个可达 pack → `DataCorruption`，消息含 PageVersion id |
| `test_orphan_data_removed` | 注入崩溃产生孤儿，恢复后被删除 |
| `test_second_runtime_on_same_directory_rejected` | 抛 `StorageInUse` |
| `test_durable_commit_survives_process_restart` | 子进程写入后退出，父进程重开读到新版本 |
| `test_default_mode_still_temporary` | 不传 `storage` 时不创建 journal，关闭后目录清空 |

## 10. 非目标

- 多进程并发写、跨机共享目录、网络文件系统。
- journal 中段损坏的容错（只容忍尾部残缺；中段损坏 fail closed）。
- 加密、压缩、迁移旧临时目录。
- 持久化 Snapshot / Lease / 进行中的 Transaction。

## 11. 风险

| 风险 | 应对 |
|---|---|
| fsync 语义在 Windows 上不完整 | 使用 `os.fsync` + 目录 fsync 的尽力路径；在 CI 上跑 Windows/Linux 双平台崩溃注入 |
| 日志无限增长 | 检查点阈值 + 关闭时检查点；基准记录日志大小 |
| 恢复期间误删活跃数据 | 孤儿判定只基于"可达 PageVersion 引用的 storage 定位"，且删除前二次枚举 |
| 性能退化 | 基准加入 `commit_durable_1gib`；与 M3 的非持久路径对比 |

## 12. 退出标准

- C-31 转 ✅；崩溃注入在 Windows 与 Linux 均通过。
- 规范升到 v1.3，新增 §8.4 持久化章节，明确"默认模式不持久"。
- `StorageConfig`、`RecoveryReport`、`StorageInUse` 进入 API 参考。
