# M5 详细设计：多对象统一发布

**目标版本：** 1.3.x
**关闭验收行：** C-65
**关闭规范问题：** Q5
**前置：** M4（组提交必须写进 journal，否则持久化模式会出现半发布）
**约束：** 未加入组的对象行为完全不变；组内对象的可见性只由组根决定。

---

## 0. 决策（Q5）

| 问题 | 决议 |
|---|---|
| API 形状 | `Runtime.begin_group(handles) → GroupHandle`；`group.transaction(handle) → GroupTransaction`；`group.commit() / rollback() / snapshot() / delete()` |
| 原子性载体 | 单条 `GroupRecord` 作为唯一可见性根，一次 CAS 切换；组内成员对象**不再**各自维护可发布根 |
| 成员变更 | 组成员在创建时固定；增删成员 = 新建组（M5 不支持动态改组） |
| 兼容性 | 未入组对象走原有 `ObjectRecord.published_manifest_id` 路径 |

---

## 1. 数据模型

```python
@dataclass(frozen=True)
class ObjectRecord:
    object_id: str
    published_manifest_id: str
    group_id: str | None = None        # 新增，默认 None

@dataclass(frozen=True)
class GroupRecord:
    group_id: str
    generation: int
    parent_group_id: str | None
    members: dict[str, str]            # object_id -> manifest_id
```

- `GroupRecord` 不可变；每次组提交产生新记录。
- 组根与对象根是**同级**的发布根；同一个对象不得同时拥有两条可见路径（入组后对象根冻结为诊断用途，不参与读取）。
- `GroupStore`（新，`gmmr/metadata_store.py`）提供 `put/get/compare_and_swap/all`，与 `ObjectStore` 同样的锁约束。

## 2. 创建与读取

### 2.1 创建

```python
group = runtime.begin_group([state_a, state_b])
```

1. 校验：同一 Runtime、尚未入组、对象存在。
2. 生成 `GroupRecord(generation=0, members={obj: 当前根})`，写入 `GroupStore`。
3. 更新 `ObjectRecord.group_id`（一次元数据写入，不改变任何读取结果）。
4. 返回 `GroupHandle`。

创建本身不需要数据拷贝；失败时回滚 `GroupRecord` 与绑定。

### 2.2 读取解析

`MemoryHandle.snapshot()` 与 `descriptor()`：

```text
record = object_store.get(object_id)
if record.group_id is None:
    manifest_id = record.published_manifest_id
else:
    manifest_id = group_store.get(record.group_id).members[object_id]
```

- Snapshot 仍只记录 `manifest_id` 与 `generation`，因此旧 Snapshot 天然稳定。
- `GroupSnapshot`（`group.snapshot()`）固定 `GroupRecord.generation` 与全部成员 manifest，提供 `manifest_for(object_id)`；用于需要"整组一致读"的调用方。

## 3. 提交协议

```text
GroupHandle.commit():
  1. 收集所有 GroupTransaction 的候选（每个成员一个待发布 Manifest + SegmentVersion + Page）
  2. 校验每个事务的基线成员 manifest 仍等于当前组成员（否则 GroupConflict）
  3. 校验预算：元数据条目、存储、Host/Device 与单事务一致
  4. 写入新 SegmentVersion / PageVersion / Manifest（对外不可见）
  5. 组装 GroupRecord{generation+1, parent=current, members=新映射}
  6. CAS(GroupStore, expected=current_group_id+generation, new)   ← 提交点
  7. 失败：删除第 4 步产生的元数据与候选数据
```

- 第 6 步之前，读者看到的是旧组根，所有成员保持旧版本。
- 第 6 步之后，一次解析即可看到全部新成员；不存在"部分成员已更新"的中间态。
- 清理异常沿用 `cleanup_errors` 语义，进入 `GroupCommitResult`。

### 3.1 GroupTransaction

复用 `Transaction` 的写入语义（`overwrite/append/resize/write/write_sparse`），差异：

- 基线是组成员 manifest，而非对象根；
- `commit()` 不发布，只登记到 `GroupHandle`；由 `group.commit()` 统一发布；
- 直接对已入组对象调用 `handle.begin_transaction()` 抛 `GroupBoundObjectError`，防止绕过组根。

## 4. 失败与冲突

| 场景 | 行为 |
|---|---|
| 组内两个事务改同一对象 | `GroupConflict`，整组不发布 |
| 成员基线已变化（其他组提交） | `GroupConflict`，调用方重建事务 |
| 组提交 CAS 失败 | 整组回滚，旧组根不变 |
| 组提交成功后清理失败 | 已发布；失败记入 `cleanup_errors` |
| 对已入组对象调用 `delete_matrix` | `GroupBoundObjectError`，提示改用 `group.delete()` |
| 组删除时仍有 Snapshot | 允许；数据由 Snapshot 保留，直到关闭后 GC |

## 5. GC 与生命周期

- GC 根集合 = 未入组对象根 ∪ 所有 `GroupRecord.members` ∪ 活跃 Snapshot 根 ∪ 未完成创建。
- 组提交后，旧 `GroupRecord` 不再是根；其成员 manifest 若无 Snapshot 引用即可回收。
- `ObjectRecord.group_id` 不参与可达性，只决定解析路径。
- 组删除：删除 `GroupRecord` 与绑定，触发 GC；成员对象本身不删除（仍可单独使用，根回退到 `published_manifest_id`）。
  - 为此，入组期间 `published_manifest_id` 保持不变（冻结），删除组后对象回到入组前版本。该行为必须写进文档，避免误解。

## 6. 持久化（M4 扩展）

- journal 增加 `group` 记录（M4 已预留 type），body 为完整 `GroupRecord`。
- 恢复时：先重放 `page/segment/manifest/root/group`，`GroupStore` 取 `seq` 最大的记录。
- 检查点 `state.json` 增加 `groups` 与 `object.group_id`。
- 旧版本（1.3.0 之前）日志没有 `group` 记录，恢复后全部对象视为未入组，兼容。

## 7. API 增量

| 符号 | 级别 | 说明 |
|---|---|---|
| `Runtime.begin_group(handles)` | Stable | 创建组 |
| `GroupHandle.transaction / commit / rollback / snapshot / delete` | Stable | 组操作 |
| `GroupTransaction` | Stable | 与 `Transaction` 同形 |
| `GroupSnapshot.manifest_for(object_id)` | Stable | 整组一致读 |
| `GroupCommitResult` | Stable | 含 `group_id`、`generation`、`members`、`cleanup_errors` |
| `GroupConflict`、`GroupBoundObjectError` | Stable | 新错误 |
| `Runtime.open_group(group_id)` | Stable | 按 id 取组句柄 |

## 8. 测试计划

| 用例 | 断言 |
|---|---|
| `test_group_commit_is_atomic_for_all_members` | 提交期间并发读者只看到"全旧"或"全新" |
| `test_ungrouped_objects_are_unaffected` | 组提交不影响同 Runtime 的其他对象 |
| `test_group_conflict_leaves_old_group_root` | 两个组事务冲突，CAS 后旧成员全部可读 |
| `test_group_transaction_bypass_is_rejected` | 对入组对象 `begin_transaction()` 抛 `GroupBoundObjectError` |
| `test_group_snapshot_survives_next_group_commit` | 旧组快照读旧成员 |
| `test_group_delete_restores_object_roots` | 删除组后对象回到入组前版本 |
| `test_group_gc_reclaims_unreachable_members` | 关闭旧组快照后，旧成员 Page 被回收 |
| `test_group_journal_recovery` | durable 模式下重启后组根与成员一致 |
| `test_group_commit_failure_cleans_prepared_pages` | 注入 CAS 失败，无孤儿 Page、无新 Manifest |

## 9. 非目标

- 嵌套组、跨 Runtime 组、组成员动态增删。
- 分布式组提交 / 两阶段提交协议。
- 组级预算合并（当前按成员分别检查）。

## 10. 风险

| 风险 | 应对 |
|---|---|
| 组根与对象根双写导致不一致 | 入组即冻结对象根；所有读取经组解析；`_internal` 提供唯一解析入口 |
| 组删除语义反直觉 | 文档 + `GroupHandle.describe()` 明确"成员回到入组前根" |
| 恢复时组记录缺失 | 视为未入组，对象根仍有效；不静默丢失数据 |
| 并发组提交 | 单一 CAS + `GroupConflict`；不自动重试 |

## 11. 退出标准

- C-65 转 ✅。
- 原子可见性用例在 CPU 与（可选）CUDA 上通过。
- journal 与检查点格式更新，M4 的恢复用例扩展到含组场景。
