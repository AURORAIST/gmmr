# MemT 运行时架构总览

本文面向第一次接手 `inference/memt_sglang/runtime` 的工程师，回答三个问题：

1. 这套代码在 SGLang 里扮演什么角色；
2. 60 多个模块分别负责什么、为什么这样分层；
3. 要改一个功能时应该从哪个文件开始。

先读 [README_zh.md](README_zh.md) 了解启动参数、HTTP 接口和客户端用法。本文说明当前代码结构；§7 记录通用矩阵记忆管理的设计与实施现状。`runtime/matrix/` 已实现通用核心（Contract / Page / Segment / Transaction）与 MemT 适配，A/B/C 三类矩阵共用同一管理核心；MemT 的单 GPU eager 流式执行已验收。SGLang 原生通用状态管理接入进度见 §7.20–7.25：MemT 流式 provider、原生 GDN 驻留 provider 及 GDN 有界 CPU offload 已接通，活动槽位搬运已完成受控性能对比，HTTP 后台取消传播缺陷已修复；通用接口收敛、更多模型和执行模式仍待实施。

---

## 1. 一句话定位

MemT 在 SGLang 的普通 KV cache 之外，为每个会话维护一份**可保存、可恢复、可事务提交的潜在记忆状态**。运行时负责：

- 把逻辑记忆状态映射到固定的 GPU/Host 物理槽位；
- 在一次模型前向中完成该批会话的记忆读写；
- 用会话租约、事务和提交回执保证并发安全；
- 在多 rank 部署中让持有同一会话的进程对“状态身份”达成一致；
- 把记忆导出为 safetensors 快照，并在需要时恢复。

---

## 2. 运行形态

```text
Python 客户端 / HTTP 调用方
        │  /memt/control、带 MemT RID 的 /generate
        ▼
┌──────────────────────────── tokenizer 侧 ────────────────────────────┐
│ server/http.py        安装路由与中间件                                │
│ server/admission.py   调度前校验；工作进程确认后才回执                │
│ server/service.py     会话、租约、epoch、事务编排（不持有张量）       │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ server/control.py：SGLang 类型化控制通道
                                │ 携带版本化 JSON envelope
                                ▼
┌──────────────────────────── 每个 worker ─────────────────────────────┐
│ server/factory.py     按配置创建 GPU/Host 池并装配运行时              │
│ execution/executor.py 逐层执行记忆读写，推进提交进度                  │
│ session/*             会话、事务、回执、逐次前向计划                  │
│ residency/*           整次前向的 GPU 准入、pin 与 LRU 换入换出        │
│ state/*               逻辑状态与 GPU/Host 物理表示、拷贝、快照        │
│ rank/*                注意力 TP 组内的协商、发布与恢复校验            │
└──────────────────────────────────────────────────────────────────────┘
```

要点：

- **tokenizer 侧不持有记忆张量**，只保存会话元数据、租约和事务进度。
- 所有物理操作都发生在 worker 侧，并且必须在**前向流围栏**之后执行。
- `server/hooks.py` 是唯一把 MemT 接入 SGLang 分配器、调度器和 tokenizer 的适配层；其余模块不感知 SGLang 内部对象。

---

## 3. 目录地图

```text
memt_sglang/
├── launch.py                 启动入口、参数校验、模型识别
├── validation.py             不支持的 SGLang 执行模式与环境校验
├── protocol/                 前后端共享的线格式、RID、错误类型
├── client/                   Python 客户端（对话、记忆、多用户）
├── models/                   各模型适配器与层内记忆读写实现
│   ├── common/               共用配置、权重、打包与钩子
│   ├── registry/             SGLang 外部模型注册入口（EntryClass）
│   ├── qwen/                 Nano（Qwen3.5 MoE）
│   ├── qwen2/                单卡 Qwen2 适配
│   ├── qwen35/               单卡 Qwen3.5 稠密适配
│   ├── deepseek/             Flash
│   └── nemotron/             Pro
└── runtime/
    ├── __init__.py           仅声明分层；导入不加载 SGLang
    ├── config.py             部署容量、控制超时、请求大小限制
    ├── features.py           实验开关及其组合校验
    ├── state/                逻辑状态 + 物理表示（最底层，也是通用矩阵的资源后端）
    ├── matrix/               通用矩阵记忆管理核心（Contract / Page / Segment / Transaction）
    ├── residency/            GPU 驻留准入与换入换出
    ├── rank/                 跨进程一致性协商
    ├── session/              会话、事务、逐次前向计划、原生 KV 配对
    ├── execution/            模型前向执行与 CUDA Graph 实验
    └── server/               HTTP、控制通道、SGLang 钩子、worker 装配
```

`models/registry/` 是 SGLang 外部模型注册面：`launch.py` 把
`SGLANG_EXTERNAL_MODEL_PACKAGE` 指向该包，SGLang 扫描其中的 `EntryClass`。
新增模型家族时在此增加一个注册模块，而不是改动模型实现目录。

测试目录与被测子包一一对应：

```text
tests/
├── fixtures/                 跨用例共享的池、Host 与传输夹具
├── state/ residency/ rank/   与 runtime 子包对应
├── matrix/                   通用矩阵核心单测（A/B/C、页表桥接）
├── session/ execution/
├── models/ client/ runtime/  与 models、client 和 runtime 根模块对应
└── integration/              需要 CUDA / 多进程的真实回归入口
```

依赖方向（箭头表示“可以导入”）：

```text
state  →  residency  →  session  →  execution  →  server
                    ↘        ↓           ↑
                      rank ──┴───────────┘   （横向协商，可被上述各层调用）

config.py / features.py：跨层共享，任何层都可导入。
```

硬性规则：

- **低层不得导入高层**。`state` 不知道 `residency` 的存在，`residency` 不知道 HTTP。
- `rank` 只做协商，不存储状态，也不执行模型。
- `server` 是最外层适配层，允许导入所有下层。
- `state/types.py`、`state/versions.py`、`state/geometry.py`、`state/transitions.py` 是纯元数据模块，**不得导入 torch**；`state/__init__.py` 因此使用惰性导出。

### 3.1 `state/`：逻辑状态与物理表示

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `types.py` | 逻辑身份与 GPU/Host 租约类型 | `StateHandle`、`StateRecord`、`PhysicalSlotLease` |
| `versions.py` | 纯元数据不变量、最新副本判定 | `require_idle`、`residency_status` |
| `geometry.py` | 不可变层形状与 FP32 容量核算 | `StateGeometry`、`state_bytes_per_session` |
| `errors.py` | 状态 IO 错误跨控制通道传播 | `raise_storage_error` |
| `slots.py` | 固定容量槽位分配与代际校验 | `SlotAllocator` |
| `slot_guards.py` | 槽位的独占转移所有权 | `SlotGuards` |
| `device.py` | 固定 FP32 GPU 张量池 | `StatePool` |
| `page_pool.py` | FP32 head 页的 slab 分配与独立物理租约 | `PagePool`、`PageLease` |
| `paged.py` | 当前 MemT 整段到 head 页映射与 GPU 地址表 | `PagedStatePool` |
| `host.py` | pageable Host 张量池 + 有界锁页 staging | `HostStatePool` |
| `host_budget.py` | Host 容量上限、staging 窗口与分配预检 | `HostPoolConfig`、`preflight_host_pool` |
| `capacity.py` | 启动前静态容量规划与校验 | `plan_capacity`、`CapacityReport` |
| `staging.py` | 经由有界锁页窗口的分块 H2D/D2H | `copy_through_staging` |
| `host_transitions.py` | Host 管理写入的独立令牌与确认规则 | `begin_host_write` |
| `copy.py` | 同步 FP32 bundle 拷贝（pageable 侧过 staging） | `copy_device_to_host`、`copy_host_to_host` |
| `copy_validation.py` | 同步/异步拷贝共用的参数校验 | `validate_copy` |
| `transitions.py` | 纯写入/传输状态转移 | `begin_write`、`complete_write`、`fail_write` |
| `transfer.py` | worker 内异步 H2D/D2H 引擎 | `StateTransferEngine` |
| `transfer_completion.py` | CUDA 完成确认与版本发布 | `_record_event` |
| `transfer_ticket.py` | 传输回执，持有元数据与张量所有者 | `TransferTicket`、`TransferStatus` |
| `storage.py` | 池选择、分配、完整逻辑状态克隆、候选写目标 | `StateStorage` |
| `reclamation.py` | 可重试的物理清理 | `StateReclaimer` |
| `registry.py` | 权威元数据与转移门禁 | `StateRegistry`、`state_locked` |
| `snapshot.py` | 逻辑状态与快照格式的适配 | `export_state`、`import_state` |
| `safetensors.py` | memory-only safetensors v1 文件格式 | `save_snapshot`、`load_snapshot` |

### 3.2 `residency/`：GPU 驻留

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `manager.py` | 整次前向准入、等待、释放与 drain | `MemoryResidencyManager` |
| `pins.py` | 执行 pin，GPU 完成确认前不释放 | `ResidencyPins` |
| `policy.py` | 仅在“可安全驱逐”集合上做确定性 LRU | `lru_candidates` |
| `migration.py` | Host↔Device 加载与回写 | `ResidencyMigration` |
| `types.py` | 不可变准入请求与物理绑定 | `ResidencyRequest`、`ResidencyLease` |
| `events.py` | 在前向执行流上记录完成事件 | `record_completion` |
| `config.py` | Host 驻留容量与支持的部署范围 | `gpu_slot_capacity`、`validate_residency_config` |

`residency` 只决定“哪些状态此刻在 GPU 上”。逻辑状态永远不会因为显存不足而被删除，只会被换出到 Host。

### 3.3 `rank/`：跨进程一致性

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `agreement.py` | 在注意力 TP 组内协商逻辑状态身份、持久化决策、维护组 epoch | `RankAgreement`、`GroupRecovering` |
| `control.py` | 序列化控制命令并对结果达成一致 | `dispatch_rank_control` |
| `forward.py` | 前向协商键与失败 writer 的协同清理 | `admission_signature`、`abort_failed_commits` |
| `publish.py` | 事务的两阶段发布（发布决策先落盘，再提交） | `publish_transaction` |
| `recovery.py` | 校验用于恢复 worker 组的副本载荷 | `import_replica_snapshot` |
| `supervisor.py` | 新 epoch 下拆组、载入已确认快照、按决策日志重放 | `RankSupervisor`、`Restore` |

单 rank 部署时这些协商退化为直接调用，不产生集合通信。

组级故障恢复的写入顺序是固定的：`RankAgreement.decide` 先在组内收集同一份决策提案，rank 0 追加到 `state/decisions.py` 的日志并 `fsync`，barrier 之后各 rank 才执行副作用。因此任何被执行的决策都已在盘上；尾部残缺记录只会是“没人收到过回复”的决策，恢复时直接丢弃。恢复期推进 `epoch`，`incarnation` 与旧 epoch 的决策一同作废旧 `RID`/回执（`Stale session incarnation`），客户端只看到可重试的 `GroupRecovering`。

### 3.4 `session/`：会话与请求生命周期

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `worker_sessions.py` | 请求绑定、提交回执、候选状态与发布切换 | `WorkerSessions`、`Transaction`、`PreparedRequest` |
| `plan.py` | 把 SGLang 批次解析为 MemT token 行区间 | `StepPlan`、`Sample` |
| `prepared.py` | 每次前向不可变的 token/slot 元数据 | `prepare_group`、`ResolvedStateBinding` |
| `kv.py` | 与会话配对的 SGLang 流式 KV 所有权 | `open_kv`、`reset_kv`、`close_kv` |

### 3.5 `execution/`：前向执行与图实验

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `executor.py` | eager 基线：一次前向内完成所有层的读写 | `MemoryRuntime` |
| `memory_graph.py` | 只读记忆节点加入解码图捕获 | `MemoryDecodeGraph` |
| `decode_graph.py` | 可断点解码图的门禁与跨 rank 对齐 | `query_graph_allowed` |
| `prefill_graph.py` | 预填充图门禁与回退 | — |
| `graph_ownership.py` | 静态图缓冲区所有权与逐次重放绑定 | `GraphPoolOwners`、`replay_bindings` |
| `graph_stats.py` | 每种图回放/回退的计数 | — |
| `decode_overlap.py` | 分阶段选择原生 overlap，保留提交同步边界 | `install_phase_overlap` |
| `query_chunks.py` | 实验性提问分块，保持单前向原子提交 | — |
| `query_coalescing.py` | 空闲预填充边界的有限合批 | `install_query_coalescing` |
| `flash_prefill.py` | Flash DP4 预填充捕获门禁与元数据修复 | — |
| `stable_c4.py` | Flash DeepSeek C4 的稳定 top-k 选择 | — |

### 3.6 `server/`：服务端集成

| 文件 | 职责 | 关键符号 |
| --- | --- | --- |
| `service.py` | tokenizer 侧的会话、租约、事务编排 | `SessionService` |
| `control.py` | 控制通道上的关联请求/回执与 worker 执行 | `WorkerControl` |
| `http.py` | 安装 `/memt/*` 路由与 `/generate` 中间件 | `install_http` |
| `admission.py` | 调度前校验，确认后才结束流式响应 | — |
| `sse.py` | 有界增量 SSE 分帧 | — |
| `hooks.py` | SGLang 分配、调度、tokenizer 钩子 | `install_sglang_hooks` |
| `factory.py` | 创建配置好的池与运行时，并挂接关闭清理 | `create_state_runtime` |
| `shutdown.py` | 在 SGLang 优雅退出路径中排空 MemT 所有权 | `install_state_shutdown` |

---

## 4. 核心概念

| 概念 | 含义 | 主要位置 |
| --- | --- | --- |
| **StateHandle** | 逻辑记忆状态的唯一身份，与物理槽位解耦 | `state/types.py` |
| **StateRecord** | 逻辑状态的元数据：内容版本、GPU/Host 副本、pending 操作 | `state/types.py` |
| **content_version** | 逻辑内容版本；提交成功时推进 | `state/versions.py` |
| **GPU/Host 槽位** | 固定容量的物理存储单元，带代际防止旧租约复用 | `state/slots.py`、`state/device.py`、`state/host.py` |
| **驻留租约（lease/pin）** | 一次前向对若干 GPU 槽位的独占使用权 | `residency/types.py`、`residency/pins.py` |
| **会话（session）** | 一份独立记忆；由 session ID 与 incarnation 标识 | `session/worker_sessions.py` |
| **事务（transaction）** | 一组提交的边界；开启时只登记一个候选写目标，不复制内容 | `session/worker_sessions.py` |
| **提交回执（receipt）** | 每个 commit 请求的 PENDING/APPLIED/ABORTED 状态 | `session/worker_sessions.py` |
| **已发布 vs 候选** | 读取看 published；commit 读 published、写事务私有 candidate | `session/worker_sessions.py` |
| **候选写目标（destination）** | 事务候选只拥有“将来被写入”的槽位；首次准入/导入时才分配 GPU 槽，内容在首次成功写入前未定义 | `state/transitions.py`、`residency/manager.py` |
| **Host 锁页暂存（staging）** | 非活跃状态放 pageable DRAM，仅用一段有界 pinned 缓冲区做 H2D/D2H | `state/host.py`、`state/staging.py` |
| **epoch / incarnation** | 服务启动标识 / 会话代际，用于拒绝旧请求 | `server/service.py` |
| **RID** | `memt\|<session>\|<query\|commit:N>\|<nonce>` | `protocol/` |
| **快照** | memory-only safetensors，导出已发布状态或事务候选 | `state/snapshot.py`、`state/safetensors.py` |

---

## 5. 两条生命周期

### 5.1 控制面（不执行模型）

```text
create ──► acquire lease ──► begin transaction ──► commit(s) ──► publish
                                                     │             │
                                                     └──► abort ◄──┘
export / import 作用于“已发布状态”或“事务候选”
reset / close 在空闲会话上执行，close 还会退休原生 KV
```

1. `server/service.py` 在 tokenizer 侧维护会话、租约与事务进度。
2. `server/control.py` 把动作编码进 SGLang 已有的类型化控制消息，worker 侧执行后再回执。
3. `session/worker_sessions.py` 在 worker 内完成真正的状态操作：
   - `create`：登记逻辑空状态（或克隆来源会话），不占用物理槽位，首次准入时才物化；
   - `begin`：登记 candidate 为“纯写目标”，不复制 published 内容，也不占显存；
   - `prepare`：为 commit RID 写入 PENDING 回执并绑定 candidate；
   - 首次 commit 前向准入时给 candidate 分配 GPU 槽位；该前向从 published 读、向 candidate 写；
   - `publish`：确认所有回执后，把会话指向 candidate，并重置原生 KV；
   - `abort`：退休 candidate，published 保持不变。

### 5.2 生成面（一次模型前向）

```text
executor.begin(batch)
  ├─ StepPlan.from_batch            批次 → token 行
  ├─ residency.acquire(requests)    工作集准入，获得 pin
  ├─ validate_advance / begin_write commit 令牌
  └─ 保存本次前向的不可变绑定
executor.run_layer(layer, ...)      每个记忆层恰好执行一次
executor.finish(success)
  ├─ 校验所有层已执行、提交长度匹配
  ├─ 在 CUDA 事件上确认写入完成
  ├─ advance 回执（失败则 fail_write）
  └─ residency.release(lease, completion)
```

关键约束：`begin` 和 `finish` 之间不允许另一个前向开始；`run_layer` 必须使用准入时的 CUDA 流；`finish(False)` 也会走完整的失败清理路径。

---

## 6. 失败原子性与不变量

这些是这套代码最重要的“不能破坏”的规则，修改时请逐条确认：

1. **一个 commit 必须在一个前向内完成**。`validate_advance` 要求提交长度恰好等于该请求的总长度，完成后不能再次推进。
2. **Published 保持只读**。首次 commit 从 Published 初始化 Candidate，后续 commit 从已确认 Candidate 累积，只写事务私有 Candidate 的写槽；`publish` 只做 Handle 切换。任何写入者都不得直接修改已发布状态，因此 abort 永远能保留 published 内容。
3. **候选不复制内容**。`begin` 只登记写目标；写槽在首次准入（或快照导入）时分配，`destination` 标记在首次成功写入后清除。候选在写入前不可被读取，也不参与 LRU 驱逐。
4. **发布要求已写入的候选**。`content_version` 未超过基线的候选（从未被 commit 或 import 写过的空事务）不允许 publish。
5. **Host 池全部 pageable，只有 staging 锁页**。状态内容不常驻锁页内存；`staging_bytes` 是有界窗口，H2D/D2H 分块经由它完成。
6. **所有记忆层必须执行且只执行一次**。`finish` 会校验 `_layers == pool.storage.keys()`。
7. **pin 只在完成事件确认后释放**。GPU 异步拷贝或计算未确认前，槽位不得被复用。
8. **失败写入隔离 Candidate**。候选状态不可发布；执行租约在 GPU 完成事件确认后释放，无法确认完成的资源保持被持有。
9. **reset/close 受控制流围栏保护**。清空状态、退休 KV、关闭会话都只能在没有活动前向时进行。
10. **未知或已退休的 RID 是惰性的**。包括仍被原生调度器 abort 的请求，不产生新的状态变更。
11. **跨 rank 先协商再提交/发布**。同一会话所在注意力 TP 组的决定必须一致；单 rank 自动退化为本地路径。
12. **Host 迁移只接受已确认的最新副本**。逻辑状态不会因显存不足被删除，只会换出。
13. **纯元数据模块保持无 torch 依赖**。`state/types.py`、`versions.py`、`geometry.py`、`transitions.py` 不得引入张量库。

---

## 7. Page / Segment：记忆状态的存储与驻留设计

本节设计基准为 **General Dynamic Matrix Memory State Management V1.2**。§7.1–7.8 记录 MemT 现有分页实现，§7.9 起给出目标与验收。V1.2 的通用核心已在 `runtime/matrix/` 落地，并成为 MemT paged-contract 路径的逻辑页映射与更新事务权威（见下“实现现状”）；流式执行和统一成本账本仍待完成。

GPU 状态默认使用真分页 `PagedStatePool`。`state_layout` 仅选择 slab 或连续 backing 的物理分配方式；两者均由 `PagedStatePool` 提供页资源，经同一 matrix 编排执行。事务、HTTP 与完整 safetensors v1 格式沿用现有协议。当前仍在 Forward 前准入全部所需状态；逐层窗口、跨层复用与预取属于后续阶段。

#### 实现现状（V1.2，2026-12-06）

`runtime/matrix/` 是算法无关的通用矩阵状态管理层，已落地并通过单测与 CUDA 回归：

- **Contract 侧（纯元数据，不导入 torch/SGLang）**：`contract.py`（`MemoryContract` / `ExecutionAdapter` 协议）、`descriptor.py`（二维 `TileKey` / `Region` / `MatrixDescriptor`，含边缘 Tile 与 Layout Epoch）、`plans.py`（`AccessPlan` / `UpdatePlan` / `OperationPlan` 与执行阶段依赖）、`coverage.py`（矩形区域精确覆盖判定）、`compatibility.py`（`CompatibilityDescriptor` / `CompatibilityPolicy`，未知默认保守失效）。
- **资源侧**：`pages.py` 的 `PageManager` 复用 `state/page_pool.PagePool` 作为有界物理后端，负责页分配、引用计数、COW 复制、pin 生命周期、有界 scratch 与传输字节计数；GPU 池 + scratch 总量受 `max_bytes` 硬上限约束，超额在分配前拒绝。
- **版本侧**：`page_table.py` 持久化基数页表（结构共享，未改子树复用）、`segments.py` 的 `SegmentManager` 负责 Segment Generation、快照引用与原子发布。
- **事务侧**：`transactions.py` 的 `TransactionManager` 统一全量覆盖 / 局部 / 稀疏 / 追加 / 缩小更新；完整覆盖不先复制旧页，局部覆盖才 COW；Candidate 全部完成前不发布，失败回滚旧版本；经页表直写的 kernel 用 `mark_written` 申报覆盖范围。
- **执行侧**：`execution.py` 的 `MatrixRuntime` 按 Contract 执行 Adapter；`MatrixBindings` 提供 `read` / `write` / `write_sparse`，以及 `read_page_table` / `write_page_table`——把逻辑 Tile 映射为物理地址表，供原生 kernel 直接消费。`MatrixStep` 跨层持有读快照和候选事务，`MatrixBatchBindings` 支持混合对象及 padding 行；CUDA 页引用由 completion event 延迟释放，不为只读 Query 额外同步整条 stream。
- **现有池桥接**：`pool.py` 的 `MatrixPoolBridge` 复用 `PagedStatePool` 已分配的 `PagePool`，不重复分配 slab；按 Segment Root 缓存当前物理租约视图，Root 变化即失效。

**权威边界（避免两套管理系统）**：通用核心是 A/B/C 等矩阵记忆的**唯一**逻辑页映射 / Segment / Transaction 权威。MemT 通过 `models/common/matrix_adapter.py` 接入：paged 路径统一保留原生 Reader/Writer kernel，由 `MatrixStep` 固定跨层读快照、创建私有候选并在完成后发布；`StateRegistry / WorkerSessions` 继续负责会话与控制面，`PagePool / SlotAllocator / DMA` 继续负责物理资源与在途保护。C1–C4 已删除 paged 直连与 contiguous slot 执行路径、`matrix_contract` 开关及各模型的 slot 数值入口。Factory 恒用 `PagedStatePool`；`state_layout` 仅选择物理 backing，不改变编排和事务。通用核心不得导入任何 `models/` 算法模块，有单测强制。

**测试**：`tests/matrix/` 覆盖 A/B/C 共用管理器、COW、回滚、克隆结构共享、兼容性保守失效、核心零 MemT 依赖、页表桥接（CPU + CUDA）；`tests/integration/matrix_contract_regression.py` 在 CUDA 上验证 A/B/C 共用管理器且实测 HBM 峰值不超过声明预算；`tests/integration/state_batch_regression.py --state-layout paged --eager-only --compare <contiguous-eager>` 与 contiguous eager 路径逐张量对比；`tests/integration/path_equivalence.py` 验证两种物理 backing 的 matrix 执行与独立稠密数值基线的输出、最终状态差值均为零。`convergence_smoke.py` 用同一个 Qwen checkpoint 和相同参数通过三个启动脚本验证完整 HTTP 生命周期、快照哈希和生成分数。

### 7.1 Segment 与 Page 的职责

MemT 的状态由模型几何决定，Commit 对固定大小矩阵执行稠密读改写。Segment 负责一致性，Page 负责物理存储和寻址。

| 对象 | 当前实现 | 约束 |
| --- | --- | --- |
| Segment | `StateHandle` 对应的全部本地记忆层 | 全部层和参与 rank 成功后才确认 Commit、推进版本 |
| Logical Page | `(handle, layer, head)` 对应完整 FP32 `(K,V)` | 同一次确认的状态版本；当前没有 V 切片 |
| Physical Page | 几何桶内独立的 `PageLease` | 池身份、Generation、Pin、传输所有权和 GPU 副本版本 |
| Bundle Lease | 兼容现有准入协议的整段租约 | 记录各层 head 到物理页的映射，不持有整段 GPU 张量 |

Published 的页在 Commit 中保持只读。paged 路径通过通用矩阵编排为每次稠密 Commit 分配新的完整 Candidate 页集，不预复制或清零将被完整覆盖的旧页。只有全部层成功且写入完成后才 Publish，Abort 在计算和传输完成后回收本次 Candidate，已发布状态保持不变。

### 7.2 页形状与几何桶

```text
read[t,h,v]   = scale * sum_k q[t,h,k] * S[h,k,v]
v_new[t,h,v]  = u[t,h,v] - sum_k w[t,h,k] * S[h,k,v]
S_next[h,k,v] = 2**g_last[h,k] * S[h,k,v] + sum_t kg[t,h,k] * v_new[t,h,v]
```

第一阶段使用完整单头页，保持现有归约和舍入顺序。各层 H、K、V 来自 `StateGeometry.layer_shapes`，形状为 `[1,H,K,V]`。每个 worker 按 `(K,V)` 建立独立几何桶，不要求所有层使用同一种大小。

| 几何 | 每页有效字节 | 每头页数 |
| --- | --- | --- |
| `K=128, V=128` | 64 KiB | 1 |
| `K=32, V=32` | 4 KiB | 1 |

`state/page_pool.py` 预分配 FP32 slab，页起点按 256 字节对齐，目标 slab 大小为 2 MiB，单页大于该值时保留完整页。每页独立分配和回收，同一状态的 head 可以位于不同 slab。`state/paged.py` 管理整段到页租约的映射。

状态递推对 V 列具有可分块结构，未来可扩展为 `(layer, head, full_K, v_range)`。但 Memory 层输出的 RMSNorm 跨完整 head 的 V 维归约，整个层不能按 V Block 独立归一化。该扩展需要完整数据流、页表坐标和数值验证，目前未开放配置；具体约束见 §7.13。

### 7.3 页表与版本确认

`PagedStatePool.storage` 保存层描述符，用于几何和设备检查。所有前向由 `MatrixStep` 持有跨层读快照和 Candidate 事务，经 `MatrixBatchBindings` 从逻辑 PageRef 生成 `[samples,H]` 的 GPU int64 读写地址表。Padding 使用零地址并在内核中掩码，Step 结束即清除临时绑定。`page_table()` 仅用于物理后端和独立内核诊断，不是第二条执行路径。

每页保存自己的 Generation、执行 Pin、传输所有权和 GPU 副本版本。整段租约的 Pin/传输操作会覆盖该段全部页。`StateRegistry.inspect` 检查有效 GPU 副本中所有页的版本，版本不一致直接拒绝使用。通用 CUDA 路径用 completion event 保护地址表实际引用的页：Query 可以异步释放引用而不额外同步整条 stream；Commit 必须在事件确认写完后才能原子发布，失败或取消同样在确认后关闭绑定并回收引用。

Host 的完整连续或 mmap backing 继续由 Segment 管理，页偏移由层/head 几何确定。Host 副本版本、pending 操作和完成事件仍在 `StateRecord` 中登记；当前一次传输覆盖完整 Segment，未开放同段内多个独立页操作并行确认。

H2D 完成且操作身份、租约和缓冲区检查通过后，才确认全部目标页的版本；部分传输失败会使目标失效，保留有效来源。完成状态无法确认时保留所有权并隔离，不能复用相关页。Writer 仍按完整层覆盖与跨 rank 协商结果确认整段版本。

### 7.4 Reader / Writer 的分页执行

- Qwen、Qwen3.5 与继承 Qwen Memory 的 Nemotron：Reader 使用地址表直接读 FP32 页，Writer 在原 WY 扫描内加载源页并写入目标页，不组装完整 GPU 状态张量。
- DeepSeek Flash：Writer 直接寻址页；Reader 将需要的页转换为既有 BF16 workspace，再调用原 GEMM，以保持原有数值顺序。该 workspace 是临时计算开销。
- Snapshot、Clone 和管理操作通过 `read_layer` / `write_layer` 接口访问。`read_layer` 可临时组装单层张量；这些入口不属于分页前向计算路径。

当前页表绑定仍由整段准入和执行租约保护。GPU 页池独立于 KV cache，通过已有 SGLang pool 初始化 hook 在 KV 容量确定前预留。第一阶段不需要新增 SGLang 源码补丁。

### 7.5 迁移、I/O 合并与失败处理

LRU 以完整 Segment 为淘汰单位，H2D/D2H 根据页映射生成拷贝视图。当来源和目标的页数据都在同一 backing 内物理相邻且无填充间隙时，合并为连续 I/O extent；跨 slab 或存在对齐空隙时分别传输。它们复用既有有界 staging 和整个传输的完成事件。

GPU 热命中保留驻留页，重复 Query 不发起 H2D。脏 GPU 副本必须写回并确认 Host 最新，才能释放物理页。源和目标在 DMA 期间都被保护，失败后沿用现有 quarantine、drain、Abort 与进程组恢复协议。

页池分配失败会回滚已预留的页和 bundle。Kernel 或后续层失败时整个 Candidate 不可发布，待已启动工作完成后统一回收；Published 保持有效。

### 7.6 CUDA Graph 与逐层窗口边界

`MEMORY_DECODE_GRAPH` 使用与 eager 相同的 `MemTMatrixAdapter` 页读取入口。捕获只固定页表缓冲区和物理 slab 的所有权；回放前用当批 `MatrixStep` 快照生成地址，检查代际和内容版本。缓存键包含实际页指针，因此同一逻辑槽号在 COW 后也会刷新，查询 pin 与快照保持到 completion event 完成。

开启 `matrix_hbm_bytes` 后，完整 FP32 状态保存在 Host，固定预分配的一至两组 HBM 窗口跨对象、跨层复用。DMA stream 通过 ready/consumer/completion 事件保护输入、输出与 pinned staging；Root 只在所有回写确认后发布。该模式目前限定单 GPU eager，启动时拒绝 graph 和多 rank。

驻留模式保留 Publish、Reset、槽代际复用、同槽 COW 换页和整段 Host 换入的 CUDA Graph 回归。TILED 的跨层复用、双窗口预取、多对象批次及失败回滚见 §7.19 的独立验收。

### 7.7 容量与性能口径

```text
pages_per_segment     = sum_layer(H[layer])
segment_payload_bytes = sum_layer(H[layer] * K[layer] * V[layer] * 4)
physical_page_bytes   = align_up(K * V * 4, 256)
gpu_state_bytes       = sum_bucket(page_capacity * physical_page_bytes)
                        + total_page_capacity * 8  # 物理地址表
```

`state/capacity.py` 与 `tools/capacity_report.py --state-layout paged` 使用同一公式，报告 payload、页数、对齐和常驻地址表。GPU pool 的 `nbytes` 与该规划一致；SGLang hook 使用对齐后的占用预留状态预算。WY/Reader workspace、批次页表和 native 模型/KV 开销仍按运行时临时开销计量。

默认驻留模式按上述公式预留完整工作集。开启 Host 页流式模式后，HBM 窗口占用为 `buffers * window_bytes`，剩余声明 HBM 预算用于 packed 投影和 Writer workspace；Host 预检同时包含 canonical 页、pinned staging、radix 索引和有界诊断历史的保守额度。一次稠密 Commit 仍改写全部页，完整快照仍传输整段数据；降低 HBM 峰值伴随 PCIe 流量与延迟成本。

稠密 COW 在读取旧 Candidate 时需要一份新的完整 Candidate 页集。物理页容量按 `gpu_slots + max_inflight_commits_per_rank` 预留完整 head 页集；逻辑 bundle 槽数仍为 `gpu_slots`。这份预留已统一计入 factory、容量报告、launcher identity 和 SGLang 状态预算。连续 backing 同样包含页地址元数据。事件保护或隔离页超出声明容量时明确报 `CapacityError`，不会静默扩容。

### 7.8 当前实现与验收范围

以下状态以 2026-12-06 的单 GPU eager 本地验收为准，证据登记在 §7.19。

| 能力 | 当前状态 | 工程入口 |
| --- | --- | --- |
| MemT head 页、数值与快照 | 多对象混合批次、连续 Commit、padding、Clone/Reset 和完整 safetensors 快照通过冻结基线对照 | `models/common/matrix_adapter.py`、`tests/integration/` |
| 页副本与批次 DMA | Host 为权威副本；一至两组 HBM replica window，校验物理代际、修订和 operation；未确认完成保持隔离与计费 | `runtime/matrix/replicas.py`、`pages.py` |
| Segment 与事务 | 持久化 byte-radix 页表；仅复制索引路径、保留历史 Root；全量/局部 COW、稀疏、追加/缩小及原子发布 | `runtime/matrix/page_table.py`、`segments.py`、`transactions.py` |
| 5b–5d 流式执行 | 多对象稳定顺序执行、窗口跨层复用、连续多 Commit、双 lane DMA；不支持的 FULL 回退明确拒绝 | `runtime/matrix/execution.py`、`runtime/execution/executor.py` |
| 5e 三类 Memory block | Qwen/Nemotron/DeepSeek 真实 block 的单/双窗口输出及 FP32 状态逐位一致；不同大模型 checkpoint 未在本机验证 | `tests/integration/family_tiled.py` |
| 兼容性与失效 | 依赖闭包、四类判定、保守 Unknown、验证转换、原子重建/失效及模型绑定 | `runtime/matrix/compatibility.py`、`invalidation.py` |
| tenant 与账本 | 可信配置绑定 session；配额、借用、归还、HTTP FIFO/轮转/老化、有界等待和队列；Host/HBM/候选/隔离计费 | `runtime/tenancy.py`、`server/fairness.py`、`matrix/ledger.py` |

整段 Host cache 仍采用 §7.5 的 Segment LRU 策略；Host 页流式执行使用上述固定窗口策略。两者都走同一 matrix 执行契约。远期 F、跨机、流式 graph、自动崩溃恢复和研究创新比较不在本次验收范围。

### 7.9 V1.1 的目标、范围与模块边界

目标是管理矩阵记忆的成本、用户资源权益和语义失效。分页是基础设施；必须分别证明物理存储正确、逻辑版本正确，以及模型语义兼容。

V1 管理二维稠密矩阵及矩阵集合，覆盖固定形状、行列追加、缩小、局部和稀疏坐标更新。首个 GPU 集成为 MemT，首个状态后端保持 FP32；Descriptor 显式记录 dtype，未验收的类型不能隐式转换后使用。固定 Tile Shape 在一个 Layout Epoch 内不变。任意 reshape 创建新 Layout Epoch，transpose 只有在布局和执行后端明确支持时才可仅改映射。

新核心先按单进程、单 GPU + pageable Host + 有界 pinned staging 实现。SSD、跨进程持久恢复、通用分布式矩阵、多写者、Delta 执行和自适应 Tile 不纳入该通用流式版本。MemT 的完整页读取 Memory Graph 已接入当前 matrix 快照；TILED 图回放仍待独立验收。现有 MemT 多 rank、mmap、快照和决策日志路径保留；它们的已有能力不能自动作为新核心的验收证据。流式模式通过独立显式能力配置接入，不能把现有 `state_layout=paged` 静默改成新模式；新模式启动时拒绝未经验证的多 rank 和 Memory Graph 组合。

| 模块 | 提供的契约 | 不承担的职责 |
| --- | --- | --- |
| Matrix Descriptor | 矩阵 ID、shape、dtype、布局和 Layout Epoch | Memory 数学公式 |
| Page Manager | 逻辑 Tile 到 PageRef 的解析、物理副本、迁移及生命周期 | 决定模型兼容性或改变算法 |
| Segment Manager | 不可变 Manifest、持久化索引、版本继承和根引用 | 保存物理指针 |
| Transaction Manager | Base Root、读写区域、私有写入、冲突检查和原子发布 | 选择物理驻留位置 |
| Execution Planner / Adapter | 计算依赖、访问范围、数值约束与工作集计划 | 越过资源预留或发布未完成状态 |
| Resource Manager | HBM/Host 预算、预留、tenant 配额、借用和准入 | 强制回收在途资源 |
| Ledger | 实际资源行为和失效原因的归因记录 | 保存矩阵副本或串行拦截每次 GPU 访问 |

通用元数据与策略不得导入模型层或 SGLang。MemT 的 layer/head 是 Adapter 生成的矩阵身份；`full_K × V_block` 是 MemT 的 Execution Tile，不能成为通用 Page Manager 的固定形状。

### 7.10 三种存储粒度与版本身份

```text
MatrixDescriptor = (matrix_id, shape, dtype, layout_epoch, tile_shape, layout)
LogicalTileKey   = (matrix_id, layout_epoch, tile_row, tile_col)
PageRef          = (page_id, content_revision)
PageObject       = (PageRef, dtype, stored_shape, payload_bytes, checksum, dependencies)
PhysicalExtent   = (extent_id, location, capacity_bytes, allocation_generation)
PageResidency    = (PageRef, extent_lease, offset, replica_revision,
                    validity, pending_operations, execution_pins,
                    transfer_owners, last_use_events)
TransferBatch    = (operation_id, page_operations, direction, dependencies, completion)
```

Logical Tile 用于坐标、读写集和失效定位；PageObject 表示确定的逻辑内容；Physical Extent 负责物理分配；Transfer Batch 负责 DMA 提交与完成汇总。一个 extent 可装多个页，回收单页只归还对应子区间；全部子区间可回收后才释放 extent。传输批次可包含多个不连续拷贝，同一完成事件不意味着它们组成一次连续 DMA。

Published PageObject 不可变。替换内容创建新 PageRef，迁移不改变 PageRef。边缘 Tile 的有效范围由 Descriptor 和页内容共同校验，填充区不得暴露为有效坐标。扩展原边缘 Tile 时构造新页，保护旧版本；缩小通过新 Descriptor/Manifest 限制可见范围，延迟回收无引用数据。

必须分别维护以下身份，不能共用一个 Generation：

| 身份 | 解决的问题 |
| --- | --- |
| Allocation Generation | extent/子区间回收复用后的陈旧租约 |
| Content Revision | PageRef 所引用的确定内容 |
| Segment Generation | 整个 Memory Object 的提交版本 |
| Layout Epoch | 逻辑坐标与布局规则变化 |
| Model Semantic Revision | 请求使用的模型和读写语义，与内容物理完整性独立 |

**共享旧页的 Content Revision 不要求等于新 Segment Generation。** Manifest G1 可以继续引用 G0 中未改变的 PageRef；副本校验必须针对叶节点引用的 PageRef，不能强制所有页随每次发布改成同一版本号。

### 7.11 页副本协议与安全回收

对某个 PageRef，只有持有相同内容修订且完成写入/传输确认的副本才可读。Host 与 HBM 可以同时为最新副本，“权威性”从 PageRef、replica revision、validity 和 pending operation 推导，不再另设可能与这些字段矛盾的单一 authority 布尔值。

| 事件 | 副本变化 | 可回收条件 |
| --- | --- | --- |
| Host 最新，提交 H2D | Host 保持有效，目标 HBM 为 INFLIGHT | 两端由传输租约持有 |
| H2D 确认成功 | Host/HBM 均为该 PageRef 的有效副本 | HBM 无执行/传输引用时可释放 |
| 私有 Draft 页写入 | pending write epoch；旧 Host 副本不得解释为新内容 | 写入确认前不得发布或释放目标 |
| 写入确认 | Draft 新修订的 HBM 最新，旧 Host 副本过期 | 必须先保留另一份有效新副本才能淘汰 HBM |
| D2H 确认成功 | Host 成为有效新副本 | 最后使用事件完成后可释放 HBM |
| DMA 部分失败 | 目标无效，已确认来源保留 | drain 后释放失败目标，不能提升版本 |
| 完成状态无法确认 | 相关 extent、子区间和引用进入 quarantine | 保持持有；不以超时作为可复用证明 |

每个页操作登记预期 PageRef、源/目标租约及 Allocation Generation、operation ID、write epoch 和完成事件。批次只有全部必要页确认成功，才能产生整批成功回执；失败目标不进入 Manifest 的可发布集合。

私有页更新后，“Host 过期”仅指该私有页新修订的副本；其他 Root 引用的旧 PageRef 及其有效副本保持有效，不能因新版本产生而一起失效。

引用分别计量：Manifest 索引引用、事务引用、请求/执行 Pin、DMA 引用和物理副本。没有 Segment 引用不代表 DMA 已结束；HBM 缓存可在存在逻辑引用时换出，但必须保留有效来源。只有逻辑引用清零且全部使用已确认结束，才能销毁页内容及最后副本。

Dirty Tracking 按声明的写集和成功写回执保守标记“可能改变”。不强制逐字节比较整个矩阵来证明变化；只有 Adapter 能证明内容未变时才复用原 PageRef。MemT 稠密 Commit 默认覆盖全部状态页，不声明稀疏写回收益。

### 7.12 Persistent Manifest 与更新事务

```text
Segment    = (object_id, segment_generation, manifest_root)
Manifest   = (matrix_descriptors, persistent_page_table_root,
              compatibility_descriptor, metadata)
Transaction = (base_root, base_generation, read_regions, write_regions,
               shape_delta, private_draft_root, reservation_ticket)
```

采用固定分支数的持久化 radix 页表，以逻辑矩阵/Tile 坐标编码为键；具体编码须稳定且包含 Layout Epoch。修改 d 个叶节点只复制必要索引路径，未修改子树共享；不得先展开全部叶节点再重建根。Root/索引节点的结构引用与页生命周期分开计量，避免每次 Commit 扫描全部页做引用增减。根校验利用已验证不可变子树和新路径覆盖信息，完整遍历作为额外审计，不进入每次小更新的必经路径。

V1 每个对象单写者、多读者。读请求持有不可变 Root 和模型语义版本；多矩阵事务共享一个根发布点。Commit 在锁或等价 CAS 临界区重新核对 Base Root/Generation、模型语义版本、写入覆盖、有效来源及 shape/layout，全部通过才一次切换 Active Root。旧事务不能覆盖新 Root。

| 更新种类 | V1 写入策略 |
| --- | --- |
| 全量/整页覆盖 | 直接分配新目标页，Kernel 从来源计算新内容，不预先复制目标页旧数据 |
| 部分页覆盖 | 页级 COW，保留未修改区域并应用更新；未触及页共享原 PageRef |
| 稀疏坐标更新 | 映射到受影响 Tile，合并同页更新后使用上述策略 |
| 行列追加 | 分配新增页；扩展旧边缘页使用 COW，更新 Descriptor 与 Root |
| 缩小 | 发布新的可见范围，旧 Root 读者继续有效，引用释放后回收 |
| 独占原地更新 | V1 仅允许无共享引用、无读者/DMA 的事务私有 Draft；写失败则丢弃整个私有结果 |
| Published 原地更新 | V1 不开放；没有读者仍不足以保证失败恢复，需另有 Undo/Shadow 协议才能引入 |
| Delta | 保留带操作语义的策略接口，V1 不执行 Delta Log；后续必须规定长度、读放大、合并期限和失败回滚 |

MemT 统一通过 matrix 编排，每次稠密 Commit 都创建新的完整 Candidate 页集。私有 Draft 在快照或其他版本继续引用其页期间不能独占修改。事务内一次 Commit 的失败使整个事务不可发布；V1 不承诺恢复失败 Commit 之前的私有中间状态。

跨对象 `MatrixStep` writer 以 source 的已持有快照为内容基线，同时登记 target 当前 Root 作为冲突基线；Candidate 分配或执行失败、主动 Abort 都不改变 target 的 Active Root。Commit 再次确认 target 基线未变化后才发布新 Root，并释放旧 target 根引用；source 的 Active Root 保持不变。

### 7.13 AccessPlan、Kernel 接口与 MemT V Block

Adapter 必须声明 `read_regions`、`write_regions`、`execution_tiles`、依赖 DAG、逐阶段 workspace、最大同时活动页、数值规则和安全释放边界。Page Manager 根据逻辑区域解析实际页集合。无法证明范围的 Adapter 使用全矩阵保守计划，不能申请较小工作集后让 Kernel 越界访问。

执行能力分为 `full_working_set`、`independent_tiles`、`ordered_reduction`，只有通过验证的 Adapter 才可声明后两种。Read/Write Set 声明不是自动访问隔离；开发验证须以边界 canary、未写区域对比、完整状态对比及可用的 GPU 访问检查工具检查声明。生产执行绑定固定的 Adapter/Kernel/访问契约版本，不接受任意调用方随请求提交未经验证的范围。

通用接口采用 `acquire_window → pack_or_bind → execute → confirm → release`：窗口描述符显式携带逻辑偏移、有效形状、物理 stride、PageRef/租约和依赖事件。默认后端允许 Gather/Pack 到有界连续 scratch；已有 Qwen 页寻址路径保留为 Adapter 后端。两者共用生命周期协议，根据正确性与实测成本选择，不要求退回全部 Gather，也不要求所有新算法改成页寻址内核。

**MemT 源码约束与第一条验证路径：**

1. Qwen 的 `models/qwen/layer.py` 先执行 QKV、门控投影和 Q/K 归一化；保留已有 GEMM 形状、stride、BF16 转换位置，先计算可复用的系数，再按 V 范围访问状态。
2. `models/common/state_scan.py` 的 WY 状态递推已有 V tile 维度；每个 tile 保留完整 K 归约及原 token/chunk 顺序。该结构支持验证分块假设，不能据此声称 Host/HBM 流式执行已实现。
3. `MemTRMSNormGated` 对完整 head 的 V 维求均方值。各块的原始读出先填入完整 `[tokens,H,V]` 读出缓冲区，之后按原实现一次归一化和门控；不得在每个 V Block 上分别做 RMSNorm，也不在 V1 改成分块统计归约。
4. 原生后续私有 Candidate 原地累积时，同一 V Block 的 Reader 必须先读旧块，再允许 Writer 覆盖该块。确认 D2H 和最后使用事件后才可复用窗口。首次 Commit 及通用 paged-contract 的每次稠密 Commit 都将 Published 来源与 Candidate 目标分开。
5. Flash 的 `models/deepseek/ops/_triton/wy.py` 共用方阵维度 D，当前 Reader 也会 Gather 完整 head 的 BF16 状态。不能直接传入矩形 `K × V_block` 并声称原 Kernel 可用；须显式适配独立 K/V、原始 stride 和 V offset，单独验证 GEMM 舍入与最终状态。
6. 单层 Qwen 验证通过后再接完整多层 Forward，随后验证 Flash/Nemotron 各自适配路径。每个不支持流式的路径保留全工作集回退；回退超预算时明确拒绝，禁止静默扩大池。

完整执行顺序为：预计算投影/系数 → 加载完整 K 的 V Block → Reader 写入读出向量对应范围 → Writer 生成私有目标块 → 确认并写回 → 复用窗口 → 汇齐读出向量 → 原有完整 head RMSNorm/门控 → 所有层及事务完成后发布。Query 跳过 Writer 和脏块写回。

Storage Tile、Execution Tile、Update Region 保持独立。一个 `full_K × V_block` 窗口可由多个逻辑二维 Tile 组装；首个 MemT 布局可选择 `(K,Bv)`，通用核心不读取 q/w/kg/g，也不假定 K/V 相等。

### 7.14 多资源预留、预算与回压

准入票据必须一起覆盖 HBM 活动窗口、scratch、页表、对齐、staging、Host 新页、Manifest 新节点及元数据。事务开始执行前，先解析或保守估计 Write Set，并预留完成它所需的 Host 容量；未知写集按全矩阵计费。新版本可逐块生成到已预留的 Host，不要求在 HBM 同时保存两个完整版本。

```text
B_HBM_managed = physical_extents + execution_scratch + device_page_tables
                + alignment + in_flight_or_quarantined_buffers
B_Host       = backing_pages + private_candidate_pages + pinned_staging
               + host_scratch + manifests_and_metadata
```

同一 backing 上的页视图只计一次物理容量；预留票据记录尚未物化的容量承诺，不重复算成实际分配。Pinned staging 单独设上限。预取使用同一票据中的额外窗口，不能隐式扩大预算。容量不足时区分“最小执行工作集超过硬上限”与“可等待资源暂被使用”：前者立即拒绝或选择已验证的更小 Tile，后者进入有界准入队列。

流式 GPU 池按并发执行窗口及其几何规划，不再按“全部状态 × 全部层”预分配。状态窗口和可界定的 workspace 上限必须在 SGLang 确定 native KV 容量之前预留；不得保留旧完整 GPU 池后再额外分配一组流式窗口。权重、KV 和其他 native 资源仍由其原预算负责。

预留采用全局固定资源顺序和全有或全无的票据获取；拿不到完整票据则归还本次临时资源，不持有一半新页再等待另一半。页池锁内不等待 GPU 事件。执行中只能使用已预留容量，不因 COW 临时申请无预算的空间。空间、计算或 DMA 失败后，旧 Active Root 不变，私有资源按完成状态清理或隔离。

事务可长时间持有 Host 候选页配额；HBM 执行配额按有界 Step/Window 租约获取，不能把整次长事务的全部页永久 Pin 在 HBM。初版先用单窗口串行路径证明预算，再加入双缓冲并重新核算 source、destination、Reader workspace 和 DMA 在途资源。不得用“两个 Buffer”代替实际峰值预算。

容量报告同时给出 managed pool 上限、实际分配、逻辑 live bytes、预留承诺、quarantine、scratch 与进程整体 CUDA 峰值。测试使用包含权重和 KV 的真实可用余量配置状态预算，不能把 PyTorch 缓存分配器保留量与实际活动数据混为一谈。

### 7.15 CompatibilityPolicy 与失效发布

Compatibility Descriptor 记录 schema、update/read semantics、Layout Epoch、dtype、producer/consumer model semantic revision，以及相关权重/算子/上游输入生成组件的依赖指纹。模型名字、patch_id、矩阵坐标和配置文件哈希都不足以单独证明兼容；依赖身份必须能绑定实际加载的组件。

Adapter 的策略接口为 `check(old_manifest, target_model) → classification/evidence`、`affected_regions()`、`transform()`、`validate()`。结果限定为 Reusable、Transformable、Invalid、Unknown。精确依赖相同可由已验证规则复用；转换只能执行已登记且经过数值验证的确定算法。Unknown 默认禁止目标模型消费，可以另行验证或重建，不能默认当作兼容。

局部失效使用依赖传播闭包，包括产生该记忆时的隐藏输入来源、共享归一化/门控以及上游层变化；不能只检查当前矩阵所属层。无法证明闭包范围时整对象失效。没有历史输入或有效重建方法时，保留明确的不可用状态，不能以全零初始化冒充恢复；冷重置是单独、显式的语义动作。

转换/重建构造私有新 Root，全部必需页兼容且有效后才发布。模型切换与可消费 Manifest 的绑定必须一致，请求 Pin 的模型语义版本不能在执行中被换掉。旧 Root 只有配对的模型仍可用时才允许继续服务；不得因转换失败让新模型回退读取不兼容旧 Root。

### 7.16 Tenant 公平与成本账本

tenant_id 是独立资源主体，可拥有多个 session/object；归属由服务端受信任映射确定，不能把每个新建 session 自动作为一个新配额用户。V1 共享可限于同 tenant 的 Clone，跨 tenant 页共享与分摊不在首版范围。

每个 tenant 记录基础 HBM/Host 配额、实际驻留、借用、执行 Pin、DMA、事务预留和等待时间。基础 HBM 权益总和不得超过扣除系统窗口/元数据预算后的可分配容量；借用可使用空闲用户暂未使用的权益对应容量，但不能占用活动票据已预留的资源。基础用户有新需求时，首先回收无 Pin、无 DMA 且可安全迁移的借用缓存，执行资源等待安全边界后归还，不能承诺即时抢占。

调度采用每 tenant FIFO、tenant 间轮转、最大并发事务/请求数和基于单调时钟的等待老化。就绪 tenant 在每轮至多获得配置的有界执行份额；超龄且可准入的队首优先。为旧等待请求保留即将释放的必要资源，避免不断被新小请求抢走。调度选择与回收应有稳定的 tie-break，不引入预测模型。

V1 以 Adapter 声明的安全边界调度；不支持暂停的路径在请求边界轮转，并限制请求 token/提交块规模，不宣称 Kernel 抢占或无条件 P99 上界。最小工作集超配额且无法合法借用的请求应明确拒绝或等待有界超时。资源公平按字节与 byte-time 统计，服务公平另计等待时间、完成量与执行时间，不能以页数替代。

| 行为 | V1 归因 |
| --- | --- |
| 私有/同 tenant 共享页驻留 | 所属 tenant，物理数据计一次 |
| 请求触发的 H2D/D2H、等候 | 发起请求的 tenant |
| COW、追加、转换与重建 | 所属更新/迁移任务及 tenant；系统发起任务另外标记 |
| 通用页表与调度器公共开销 | 系统成本 |

Ledger 异步或批量记录 HBM byte-seconds、传输字节/时间、旧内容复制字节、新内容生成字节、Manifest 节点分配、workspace、等待和失效原因。COW 复制放大与算法必需的新状态写入分开报告。先输出成本向量，不把不同单位无权重相加，也不为记账额外保存矩阵数据。

### 7.17 失败模型与发布不变量

| 失败点 | 必须保持的行为 |
| --- | --- |
| 预留或分配失败 | 不开始 payload 更新；释放本次临时预留，旧 Active Root 不变 |
| Kernel/访问契约失败 | 整个事务不可发布；源版本不变；等待已发起工作或 quarantine |
| DMA 部分失败/迟到事件 | 不确认目标 PageRef；检查 operation/租约代际，不让旧事件确认新分配 |
| 任一层、矩阵或 Tile 缺失 | 不产生完整执行回执，不切 Root |
| Base Root 或模型语义版本冲突 | 拒绝 Commit，不能覆盖新版本 |
| Root 切换后清理失败 | 已发布结果保持生效；旧资源进入延迟清理，不把成功发布回滚成未提交 |
| 进程崩溃 | 新单 GPU 核心不承诺自动恢复内存状态；持久恢复必须另验数据与日志的原子顺序 |

必须保持：坐标覆盖唯一且完整、已发布内容不可变、多矩阵根原子切换、执行保持声明的数值规则、最后有效副本不丢失、在途资源不回收、模型兼容性通过后才消费。现有 safetensors、mmap 和决策日志分别有其用途，不能仅因文件存在便推导出完整页数据的崩溃一致性。

### 7.18 实施顺序与项目化落点

八阶段实现与本地验收已按 §7.19 登记。阶段 1 保留原单层证明；阶段 2–8 增补了 radix 结构、异步失败清理、真实多层有界执行、三类 block 数值与 HTTP 多租户竞争证据。该登记限定本机已执行配置，不推导多卡或其他 checkpoint 的发布资格。

| 阶段 | 交付与通过条件 | 主要依赖 |
| --- | --- | --- |
| 1：源码契约与单层验证 | 冻结 Qwen 的投影/Reader/Writer/RMSNorm 边界；完整矩阵大于 GPU 窗口预算，逐 V Block 输出和最终状态满足原数值标准，测出实际峰值 | 当前连续与分页基准 |
| 2：通用矩阵与 Segment | Descriptor、二维 Tile、独立 PageRef、持久化页表、结构引用；三类矩阵重组正确，单页更新只复制索引路径，旧 Root 有效 | 阶段 1 的接口约束 |
| 3：页副本与资源票据 | 单页版本/operation、Host/HBM 副本、批次 DMA、全有或全无预留；部分失败和迟到事件安全，空间与引用回到稳定值 | 阶段 2 |
| 4：事务与更新 | 全覆盖直写、部分 COW、稀疏坐标、追加/缩小、私有独占、Root 冲突检查；故障不改变 Active Root | 阶段 2–3 |
| 5：MemT 完整流式接入 | Step/Window Lease、跨层复用、连续多 Commit、Query、Clone/Reset/完整快照；先串行再双缓冲，Flash/Nemotron 单独验收 | 阶段 1–4 |
| 6：兼容性与失效 | Policy、依赖闭包、四类结果、转换验证和模型/Root 绑定；局部与全量失效、Unknown 不误复用 | 核心依赖阶段 2–4，MemT 策略验收依赖阶段 5 |
| 7：用户资源与账本 | tenant 身份、配额/借用/归还、轮转与老化、Host/事务预算、成本归因；竞争和长请求场景验证 | 阶段 3–5，与阶段 6 的策略实现解耦 |
| 8：系统对照与发布验收 | 完成 §7.19 的需求矩阵；对比连续驻留、现有整段 Host 换入换出、单/双窗口；报告收益、代价和不支持范围 | 阶段 1–7 |

阶段 1 只做有界单层执行验证，不把临时验证调度器当作最终 Page/Transaction Manager。正式核心接口由阶段 2–4 承接。数值与故障验证贯穿各阶段，阶段 8 汇总系统证据。

通用核心已落在 `runtime/matrix/`；现有 `state/` 作为资源后端（`PagePool` / DMA / Host）复用，HTTP 和 safetensors v1 不因内部重构自动改格式：

| 已实现模块 | 单一职责 |
| --- | --- |
| `contract.py` | `MemoryContract` 与 `ExecutionAdapter` 协议边界 |
| `descriptor.py` | 矩阵、二维 Tile、布局与坐标验证（无 torch） |
| `plans.py` | `AccessPlan` / `UpdatePlan` / `OperationPlan` 与执行阶段依赖 |
| `coverage.py` | 逻辑矩形区域的精确覆盖判定 |
| `compatibility.py` | 兼容性描述、策略协议与保守失效判定 |
| `pages.py` | `PageManager`：物理页分配、引用、COW、pin、scratch 与成本计数 |
| `page_table.py` | 持久化基数页表（结构共享） |
| `segments.py` | `SegmentManager`：Generation、快照、原子发布、结构共享 |
| `transactions.py` | `TransactionManager`：Candidate、COW、Commit、Rollback |
| `execution.py` | `MatrixRuntime` 与 `MatrixBindings`（含页表桥接） |

GPU/Host 数据操作复用现有后端或放入对应迁移模块，模型公式留在 `models/<family>/` 的 Adapter，流式编排留在 `runtime/execution/`。纯元数据文件不引入 torch/SGLang。避免把上述职责集中到 `paged.py` 或继续扩张 `executor.py`。

测试按子包镜像源码（`tests/state/`、`tests/residency/`、`tests/matrix/` 等）与 `tests/integration/`；新核心确有独立职责时采用正式单测命名，不创建 smoke/probe/debug 脚本。容量继续使用 `tools/capacity_report.py`，性能继续复用现有基线入口，报告写 `/tmp` 或显式输出目录。单卡验证最多运行两个自建 GPU worker，优先串行。

### 7.19 需求覆盖与最终验收

本地证据目录：`../../.trae/specs/stages2-8-completion/validation/`；完整命令、指标和限制见 [阶段 2–8 验收报告](../../.trae/specs/stages2-8-completion/report.md)。下面的“通过”指单 GPU eager 的已测范围。

| 编号 | 要求 | 结果与证据 |
| --- | --- | --- |
| R1 通用性 | 固定、动态增长、局部/稀疏矩阵共用核心 | 通过：`test_management.py`、`matrix-abc.json`；16,384 坐标页表更新仅新增单条 radix 路径，1,024 页发布只 retain 一个变更页，历史 Root 可读 |
| R2 工作集成本 | 完整记忆大于 HBM 预算仍可运行 | 通过：`streaming-acceptance.json`；单对象 12 MiB > 预设 8 MiB；多次 Commit、Publish/Abort、Query、Clone/Reset 的四臂 94 项观测完全相等；包含窗口与 workspace 的实测峰值低于预算 |
| R3 复制与迁移成本 | COW 共享、全覆盖直写、版本热命中 | 通过：`test_management.py`、`test_replicas.py`、`matrix-abc.json`；页修订一致热命中不重复 H2D；稠密 MemT 的完整 H2D/D2H 成本在四臂报告中单列 |
| R4 原子性与生命周期 | 不完整状态不发布，在途资源不回收 | 通过：`test_atomic_rebuild.py`、`test_replicas.py`、`family-tiled.json`；覆盖分配/Kernel/事件查询/确认失败、迟到 operation、Root 冲突，以及延迟 GPU 后的 stage 异常和后续重用 |
| R5 数值语义 | 输出、每次 Commit 状态及多步累积符合原算法 | 通过：C0 `c0.log` 三路径 diff=0；`streaming-batch.json` 与冻结 C1 的 108 项哈希相同；三类真实 block × 单/双窗口逐位一致；既有公式参考测试通过 |
| R6 兼容失效 | 不兼容数据不复用，验证后原子发布 | 通过：兼容性四态、闭包外变化、转换失败、无来源、局部/上游/全局失效、整组 fence 失败、模型替换和重建 Base Root 冲突测试 |
| R7 多用户公平 | 基础配额可服务，借用可归还 | 通过：`tenant-competition.json` 的大小用户/长持有/持续到达；FIFO、轮转、aging、超时和队列上限单测；`current-http/*-competition.json` 的三大租户会话与一个小租户会话真实并发请求全部完成，报告等待与服务量 |
| R8 Host 与总预算 | 页、staging、候选、元数据和隔离均有界 | 通过：Host 分配前预检、持有到确认完成、隔离回收退款、晚绑定峰值与槽复用归因测试；窗口/Host/元数据额度、HBM byte-time、allocator 保留量和进程 RSS 均记录；request 诊断保留最近 2,048 项，事件历史有界 |

对照必须固定 checkpoint、输入序列、数值设置、用户负载、HBM/Host 预算，分别报告吞吐、P95/P99、传输量、HBM byte-time、冷/热状态和元数据成本。降低峰值不等于提高吞吐，新增 PCIe 流量与等待时间也必须报告。

流式峰值测量时不得在 GPU 另存完整输入矩阵或完整 oracle 状态绕过池预算。基准与流式臂串行运行，基准结果先归档到 CPU 并释放 GPU 引用；同步后重置峰值计数，再测流式臂。报告活动分配与 allocator 保留量，并以管理器分配账目交叉检查，防止“窗口很小但池外仍有完整矩阵”的假收益。

本次结果证明已测单 GPU eager 配置可用。冷启动/autotune 的临时分配单独披露，不包含在稳态 8 MiB 结论中；驻留和整段 Host 臂在同一 8 MiB 上限下不可容纳，只作为超预算参考。不同大模型权重、多 rank、流式 graph 与崩溃恢复仍须分别验收。与 CUDA VMM/普通 Buffer 的研究比较另行开展，Page Table、COW、Manifest 或 DMA 双缓冲本身不作为研究创新结论。

---

### 7.20 SGLang 通用状态管理接入：接口对齐与第一阶段

依据当前实际运行的 SGLang 0.5.16 源码，优先复用下列边界。它们不是一个已经支持任意矩阵的统一接口，接入时需要保留各类状态的语义。

| SGLang 现有接口 | 原有职责 | 我们的接入边界 |
| --- | --- | --- |
| `ModelRegistry`、`LinearAttnModelSpec` | 识别架构、配置和计算后端，声明线性注意力缓存能力 | 模型发现与能力声明；MemT 是额外记忆残差，不能为了接入而冒充原生 GDN 状态 |
| `BaseLinearStateParams`、`Mamba2StateShape` | 声明 conv/temporal 状态的形状、dtype、层和 TP 分片 | 借鉴状态描述方式；适配器仍需说明其实际布局、访问范围与数值规则 |
| `KVCacheConfigurator` | 分配原生 KV/循环状态预算，选择池与分配器 | 在原生 KV 容量确定前预留托管状态和工作区；正式 provider 接入仍待替代当前 hook |
| `PoolEntry`、`HostPoolGroup` | 组织不同状态池、层映射、分配/回收与 Host/Device 搬运 | 对齐池和传输生命周期；不因名字相似就认为索引空间可以直接互换 |
| `FULL/SWA/MAMBA`、`CacheInitParams` | 按组件管理前缀缓存、锁、逐出和迁移 | 复用适用的生命周期；MemT 发布/候选事务不能直接视为可复用前缀缓存 |

第一阶段已经抽离**工作区需求与预算求解**：

1. `runtime/matrix/workspace.py` 定义不导入 torch、SGLang 或模型代码的 `WorkspacePhase` 和 `WorkspaceRequirements`。每阶段声明 `fixed_bytes + tokens × bytes_per_token`；临时分配重叠的内存必须计入同一阶段，跨层顺序执行取峰值，物理窗口 lane 另计。
2. `models/common/workspace.py` 持有当前 MemT 的状态扫描与输出归一化公式、head 几何及元数据预留。其他算法必须声明自己的需求，不套用 MemT 公式。当前 MemT 页面和 kernel 仍保留原 FP32 约束。
3. `MemoryContract.workspace` 携带适配器声明。启动和 worker 装配使用同一 provider；实际执行在投影前读取适配器契约进行预算检查，缺少声明或预算不足立即拒绝。通用预算求解器不读取 `num_heads`、`head_dim` 或 `[1,H,K,V]`。
4. `/memt/identity` 的 `streaming_workspace` 导出解析后的 token 上限、物理 lane 字节、管理 HBM 和阶段声明，便于核对实际生效配置。HTTP 准入规则及原有 numerics 行为保持不变。

该契约当前表达关于 token 数的仿射上界；非线性或其他工作量维度需由适配器给出已证明的保守上界或扩展契约，不自动推断。声明不等于分配隔离，物理峰值仍通过 GPU 验收交叉检查。

该工作区拆分阶段本身未修改 SGLang 源文件、未新增上游 CLI 开关，也未将原生 Mamba/GDN 池切换到我们的流式执行。随后原生预算和 eager 生命周期接入见 §7.21，真实 GDN 驻留池适配见 §7.22。当前模型和单张 RTX 5090 保持不变。

本阶段验证：421 项测试、389 个子测试通过，CUDA 未跳过；全部六个记忆层的六组 GPU 工作区验收通过，准入上界与上一版完全一致；2,048-token 提交、4,096-token 查询在并发 1/4/16 下共 192 次 HTTP 查询与驻留臂输出、状态及重复轮次精确一致。默认 16MiB 预算仍解析为 72-token 上限，73-token 查询/提交返回 400 后同一会话可继续使用。完整证据为工作区 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a9-generic-workspace.json`；这些检查证明本次契约拆分保持原有行为，不代表原生非 MemT provider 已接通。

### 7.21 SGLang 原生 State Provider API v1

原生接入以独立的 `patches/sglang-state-provider.patch` 交付，针对固定 SGLang
0.5.16，核心不导入 `memt_sglang`。首阶段接入以下三个文件；§7.22 再扩展至六个：

| 文件 | 原生职责 |
| --- | --- |
| `model_executor/state_provider.py` | 注册 provider、冻结预算计划、生命周期状态机、异常回收与可重试关闭 |
| `mem_cache/kv_cache_configurator.py` | 在 provider 分配前从 native KV 预算扣除完整声明票据，然后初始化 provider |
| `model_executor/model_runner.py` | 发现 provider、完成 KV 后校验、在 eager 实际执行边界调用 begin/end |

模型在加载阶段调用 `register_state_provider(model, provider)`。provider 实现
`plan(runner) -> StateProviderPlan(name, reserved_bytes)`、`initialize`、
`after_kv_initialized`、`begin_forward`、`end_forward(success)` 和 `close`。
plan 只声明需求，不能分配负载。预算先于初始化计算，初始化之后禁止再次按相同
票据扣减预算，避免实际分配和声明重复计费。完整 HBM 票据包含尚未分配的工作区；
先前旧接入只让 native 规划看到已分配的物理窗口，原生接入修正了这一缺口。

初始化失败会按逆序清理已经开始的 provider，禁止在同一 worker 重试分配。
forward begin 部分失败或模型抛错时逆序回调 `end_forward(False)`；完成回调失败
会使 manager 进入失败态。关闭失败保留未释放的 owner 并禁止新 forward，可以
再次关闭；已成功关闭的 provider 不会重复关闭。provider 负责 CUDA 完成围栏和
自身事务语义；该 API 不保证多个 provider 的跨对象原子发布，也不提供 kernel 抢占。

MemT 实现在 `models/common/state_provider.py`，仍使用既有状态池和计算适配器。
原生模式不安装 `ModelRunner.alloc_memory_pool` 的旧 monkeypatch，模型包装器也
不再重复调用 runtime.begin/finish；会话控制、权重识别和模型投影适配仍保留原有
MemT 接入逻辑。未注册 provider 的普通模型与 draft worker 保留原生池选择；
普通模型不自动获得额外记忆语义。

API v1 限 eager，启动前拒绝图捕获、推测解码与 post-capture KV 扩容；MemT
provider 另限制单 GPU、串行调度、原子 prefill。本阶段尚无真实 GDN 接入，随后
驻留池接入见 §7.22；`PoolEntry/HostPoolGroup` 的数据适配和更广执行模式仍待实施。
本次仅在隔离副本测试，未覆盖安装包；当前 Qwen3.5-0.8B 和 RTX 5090 不变。

启动参数 `--state-provider-mode auto|native|legacy` 显式控制接入方式。
identity 返回模式、版本和 API 实现哈希；metrics 的
`memt_state_provider_reserved_bytes`、`memt_state_provider_forward_total`、
`memt_state_provider_failed_forward_total` 用于核对实际执行。
失败 forward 计数指模型执行/回调失败，不等于客户端断流次数；一次已完成的只读
forward 可以在客户端断流后通过请求退休流程安全结束。

验证与源码快照见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a10-native-state-provider.json`。
CPU 检查直接应用交付补丁并执行其中实际预算/分配方法，包含独立的非 MemT 状态
provider；它证明接口可独立使用，不代表另一个真实模型已完成部署验收。

两种依赖环境各通过 436 项测试、389 个子测试，CUDA 未跳过；192 次长输入查询
和 96 次默认预算查询在并发 1/4/16 下逐位一致，长输入结果也与旧接入精确一致。
读查询断流后会话可复用、发布状态不变；73-token 输入仍在 72-token 默认上限前
拒绝。流式长输入臂的 native reservation 为 1,342,177,280 bytes，默认臂为
16,777,216 bytes，均完整扣除票据；resident provider 预留状态池和地址表，临时
激活仍由公共运行空间承担，不能将这张票据解释为整个进程峰值。

### 7.22 第二个真实 provider：原生 GDN 驻留池

在同一 Qwen3.5-0.8B checkpoint 和单张 RTX 5090 上，原生 GDN 成为第二个真实
provider。新增原生 `model_executor/gdn_state_provider.py`，不导入 MemT；
`server_args.py` 提供两个 opt-in 开关，`scheduler.py` 在标准 `/server_info` 返回
绑定和审计状态。交付仍为独立补丁，安装包未被覆盖。

通用接口新增 `StateTensorSpec`、`NativeStatePoolBinding` 与
`StateProviderPlan.budget_owner`。它们描述实际层号、槽位、轴、shape、stride、
dtype 和字节数。GDN 读取原生 `BaseLinearStateParams`，校验真实 native pool，
包括 dummy slot、原生层映射、连续独立存储和后端缓存的逐层视图。

| 本次实际绑定 | shape | dtype |
| --- | --- | --- |
| 卷积状态 `conv.0` | `[18, 17, 6144, 3]`，层/槽/通道/历史 | BF16 |
| 循环状态 `temporal` | `[18, 17, 16, 128, 128]`，层/槽/头/value/key | FP32 |

18 个 GDN 层来自当前模型配置；17 个槽包含 16 个可分配槽和一个原生 dummy 槽。
总 payload 为 332,144,640 bytes（约 316.8MiB），已由原生 Mamba 预算承担，
因此 `budget_owner="native"` 的 provider 额外预留必须为零。MemT 仍独立声明
完整票据。开启 GDN provider 前后，两者合计外部预留和 65,536-token 容量均不变。

`ModelRunner` 先建立原生配置元数据，再注册 GDN 并冻结所有 provider 计划；
KV 分配后绑定池。每次 begin 校验池、层映射、张量对象、地址和布局没有变化。
生命周期范围覆盖原生 deferred Mamba clear/COW 和模型执行，计算内核与原生
分配/回收算法均保持原实现。`close` 解除逻辑使用，物理池仍归原生 allocator。
原生状态部分更新后若 forward 失败，会使 manager 失效并要求 worker 重启；
没有为 GDN 添加快照回滚，也没有跨 provider 原子发布保证。

`--enable-gdn-state-provider` 默认关闭；当前只验收单卡 CUDA、串行 eager、
关闭 radix cache 和原子 prefill。图捕获、推测执行、disaggregation、ReplaySSM、
page-major、unified memory 和随机缓存舍入均拒绝。`--gdn-state-provider-audit`
可单独用于开启/关闭 provider 的对照；同步回读活动请求，最多保留 128 条指纹。
审计有额外开销，不参与性能结论。

两种依赖环境各通过 444 项测试、389 个子测试，CUDA 无跳过。192 次长输入
查询（2048-token 文档/4096-token 查询、并发 1/4/16）在驻留/4MiB MemT 窗口
之间逐位一致，也与上一阶段精确一致。另有默认 16MiB 预算下 48 次查询，覆盖
并发 1/4/16、超限拒绝和只读查询断流后的会话复用。
独立启停 GDN provider 的相同输入测试各记录 54 次 forward 状态，覆盖全部
18 层的卷积及循环状态；两组指纹逐项相同，每类状态各有 45 个不同指纹，确认
真实状态持续更新。输出 token、文本和 MemT 发布状态也完全一致。

验证记录见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a11-native-gdn-provider.json`。
这一步完成驻留池的通用绑定、计费归属和生命周期接入。GDN 尚未使用 MemT
流式窗口，本阶段没有新增 GDN CPU offload 或节省 GDN 显存的结论；随后逐层
offload 见 §7.23。其他模型、矩阵几何和执行模式需要独立验收。

### 7.23 原生 GDN 有界 CPU offload

同一 checkpoint 和单张 RTX 5090 下，新增原生 `model_executor/gdn_offload.py`。
`--gdn-state-offload` 默认关闭；开启后使用 `HybridReqToTokenPool` 的显式 pool
factory 创建 CPU backing 和一个 GPU 层窗口，不先创建完整 GPU GDN 池。
补丁现触及九个原生文件，新增修改范围是池 factory、GDN backend 层调用边界和
offload 实现；卷积与 GDN 计算内核、模型投影和 native 槽位分配算法均未修改。

CPU backing 保持原生 `[layer, slot, ...]` 布局、BF16/FP32 dtype 和所有槽位，
包括 dummy slot。GPU 窗口保持原生逐层张量布局；只有持有当前层 lease 时，
`mamba2_layer_cache` 才返回这个窗口，禁止缓存并跨层使用。GDN backend 的
完整 decode/extend 调用处于 lease 内，先 H2D、执行原生内核、再 D2H，在当前
CUDA stream 同步后才能复用窗口或修改 CPU backing。没有 DMA/计算重叠。

deferred clear/COW 仍在 provider forward 生命周期内，但数据操作改在 CPU
backing 上完成；COW 保持源快照语义，逐层逐张量处理，临时张量不超过一层。
native 请求槽位的分配与退休保持原算法。布局、地址、重复层、缺失层或中途
失败会禁止继续执行；部分原生更新不能回滚，仍要求重启 worker。物理池的
所有权仍属于 native request/cache 生命周期，provider close 不独立释放原生池。

预算由同一原生配置推导，在任何状态张量分配之前检查。CPU 上限覆盖全池负载
与一层 COW 张量临时空间；索引/对象元数据、进程 RSS 和库分配不属于该票据。
GPU 按各张量向 2MiB 取整保守预留，实际分配大于预留则拒绝；native KV 规划
只扣该窗口预留，不再扣全层 GPU 状态，manager 也不重复扣 GDN 票据。

| 当前 18 层、17 槽（含 dummy） | bytes | MiB |
| --- | --- | --- |
| 原生 GDN 驻留 GPU 张量 | 332,144,640 | 316.8 |
| offload GPU 窗口负载 | 18,452,480 | 17.6 |
| offload GPU 实际分配（含 allocator 取整） | 19,501,056 | 18.6 |
| native KV 扣除的 GPU 预留 | 20,971,520 | 20.0 |
| CPU backing / COW 张量临时空间上限 | 332,144,640 / 18,452,480 | 316.8 / 17.6 |

本次配置上限为 GPU 32MiB、CPU 512MiB。单独状态池探针同时测量了启动峰值，
没有完整 GPU 状态池的临时峰值；相对原生驻留池实际减少 312,643,584 bytes
（约 298.2MiB）。该结果只覆盖 GDN 状态池，不能解释为整个模型/进程峰值。
端到端验收中 token 容量仍为 65,536，因为测试使用相同显式容量上限，不能据此
声称已经测得容量或吞吐提升。

驻留/CPU offload 的 54 次状态审计逐项相同，涵盖全部 18 层两类状态；输出
token、文本和 MemT 发布状态精确一致。另有 192 次长输入查询和 48 次默认预算
查询，覆盖并发 1/4/16、槽位复用、超限拒绝和只读断流后的会话复用；长输入也
与上一阶段 GDN 驻留实现逐位一致。两种依赖环境各通过 453 项测试、389 个
子测试，无 CUDA 跳过。独立 GPU 探针还比较了真实 CUDA 索引下的 clear/COW
和整池最终内容。

验收与源码快照见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a12-gdn-offload.json`。
当前要求单卡串行 eager、关闭 radix cache、原子 prefill、显式请求数上限，拒绝
memory saver 和 §7.22 的其他未支持模式。逐层窗口随槽位数增长，预算不足会
拒绝，不提供任意槽位数下恒定大小的 head/slot 分块，也未加入异步预取。
跨模型、外部 offload 基线和 E6 硬件轴仍未完成。

### 7.24 受控性能基线与活动槽位搬运

§7.23 的首版每层搬运整个 17 槽窗口，即使只有一个请求也搬运全部槽位。
本阶段在同一模型、RTX 5090、GPU 32MiB / CPU 512MiB GDN 预算下优化为
按实际活动槽位搬运；GPU 窗口依然容纳全部槽位，分配仍为 19,501,056 bytes。

`gdn_layer_state` 从后端实际 `ForwardMetadata.mamba_cache_indices` 建立传输
计划，每个 native forward 只同步读取一次，后续 18 层复用同一计划。`-1` 为
padding，不搬运；槽 `0` 若被实际引用则作为 dummy 搬运。合法真实槽不得重复，
索引越界、非整数/非一维、radix 跟踪状态和 forward 中替换元数据都会拒绝。
相邻槽合为连续 DMA 区间，使用原生物理索引，无索引重映射或 GPU gather。
H2D/D2H 均只覆盖这些区间，其他 CPU backing 保留原值。每个 forward 重新
规划，因此之前的 deferred clear/COW 对下一次换入立即可见；异常失效与同步
lease 语义沿用前一阶段，没有加入第二窗口或异步预取。

诊断新增 `transfer_policy`、`active_slot_layers_copied`、
`coalesced_ranges_copied`、`metadata_reads` 和 `last_active_slots`。
`H2D bytes = D2H bytes = 槽位/层计数 × 单层单槽负载`，可直接核对真实搬运量。
状态审计改为逐层计算活动请求与整池指纹，覆盖 dummy、空闲及非活动槽；
仍最多保留 128 条记录，启用时不参加性能结论。

性能测试统一使用 MemT 4MiB 窗口，只改变原生 GDN 驻留/全槽 offload/活动槽
offload。短输入为文档64/查询64 tokens，长输入为2048/4096；每档并发1/4/16，
每客户端先预热3个周期，每轮16次 commit+publish+query，测量3轮，共864次
查询。审计关闭，GPU 测量串行执行；NVML 每秒采样并确认无其他 CUDA 计算
进程。每轮 native 诊断在计时区间外采集；allocator 峰值包含启动和预热，设备
显存峰值为采样值。吞吐分母包含提交排队和完整周期，不能解读为纯 decode 吞吐。

| 输入 / 并发 | GDN 驻留 tok/s | 全槽 offload tok/s | 活动槽 offload tok/s | 相对全槽提高 |
| --- | ---: | ---: | ---: | ---: |
| 短 / 1 | 26.20 | 19.84 | 24.13 | 21.6% |
| 短 / 4 | 41.71 | 30.81 | 34.73 | 12.7% |
| 短 / 16 | 40.37 | 33.69 | 37.22 | 10.5% |
| 长 / 1 | 24.55 | 18.20 | 22.03 | 21.0% |
| 长 / 4 | 35.56 | 27.80 | 32.41 | 16.6% |
| 长 / 16 | 35.78 | 29.55 | 32.98 | 11.6% |

表中为三轮中位数，逐轮范围、TTFT/ITL p95、CPU maxrss、CUDA allocator 峰值
和传输计数见报告。单请求 GDN 双向传输由633.5降为37.3MiB/forward，减少
94.1%；并发档的实测累计传输减少约84%–88%，也受动态成批次数影响。
活动槽 offload 相对驻留仍有约8%–17%的吞吐代价，不能称为超越驻留的提速。
上述为本机受控负载的观测，没有置信区间、显著性或更广模型性能保证。

三种性能路径的 token、文本与 MemT 发布状态精确一致。独立驻留/活动槽
审计的54次记录也逐项相同，包含全部18层两类状态的活动请求与整池指纹。
定向测试覆盖稀疏区间、dummy、全padding、重复/非法索引、元数据替换、
不活动GPU行被污染后的CPU backing保持、COW后下一批次换入和失败后禁止复用。
另完成192次长输入、48次默认预算和256次并发槽位复用查询，覆盖超限拒绝及
读查询断流后的会话复用；两种依赖环境各通过464项测试、389个子测试，CUDA
未跳过。曾有一次默认预算测试在并发16预热阶段缺少SSE成功终止确认，无模型
异常栈；补充诊断后的复测及256次复用测试未复现，原因尚未定位，保留在报告中，
不能把复测成功解释为该HTTP中断已被修复。完整回归与失败记录见
`RSI/.trae/specs/sglang-native-memt-mainline/evidence/a13-gdn-active-slots.json`。

随后可稳定复现的后台取消传播缺陷及其修复见 §7.25；历史单次断流仍不能唯一归因。
此阶段未扩大可支持模式，未覆盖安装包，仍以固定 SGLang 0.5.16 源码补丁交付。
通用池接口整理、异步化、外部基线和成本参数重标定仍为后续工作。

### 7.25 流终止确认与请求退休

HTTP 接入原本先捕获原生响应体，等待 worker fence，再向客户端发送成功终止。
原生 SGLang 的 StreamingResponse 在响应体之后还有后台 abort 清理任务。
旧实现直接读取整个原生子任务的 `result()`；子任务若在后台被取消，会把
`CancelledError` 传播为 HTTP 调用方取消，丢失成功终止确认；后台异常也会把已
完整结束的生成改判失败。该机制已由确定性 CPU 测试复现：修复前三项失败，
包含完整响应后的后台取消、后台异常，以及响应未完成前子任务取消。

修复区分四个阶段：原生响应体完成、worker 退休确认、ASGI 发送确认、原生后台
尾部完成。响应体必须同时具备完整 ASGI body、合法 terminal metadata 和
`[DONE]`；满足后，后台尾部结果仅被观察和记录。成功终止仍严格等待相关 worker
fence，失败/超时不会返回成功。未完成的原生子任务取消变为明确错误响应；真正
的 HTTP 调用方取消仍取消原生生成，并保留 shield 持有的退休任务。`http.disconnect`
只在原生现有 receive 调用上观察，不增加第二个收包消费者，不改变协议门禁。
另以确定性测试复现并修复退休子任务自行取消的同类传播问题：shield 抛出取消
时区分子任务取消与 HTTP 调用方取消；前者转为明确失败并标记 uncertain，
恢复确认前禁止复用，后者继续保留独立退休任务。

调度器控制路径仍先同步 forward stream，再退休准确 RID 并执行原生 abort；
因此本次没有改变 CUDA 完成、槽位回收或发布算法。新增观测验证原生 request
槽和 Mamba/GDN 槽在测试结束后全部归还。写请求仍不支持流式输出：执行前取消
的回执不可发布；写已应用但 HTTP 确认丢失时，候选状态保持私有，已应用回执
重试不会重复写，只有显式 publish 才切换 Published。worker fence 传输失败会
保留 uncertain 会话并阻止继续使用，直到 recovery 获得确认。

`/memt/http_diagnostics` 仅返回前端 counters/gauges，不调用 worker，不暴露
RIDs、会话名、文本、token 或租约。counter 的 event 标签来自固定代码事件；
前端总计只附到第一份 worker metrics snapshot。诊断包含清理任务数、忙碌和
uncertain 会话数，以及生成完成/失败、原生尾部取消/异常、调用方取消、已观察
socket 断开、退休和发送结果。ASGI send 成功不等于网络对端已收到确认。

真实模型验收保持同一 Qwen3.5-0.8B、RTX 5090 和 GDN GPU32MiB/CPU512MiB
预算。测试专用启动器针对 FastAPI 的 BackgroundTasks 覆写实现，分别注入取消、
异常及混合故障，并要求日志注入标记和对应诊断计数都为正，避免未注入也通过。
正常/取消/异常/混合短输入共384次查询，正常/混合长输入的驻留及4MiB窗口共
192次，另有256次混合故障复用测试。随后补充只读 socket 断开计数，最终版本
再通过96次混合故障查询；退休子任务取消修复后再通过16次，共944次；主矩阵
版本的 HTTP 源码单独归档。对照路径
的输出 token、文本及发布状态精确一致，所有检查的前端任务和原生槽位均清空。
两种依赖环境各通过486项测试、391个子测试，CUDA 未跳过。

记录见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a14-stream-lifecycle.json`。
本轮是在共享 GPU 上做功能验收，不作性能结论。修复发生在 MemT HTTP 适配层，
没有修改原生计算内核、checkpoint 或已安装 SGLang 包；注入仅在测试入口启用。
§7.24 历史那次断流缺少取消细节，不能唯一归因于本次复现路径，也不能由复测
推断所有断流原因已消除。未新增 GDN 回滚、GPU 内核抢占、跨 provider 原子
发布或保留 KV 会话的真实模型验收；通用池接口收敛与更广执行模式仍为后续。

### 7.26 独立于模型的逐层状态搬运

原生补丁新增 `mem_cache/state_pool.py`，GDN offload 实际调用该模块完成活动
槽位规划和 Host/Device 双向搬运。通用核心不导入 MemT、GDN 或模型配置，
不读取 head、key/value 或卷积公式，也不分配状态张量。

`StateSlotPlan` 显式携带索引空间名、容量和连续范围。适配器声明 padding 与
dummy 的含义；没有声明时槽 0 也是普通槽，重复使用会拒绝。GDN 明确传入
padding=-1、dummy=0，保持原有物理槽位语义。计划会校验整数、范围与重复项；
搬运时再核对索引空间及容量，不能直接把 request/KV 索引当作状态索引。

`LayerStateTransfer` 将多个 `[layer, slot, ...]` CPU 张量绑定到对应的
`[slot, ...]` 窗口，分别允许不同形状和 dtype。全局层号到本地行通过显式表映射；
每次搬运前校验所有绑定张量的地址和布局。CUDA 窗口要求 pinned Host，拒绝
跨 plane 存储别名及布局不匹配。它在调用方的当前 stream 上排入搬运；GDN
适配器仍持有层租约，并在写回后同步，失败后阻止复用。该接口本身不提供
预算求解、异步重叠、GPU 抢占或事务回滚。

GDN 的窗口分配、预算票据、一次 forward 一次索引读取、活动范围合并、清零、
COW 与失败处理沿用原路径。`/server_info` 的 `gdn_offload` 新增
`pool_transfer_backend="layer_state_transfer_v1"`，用于验证真实执行使用该模块。

验证包含另一组非 GDN 状态：3 个非连续全局层号、7 个槽位、FP64 矩阵、INT16
向量和 INT32 标量，在 CPU/CUDA 上验证重复窗口使用、稀疏搬运、非活动行不被
写回及空计划；绑定本身不增加 CUDA 状态分配。错误索引空间、非法层号、容量
不符和末尾 plane 布局变化均在第一次拷贝前拒绝。真实模型验收记录见
`RSI/.trae/specs/sglang-native-memt-mainline/evidence/a15-state-pool.json`。

同一 checkpoint 的驻留池、旧 offload 和通用搬运路径各 54 条活动状态/整池
指纹记录逐项一致。累计 300 次测量查询覆盖短输入、2,048-token 提交、
4,096-token 查询、并发 1/4/16 和混合后台故障，输出与状态校验通过；全部检查
的前端任务和原生槽位均清空。GDN GPU 实际分配仍为 18.6MiB，沿用 GPU32MiB/
CPU512MiB 上限。两种依赖环境各通过 512 项测试、391 个子测试，CUDA 未跳过。
本轮仅作功能验收，不把旧版性能数据自动归到新路径。

这是通用池接口收敛的第一步。SGLang 原生 `PoolEntry/HostPoolGroup` 面向缓存
迁移，两侧索引可不同，并包含所有层备份与缓存分配/逐出协议；当前逐层窗口
不能直接交给其 `backup_from_device_all_layer`。下一阶段须实现独立索引映射和
完成事件适配，并分别保留缓存状态与 MemT 候选/发布事务的语义。本阶段没有
修改 HiCache 分配器或扩大原生 provider 的执行模式，模型和 RTX 5090 保持不变。

独立索引与完成所有权的后续桥接见 §7.27。

### 7.27 原生 PoolEntry/HostPoolGroup 桥接

`mem_cache/state_pool_bridge.py` 使用真实原生 `PoolEntry` 和 `HostPoolGroup`
加载路径，不复制 HiCache 的分配器。`StateSlotMapping` 分别声明两侧索引空间、
容量和一对一槽位对应，合并两侧都连续的范围；容量、重复目标、命名空间和
层映射错误在拷贝前拒绝。同一组中的 sidecar 保留各自的索引和层映射。

`LayerStateHostPool` 将已分配的 canonical Host backing 暴露为原生池条目；
`LayerStatePoolGroup` 继承原生加载方法，并显式增加逐层写回能力。完整原生
Mamba Host 池继续使用其原有整层备份方法，逐层窗口调用整层备份会拒绝，
避免把窗口中最后一层的内容误写到全部层。借用的 canonical backing 不提供
第二套 alloc/free/clear 权威。

`NativePoolTransferBridge` 移植已有 `PageReplicaManager` 与 transfer-ticket 的
持有、完成、隔离和 drain 规则，调用 owner 提供的 hold/release/validate/drain
接口。传输、GPU 消费和写回在当前 stream 排序，完成事件确认后才释放所有权。
未确认任务阻止窗口复用与逐出，迟到票据不能释放新操作；查询/等待/drain
失败保留所有权，直到确认 drain。错误后的桥接继续拒绝执行，恢复决策留给
owner；部分写回不被解释为回滚。索引的版本计数也被冻结；inference tensor
没有版本计数时检查有界索引内容，不能靠重新 prepare 把在途任务重定向。

GDN 已实际通过这一原生组加载与逐层写回，每层完成确认后才复用 GPU 窗口。
预算、CPU canonical backing、槽位清零/COW 和原生 request allocator 保持原有
归属；MemT 的候选、写回执和显式 publish 沿用已有事务实现。DMA 完成票据
不等同于事务提交回执，bridge 不自动发布任何候选。

定向测试使用真实 CPU/CUDA 张量、真实 native group 分发、原生 Mamba Host
页优先布局与 CUDA 搬运内核，以及现有 SlotAllocator 的 generation/在途保护，
覆盖不同容量、独立索引、sidecar、非法映射、迟到完成、索引变更和失败隔离。
真实模型回归记录见
`RSI/.trae/specs/sglang-native-memt-mainline/evidence/a16-native-pool-bridge.json`。

该桥接提供原生传输协议适配，不自动启用 HiCache controller 的缓存分配、
前缀共享或缓存逐出策略；这些操作仍由各 owner 声明。当前 GDN 继续关闭
radix cache，桥接不把 MemT 已发布状态当作原生可共享前缀。新执行模式的兼容
必须另行验证，不能仅删除 eager/overlap/graph 的启动保护。

本阶段累计 556 次测量查询通过，覆盖长输入、并发 1/4/16、后台故障注入与
256 次连续槽位复用查询。两种依赖环境各通过 529 项测试、391 个子测试。

### 7.28 原生查询分块与原子提交

复用已有 `query_chunks.install_atomic_commit_guard` 和逐步执行计划，原生
provider 新增显式 `supports_chunked_prefill` 声明。所有 provider 都声明支持后
才能启用；MemT 还要求 `MEMT_EXPERIMENT_QUERY_CHUNKS=1`。查询按原生预算
分块，提交仍以完整输入执行一次 forward，必要时独占一个 prefill 批次。
写回执与显式 publish 沿用原协议；分块查询不会修改 Published。

流式工作区允许此能力时，chunk 大小和完整提交输入都必须通过原有有界预算
检查；未因此放宽每请求输入限制或 mixed-chunk 限制。默认不分块。strict
推理还校验原生 attention 截断对齐：当前 Triton/FlashInfer 默认 4,096 tokens，
更小的 chunk 启动时拒绝，避免调度器反复返回 OTHER 而长查询永不被准入。
更改原生对齐环境变量会改变数值配置，本次验收保留默认对齐。

同模型、同 RTX 5090，默认客户端把 8,192-token 文档拆成四次 2,048-token
写入，并在同一事务中发布；补测另外用 `commit_turns` 验证真正单次
8,192-token 提交，日志确认其不被查询分块拆开。8,192-token 查询实际按
4,096-token 分块。驻留和 4MiB 窗口在并发 1/4/16 下与不分块对照的文本、
token 和 Published 状态指纹一致。全部验收累计 224 次查询，两种依赖
环境各通过 534 项测试、391 个子测试。GDN GPU32MiB/CPU512MiB 预算保持
不变；长输入沿用有界 1,280MiB MemT 工作区。这里不声明不同分块下原生
GDN 临时状态逐位一致；它不属于 MemT Published 状态。

记录见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a17-native-query-chunks.json`。
最初 256-token 分块未满足 strict 对齐，被排除并保留失败日志；数值配置未放宽。


### 7.29 原生重叠调度

复用 `decode_overlap` 的阶段开关与原子写边界，原生 provider 显式声明
`supports_overlap_schedule`，所有 provider 均支持后才能启动。开启需要
`MEMT_EXPERIMENT_OVERLAP=1` 和 `MEMT_EXPERIMENT_NATIVE_STREAM_OVERLAP=1`；
只重叠解码时另设 `MEMT_EXPERIMENT_DECODE_ONLY_OVERLAP=1`。

同模型与 RTX 5090，4MiB MemT 窗口、GDN GPU32MiB/CPU512MiB，串行 eager、
仅解码重叠、预填充与解码均重叠共验证 288 次查询，并发 1/4/16、每档重复两次。
三者文本、输出 token、Published 指纹一致，取消后会话可复用，关闭后原生槽位
16/16 归还。每层桥接仍持有租约至完成确认；调度重叠不表示单个 GDN 窗口可被
并行读写。本轮未验证分块与重叠的组合，也不从共享 GPU 功能测试推导加速比。
记录见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a18-native-overlap.json`。


### 7.30 原生 Breakable CUDA Graph（实验能力）

复用现有 `prefill_graph`、`decode_graph` 的 eager 记忆断点、逐次执行计划与
Graph 所有权逻辑；Qwen 的 `decode_context` 复用 Nemotron 已有的 native split-op
上下文接口。原生 manager 新增捕获与回放生命周期：捕获不得借用活跃请求，
实际回放每次重新进入 provider。GDN 解码把 CPU 索引准备、逐层搬运、原生计算与
写回完成确认置于 eager 断点中；状态搬运不进入 CUDA capture。

所有 provider 必须显式声明 `supports_breakable_graph`。A19 验收单卡、关闭
overlap、MemT 记忆常驻、GDN 保持有界 CPU offload 的组合；分页窗口的后续
扩展见 §7.31。查询分块与 Graph、查询分块与 overlap 均在启动时拒绝。捕获 gear 必须显式给定，
Graph 桥接缓冲计入 provider 预算，再分配 KV；原生激活 Graph 内存由 SGLang 管理。

| 模式 | 显式实验开关 | 本轮捕获 gear | MemT 额外桥接预留 |
| --- | --- | --- | --- |
| 预填充 Graph | `MEMT_EXPERIMENT_PREFILL_GRAPH=1` | tokens 64 | 24MiB |
| 解码 Graph | `MEMT_EXPERIMENT_DECODE_GRAPH=1` | batch 1/4/16 | 72MiB |
| 两者均启用 | 两个开关 | 上述两组 | 96MiB |

同时传入对应的 `--cuda-graph-config`，backend 为 `breakable`；没有设置的阶段为
`disabled`。以上数值是六个记忆层在当前 dtype/gear 下的有界预留，不是所有模型
的常数。测试入口 `tests/integration/native_modes.py --native-mode
prefill_graph|decode_graph|graphs` 会设置这些配置并检查实际捕获/回放证据。

当前 checkpoint 与 RTX 5090 上，eager/解码 Graph/预填充 Graph/两者均启用，
并发 1/4/16 共 192 次测量查询的 token、文本和 Published 指纹一致，取消后可复用，
关闭后槽位归还。追加整池审计与长输入重叠共 16 次测量查询通过：GDN 在 eager
和 Graph 下各 54 条活动状态及整池指纹精确一致；真正单次 8192-token 提交与
8192-token 查询在两种重叠模式下均与 eager 一致。两套依赖环境的最终完整回归
各通过 553 项测试、391 个子测试，未跳过 CUDA 检查。

补测发现 Graph 捕获会改写 canonical dummy 槽位，已通过捕获上下文标识、
只准 dummy/padding 索引、每层完成确认后恢复 dummy 原值修复。快照仅占单层
一个槽位，复用既有 CPU scratch 预算；未增加 GPU/Host 上限，不复制整池。
44 项相关 CPU/CUDA/能力测试通过，并重新跑完以上完整回归与 HTTP 验收。
此处验证的是列出的配置，不代表所有模式组合或模型均已支持。

单服务与整卡占用需分开：已测短请求 eager 的 PyTorch 分配峰值约 2.64–2.87GiB，
2048-token 提交/4096-token 查询约 2.94–3.17GiB，8192-token 单次提交与查询
约 3.19–3.36GiB；当前短输入 Graph 验收约 2.90GiB。CUDA 驱动与上下文等
非 PyTorch 分配不在这些数值内。这不是最小部署显存测量，也不能把同时运行的
其他服务占用当成本服务需求。GDN GPU 状态实际仍为 18.6MiB、上限 32MiB；
长输入使用的 1,280MiB MemT 工作区只在对应配置显式启用。

记录见 `RSI/.trae/specs/sglang-native-memt-mainline/evidence/a19-native-graphs.json`。
受控性能入口 `tests/integration/native_benchmark.py` 复用原有 HTTP 测量，默认在运行前
要求无其他 GPU 进程，运行中检测外来进程并使受控性能判据失效，不终止其他任务。
当前 GPU 共享但有足够空闲显存，功能验收已在其他任务保持运行时完成。
共享 GPU 的吞吐/延迟不作为受控性能对比。A20 记录的是当时的性能缺口；
后续显式探索扫描与当前成本重标定见 §7.33，外部基线和硬件轴仍暂缓。

### 7.31 有界分页窗口与 Breakable Graph

`MEMT_EXPERIMENT_NATIVE_STREAM_GRAPH=1` 要求原生
`STATE_PROVIDER_STREAM_GRAPH_API_VERSION=1`，在原有 eager 记忆断点复用窗口、
租约、页表和事务执行器。骨干捕获，MemT/GDN 记忆计算与搬运留在 eager 断点，
没有复制另一套记忆实现。有限 gear 的桥接票据在流式工作区票据之外独立预留，
二者均先于 KV 规划扣除；原生激活图内存仍归 SGLang 管理。

当前同模型/5090 验收包括 eager、decode Graph、prefill Graph、两者开启的
4MiB 对照 192 次查询；512KiB/1MiB/2MiB/4MiB 全图窗口扫描追加 192 次；
真正单次 8192-token 提交和查询追加 4 次，日志确认 8192-token prefill 实际图
回放。共 388 次测量查询的文本、token 和 Published 状态精确一致，取消后可复用。
长输入对照保持完整轮次的原生 KV 语义，不拿四个独立 2048-token 提交冒充
一次 8192-token 提交。

在 `inference/` 内使用补丁后的原生源码重跑短输入验收：

```bash
PYTHONPATH=. python tests/integration/native_modes.py \
  --checkpoint /models/MemT-Qwen3.5-0.8B-Initial \
  --sglang-python-path /path/to/sglang/python \
  --state-provider-mode native --enable-gdn-state-provider --gdn-state-offload \
  --native-mode graphs --window-graphs --arms 512K 1M 2M 4M \
  --concurrency 1 4 16 --requests 16 --repeats 1 \
  --document-tokens 64 --prompt-tokens 64 --max-tokens 8 \
  --check-cancellation --native-round-stats --output /tmp/memt-window-graphs
```

该入口设置 prefill gear 64、decode gear 1/4/16。长输入须另设
`--prefill-graph-tokens 8192 --whole-document-commit --document-tokens 8192
--prompt-tokens 8192 --hbm-bytes 1342177280 --matrix-max-tokens 8192
--max-prefill-tokens 8192 --prefill-max-requests 16 --context-length 16384`；
这是显式有界的大工作区，不沿用 16MiB 短输入预算。

不支持分页记忆算子本身进入 `MemoryDecodeGraph` 捕获；HiCache+Graph、
query chunks+Graph、overlap+Graph 和多 rank 均不在当前支持组合内。
记录见 `evidence/a21-window-graphs.json`，早期精确来源与最终交付来源分别存档。

### 7.32 原生 HiCache 与事务安全的前缀共享

当前真实路径是原生 `UnifiedRadixCache` 的 KV+MAMBA 混合池。
`CanonicalGDNHostPool` 复用原生 Host allocator、`HostPoolGroup` 和 controller
的锁、完成确认及 LRU。它按原有 `StateSlotMapping` 在独立索引空间搬运选定的
GDN checkpoint，校验布局、预算和活动状态；canonical CPU 恢复完成后才允许
逐层装入 GPU 窗口，并在 CPU deferred COW/clear 前等待原生恢复完成。
MemT 矩阵继续由原 provider 管理，不在 HiCache 中复制一套分配器。

worker 在 prepare 确认中给出 Published 内容来源和读取开关，前端结合 epoch/rank
生成查询缓存命名空间。克隆继承不可变来源，允许安全共享；确认的写入、导入、
发布及 reset 改变内容来源，读取开关改变也会隔离缓存。候选提交使用内部私有
nonce，在原生匹配和插入入口都拒绝复用；abort 保留旧 Published 身份。
旧身份由原生 LRU 有界逐出。caller 不能覆盖保留前缀，影响前缀计算但当前身份
未覆盖的 embedding override、token type ids 和 LoRA 在准入前拒绝。

显式开启 `MEMT_EXPERIMENT_NATIVE_HICACHE=1`，并传入：

```text
--enable-hierarchical-cache --enable-gdn-state-hicache
--max-mamba-cache-size 16 --mamba-radix-cache-strategy no_buffer --page-size 1
--hicache-size 1 --hicache-mem-layout page_first --hicache-io-backend kernel
--gdn-hicache-host-bytes 536870912
```

同时需要原生 provider、GDN offload 和有界 MemT 窗口。已测 GDN 基础预算仍为
GPU 32MiB、canonical Host 512MiB，GPU 实际 18.6MiB；额外 GDN HiCache
预算为 512MiB，含 payload、scratch 和索引元数据的预留为 526,439,232 bytes。
KV HiCache 的 `--hicache-size 1` 是原生整数十进制 GB，并按页舍入；这两份
额外 CPU 缓存不能算进原 canonical Host 的 512MiB 后又声称预算未增加。
Host 分配前还检查系统可用 RAM 和原生 reserve。16 个 Mamba 槽的该配置把
原生活跃请求上限降为 5；客户端并发 16 测试包含排队，不表示 16 路 GPU 同时执行。

260 次测量查询（含 eager 对照及 60 次缓存协议查询）通过。验证实际 prefix hit、
克隆共享、20 个冷前缀压迫后的 Host 恢复、候选隔离、abort、publish、读取关闭
及 reset；协议记录 72 次逐层 slot load、31 次完整 checkpoint backup。
8192-token 单次提交/查询在客户端并发 1/4/16 下与相同轮次边界的 eager 基线
输出和 Published 指纹精确一致。取消、拒绝和关闭后无 MemT 活跃资源或待处理
搬运；原生 cache 保留项有明确所有者，验收 `free + cached == total`。

可重跑 `tests/integration/prefix_cache_http.py --cache-control hicache` 的协议测试，
或 `native_modes.py --native-mode hicache` 的并发/长输入测试，其他参数沿用 §7.31
入口，去掉 `--window-graphs`。当前仅接受单卡串行 eager/full prefill、`no_buffer`、
内建缓存、page-first 布局；测试使用 kernel IO。外部存储、自定义 radix backend、
HiCache 与 Graph/overlap/query chunks、保留 KV 会话均被拒绝。

A22 阶段原依赖/补丁依赖各通过 566 项测试、391 个子测试，无 CUDA 跳过。17 个
原生补丁文件可从 pinned 原始文件干净应用，并逐字节匹配已测隔离源码；安装的
SGLang 文件没有修改。报告、完整来源哈希和失败尝试记录见
`evidence/a22-native-hicache.json` 与 `evidence/e22-hicache/`。

### 7.33 当前实现的窗口扫描与成本重标定

用户选择实施窗口性能、HiCache、分页 Graph，外部基线暂缓。固定当前模型、
RTX 5090、strict、KV 65,536 tokens，测试 resident/512KiB/1MiB/2MiB/4MiB、
客户端并发 1/4/16、每格三轮各 16 周期：单次 2048-token 提交后查询 4096-token
prompt，最多生成 8 tokens。720 次测量查询的文本、token、Published 指纹与
resident 精确一致，重复轮次一致，工作区不超显式 1280MiB 上限。

| 窗口 | C=1 token/s | C=4 token/s | C=16 token/s |
| --- | ---: | ---: | ---: |
| resident | 10.9 | 16.0 | 22.7 |
| 512KiB | 7.5 | 9.4 | 9.3 |
| 1MiB | 11.0 | 17.5 | 12.9 |
| 2MiB | 10.3 | 13.5 | 15.1 |
| 4MiB | 10.7 | 21.6 | 22.4 |

这是共享 GPU 下三轮中位数，**不是受控加速比或最优性结论**。其他任务负载
随时间变化，部分窗口甚至高于 resident，不能归因于窗口算法。完整轮次范围、
合并样本的 TTFT/ITL p95 和周期 p95/p99 见 `a23-window-scan.json`；每格仅
48 个查询，尾延迟是描述统计，不是生产 p99 保证。独立图保存为
`e23-window-scan/window-scan.png` 和 `.svg`。

完整 HTTP 源码哈希在三次驱动间一致。首驱动完成前三个臂后，其他 SGLang
任务临时占满 GPU，2MiB 启动的预算校验拒绝；只补剩余 2MiB/4MiB，保留首驱动
失败状态和完整轮次来源，未停止其他任务，也未混入此前源码切换的排除数据。
最终 native-only 补充检查仅拒绝不支持的缓存入口，没有修改前向算子，并经两套
完整回归覆盖。

当前六个记忆层另做 25 格、375 次测量 forward 的轮转标定。20 个 streaming
格的实际 N(W) 全部命中预测，四档加权 stage/forward 为 33.6/16.8/8.4/6.0。
有效拟合 `T−T_res = 1.626ms × N + 0.949ms`，RMSE 2.868ms；留一窗口
误差为 4.86%/0.06%/17.60%/27.46%。这是含同步/指纹开销且受共享负载影响的
有效斜率，不能继续沿用旧 0.63–0.68ms 常数、≤8% 外推或硬件无关性主张。
本轮完成探索扫描和重标定数据；受控性能/W* 判据、更强模型证据仍需空闲 GPU
复测，同 checkpoint 外部基线按用户要求暂缓，硬件轴不改变。

记录见 `evidence/a23-window-scan.json`；所有新证据均限制在上述模型、配置、
输入长度与有限运行次数，不等同于 SGLang 上游默认支持或任意模型的通用保证。

### 7.34 负载分离、Host 恢复扇出与 checkpoint 拷贝优化

`e5_http.py` 和 `native_benchmark.py` 在原有默认 `mixed` 外增加 `query_only`
与 `commit_only`。三者复用同一租约、提交、发布、SSE、状态指纹和关闭检查，
不复制服务实现。纯查询先在计时外写入一次种子，每轮验证 Published 指纹不变，
实测 forward 指标不得出现 commit；纯写入不发 query，输出 token 数为零，
主指标为实际提交的 input token/s。所有负载还报告周期 req/s、分阶段分位数和
样本数；小于 1000 个请求的 p99 明确标为描述统计。

`--slo-query-ms` 约束查询完成耗时，`--slo-commit-ms` 约束写入排队到发布完成的
耗时。SLO goodput 按满足所有适用约束的完整周期数除以墙钟计算；未设置适用
SLO 时返回空值。不把首 token 延迟替代完整查询耗时，不忽略写入排队成本。

原生 `no_buffer` 只保留相应执行位置的 recurrent checkpoint。重复相同完整
prompt 不保证命中：缓存位置可能已经超过下一次请求所需的严格前缀。预热改为
`prompt[:-1]`、只采样一个不参与后续 forward 的输出 token，使 checkpoint 留在
严格前缀上；实际测量仍使用完整原 prompt 和原输出长度。所有额外预热在计时外，
baseline/candidate 执行同样准备。`--cache-phase hot` 要求每次测量实际命中；
`prewarmed` 则保留预算压力下的真实热/冷/混合分类，不把预热意图当作命中结果。

长前缀的 KV+Mamba Host 恢复暴露了原桥接缺陷：原生 Mamba 组件会把同一
Host checkpoint 同时恢复到缓存节点与请求私有槽。原 `StateSlotMapping` 双边
唯一要求错误拒绝该操作，导致 scheduler 退出。新增不可变 `read_source` 声明：

| 操作 | `read_source` | 可重复的一侧 | 必须唯一的一侧 |
| --- | --- | --- | --- |
| 默认兼容映射 | `None` | 无 | Host 和 Device |
| 恢复 H→D | `host` | Host 只读源 | Device 写目标 |
| 备份 D→H | `device` | Device 只读源 | Host 写目标 |

边界、索引类型、dummy、布局、活动状态及锁仍保留；方向性映射不能反向执行。
Host 传输复用原生 allocator、节点锁和完成确认，源复用不变成多个写者。
测试包含 CPU/CUDA、多 plane、不同 dtype、非法目标碰撞和逐位内容检查。
功能修复同步应用到对照基线；不把旧基线崩溃算作候选的性能收益。

checkpoint 备份原来逐层提交 CPU `copy_`。Host 为 page-first 布局时，候选按
连续映射区间选择 checkpoint 或 layer 方向：每个 plane 的调用数为
`min(区间槽数, 层数)`，不大于原先的层数；不做 `.contiguous()` 或分配完整副本。
对当前单槽 checkpoint，18 层 × 2 planes 的 36 次调用降为 2 次。较大批次不能
仅据调用数宣称加速；原始配对数据、被否决的整段转置候选和端到端对照分别保存。

固定 seed 的正式重复入口：

```bash
PYTHONPATH=. python tools/paired_memory_benchmark.py \
  --output /tmp/memt-paired \
  --baseline-sglang-python /path/to/corrected-baseline/python \
  --candidate-sglang-python /path/to/candidate/python \
  --pairs 5 --checkpoint /models/MemT-Qwen3.5-0.8B-Initial \
  --arms 4M --workload mixed --concurrency 1 4 16 --requests 256 --repeats 1 \
  --max-running-requests 5 --mamba-cache-slots 16 --port 30175
```

加 `--dry-run` 只保存交替 AB/BA 计划与事前模板哈希。运行时逐次检查源码、
模型/精度、输入长度、KV、原生活跃容量和布局；配对重复取每轮中位数，不把同轮
请求当成多个独立实验。单侧中位数下界使用二项分布的精确顺序统计量；共享 GPU、
缺失时延或内容不一致均不能通过计时门禁。该入口只报告计时子集，质量、p99、
资源、持续运行和上游集成门禁仍需各自完成。

本轮代码及验收原始数据位于 `evidence/e25-workload-optimization/`；更早试验
保留为中间候选，最终结果以相同功能修复后的 A/B 源码快照为准。模型、单卡及
固定 seed 不变，未启动多卡或多 seed 扫描。

最终 15 个配置覆盖自然查询、预热查询、纯写入、混合周期及 4096-token 长查询，
各有修复基线/优化版/关闭 HiCache 三臂，并发 1/4/16，共 720 个测量周期：
576 次查询、288 次提交周期（混合周期同时属于两类）。补充协议验证 34 次查询、
容量验证 48 次查询，总计 658 次测量查询；适用的 token、文本和 Published 指纹
均精确一致。两套依赖环境各通过 625 项测试、391 个子测试，无 CUDA 跳过。

单线程 CPU、当前 18 层几何，七组交替配对的 checkpoint 备份微基准：

| 槽数 | 旧复制中位数 | 新复制中位数 | 耗时变化 |
| --- | ---: | ---: | ---: |
| 1 | 0.998ms | 0.764ms | 降低 23.5% |
| 4 | 5.693ms | 5.344ms | 降低 6.1% |
| 16 | 23.845ms | 23.893ms | 增加 0.2%，无明确收益 |

这是共享 Host、pageable 源的 CPU 微基准；生产源是 pinned，不能当作 HTTP
加速比。单槽的配对改善中位数为 22.5%，七组均为正；16 槽的配对区间包含零。
共享 GPU 端到端数据仍有收益与退化观测，不能宣称所有指标优于基线。

不扩大 GDN GPU 32MiB、canonical CPU 512MiB、额外 GDN HiCache 512MiB
预算，显式 `--mamba-cache-slots 25 --max-running-requests 16` 已验证原生准入
上限由 5 提高到 8；客户端并发 16 仍含排队。物理 GDN 状态 GPU 占用由
18.6MiB 增至 26.9MiB，canonical payload+scratch 为 536,207,360 bytes，额外
GDN HiCache 预留为 536,208,192 bytes，分别不超过其 512MiB 上限。
这利用了原预算内的余量，不能称为物理占用不变；25 槽是本模型的已测配置，
A25 当时尚未实现自动规划；后续实现和当前验收见 §7.35。26 槽已被既有预算检查拒绝。
生产 launcher 对应参数为 `--max-mamba-cache-size 25`；
`--mamba-cache-slots` 是验收驱动中转交该参数的开关。

最终交付的 17 个 native 文件可从 pinned 基线干净应用并逐字节匹配已测源码。
汇总见 `evidence/a25-workload-optimization.json`。受控五组配对、正式 p99、
完整质量/持续运行矩阵、HiCache+Graph 和主分支迁移仍是后续门禁。

### 7.35 原生 GDN 自动容量规划

`--gdn-state-auto-capacity` 是默认关闭的原生 SGLang 开关，要求已启用 GDN
provider 和有界 offload。它在 `KVCacheConfigurator._handle_max_mamba_cache`
分配之前计算容量，再复用原生请求准入、KV 预算扣除及池初始化流程。此规划
直接读取原生 conv/temporal 形状、数据类型、本 rank 层数及缓存槽位比例，
没有把当前模型的 25 槽写成默认值；仍只交付当前支持的单 GPU 模式。

设每槽每层所有状态平面字节之和为 B、GDN 层数为 L、真实槽数为 S，规划约束为：

- canonical CPU 权威状态及一层 COW 工作区共 `(L+1)*(S+1)*B` bytes；
- GPU 每个状态平面按 2MiB 保守取整后求和，不超过 GDN HBM 预算和剩余可分配显存；
- 启用 HiCache 时，独立 L2 预算至少覆盖一个 `L*B` checkpoint、`(S+1)*B`
  工作区及 32 bytes 元数据；完整 L2 池仍由原有有界分配器规划。

`S+1` 包含原生 dummy 槽。规划器通过单调约束的二分搜索找最大可行 S；
预算连一个请求所需槽位都容不下时，在分配前报出具体限制来源。
不开前缀缓存时 S 不超过请求上限，避免分配无法使用的额外槽。
开启缓存时，物理槽位利用声明预算容纳缓存，活跃请求仍按原生比例和 KV 容量
限制。显式 `--max-mamba-cache-size` 在自动模式下是硬上限；不开自动模式时
保持原先的精确手动容量及超限拒绝行为。

`/server_info.internal_states[].gdn_offload.capacity_plan` 返回实际槽数、原生
槽位比例、状态侧请求上限、预算限制来源和分配计划。状态侧上限不等于吞吐量，
实际调度还可能受 KV 容量限制；GPU/CPU 预算也不包括权重、KV 和 MemT 工作区。
当前模型、5090 及 32MiB/512MiB/512MiB 三项 GDN 预算不变，已自动得到
25 槽、状态侧准入上限 8；同容量手动对照的输出、token 与 Published 状态精确
一致。关闭缓存时自动得到 16 槽、准入 16；显式 16 槽上限下得到准入 5。
这将原默认缓存配置的准入从 5 提至 8（增加 60%），物理状态显存仍由
18.6MiB 增至 26.9MiB，没有把容量变化当作吞吐量提升。

重跑使用 `tests/integration/native_benchmark.py --native-mode hicache
--auto-gdn-capacity`，其他模型路径、原生补丁路径和输入参数与 §7.34 相同。
`--mamba-cache-slots` 仍只属于验收驱动，对应转发原生 `--max-mamba-cache-size`。
逐出协议读取实际 canonical/L2 容量，分别验证从 L2 恢复和两级逐出后重新
计算。25 个真实槽、26 个 L2 checkpoint 的配置下，24 个冷前缀触发真实 Host
恢复计数增长；29 个新前缀则逐出两级缓存，随后重算与恢复路径输出精确一致。
完整逐出后，事务隔离检查先重新预热严格较短的前缀；不能要求已丢失的缓存
继续命中，也不能用同长输入末状态作为 `no_buffer` 的可复用 checkpoint。

验收含查询、写入、混合、长输入、手动上限和无缓存六类手动/自动对照，每类
并发 1/4/16，共 12 组配置、576 个测量周期（480 次查询、192 次写入周期）；
补充恢复/逐出/事务协议 138 次查询，总计 618 次。两套完整回归各通过
672 项测试、391 个子测试，CUDA 无跳过；17 文件交付补丁干净应用并逐字节
匹配锁定运行时。共享 GPU 数据没有建立受控 HTTP 提速结论。

并行聊天仍在修改实验目录，因此本轮指定
`/home/ustc1958/lxy/RSI/.sglang-native-e26-validated/patched/python`
为已验收原生路径；当前交付的 `sglang-state-provider.patch` 与此副本一致。
另一个目录中的双缓冲改动保留在 A27 实验快照中，未纳入本轮交付。
矩阵源码快照在 `e26-auto-capacity/validated-source/`，最终协议源码在
`e26-auto-capacity/protocol-source/`；两者生产代码、native 和配置哈希相同，
仅逐出协议驱动随后修正。失败尝试分别保留，未替换为通过记录。

原始证据在 `evidence/e26-auto-capacity/`，汇总见
`evidence/a26-auto-capacity.json`；受控性能、完整质量/长稳矩阵、HiCache+Graph
及上游主分支迁移仍是独立后续工作。

### 7.36 单窗口批量完成确认

`--gdn-offload-transfer-mode stream_ordered` 是显式启用的原生 GDN 搬运模式，
默认仍为 `synchronous`。生产 launcher 和原生 `ServerArgs` 均接受此参数；
验收驱动对应 `--gdn-transfer-mode stream_ordered`。模式要求原生 GDN provider、
有界 offload 和更新补丁的 `GDN_STREAM_ORDERED_API_VERSION=1`。

此模式沿用 `PoolEntry`、`HostPoolGroup`、已有桥接与单个 GPU 状态窗口。
`NativePoolTransferBatch` 在整个前向期间保留原生桥接租约，按同一 CUDA 流依次
提交各层 H2D、原生状态内核和 D2H。下一次窗口使用在 GPU 上排在上一次写回
之后，CPU 不必逐层等待；其他所有者、CPU 槽位改写和逐出仍受到租约阻止。

完成事件记录在最后一次 GDN 状态写回后，避免覆盖后续无关的 attention/lm_head
计算。前向结束时确认该事件，再释放租约；部分批次在结束时记录事件。原生
provider 管理器逆序结束 GDN 和 MemT，GDN 完成失败会向后传递 `success=False`。
事件确认前不会通过本批次释放状态。流、索引代际、布局或绑定变化会拒绝继续；
异常时排空原始流，排空失败则保留隔离租约并要求 worker 重启。
拒绝加入已被其他传输占用的桥接时，不能中止对方租约，已有对应回归测试。

Graph 捕获阶段继续逐层完成并恢复 dummy 槽；正常回放可批量确认。
当前 18 个 GDN 层的正常前向，桥接 CPU 完成等待由 18 次降至 1 次。
这是 **GDN 桥接**的计数，不包含元数据复制、MemT 或其他原生同步。
不新增 GPU 状态窗口、搬运 backing 或 gather，不改变状态 dtype 与原生物理槽号；
批次元数据按层数有界。完整双窗口在同一 32MiB 预算下按实际布局计算只能容纳
13 个真实槽、缓存准入 4，未采用该方案。该数字是预算估算，不是双窗口性能测量。

A27 保持当前 checkpoint、5090 和 GDN 32MiB/512MiB/512MiB 上限。
启用 HiCache 时仍为 25 槽、准入 8、实际 GPU 状态分配 26.9MiB；
无缓存时仍为 16 槽、准入 16、实际分配 18.6MiB。
验证查询、写入、混合、长输入、无缓存、独立 Graph、query chunks 与 overlap
八类模式的串行完成/批量完成对照；HiCache+Graph 组合仍按既有能力检查拒绝。

最终 16 组配置共 768 个测量周期（672 次查询、288 次写入周期）；
追加事务/逐出协议 138 次、审计查询 8 次和驻留对照 48 次，
共 866 次模型查询，适用的输出/token/Published 状态精确一致。
内部审计的 54 条记录包含活动槽与整池（含 dummy/空闲槽）GDN 指纹，均精确一致。
原始/补丁两套依赖环境各 695 项测试和 391 个子测试通过，CUDA 无跳过。
17 文件补丁干净应用并匹配最终原生副本，权重/tokenizer/config 的九份 SHA256 与 A25 相同。

附加的一万次复用检查使用当前 checkpoint 的真实 GDN 几何和 pinned CPU/CUDA
搬运，每轮轮换槽位、等待完成后清零，再执行下一轮；逐层检查所有非 dummy
状态及边界无残留租约。它验证搬运对象长期复用，不替代完整 HTTP/质量长稳矩阵。
算子微基准使用两个独立池做五组交替配对，报告两池总占用；单模式相对基线的
GPU 状态占用不变。共享 GPU/Host 数据保留所有收益和退化，不建立端到端因果
提速、正式 p99 或全指标通过结论。

正式配对驱动新增 `--baseline-transfer-mode` 与 `--candidate-transfer-mode`，
会核对实际原生池模式并继续检查相同有效容量、预算、输出和来源。已保存四类
负载的五组交替 A/B dry-run 计划，每格 1024 请求，尚未执行；共享 GPU 预检
仍拒绝正式性能通过，不能把规划成功当作测量通过。

本轮原生运行目录为
`/home/ustc1958/lxy/RSI/.sglang-native-e27-ordered/patched/python`，
生产及驱动冻结副本位于 `evidence/e27-ordered-transfers/candidate-source/inference/`。
共享实验目录中的双缓冲工作保留，未合入本次补丁。
原始证据见 `evidence/e27-ordered-transfers/`，汇总为
`evidence/a27-ordered-transfers.json`。

### 7.37 HiCache 与 Breakable Graph 组合

A28 在现有原生 HiCache 与 Breakable Graph 之上增加显式组合能力：
`--enable-gdn-hicache-graph`，能力标记为 `STATE_PROVIDER_HICACHE_GRAPH_API_VERSION=1`。
要求 GDN provider、有界 offload、原生 HiCache、至少一个 breakable 阶段及原有
MemT Graph 能力开关。只支持单 GPU、串行 full prefill、`no_buffer`、
`page_first`/`kernel` 和进程内 CPU L2；overlap、query chunks、full Graph、
外部存储与其他未经支持的组合继续在启动时拒绝。默认配置保持原有门禁。

对照参考目录 `infra/MemT-1.0/inference` 后，复用已移植的 live token 长度、
绝对位置、RID 与前缀元数据保护、logits 输出桥接和 Graph 张量所有权。
缓存命中后 prefill 可能只剩一个 token，捕获档位须覆盖该形状；未覆盖形状仍由
原有 eager 回退处理。查询继续使用 Published 内容/读取策略命名空间，
Candidate 写入不匹配、不插入缓存、不回放查询图，发布与失效顺序不变。

provider 管理器在 live runner 成功返回、所有 provider 完成后记录
`graph_replays_completed` 和 `graph_replay_keys`，分别区分 prefill/decode；
每阶段最多保留 128 个形状，额外形状只累计 overflow。捕获次数不能充当回放
次数，该观测不增加 CUDA 同步。完整 HTTP 结果和内部 GDN 指纹另行核对。

短输入 prefill 档位为 `[1,2,4,8,16,32,64]`，decode 为 `[1,4,8]`；
长输入增加 4096 档。现有预算契约为每个捕获档位预留有界 MemT 工作区，
两阶段组合短/长输入额外预留分别为 240/432MiB；原生骨干图的实际内存另报。
GDN 32MiB GPU、512MiB canonical CPU、512MiB L2 上限保持不变，
25 个真实槽、准入 8、状态实际 GPU 26.9MiB 和 65536-token KV 容量保持一致。
HiCache KV L2 另设 `--hicache-size 1`（十进制 GB）。长输入 eager 与 Graph
两臂均使用 `mem_fraction_static=0.8`，短输入仍 0.7；这是相同的规划设置，
未扩大显式 KV/状态上限。总 GPU 内存随图工作区增加，不能声明完全不变。

复现组合入口（在 `inference/`，使用本轮更新补丁的隔离原生副本）：

```bash
python tests/integration/native_benchmark.py \
  --checkpoint /home/ustc1958/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial \
  --sglang-python-path /home/ustc1958/lxy/RSI/.sglang-native-e28-hicache-graphs/patched/python \
  --native-mode hicache_graphs --window-graphs --auto-gdn-capacity \
  --gdn-transfer-mode stream_ordered --max-running-requests 16 \
  --arms 4M --concurrency 1 4 16 --requests 16 --repeats 1 \
  --workload query_only --cache-phase prewarmed --length short \
  --allow-shared-gpu --output /tmp/memt-hicache-graphs
```

仅 prefill/decode 对应 `hicache_prefill_graph`/`hicache_decode_graph`。
上述共享 GPU 参数仅用于功能复现；正式性能应移除该参数并通过隔离预检。
`paired_memory_benchmark.py` 增加每臂独立的 `--baseline-window-graphs` 与
`--candidate-window-graphs`，可用 eager HiCache 对照组合，避免把图开关错误地
传给基线。已保存五类负载的五组 AB/BA、每格 1024 请求计划，未启动正式测量。

最终 13 组配置、39 个并发测量格共 624 周期（528 次查询、192 次写入周期）；
补充 eager/Graph 有序搬运/Graph 同步搬运三组缓存协议 219 次查询、
内部状态审计 12 次、断流后同会话复用 3 次，共 762 次完整查询，另有 3 次主动断流。
1-token 热后缀、4096-token 冷 prefill 与 decode 均有真实成功回放记录。
CPU 恢复、两级逐出后重算、clone、读取开关、reset、import/abort/publish
与 eager 的适用输出/token/Published 状态精确一致；导入 Candidate 在发布前不可见。
每组内部审计 54 条活动槽和整池 GDN 指纹精确一致，含 dummy/空闲槽。
两套依赖环境各 711 项测试、391 子测试通过，CUDA 无跳过。
17 文件补丁干净应用并逐字节匹配原生副本，九份权重/tokenizer/config 哈希
与 A25/A27 相同。源码在主矩阵和补充协议前后均一致。

所有吞吐/时延数据保留改善与退化，属于共享资源探索结果；未达到正式 p99、
受控五组显著性、全指标优于基线、质量/完整 HTTP 长稳或上游 main-ready 判据。
完整证据在 `evidence/e28-hicache-graphs/`，汇总为
`evidence/a28-hicache-graphs.json`。原生运行路径为
`/home/ustc1958/lxy/RSI/.sglang-native-e28-hicache-graphs/patched/python`。

### 7.38 四槽搬运复测与微基准噪声控制

A27 曾报告 `stream_ordered` 在 4 个活动槽时比 `synchronous` 慢约 9%。A29 使用
同一 18 层 GDN 几何、32MiB/512MiB 预算和两个独立池复测，并加入一个与基线完全
相同的 `synchronous_control` 池作为 A/A 噪声基线。每轮 15 个 block、每臂 3 次
前向，统计每个 block 的 ordered/sync 比值中位数及 bootstrap 区间。

| 活动槽 | ordered/sync 中位数 | 95% 区间 | A/A 噪声区间 |
| --- | ---: | --- | --- |
| 1 | 0.95 | [0.93, 1.06] | [0.93, 1.07] |
| 4 | 0.86 | [0.74, 1.09] | [0.90, 1.60] |
| 8 | 0.84 | [0.70, 1.06] | [0.83, 1.17] |
| 16 | 0.87 | [0.76, 1.05] | [0.90, 0.99] |

共享 GPU 下两个完全相同基线的比值可偏离到 1.60，已经大于 A27 报告的 +9%；
因此四槽退化不能复现，没有修改生产搬运代码的依据。后续两次独立复测在 4 槽
分别得到 0.965 和 1.119（31-block，A/A [0.99, 1.46]）：三次结果随宿主负载
翻转，说明该差异由共享 GPU 干扰主导。仅 8 槽的 31-block 复测以 0.861 超过
其 A/A 下界，仍属探索性结论。所有档位都不足以支持正式 p50/p95/p99 或
受控加速比；后者仍需独占 GPU。
复测驱动为 `tests/integration/transfer_benchmark.py`，包含 A/A 对照与
`regression_beyond_aa_noise` 判定；原始结果见 `evidence/e29-transfer-recheck/`，
汇总为 `evidence/a29-transfer-recheck.json`。A27 的五组原始数据保留，不改写。

随后用同一补丁、`eager`、4M、自动容量、`query_only`/`prewarmed`/短输入、
并发 1/4、每格 32 请求，跑了 5 组交替 A/B 的 HTTP 级对比。`stream_ordered`
相对 `synchronous` 在 10 个预注册指标中 8 个达到 ≥20%：tokens/s 在并发 1/4
分别提高 52.7%/36.5%，周期与查询 p95 降低 24.7%–29.7%，未观察到指标退化；
并发 1 的 TTFT p95 与并发 4 的 ITL p95 未达 20%。该运行仍是共享 GPU（外部
计算进程占用 79%），且每格仅 32 请求，`paired_timing_subset_passed=false`，
因此生产默认保持 `synchronous`。原始数据见 `evidence/e30-http-transfer-paired/`，
汇总为 `evidence/a30-http-transfer-paired.json`；正式改默认前需独占 GPU 和
更大样本复验。

### 7.39 服务端多用户身份、所有权与有界准入

A31 将已有可信多 session 竞争实验补充为真正按凭证授权的 HTTP 多用户入口。
模型与 RTX 5090 保持不变，沿用原生 provider、GDN/HiCache、MemT 有界页池、
WorkerSessions 事务和完成回执。新增模块 `runtime/server/multiuser.py` 不导入模型，
不会为每个用户复制模型权重或单独创建 GPU 状态窗口。

身份分为三个独立权限域：用户仅能调用自己的 `/memt/control`、`/generate`
与公共能力查询；operator 只读聚合诊断 `/memt/identity`、`/memt/metrics`、
`/memt/http_diagnostics`、`/memt/multi_user`、`/server_info`；原生启动预热仅在
回调执行期间持有临时凭证，允许 `/model_info` 与普通 warmup generation。
`/health` 保留无身份的就绪探测。其他路由/方法、未带会话的用户生成、重复
Authorization 和客户端伪造 owner/tenant/user_id 均拒绝。内部预热复制 ServerArgs，
不改变外部共享 API key，成功或失败都撤销临时凭证；无需修改 SGLang 包。

服务器在创建前登记 owner，之后先检查 owner 再检查 lease；inspect、cancel、
recover、clone 的 source 和生成 RID 都包含在这一约束内。不存在与其他用户
持有的 session 返回相同访问拒绝。默认 session ID 使用客户端 UUID，服务内
全局唯一；关闭/恢复继续沿用既有 incarnation/epoch 和 worker fence。

| 资源 | 策略默认值 | A31 实测配置 |
| --- | --- | --- |
| 用户 session 预留 | 每用户显式配置，总和不得超过全局 session 上限 | 8 用户 × 2，合计 16 |
| generation 准入 | 全局 8，每用户 2 | 全局 8，每用户 1 |
| generation 排队 | 每用户 64、全局最多 4096，超时 30 秒 | 每用户 8，超时 30 秒 |
| 整个 HTTP 生命周期 | 每用户 active + queue 个请求，入口先限数再读 body | 每用户最多 9 |
| HTTP body | 每请求最多 1MiB，可显式配置至 16MiB | 1MiB |
| 开放事务 | 每用户 1，不超过全局事务容量 | 每用户 1，全局 2 |
| 持久快照 | 每用户最多 16 个 | 每用户 2 个 |

沿用 FairAdmission 的租户内 FIFO、租户间轮转与 aging，增加每用户 active 上限，
已占满自身配额的队列不会挡住其他用户。quantum 是包含 worker 结束确认的完整
generation；不提供 token 级抢占或墙钟 SLO。事务在 begin RPC 前占用配额，
已知拒绝释放，丢失确认则保留占用，直到 fence/recover 证实结果；一用户无法
用多个 session 占满两个实验事务槽。429 要求调用方退避，不自动重放写入。

HiCache 命名空间在 Published 内容/读取策略/epoch/rank 之外加入认证 owner。
同用户 clone 仍可共享，跨用户默认不共享；用户不能指定原生 extra_key。
快照逻辑名映射到用户散列前缀，同名文件互不影响；提交别人的物理文件名也
重新进入自己的命名空间。快照计数从磁盘恢复，每用户 export 锁覆盖完整 RPC，
避免并发越过配额。返回客户端的仍为逻辑文件名；候选 import/publish/abort
沿用现有事务协议，普通 HTTP 用户没有文件系统访问权。

生成策略与客户端凭证的例子（文件应由 operator 持有，用户只分发自己的 token）：

```python
import hashlib, json, os, secrets

keys = {name: secrets.token_urlsafe(32) for name in ("operator", "alice", "bob")}
policy = {
    "operator_token_sha256": hashlib.sha256(keys["operator"].encode()).hexdigest(),
    "users": [
        {"id": name, "token_sha256": hashlib.sha256(keys[name].encode()).hexdigest(),
         "max_sessions": 2}
        for name in ("alice", "bob")
    ],
    "admission_capacity": 4, "max_active_per_user": 1,
    "max_queue_per_user": 8, "max_open_transactions_per_user": 1,
    "max_snapshots_per_user": 2, "max_request_bytes": 1048576,
    "queue_timeout_seconds": 30,
}
for filename, value in (("user-policy.json", policy), ("user-keys.json", keys)):
    fd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2)
```

在现有启动命令上增加 `--multi-user-config /secure/user-policy.json`，并确保
全局 session 上限至少 4、native 请求容量至少 4；客户端为每个用户分别建立
`NativeClient(url, api_key=keys["alice"])`。策略在启动时读取，更新凭证需要重启。
原生 `--api-key`/`--admin-api-key`、多 tokenizer、DP>1 和旧静态 tenant-session
配置与此模式互斥，避免不同身份入口或资源归属混用。

当前资源隔离提供用户级逻辑配额与有界队列，物理 KV/GDN/Host 仍为全局共享池，
没有每用户 HBM/KV 字节硬分区。历史 TenantPool 的静态字节账本尚未接入动态
认证用户归属；OIDC/IdP、账号生命周期、多前端协调和授权跨用户共享也未实现。
关闭多用户模式时继续使用原有可信部署接口，已保存 feature-off 对照。

实测对照为可信 Graph、认证 eager、认证 HiCache＋Graph，保持同模型、seed 42、
状态预算、25 个真实 GDN 槽、准入 8 和 65536-token KV。MemT 仍用 16MiB/512MiB
预算、4MiB 窗口、72 个 managed token 与 `prefill_max_requests=1`；Graph 另有
240MiB 有界工作区，GDN 仍为 32MiB/512MiB/512MiB，KV L2 另为十进制 1GB。
客户端并发 16 包含排队，不能当作 16 个同时活跃的原生请求。

三组共 678 次完整查询（认证 452、可信对照 226）、51 次模型写入、3 次主动断流，
9 个主测量格共 288 次查询。68 次预期访问/配额拒绝单列，不算有效请求失败。
每用户 Published/clone/import 状态与对照精确一致；大用户 16 次对其他用户各
2 次的非均衡到达全部完成。跨用户压力后每组确认 36 次 GDN 层恢复，超过两级
容量后缓存未命中但输出精确重算；取消后可复用同用户会话，关闭后无残留租约、
事务、排队和状态。新增专项 59 项通过，双环境各 771 项/391 子测试、CUDA 无跳过。

固定八位代号探针在三个模式下均为 memory-on 0/8、memory-off 0/8，均完整结束，
输出相同的 `88888888`。该失败不能靠状态指纹通过来替代，应继续定位固定
checkpoint 的记忆编码、写入、读取及训练能力；本轮没有修改权重、tokenizer 或
硬件。共享 GPU 的吞吐/延迟仅作探索，未通过正式 p99、完整长稳和质量门禁。
早期压力 fixture、输入准入与启动预热的失败尝试均保留。最终源码和原始证据
位于 `evidence/e31-multiuser/`，汇总见 `evidence/a31-multiuser.json`。

### 7.40 固定 Initial checkpoint 的召回根因与质量门禁

A32 保持当前权重、tokenizer、模型与 RTX 5090 不变，定位 A31 八位代号召回
0/8 的原因。CPU 只读审计将当前 `memory.safetensors` 的全部 36 个参数，与
`training/vendor/memt_nano_hf/modeling_memt.py` 中 MemTMemory 按 seed 42 的
新初始化结果逐张量比较，**36/36 bitwise 相同**。构建器
`training/memt_training/train/export.py` 的 `memory=None` 分支正是这一初始化路径。
这是参数内容证据，不能仅凭 `Initial` 名称、checkpoint ID 或“已加载”来推断训练状态。

独立启动串行 native eager correctness server，关闭 HiCache/Graph，固定八个
用户事实。五个独立控制各 8 次，共 40 次查询与 8 次模型写入：

| 控制 | 记忆读取 | 问题是否携带原文 | 代号召回 |
| --- | --- | --- | --- |
| empty | 开，状态为空 | 否 | 0/8 |
| stored_off | 关，已有非零状态 | 否 | 0/8 |
| stored_on | 开，已有非零状态 | 否 | 0/8 |
| full_history_control | 关 | 是，显式原文回放 | 8/8 |
| reimported_on | 开，快照重新导入 | 否 | 0/8 |

所有回答完整结束。原始 token 与客户端解析均保存，质量门禁仅为固定代号探针，
全文回放成功不能计作潜在记忆成功。八个用户的六层 Published 张量均非零且互异，
查询前后指纹相同；六层 Reader 残差与真实 o_proj 输入增量均非零，关闭读取与
空状态均精确为零。开读取使首 token 的 log-probability 改变，但未改变错误答案；
导入同一快照后全部 token 概率精确复现。空状态与关闭读取的概率也精确一致。

对 user 0 捕获的同一组 normalized hidden inputs，使用独立 HF MemTMemory.forward
在 CPU 上分别计算六层 Writer 和 Reader。Writer 相对 L2 误差约 0.27%，Reader
约 0.4%，均低于既有训练/原生对齐的 5% 阈值。这是 BF16 数值一致性检查，
不是逐位相等或召回质量通过。实际注入与概率变化证据排除了本探针中的
“没有写入”“读取开关失效”“残差未注入”和“仅输出解析错误”等解释。

当前结论是：服务链路按所检查语义执行，固定 checkpoint 的记忆参数保持初始化，
未验证出有用的个人代号召回能力。窗口、缓存、Graph、队列或调大 gate 都不能
作为训练证据。本轮没有训练、改写参数或拼接原文来声称修复潜在记忆。
要学习记忆语义需单独训练记忆参数，这会改变 checkpoint，超出当前冻结约束。

新增只读工具和独立质量门禁：

```bash
PYTHONPATH=. python tools/check_memory_initialization.py \
  --checkpoint /home/ustc1958/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial \
  --reference-root .. --output /tmp/memt-initialization.json

PYTHONPATH=. python tests/integration/memory_recall_diagnosis.py \
  --checkpoint /home/ustc1958/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial \
  --sglang-python-path /home/ustc1958/lxy/RSI/.sglang-native-e28-hicache-graphs/patched/python \
  --users 8 --output /tmp/memt-recall-diagnosis

PYTHONPATH=. python tools/check_memory_flow_reference.py \
  --checkpoint /home/ustc1958/lxy/RSI/models/MemT-Qwen3.5-0.8B-Initial \
  --probe /tmp/memt-recall-diagnosis --reference-root .. \
  --output /tmp/memt-hf-alignment.json
```

初始化审计若不匹配，只报告 `training_unverified`，不自动判定“已训练”。
`tools/memory_quality_gate.py` 要求五个控制的每个用户均有完整结果，缺失/重复
样本、截断、其他用户代号或仅全文回放成功都无法通过 latent recall 门禁。
本次 threshold=1.0，潜在记忆质量仍为失败，项目整体继续 in_progress。

测试用 `recall_probe_server.py` 仅在专门诊断进程安装观察器及私有 probe route，
正常 launcher 没有该接口。诊断会同步 GPU，不能测性能。标量环最多 4096 条，
捕获最多 128 文件/256MiB payload；本次实际 2208 条层事件、36 文件、约 8.2MiB
捕获 payload，另保留首用户 FP32 Published 快照。全部诊断控制使用同一有界
64MiB MemT 工作区、4MiB 窗口、256 managed token、Host 512MiB，单请求运行；
模型/GDN 存储及原生 KV 预算分别记录，不能与 A31 并发性能直接比较。

17 项新增门禁测试通过，原始/补丁两环境各 788 项测试及 391 子测试，CUDA
无跳过。九份模型/tokenizer/config SHA256 与 A31 相同，普通执行路径没有改变。
原始证据与冻结源码在 `evidence/e32-recall-diagnosis/`，汇总为
`evidence/a32-recall-diagnosis.json`。

## 8. 使用方式

### 8.1 启动与自检

```bash
# 在 inference/ 目录
python -m memt_sglang.launch --model-path /models/MemT-1.0-Nano --dry-run
sh start_memt_nano.sh /models/MemT-1.0-Nano
```

`--dry-run` 只校验模型与运行时配置，不加载 SGLang 或权重。

### 8.2 Python 客户端与 HTTP

完整示例见 [README_zh.md](README_zh.md) 的“Python 客户端”和“HTTP 接口”章节。客户端负责自动携带 epoch、租约和 RID；一般不需要直接调用 `runtime/`。

### 8.3 低层运行时（集成与测试）

```python
from memt_sglang.runtime.state.device import StatePool
from memt_sglang.runtime.execution.executor import MemoryRuntime

pool = StatePool(
    {2: (1, 1, 2, 2)},          # layer -> (layers, 1, heads, dim)
    max_sessions_per_rank=3,
    max_inflight_commits_per_rank=2,
    device="cpu",
)
runtime = MemoryRuntime(pool)
runtime.worker_sessions.create("s1")
runtime.worker_sessions.prepare("memt|s1|query|n1")
plan = runtime.begin(batch(["memt|s1|query|n1"]))
runtime.run_layer(2, hidden, output, compute)
runtime.finish(True)
```

`batch`、`compute`、`hidden/output` 的构造见 `tests/state_fixtures.py` 与 `tests/test_state_forward.py`；注意 `pool` 中声明的每个记忆层都必须在 `finish` 前执行一次。

### 8.4 单用户基线评测

`tools/single_user_baseline.py` 把“完整 runtime 路径”与“直接调用 memory block 的裸 kernel 路径”放在同一进程内对比，输出 Query/Commit 的中位/P90 延迟、结构字节数、Host 迁移字节与候选拷贝字节（当前为 0）。

```bash
# CPU：参考实现，只验证评测管线与结构账目
python tools/single_user_baseline.py

# CUDA：真实 memory block，输出可用的内核延迟与 HBM 账目
python tools/single_user_baseline.py --checkpoint /models/MemT-1.0-Nano \
    --device cuda --iterations 50

# 打开 pageable Host 驻留，计量换入换出字节
python tools/single_user_baseline.py --device cuda --host --checkpoint /models/MemT-1.0-Nano
```

`measured_hardware=false` 表示当前只是 CPU 参考模式，延迟仅反映元数据开销，不可当作内核性能。

### 8.5 指标导出

Worker 侧维护 `RuntimeMetrics`（计数器 + 有界延迟直方图），HTTP 侧暴露 Prometheus 文本：

```bash
curl -s localhost:30000/memt/metrics
```

| 指标 | 类型 | 含义 |
|---|---|---|
| `memt_sessions` | gauge | 当前会话数 |
| `memt_open_transactions` / `memt_active_requests` | gauge | 未完成事务与前向内请求数 |
| `memt_states` / `memt_retired_states` | gauge | 逻辑状态总数 / 待回收数 |
| `memt_gpu_slots_free` / `memt_gpu_slots_total` | gauge | 显存槽位占用 |
| `memt_host_slots_free` / `memt_host_slots_total` | gauge | Host 槽位占用（配了 Host 池才有） |
| `memt_staging_bytes` | gauge | 锁页暂存窗口大小 |
| `memt_pinned_slots` | gauge | 被活跃租约 pin 住的槽数 |
| `memt_pending_transfers` | gauge | 未完成的 H2D/D2H |
| `memt_admission_total` / `memt_admission_failed_total` | counter | 准入成功/彻底失败（含 `writes` 标签） |
| `memt_admission_retry_total{reason="pin_conflict"}` | counter | 因 pin 冲突重试 |
| `memt_eviction_total` / `memt_writeback_total` | counter | LRU 换出 / 脏页回写 |
| `memt_transfer_total` / `memt_transfer_bytes_total` | counter | 按 `direction="h2d"/"d2h"` 的传输次数与字节 |
| `memt_publish_total` / `memt_publish_milliseconds` | counter + histogram | 发布次数与耗时 |
| `memt_abort_total` / `memt_transaction_begun_total` | counter | 事务开始/放弃 |
| `memt_forward_total{commits}` / `memt_forward_tokens_total` | counter | 前向步数与 token 行数 |

多 rank 部署用 `rank` 标签区分，不做跨 rank 累加（TP 各 rank 各自持有分片，累加会重复计数）。

### 8.6 容量规划与演练

启动前先做静态容量校验，不通过直接拒绝启动（避免分配几千兆后才 OOM）：

```bash
# GPU-only：槽位 = 物化状态上界 + commits（默认物化上界等于会话数）
python tools/capacity_report.py --sessions 8 --commits 2 --gpu-budget-gb 32

# 1000 个逻辑会话，但同一时刻只允许 64 个持有字节
python tools/capacity_report.py --sessions 1000 --materialized 64 --commits 2

# Host 驻留：GPU 槽位是物理量，必须用 --gpu-slots 显式声明
python tools/capacity_report.py --checkpoint /models/MemT-1.0-Nano \
    --sessions 1000 --materialized 64 --commits 2 \
    --host-slots 66 --gpu-slots 3 --gpu-budget-gb 32
```

容量口径按“物理槽位为权威、逻辑会话只做上限”计量：

- `create` 只登记逻辑状态，不占物理槽；首次用于 query/commit 时才物化（`StateRegistry.materialize`）。因此**逻辑会话数不再是最坏情况的计费基数**。
- GPU-only：`gpu_state_slots` 未显式配置时 `= 物化上界 + commits`；显式配置时以物理槽位为准（报告标注 `declared physical`）。槽位至少 2（一次提交的 source 与 destination）。
- Host：`host_state_capacity >= commits + 1`，`max_materialized = host_state_capacity - commits`；不再要求 Host 覆盖全部逻辑会话。GPU 槽位仍按 `max_running_requests + min(max_running_requests, commits)` 校验。
- 物化预算耗尽时，首次使用抛 `CapacityError("Materialized state budget exhausted...")`，让客户端看到的是容量错误而不是超时。
- 报告同时给出“逻辑会话上界 / 物化上界 / 槽位来源”，任一超预算返回非零；`--host-slots` 非零却缺 `--gpu-slots` 直接报错。`create_state_runtime` 启动时用同一套计算并写日志。

长稳/恢复演练（CPU 可跑，`--device cuda` 换真机）：

```bash
python tools/memt_drill.py --iterations 200 --abort-every 5 --recover-every 20
```

它会持续 query/commit/publish，周期性 abort（校验 published Handle 与版本不变）、周期性 snapshot 导出→关闭→重建→导入（校验内容逐字节一致），结束时断言 `leaked_slots == 0`。

多进程组恢复演练（Gloo + CPU StatePool，2 进程，真实 `SIGKILL`）：

```bash
python tests/integration/multiprocess_recovery.py
```

在“prepare 发布”“commit 发布决策”“恢复期快照导入”三个点各杀一次 rank 1，然后用新进程组从已确认快照 + 决策日志恢复。断言：同一事务最多发布一次；恢复内容与快照逐字节一致；旧 epoch 的 `incarnation` 被拒绝为 `Stale session incarnation`；`leaked_slots == 0`。决策日志通过 `memt_runtime.decision_log_directory` 或 `MEMT_DECISION_LOG_DIRECTORY` 指定，每个注意力 TP 组写 `tp-<首 rank>.jsonl`。

---

## 9. 想改功能，从哪里开始

| 目标 | 首选文件 |
| --- | --- |
| 启动参数、模型识别、配置校验 | `launch.py`、`validation.py`、`runtime/config.py` |
| 新增/修改 HTTP 路由 | `runtime/server/http.py`、`runtime/server/admission.py` |
| 控制动作语义 | `runtime/server/service.py`（前端编排）、`runtime/server/control.py`（worker 执行） |
| 会话、事务、提交回执 | `runtime/session/worker_sessions.py` |
| 批次到 token 行的规划 | `runtime/session/plan.py`、`runtime/session/prepared.py` |
| 前向中的记忆读写与提交 | `runtime/execution/executor.py` |
| CUDA Graph 捕获与回放 | `runtime/execution/*_graph.py`、`graph_ownership.py`、`flash_prefill.py` |
| GPU 准入、LRU、换入换出 | `runtime/residency/manager.py`、`policy.py`、`migration.py`、`pins.py` |
| Host 容量与预留 | `runtime/residency/config.py`、`runtime/state/host_budget.py` |
| 状态类型与版本规则 | `runtime/state/types.py`、`runtime/state/versions.py` |
| 物理槽位、页池与张量池 | `runtime/state/slots.py`、`device.py`、`page_pool.py`、`paged.py`、`host.py` |
| 同步/异步拷贝 | `runtime/state/copy.py`、`transfer*.py` |
| 快照格式与导入导出 | `runtime/state/snapshot.py`、`safetensors.py` |
| 多 rank 一致性 | `runtime/rank/agreement.py`、`control.py`、`publish.py`、`recovery.py` |
| 组级故障恢复与决策日志 | `runtime/rank/supervisor.py`、`runtime/state/decisions.py` |
| 模型层接入 | `models/common/hooks.py`、`models/*/model.py` |
| 关闭与失败清理 | `runtime/state/reclamation.py`、`rank/forward.py`、`server/shutdown.py` |

---

## 10. 验证命令

```bash
cd inference

# 单元测试（不需要 GPU，集成测试默认跳过）
PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -p no:cacheprovider --ignore=tests/integration

# 语法检查，直接解析源文件
python - <<'CHECK'
import ast
from pathlib import Path
for root in ('memt_sglang', 'tests', 'tools'):
    for path in Path(root).rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
CHECK

# 确认运行时导入不会加载 SGLang
python -c "import memt_sglang.runtime, sys; assert 'sglang' not in sys.modules"
```

最近一次源路径回归使用 `MEMT_NO_AUTOTUNE=1 MEMT_TEST_REQUIRE_CUDA=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=inference python -m unittest discover -s inference/tests`，共 249 项测试通过（2026-12-05，RTX 5090）。开启 `MEMT_EXPERIMENT_FUSED_WY_U=1` 后，5 项 Reader/Writer 测试也通过。

分页集成回归复用现有入口。在 `inference/` 下设置 `PYTHONPATH=.`、`PYTHONDONTWRITEBYTECODE=1`、`MEMT_NO_AUTOTUNE=1`，并将下面的 checkpoint 路径替换为本地完整目录：

```bash
# 六种配置下的连续布局基准与分页结果精确对比，包含混合批次和 padding
python tests/integration/state_batch_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --eager-only \
    --output /tmp/memt-contiguous-batch.json
python tests/integration/state_batch_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --eager-only --state-layout paged \
    --compare /tmp/memt-contiguous-batch.json --output /tmp/memt-paged-batch.json

# 热命中不发起 H2D，脏页淘汰/重载与常驻基准保持精确一致
python tests/integration/residency_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --state-layout paged \
    --output /tmp/memt-paged-residency.json

# 主进程加一个子进程，共两个 rank，共享一张 GPU
python tests/integration/rank_cuda_regression.py \
    --checkpoint /models/MemT-Qwen3.5-0.8B-Initial --state-layout paged \
    --output /tmp/memt-paged-rank.json

# GDN 状态窗口搬运配对微基准：含相同基线的 A/A 噪声对照
python tests/integration/transfer_benchmark.py \
    --native-python /path/to/patched/python \
    --state-report /path/to/results.json --blocks 15 \
    --output /tmp/memt-transfer-benchmark.json
```

上述分页集成分别通过 108 项批次张量对比、46 项 LRU 张量对比和双 rank 控制一致性/故障恢复验证。双 rank 使用 Gloo 元数据集合通信与真实 Memory CUDA 内核，未验证完整 SGLang TP 模型前向。Page / Segment 后续阶段见 §7.8。

---

## 11. 旧扁平模块对照

重构前 `runtime/` 是 60 个扁平文件；现在按职责归档。若你熟悉旧路径，可按此表迁移：

| 新位置 | 原模块 |
| --- | --- |
| `runtime/state/types.py` 等 21 个文件 | `state_types.py`、`state_versions.py`、`state_geometry.py`、`state_errors.py`、`state_slots.py`、`state_slot_guards.py`、`state_device.py`、`state_host.py`、`state_host_budget.py`、`state_host_transitions.py`、`state_copy.py`、`state_copy_validation.py`、`state_transitions.py`、`state_transfer.py`、`state_transfer_completion.py`、`state_transfer_ticket.py`、`state_storage.py`、`state_reclamation.py`、`state_registry.py`、`state_snapshot.py`、`snapshots.py` |
| `runtime/residency/manager.py` 等 7 个文件 | `residency.py`、`residency_config.py`、`residency_events.py`、`residency_migration.py`、`residency_pins.py`、`residency_policy.py`、`residency_types.py` |
| `runtime/rank/agreement.py` 等 5 个文件 | `rank_agreement.py`、`rank_control.py`、`rank_forward.py`、`rank_publish.py`、`rank_recovery.py` |
| `runtime/session/worker_sessions.py` 等 4 个文件 | `worker_sessions.py`、`prepared.py`、`plan.py`、`kv.py` |
| `runtime/execution/executor.py` 等 11 个文件 | `executor.py`、`decode_graph.py`、`decode_overlap.py`、`prefill_graph.py`、`flash_prefill.py`、`memory_graph.py`、`graph_ownership.py`、`graph_stats.py`、`query_chunks.py`、`query_coalescing.py`、`stable_c4.py` |
| `runtime/server/service.py` 等 8 个文件 | `service.py`、`control.py`、`http.py`、`hooks.py`、`sse.py`、`admission.py`、`state_runtime_factory.py`、`state_shutdown.py` |
| `runtime/config.py`、`runtime/features.py` | 保持原名 |

对外入口 `memt_sglang.launch`、`memt_sglang.client`、`memt_sglang.protocol` 未改变。
