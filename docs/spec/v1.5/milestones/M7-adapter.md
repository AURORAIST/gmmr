# M7 详细设计：算法适配器与 MemT 集成

**目标版本：** 1.5.0
**关闭验收行：** C-66、C-67
**关闭规范问题：** Q8
**前置：** M2（公开 API 与文档）、M4（如需持久化的工作负载）、M6（依赖算子，若 MemT 需要局部依赖）
**约束：** 核心库不得出现任何具体记忆算法的语义；适配器只能通过公开契约接入。

---

## 0. 决策（Q8）

采用归档 v1.0 Interface Specification 中的 SPI 形状，但**收窄为可验证的最小集**：

| v1.0 概念 | M7 决议 |
|---|---|
| `MemoryContract` | 保留：声明矩阵形态、Page 候选、支持的更新模式 |
| `OperatorDescriptor` | 保留：算子名、输入数、分块策略、数值策略、资源画像 |
| `DecompositionPolicy` | 保留：`tile_shape()` 与 `dependencies()` |
| `NumericalPolicy` | 保留：公共 dtype、累加 dtype、容差声明 |
| `ResourceProfile` | 保留：单 Tile workspace 上界、峰值声明 |
| `MemoryAdapter` SPI | 收窄为"注册 + 操作枚举 + 打开/关闭"四个方法 |
| 语义执行图 / UpdatePlan | **不**在本里程碑公开；由 `map/reduce/transaction` 承载 |
| 自动分解 | **不**提供；适配器必须显式声明分块合法性 |

---

## 1. 契约定义

```python
# gmmr/adapters/contract.py（Stable）

@dataclass(frozen=True)
class MemoryDescriptor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    page_shape_candidates: tuple[tuple[int, ...], ...]
    update_modes: frozenset[Literal["overwrite", "append", "region", "sparse", "resize"]]

@dataclass(frozen=True)
class NumericalPolicy:
    compute_dtype: str | None          # None = 与输入相同
    accumulate_dtype: str | None       # 归约累加 dtype
    rtol: float = 0.0
    atol: float = 0.0

@dataclass(frozen=True)
class ResourceProfile:
    workspace_bytes: Callable[[tuple[int, ...]], int]
    max_tile_bytes: int

@dataclass(frozen=True)
class OperatorDescriptor:
    name: str
    kind: Literal["map", "reduce", "update"]
    input_count: int
    factory: Callable[[], "StreamingOperation"]
    decomposition: "DecompositionPolicy"
    numerical: NumericalPolicy
    resource: ResourceProfile

class DecompositionPolicy(Protocol):
    def tile_shape(self, descriptor: MemoryDescriptor, budget: ResourceBudget) -> tuple[int, ...]: ...
    def dependencies(self, tile: TileAccess) -> Sequence[Region]: ...

class MemoryContract(Protocol):
    def describe(self, handle) -> MemoryDescriptor: ...
    def operators(self) -> Sequence[OperatorDescriptor]: ...

class MemoryAdapter(Protocol):
    name: str
    version: str
    def open(self, handle) -> MemoryContract: ...
    def close(self) -> None: ...
```

约定：

- `factory()` 必须返回实现 `process_tile`（map/update）或 `consume_tile`（reduce）的对象；
- `decomposition.dependencies` 默认返回 `()`，等价于无依赖；
- `resource.workspace_bytes` 必须给出上界，禁止返回动态值；
- 适配器不得访问 `gmmr._internal` 或任何 `_` 前缀成员。

## 2. 注册与解析

- 入口点组：`gmmr.adapters`。
- `pyproject.toml` 示例：

```toml
[project.entry-points."gmmr.adapters"]
memt = "gmmr_memt:adapter"
```

- 解析：`gmmr.adapters.load("memt")` → 导入并实例化；`gmmr.adapters.registry()` → 已安装适配器清单。
- 失败模式：入口点导入失败 → `AdapterLoadError`，消息包含 entry point 名与原始异常；不得静默跳过。
- 核心库不导入任何适配器；`gmmr.__init__` 不加载入口点（避免副作用）。

## 3. 一致性测试套件

`python -m gmmr.adapters.conformance --adapter <name> [--device cpu|cuda]`

必测项：

| 项 | 断言 |
|---|---|
| 描述符合法 | `describe()` 返回的 descriptor 可构造 `MatrixDescriptor` |
| 读写往返 | create → adapter 读 → 与输入逐元素相等 |
| map 正确性 | 每个 `kind="map"` 算子与 NumPy 参考实现一致（按 `NumericalPolicy` 容差） |
| reduce 精确性 | 整数精确；浮点与声明累加 dtype 一致 |
| 更新模式 | `update_modes` 中每种模式各一条用例 |
| 快照稳定 | 旧 Snapshot 在更新后可读 |
| 预算有界 | 报告峰值不超预算；workspace 不超声明 |
| 失败回滚 | 注入算子异常，输出不发布、源不变 |
| 无隐藏分配 | 运行前后 DevicePool 统计差等于声明值（CUDA 环境可测） |

任何适配器发布前必须通过该套件；CI 用 `--adapter reference`（包内自带的最小示例适配器）保证套件本身可用。

## 4. MemT 参考适配器

包名：`gmmr_memt`（独立发行，不放进核心仓库；仓库内只保留 `examples/adapters/memt_reference.py` 作为最小示例）。

### 4.1 状态映射

- MemT 的记忆状态按"层 × 头 × 维度"组织。适配器提供两种映射：
  1. **逐层矩阵**：每层一个 `MemoryHandle`，形状 `(heads, seq, dim)`；
  2. **堆叠矩阵**：单矩阵形状 `(layers*heads, seq, dim)`，便于整组更新。
- `page_shape_candidates` 由适配器按隐藏维度给出，例如 `(1, 64, 64)`、`(1, 128, 128)`。
- `update_modes` 覆盖 MemT 实际使用的 `overwrite`、`region`、`sparse`。

### 4.2 算子

| 算子 | kind | 说明 |
|---|---|---|
| `memt.read` | map | 逐 Tile 复制到输出（用于一致性验证） |
| `memt.update` | update | 按 Region/稀疏坐标写入，复用 MemT 的写入逻辑 |
| `memt.transform` | map | 调用 MemT 的变换核，输出写回提供的 view |
| `memt.reduce` | reduce | 使用 MemT 的归约顺序；若与 GMMR 的 float64 部分和不同，用 `NumericalPolicy` 显式声明 |

### 4.3 有界性

- 所有 Kernel 必须写入提供的 `output` view，workspace 只使用 `workspace_bytes` 声明值；
- 适配器内部不得缓存整层张量；确需缓存的必须在 `ResourceProfile` 中声明并计入工作集；
- 一致性套件的"无隐藏分配"项为发布门槛。

### 4.4 验收

| 项 | 标准 |
|---|---|
| 小配置逐元素 | 与 MemT 原生实现完全一致（浮点按 `rtol/atol`） |
| 4 GiB 状态 + 1 GiB 池 | 逐页校验输出，预算报告可解释 |
| 更新模式覆盖 | overwrite/region/sparse 各一条端到端用例 |
| 失败注入 | 算子异常时旧版本可读、无孤儿数据 |
| 文档 | 适配器指南：注册、映射选择、预算调参、已知限制 |

## 5. 分层与依赖规则

```text
gmmr（核心）      ← 不知道任何适配器
gmmr.adapters     ← 只依赖核心公开 API
gmmr_memt         ← 依赖 gmmr + MemT
```

- 核心仓库的 CI 不安装 MemT；`gmmr_memt` 有独立 CI。
- 核心仓库保留一个 `reference` 适配器（纯 NumPy），仅用于验证 SPI 与一致性套件。

## 6. 测试计划

| 用例 | 断言 |
|---|---|
| `test_reference_adapter_passes_conformance` | 包内 reference 适配器通过全部一致性项 |
| `test_adapter_entry_point_load_failure_is_explicit` | 坏入口点抛 `AdapterLoadError` 且含名称 |
| `test_core_does_not_import_adapters` | `sys.modules` 中无适配器模块 |
| `test_adapter_cannot_touch_internal` | 静态检查：适配器源码不出现 `gmmr._internal` / `._` 访问 |
| `test_memt_reference_example_runs_cpu` | 示例在小矩阵上与 NumPy 参考一致 |

## 7. 非目标

- 不把 MemT 的算法语义写进核心；
- 不提供自动分块推断、自动调参、Kernel 生成；
- 不承诺性能超越原生 MemT；
- 不支持非矩阵形态的记忆（对象图、指针结构）。

## 8. 风险

| 风险 | 应对 |
|---|---|
| MemT 版本漂移 | `gmmr_memt` 固定 MemT 版本区间；升级走独立发布 |
| 适配器隐藏分配破坏有界性 | 一致性套件的"无隐藏分配"项 + CUDA 峰值测量 |
| SPI 过早冻结 | 1.5.0 标 Experimental；2.0 再转 Stable（M8） |
| 核心与适配器耦合 | 入口点 + 分层规则 + CI 静态检查 |

## 9. 退出标准

- C-66、C-67 转 ✅。
- `gmmr.adapters` 公开 API 进入文档并标 Experimental。
- reference 适配器通过一致性套件；MemT 适配器端到端验收记录进入 `VALIDATION.md`。
- 核心测试不依赖 GPU 或 MemT。
