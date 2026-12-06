# M2 详细设计：公开可用

**目标版本：** 1.2.0
**关闭验收行：** C-21、C-63、C-70、C-71、C-72、C-73、C-74、C-75
**关闭规范问题：** Q3、Q10
**前置：** M1
**约束：** 只允许新增（带默认值字段、新方法、新错误类型）；不得删除或改名 Stable 符号。

---

## 0. 决策

| 编号 | 问题 | 决议 |
|---|---|---|
| Q3 | `Runtime.close` 在仍有活跃资源时的行为 | **预检 + 一次性报错**：不部分关闭；抛新增的 `RuntimeCloseError`（`GMMRError` 子类），消息列出全部阻塞项。`__exit__` 在已有异常时改为"附加说明、不覆盖原异常" |
| Q10 | API 参考生成方式 | **docstring 抽取**（mkdocs + mkdocstrings），不手写第二份签名文档；手写只保留概念说明 |

---

## 1. 关闭语义

### 1.1 现状

`Runtime.close` 依次检查 Snapshot / 未完成创建 / PageLease / pending-retiring，任一不满足就 `raise RuntimeError`。`Runtime.__exit__` 无条件调用 `close(wait=True)`，因此 with 块内的原始异常会被覆盖。

`Transaction.__init__` 先 `handle.snapshot()`，再查 Manifest/Segment；后者失败会留下活跃 Snapshot，导致 Runtime 之后无法关闭。

### 1.2 设计

**新增错误类型**（`gmmr/errors.py`）：

```python
class RuntimeCloseError(GMMRError):
    """Runtime cannot close because managed resources are still active."""
    def __init__(self, blockers: tuple[str, ...]):
        self.blockers = blockers
        super().__init__("cannot close Runtime: " + "; ".join(blockers))
```

**`Runtime.close(wait=False)`：**

1. 在 `_metadata_lock` 内做只读预检，收集全部阻塞项：活跃 Snapshot 数、未完成创建数、活跃 PageLease 数、pending/retiring PageVersion 数、未关闭 DeviceLease 数。
2. 有阻塞项 → 抛 `RuntimeCloseError(tuple(blockers))`，**不做任何关闭动作**，Runtime 仍可用。
3. 无阻塞项 → 按 `deviceresidency → pool（仅自有）→ page_store` 顺序关闭，置 `_closed`。
4. 幂等：`_closed` 为真时直接返回。

**`Runtime.__exit__`：**

```python
def __exit__(self, exc_type, exc, tb):
    if exc is None:
        self.close(wait=True)
    else:
        try:
            self.close(wait=True)
        except Exception as cleanup_exc:
            if hasattr(exc, "add_note"):
                exc.add_note(f"GMMR cleanup failed: {type(cleanup_exc).__name__}: {cleanup_exc}")
    return False
```

- Python 3.10 无 `add_note`：退化为不附加，但绝不覆盖原异常。
- 语义写进规范 §4.2/§4.10：**上下文退出不得改变主异常**。

**`Transaction.__init__`：**

```python
self.base_snapshot = handle.snapshot()
try:
    self.base_manifest = ...
    self.base_segment = ...
    self.base_descriptor = ...
except BaseException:
    self.base_snapshot.close()
    raise
```

### 1.3 测试

| 用例 | 断言 |
|---|---|
| `test_close_reports_all_blockers` | 同时留 1 个 Snapshot 和 1 个 PageLease，错误消息同时包含两者；Runtime 仍可执行读取 |
| `test_close_is_retryable_after_blockers_released` | 释放后再次 `close()` 成功，`stats()` 拒绝访问 |
| `test_context_exit_preserves_original_exception` | with 块抛 `ValueError` 且存在泄漏 Snapshot，最终异常仍是 `ValueError`，且带有 cleanup note（3.11+） |
| `test_transaction_constructor_failure_does_not_leak_snapshot` | 注入 `get_segment` 失败，`stats().active_snapshot_count == 0` |
| `test_transaction_constructor_failure_allows_runtime_close` | 上一条之后 `runtime.close()` 成功 |

---

## 2. API 边界收敛

### 2.1 现状

跨模块私有访问：`managed.py` → `executor._build_map_plan`、`runtime._host_window`、`transaction._staged_pages`；`region_execution.py` → `tx._staged_pages`；`transaction.py` → `runtime._host_window`、`runtime._check_metadata_room`。函数内 `import` 用于绕开循环依赖。

### 2.2 设计

新增 `gmmr/_internal.py`（不导出、不写文档、无兼容承诺），把跨模块协作集中为函数：

```python
# 只做转发与断言，不放业务逻辑
def host_window(runtime) -> int | None: ...
def page_budget_bytes(descriptor) -> int: ...          # 原 managed._page_bytes
def build_map_plan(executor, descriptors, output, operation, depth=1): ...
def build_reduce_plan(executor, descriptor, reducer): ...
def validate_native_budget(executor, plan) -> None: ...
def staged_store(transaction): ...                     # 返回内部暂存对象
def base_segment(transaction): ...
def check_metadata_room(runtime, requested) -> None: ...
def check_storage_room(runtime, requested) -> None: ...
```

- `managed.py`、`region_execution.py`、`transaction.py` 改为调用这些函数，不再直接读私有属性。
- `StreamingExecutor` 增加 `plan_map(...)` / `plan_reduce(...)` 两个 Experimental 方法，内部委托 `_build_*_plan`；`_internal` 调用公开方法而非私有方法。
- 循环依赖处理：`_internal` 只在函数体内导入需要双向依赖的模块，保持模块导入图无环。静态检查在 CI 用 `python -c "import gmmr"` + 分模块导入测试覆盖。

### 2.3 测试

| 用例 | 断言 |
|---|---|
| `test_public_surface_matches_all` | `gmmr.__all__` 中每个名字可导入，且 `__init__` 不再在 `__all__` 之后追加导入 |
| `test_internal_module_is_not_exported` | `"_internal" not in dir(gmmr)` |
| `test_modules_import_independently` | 依次 `import gmmr.managed / gmmr.region_execution / gmmr.transaction` 均成功，无循环导入 |

---

## 3. 版本单一来源

### 3.1 设计

- 唯一常量：`gmmr/__init__.py::__version__ = "1.2.0"`。
- `pyproject.toml`：

```toml
[project]
dynamic = ["version"]

[tool.setuptools.dynamic]
version = {attr = "gmmr.__version__"}
```

- 删除根目录 `VERSION` 文件（当前无代码引用）。
- 新增测试：安装态下 `importlib.metadata.version("gmmr") == gmmr.__version__`；未安装时 `skipTest`。

### 3.2 测试

| 用例 | 断言 |
|---|---|
| `test_package_version_is_single_sourced` | 上述相等关系 |
| `test_no_version_file` | 仓库根无 `VERSION`（防止回归） |

---

## 4. 打包与依赖

### 4.1 `pyproject.toml` 目标形态

```toml
[project]
name = "gmmr"
dynamic = ["version"]
description = "Generic Matrix Memory Runtime with bounded GPU streaming"
readme = "README.md"
license = {text = "Apache-2.0"}
requires-python = ">=3.10"
dependencies = ["numpy>=1.24"]
classifiers = [
  "License :: OSI Approved :: Apache Software License",
  "Programming Language :: Python :: 3 :: Only",
  "Operating System :: OS Independent",
  "Typing :: Typed",
]

[project.optional-dependencies]
cuda = ["torch>=2.0"]

[project.scripts]
gmmr = "gmmr.__main__:main"

[project.urls]
Homepage = "https://github.com/<org>/gmmr"
Documentation = "https://<org>.github.io/gmmr/"
```

- 新增 `py.typed`（PEP 561）；公开函数补齐返回类型注解（只加注解，不改行为）。
- `__main__.py::main` 返回 `int` 退出码，便于 entry point。
- 构建产物：sdist + wheel；`twine check` 通过。

### 4.2 测试

| 用例 | 断言 |
|---|---|
| `test_console_entry_point_metadata` | 安装后 `gmmr --device cpu` 退出码 0 |
| `test_wheel_contains_py_typed` | wheel 内存在 `gmmr/py.typed` |

---

## 5. CI 与质量门禁

### 5.1 工作流

`.github/workflows/ci.yml`：

| Job | 内容 | 门禁 |
|---|---|---|
| `test` | matrix：`windows-latest`/`ubuntu-latest` × 3.10/3.11/3.12/3.13；`python -m unittest discover -s tests -v` | 必须全绿 |
| `lint` | `ruff check`（`E,F,W,I,B,UP`）+ `ruff format --check` | 0 error |
| `coverage` | `coverage run -m unittest discover` + `coverage report --fail-under=85` | ≥85% |
| `build` | `python -m build` + `twine check` + 上传 artifact | 成功 |
| `smoke` | 干净 venv 安装 wheel → `python -m gmmr --device cpu` | 输出 `STANDALONE RUNTIME A/B/C PASSED` |
| `cuda` | `workflow_dispatch` + self-hosted `cuda` label；`examples/*_cuda.py` 与 CUDA 用例 | 手动触发，结果记录到 `VALIDATION.md` |

`.github/workflows/cuda-nightly.yml`：定时在 CUDA runner 上跑，失败不阻塞主分支，但会在 issue 中标记 `cuda-pending`。

### 5.2 质量规则

- 禁止 `except Exception: pass`（`ruff` 规则 `BLE001` 或自定义 grep）。
- 禁止新增 `print`（`T201`）；`__main__.py` 与 `examples/` 豁免。
- `tests/` 允许 `assert`。
- 覆盖率不计 `examples/`。

### 5.3 测试

CI 本身不作为单元测试；用一次 PR 验证六个 Job 全部可运行，并把首次全绿链接写进 `VALIDATION.md`。

---

## 6. 文档

### 6.1 结构

```text
README.md               英文主 README（PyPI 展示）
README.zh-CN.md         中文 README（内容对应，互相链接）
docs/
  spec/                 规范（本套）
  api/                  mkdocs 生成的 API 参考（构建产物不入库）
  guides/               入门、并发、预算、CUDA、持久化（M4 后）
  runtime-design.md     目标架构（保留）
  standalone.md         使用说明（保留，校正版本）
mkdocs.yml
```

- `mkdocs.yml`：`mkdocs-material` + `mkdocstrings[python]`；导航：Getting started / Guides / Specification / API / Roadmap。
- API 页只放 `::: gmmr.Runtime` 这类指令，签名与 docstring 从代码抽取。
- GitHub Pages 由 `docs` workflow 发布。

### 6.2 内容校正（关闭 C-75）

| 文件 | 必改 |
|---|---|
| `README.md` | 版本、能力表补 v1.2 行、测试数、安装方式、CUDA 可选依赖 |
| `MILESTONE_STATUS.md` | 改为按 M0–M8 的状态表，指向 ROADMAP |
| `VALIDATION.md` | 拆成"历史记录（归档）"与"当前可复现结果（由 M3 基准生成）" |
| `docs/standalone.md` | 版本号、packed 默认路径、`staging_disk_bytes` |
| `docs/runtime-design.md` | 明确"目标架构"与"当前符合性"两节，删除"现行 StagingStore"的过时描述 |
| `GMMR_PROJECT_BACKUP_v1.0.0.md` | 移动到 `docs/archive/v1.0/`，根目录不再保留 |

### 6.3 测试

`docs` 构建作为 CI 的 `docs` job：`mkdocs build --strict` 必须成功（断链、缺失引用即失败）。

---

## 7. 逐文件变更清单

| 文件 | 变更 |
|---|---|
| `gmmr/errors.py` | 新增 `RuntimeCloseError` |
| `gmmr/runtime.py` | close 预检与一次性报错；`__exit__` 保护主异常 |
| `gmmr/transaction.py` | 构造失败关闭 Snapshot；改用 `_internal` 访问 |
| `gmmr/managed.py`、`region_execution.py` | 改用 `_internal`；删除函数内 import |
| `gmmr/streaming.py` | 新增 `plan_map` / `plan_reduce`（Experimental） |
| `gmmr/_internal.py` | 新增 |
| `gmmr/__main__.py` | `main() -> int` |
| `gmmr/__init__.py` | `__version__ = "1.2.0"`；`__all__` 整理；导出 `RuntimeCloseError` |
| `pyproject.toml` | dynamic version、extras、scripts、urls、ruff 配置 |
| `py.typed`、`LICENSE`、`NOTICE`、`CONTRIBUTING.md`、`SECURITY.md`、`CODE_OF_CONDUCT.md` | 新增 |
| `.github/workflows/*.yml` | 新增 |
| `mkdocs.yml`、`README.zh-CN.md` | 新增 |
| `VERSION` | 删除 |

## 8. 风险

| 风险 | 应对 |
|---|---|
| `__exit__` 行为改变影响既有调用方 | 只在"已有异常"时改变；正常退出仍抛 `RuntimeCloseError` |
| 覆盖率 85% 门槛过高 | 先测出基线再定阈值；不达标先补关键路径用例，不降低门禁 |
| 文档双语文档维护成本 | 中文只维护"快速开始 + 差异说明"，规范以中文为源、英文翻译延后到 1.2.x |
| `_internal` 变成第二个公共 API | 命名、文档、`__all__` 三处明确排除；ruff 禁止从外部导入 |

## 9. 退出标准

- C-21、C-63、C-70…C-75 转 ✅。
- `pip install gmmr==1.2.0` 后 `python -m gmmr --device cpu` 通过。
- CI 六个 Job 首次全绿，链接写入 `VALIDATION.md`。
- `mkdocs build --strict` 通过。
