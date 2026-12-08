"""Exercise the shipped SGLang patch without changing the installed package."""

import ast
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_patched(tmp_path_factory):
    root = tmp_path_factory.mktemp("native-state-api")
    installed = Path(importlib.metadata.distribution("sglang").locate_file("sglang"))
    manifest = json.loads((ROOT / "patches/manifest.json").read_text())
    for name, expected in manifest["state_provider_base_sha256"].items():
        data = (installed / name.removeprefix("python/sglang/")).read_bytes()
        assert hashlib.sha256(data).hexdigest() in (
            expected if isinstance(expected, list) else [expected]
        )
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    patch = ROOT / "patches/sglang-state-provider.patch"
    assert (
        hashlib.sha256(patch.read_bytes()).hexdigest()
        == manifest["patch_sha256"][patch.name]
    )
    subprocess.run(["git", "-C", str(root), "apply", "--check", str(patch)], check=True)
    subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
    path = root / "python/sglang/srt/model_executor/state_provider.py"
    spec = importlib.util.spec_from_file_location("native_state_api_test", path)
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    path = root / "python/sglang/srt/mem_cache/state_pool.py"
    spec = importlib.util.spec_from_file_location("native_state_pool_test", path)
    pools = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pools
    spec.loader.exec_module(pools)
    api.state_pool_module = pools
    path = root / "python/sglang/srt/mem_cache/state_pool_bridge.py"
    spec = importlib.util.spec_from_file_location("native_state_pool_bridge_test", path)
    bridge = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bridge
    # Retain native imports outside patch.dict: unloading/reimporting Triton's
    # C extension by restoring all of sys.modules is not supported.
    importlib.import_module("sglang.srt.mem_cache.memory_pool_host")
    from unittest.mock import patch

    with patch.dict(sys.modules, {"sglang.srt.mem_cache.state_pool": pools}):
        spec.loader.exec_module(bridge)
    api.state_pool_bridge_module = bridge
    path = root / "python/sglang/srt/model_executor/gdn_state_provider.py"
    if path.exists():
        previous = sys.modules.get("sglang.srt.model_executor.state_provider")
        sys.modules["sglang.srt.model_executor.state_provider"] = api
        try:
            spec = importlib.util.spec_from_file_location("native_gdn_api_test", path)
            gdn = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = gdn
            spec.loader.exec_module(gdn)
            api.gdn_provider_module = gdn
        finally:
            if previous is None:
                del sys.modules["sglang.srt.model_executor.state_provider"]
            else:
                sys.modules["sglang.srt.model_executor.state_provider"] = previous
    return root, api


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    return load_patched(tmp_path_factory)


class BufferProvider:
    """An independent mutable state algorithm, with no MemT model/session API."""

    def __init__(self, api, name="buffer", reservation=64, events=None):
        self.api, self.name, self.reservation = api, name, reservation
        self.events = events if events is not None else []
        self.values, self.saved = [], None
        self.close_count = 0

    def plan(self, runner):
        self.events.append((self.name, "plan"))
        return self.api.StateProviderPlan(self.name, self.reservation)

    def initialize(self, runner):
        self.events.append((self.name, "initialize"))
        self.values = [0, 0, 0]

    def after_kv_initialized(self, runner):
        self.events.append((self.name, "ready"))

    def begin_forward(self, batch):
        self.events.append((self.name, "begin"))
        self.saved = self.values.copy()

    def end_forward(self, success):
        self.events.append((self.name, "end", success))
        if not success:
            self.values = self.saved

    def close(self):
        self.close_count += 1
        self.values = []
        self.events.append((self.name, "close"))


def runner_for(api, *providers):
    model = SimpleNamespace()
    for provider in providers:
        api.register_state_provider(model, provider)
    return SimpleNamespace(model=model, is_draft_worker=False)


def test_independent_provider_reserves_before_allocation_and_balances_forwards(patched):
    _, api = patched
    provider = BufferProvider(api)
    manager = api.StateProviderManager.for_runner(runner_for(api, provider))
    assert manager.reserve_from(1000) == 936
    assert provider.values == []
    manager.initialize()
    with pytest.raises(RuntimeError, match="before provider allocation"):
        manager.reserve_from(1000)
    manager.after_kv_initialized()
    with manager.forward_step(object()):
        provider.values[0] = 7
        assert manager.active
    with pytest.raises(ValueError, match="request failed"):
        with manager.forward_step(object()):
            provider.values[0] = 99
            raise ValueError("request failed")
    assert provider.values == [7, 0, 0]
    assert manager.forwards_completed == manager.forwards_failed == 1
    assert not manager.active
    manager.close()
    manager.close()
    assert provider.close_count == 1


def test_partial_initialization_closes_all_started_providers_once(patched):
    _, api = patched
    events = []
    first, second = (
        BufferProvider(api, "a", events=events),
        BufferProvider(api, "b", events=events),
    )

    def fail(runner):
        events.append(("b", "partial"))
        raise MemoryError("initialization failed")

    second.initialize = fail
    manager = api.StateProviderManager.for_runner(runner_for(api, first, second))
    with pytest.raises(MemoryError):
        manager.initialize()
    assert events[-2:] == [("b", "close"), ("a", "close")]
    assert manager.closed and manager.status == "failed"
    with pytest.raises(RuntimeError):
        manager.initialize()


def test_completion_failure_poisoning_retains_original_error(patched):
    _, api = patched
    provider = BufferProvider(api)
    manager = api.StateProviderManager.for_runner(runner_for(api, provider))
    manager.initialize()
    manager.after_kv_initialized()

    def fail(success):
        raise OSError("completion failed")

    provider.end_forward = fail
    with pytest.raises(ValueError) as caught:
        with manager.forward_step(None):
            raise ValueError("model failed")
    assert "completion failed" in caught.value.__notes__[0]
    assert manager.status == "failed" and not manager.active
    with pytest.raises(RuntimeError):
        with manager.forward_step(None):
            pass
    manager.close()


def test_no_provider_and_draft_paths_preserve_native_behavior(patched):
    _, api = patched
    plain = api.StateProviderManager.for_runner(runner_for(api))
    with pytest.raises(RuntimeError, match="after pool planning"):
        api.register_state_provider(plain.runner.model, BufferProvider(api))
    assert plain.reserve_from(1000) == 1000
    plain.require_eager("graph")
    with plain.forward_step(None):
        pass
    provider = BufferProvider(api)
    runner = runner_for(api, provider)
    runner.is_draft_worker = True
    draft = api.StateProviderManager.for_runner(runner)
    assert draft.providers == () and provider.events == []


def test_invalid_registration_over_budget_and_unsupported_modes(patched):
    _, api = patched
    model = SimpleNamespace()
    with pytest.raises(TypeError):
        api.register_state_provider(model, object())
    provider = BufferProvider(api)
    runner = runner_for(api, provider)
    with pytest.raises(ValueError):
        api.register_state_provider(runner.model, provider)
    manager = api.StateProviderManager.for_runner(runner)
    with pytest.raises(RuntimeError):
        api.register_state_provider(runner.model, BufferProvider(api, "another"))
    with pytest.raises(MemoryError):
        manager.reserve_from(64)
    with pytest.raises(ValueError, match="eager"):
        manager.require_eager("graph")


def test_begin_failure_unwinds_partial_forward_in_reverse_order(patched):
    _, api = patched
    events = []
    a = BufferProvider(api, "a", events=events)
    b = BufferProvider(api, "b", events=events)
    manager = api.StateProviderManager.for_runner(runner_for(api, a, b))
    manager.initialize()
    manager.after_kv_initialized()
    original = b.begin_forward

    def fail(batch):
        original(batch)
        raise ValueError("admission failed")

    b.begin_forward = fail
    with pytest.raises(ValueError):
        with manager.forward_step(None):
            raise AssertionError("body must not execute")
    assert events[-2:] == [("b", "end", False), ("a", "end", False)]
    assert not manager.active and manager.status == "ready"
    manager.close()


def test_graph_capture_is_rejected_before_any_provider_plan_or_allocation(patched):
    _, api = patched
    provider = BufferProvider(api)
    runner = runner_for(api, provider)
    runner.server_args = SimpleNamespace(
        cuda_graph_config={
            "prefill": {"backend": "disabled"},
            "decode": {"backend": "breakable"},
        }
    )
    with pytest.raises(ValueError, match="before capture"):
        api.StateProviderManager.for_runner(runner)
    assert provider.events == []
    runner.server_args.cuda_graph_config["decode"]["backend"] = "disabled"
    runner.spec_algorithm = SimpleNamespace(is_none=lambda: False)
    with pytest.raises(ValueError, match="speculative"):
        api.StateProviderManager.for_runner(runner)
    assert provider.events == []


@pytest.mark.parametrize("mode", ["legacy", "auto", "native"])
def test_missing_native_api_has_explicit_mode_behavior(monkeypatch, mode):
    from memt_sglang.models.common import state_provider

    def missing(name):
        raise ModuleNotFoundError("not installed", name=name)

    monkeypatch.setattr(
        state_provider, "importlib", SimpleNamespace(import_module=missing)
    )
    if mode == "native":
        with pytest.raises(RuntimeError, match="no patch is installed automatically"):
            state_provider.native_state_api(mode)
    else:
        assert state_provider.native_state_api(mode) is None


def test_native_api_version_or_dependency_error_never_silently_falls_back(monkeypatch):
    from memt_sglang.models.common import state_provider

    monkeypatch.setattr(
        state_provider,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(STATE_PROVIDER_API_VERSION=2)
        ),
    )
    with pytest.raises(RuntimeError, match="v1"):
        state_provider.native_state_api("auto")

    def broken(name):
        raise ModuleNotFoundError("broken dependency", name="other_dependency")

    monkeypatch.setattr(
        state_provider, "importlib", SimpleNamespace(import_module=broken)
    )
    with pytest.raises(ModuleNotFoundError, match="broken dependency"):
        state_provider.native_state_api("auto")


def test_failed_close_can_be_retried_without_closing_successful_peers_twice(patched):
    _, api = patched
    a, b = BufferProvider(api, "a"), BufferProvider(api, "b")
    manager = api.StateProviderManager.for_runner(runner_for(api, a, b))
    manager.initialize()
    manager.after_kv_initialized()
    original = b.close
    b.close = lambda: (_ for _ in ()).throw(OSError("not fenced"))
    with pytest.raises(BaseExceptionGroup):
        manager.close()
    assert not manager.closed and a.close_count == 1 and manager.status == "failed"
    with pytest.raises(RuntimeError):
        with manager.forward_step(None):
            pass
    b.close = original
    manager.close()
    assert manager.closed and a.close_count == b.close_count == 1


def test_memt_provider_reserves_the_entire_ticket_not_only_the_window(patched):
    from dataclasses import asdict

    from memt_sglang.models.common.state_provider import MemTStateProvider
    from memt_sglang.runtime.config import RuntimeConfig

    _, api = patched
    model = SimpleNamespace(memt_state_shapes={0: (1, 8, 256, 256)})
    config = RuntimeConfig(
        max_sessions_per_rank=16,
        max_inflight_commits_per_rank=2,
        matrix_hbm_bytes=16 << 20,
        matrix_window_bytes=4 << 20,
        matrix_host_bytes=512 << 20,
        matrix_max_tokens=72,
    )
    runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config={"memt_runtime": asdict(config)}),
        server_args=SimpleNamespace(
            tp_size=1,
            ep_size=1,
            dp_size=1,
            pp_size=1,
            nnodes=1,
            disable_overlap_schedule=True,
            cuda_graph_config={
                p: {"backend": "disabled"} for p in ("prefill", "decode")
            },
        ),
    )
    provider = MemTStateProvider(SimpleNamespace(model=model), api)
    assert provider.plan(runner).reserved_bytes == 16 << 20


def test_model_wrapper_does_not_repeat_native_begin_or_finish():
    from unittest.mock import Mock

    from memt_sglang.models.common.hooks import MemoryHooks

    runtime = SimpleNamespace(begin=Mock(), finish=Mock())
    hooks = MemoryHooks()
    hooks.model = SimpleNamespace(memt_runtime=runtime)
    hooks.pending = {}
    hooks.native_state_provider = SimpleNamespace(manager=SimpleNamespace(active=True))
    assert hooks.forward(lambda *args: 42, None, None, object()) == 42
    runtime.begin.assert_not_called()
    runtime.finish.assert_not_called()
    hooks.native_state_provider.manager.active = False
    with pytest.raises(RuntimeError, match="native SGLang state lifecycle"):
        hooks.forward(lambda *args: None, None, None, object())


def source_method(path, class_name, method, globals):
    """Compile the actual shipped native method against CPU-only dependencies."""
    tree = ast.parse(path.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            fn,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), globals)
    return globals[method]


def test_actual_runner_and_configurator_reserve_once_and_initialize_in_order(
    patched, monkeypatch
):
    root, api = patched
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.state_provider", api)
    if hasattr(api, "gdn_provider_module"):
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.model_executor.gdn_state_provider",
            api.gdn_provider_module,
        )
    base = root / "python/sglang/srt"
    events = []
    provider = BufferProvider(api, events=events)
    runner = runner_for(api, provider)
    runner.pre_model_load_memory = 8
    runner.memory_pool_config = None
    runner.is_hybrid_swa = False
    args = SimpleNamespace(mem_fraction_static=0.5)
    runner.server_args = args
    sizes = SimpleNamespace(
        max_total_num_tokens=32,
        max_running_requests=4,
        full_max_total_num_tokens=None,
        swa_max_total_num_tokens=None,
    )
    pools = SimpleNamespace(
        req_to_token_pool=None,
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=None,
        unified_memory_pool=None,
    )
    profile = source_method(
        base / "mem_cache/kv_cache_configurator.py",
        "KVCacheConfigurator",
        "_profile_available_bytes",
        {
            "get_available_gpu_memory": lambda *a, **kw: 6,
            "get_world_group": lambda: SimpleNamespace(world_size=1, cpu_group=None),
        },
    )
    configure = source_method(
        base / "mem_cache/kv_cache_configurator.py",
        "KVCacheConfigurator",
        "configure",
        {
            "logger": SimpleNamespace(info=lambda *a: None),
            "get_available_gpu_memory": lambda *a, **kw: 6,
            "KVCacheConfigResult": lambda **kw: SimpleNamespace(**kw),
        },
    )

    def init_config():
        c = SimpleNamespace(
            device="cpu",
            gpu_id=0,
            server_args=args,
            mambaish_config=None,
            post_capture_kv_active=False,
            state_providers=getattr(runner, "state_providers", None),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            is_draft_worker=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
        )

        def resolve(memory):
            budget = profile(c, memory)
            assert provider.values == []
            assert budget == (2 << 30) - 64
            events.append(("native", "reserve"))
            return object()

        def init_pools(**kwargs):
            assert provider.values == [0, 0, 0]
            events.append(("native", "kv"))
            return pools

        c._resolve_memory_pool_config = resolve
        c._derive_pool_sizes = lambda **kw: sizes
        c._init_pools = init_pools
        c.configure = lambda **kw: configure(c, **kw)
        runner.kv_cache_configurator = c

    runner.init_kv_cache_configurator = init_config
    runner._init_post_memory_pool_components = lambda: events.append(("native", "post"))
    allocate = source_method(
        base / "model_executor/model_runner.py", "ModelRunner", "alloc_memory_pool", {}
    )
    allocate(runner)
    assert events == [
        ("buffer", "plan"),
        ("native", "reserve"),
        ("buffer", "initialize"),
        ("native", "kv"),
        ("native", "post"),
        ("buffer", "ready"),
    ]
    assert runner.max_total_num_tokens == 32
    with pytest.raises(RuntimeError, match="cannot be reinitialized"):
        allocate(runner)
    runner.state_providers.close()
