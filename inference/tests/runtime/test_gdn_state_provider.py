"""Native multi-dtype GDN bindings, accounting, and pre-COW lifecycle."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from tests.runtime.test_state_provider import load_patched, source_method


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    return load_patched(tmp_path_factory)


def make_runner():
    conv = torch.zeros(2, 4, 11, 3, dtype=torch.bfloat16)
    temporal = torch.zeros(2, 4, 2, 3, 5, dtype=torch.float32)
    state = SimpleNamespace(conv=[conv], temporal=temporal)
    state.mem_usage_bytes = lambda: sum(
        t.numel() * t.element_size() for t in [*state.conv, state.temporal]
    )
    cache = {}

    def layer(i):
        if i not in cache:
            cache[i] = SimpleNamespace(
                conv=[t[i] for t in state.conv], temporal=state.temporal[i]
            )
        return cache[i]

    pool = SimpleNamespace(size=3, mamba_cache=state, mamba2_layer_cache=layer)
    request_pool = SimpleNamespace(
        mamba_pool=pool,
        mamba_map={1: 0, 4: 1},
        get_mamba_indices=lambda idx: idx,
        translate_mamba_indices=lambda idx: idx,
    )
    params = SimpleNamespace(
        layers=[1, 4],
        shape=SimpleNamespace(conv=[(11, 3)], temporal=(2, 3, 5)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    return SimpleNamespace(
        model=SimpleNamespace(),
        is_draft_worker=False,
        device="cpu",
        req_to_token_pool=request_pool,
        kv_cache_configurator=SimpleNamespace(
            mambaish_config=SimpleNamespace(mamba2_cache_params=params),
            layer_info=SimpleNamespace(start_layer=0, end_layer=6),
        ),
    )


def bound_provider(api, runner):
    provider = api.gdn_provider_module.NativeGDNStateProvider()
    # CPU data-path tests deliberately bypass the CUDA deployment guard.
    provider.plan = lambda runner: api.StateProviderPlan("gdn", 0, "native")
    api.register_state_provider(runner.model, provider)
    runner.state_providers = api.StateProviderManager.for_runner(runner)
    runner.state_providers.initialize()
    runner.state_providers.after_kv_initialized()
    return provider


def batch(rid="request"):
    return SimpleNamespace(
        rids=[rid],
        req_pool_indices=torch.tensor([1]),
        global_num_tokens_cpu=None,
        forward_mode=SimpleNamespace(
            is_decode=lambda: False,
            is_extend=lambda **kw: True,
            is_cpu_graph=lambda: False,
            is_split_prefill=lambda: False,
        ),
    )


def test_descriptors_preserve_real_rank_dtype_axes_and_native_views(patched):
    _, api = patched
    runner = make_runner()
    binding = api.gdn_provider_module.describe_native_gdn_pool(runner)
    assert binding.layer_ids == (1, 4) and binding.slot_capacity == 4
    conv, temporal = binding.tensors
    assert conv.shape == (2, 4, 11, 3) and conv.dtype == "torch.bfloat16"
    assert temporal.shape == (2, 4, 2, 3, 5) and temporal.axes[-2:] == ("value", "key")
    assert binding.payload_bytes == 1488
    view = runner.req_to_token_pool.mamba_pool.mamba2_layer_cache(0)
    runner.req_to_token_pool.mamba_pool.mamba_cache.temporal[0, 1].fill_(7)
    assert torch.all(view.temporal[1] == 7)


def test_native_pool_binding_does_not_reduce_kv_budget_twice(patched):
    _, api = patched
    runner = make_runner()
    provider = bound_provider(api, runner)
    manager = runner.state_providers
    assert manager.reserved_bytes == 0
    assert manager.diagnostics()["native_pool_payload_bytes"] == 1488
    assert manager.diagnostics()["budget_owners"] == {"gdn": "native"}
    with pytest.raises(ValueError, match="second time"):
        api.StateProviderPlan("gdn", 1488, "native")
    with pytest.raises(RuntimeError):
        manager.bind_native_pool("gdn", provider.binding)
    manager.close()
    # Binding lifetime is separate from ownership of native physical storage.
    assert runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.numel() == 240


def test_mismatched_native_geometry_or_undeclared_state_rejected(patched):
    _, api = patched
    runner = make_runner()
    runner.kv_cache_configurator.mambaish_config.mamba2_cache_params.shape.temporal = (
        2,
        5,
        3,
    )
    with pytest.raises(ValueError, match="shape/dtype"):
        api.gdn_provider_module.describe_native_gdn_pool(runner)
    runner = make_runner()
    runner.req_to_token_pool.mamba_pool.mamba_cache.mem_usage_bytes = lambda: 99999
    with pytest.raises(ValueError, match="undeclared auxiliary"):
        api.gdn_provider_module.describe_native_gdn_pool(runner)


def test_rebound_cached_storage_poisoning_prevents_model_execution(patched):
    _, api = patched
    runner = make_runner()
    provider = bound_provider(api, runner)
    state = runner.req_to_token_pool.mamba_pool.mamba_cache
    state.temporal = state.temporal.clone()
    with pytest.raises(RuntimeError, match="rebound"):
        with runner.state_providers.forward_step(batch()):
            pytest.fail("invalid binding must not execute")
    assert provider.failed and runner.state_providers.status == "failed"
    runner.state_providers.close()


def test_actual_native_forward_brackets_deferred_state_changes(patched):
    root, api = patched
    runner = make_runner()
    provider = bound_provider(api, runner)
    events = []
    runner.decode_cuda_graph_runner = runner.prefill_cuda_graph_runner = None
    runner.hisparse_coordinator = None
    runner._prepare_eager_forward_batch = lambda b: events.append("prepare")

    def deferred(b):
        assert provider.active and runner.state_providers.active
        events.append("clear/cow")

    runner._maybe_execute_deferred_mamba_cow_and_clear = deferred

    def execute(b, **kw):
        assert provider.active
        runner.req_to_token_pool.mamba_pool.mamba_cache.temporal[0, 1].add_(1)
        events.append("model")
        return object()

    runner.eager_runner = SimpleNamespace(execute=execute)
    runner.pp_group = SimpleNamespace(is_last_rank=True)
    forward = source_method(
        root / "python/sglang/srt/model_executor/model_runner.py",
        "ModelRunner",
        "_forward_raw",
        {
            "has_forward_context": lambda: True,
            "contextlib": contextlib,
            "EagerRunner": type("Eager", (), {}),
            "ModelRunnerOutput": lambda **kw: SimpleNamespace(**kw),
        },
    )
    result = forward(runner, batch(), None)
    assert not result.can_run_graph and events == ["prepare", "clear/cow", "model"]
    assert not provider.active and runner.state_providers.forwards_completed == 1
    assert torch.all(
        runner.req_to_token_pool.mamba_pool.mamba_cache.temporal[0, 1] == 1
    )
    runner.state_providers.close()


def test_partial_native_update_is_fail_closed_without_claiming_rollback(patched):
    _, api = patched
    runner = make_runner()
    provider = bound_provider(api, runner)
    with pytest.raises(ValueError) as caught:
        with runner.state_providers.forward_step(batch()):
            runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.add_(1)
            raise ValueError("native model failed")
    assert "restart required" in caught.value.__notes__[0]
    assert provider.failed and runner.state_providers.status == "failed"
    with pytest.raises(RuntimeError):
        with runner.state_providers.forward_step(batch()):
            pass
    assert torch.all(runner.req_to_token_pool.mamba_pool.mamba_cache.temporal == 1)
    runner.state_providers.close()


def test_diagnostic_hashes_ignore_request_names_and_history_is_bounded(patched):
    _, api = patched
    a, b = make_runner(), make_runner()
    first = api.gdn_provider_module.GDNStateAuditor(a, limit=4)
    second = api.gdn_provider_module.GDNStateAuditor(b, limit=4)
    for i in range(10):
        a.req_to_token_pool.mamba_pool.mamba_cache.temporal.fill_(i)
        b.req_to_token_pool.mamba_pool.mamba_cache.temporal.fill_(i)
        first.record(batch(f"left-{i}"))
        second.record(batch(f"right-{i}"))
    assert first.snapshot() == second.snapshot()
    assert (
        first.snapshot()["total_records"] == 10
        and len(first.rows) == len(first.requests) == 4
    )


def test_generic_native_binding_rejects_inconsistent_slot_axis(patched):
    _, api = patched
    spec = api.StateTensorSpec(
        "other-state", (2, 3), (3, 1), ("layer", "slot"), "float16", 2
    )
    with pytest.raises(ValueError, match="slot axis"):
        api.NativeStatePoolBinding("other", (1, 4), 4, (spec,))
