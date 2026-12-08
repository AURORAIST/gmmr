"""Native execution capabilities fail before allocation on invalid combinations."""

from types import SimpleNamespace

import pytest

from memt_sglang.runtime.features import validate_query_chunks
from memt_sglang.runtime.state.workspace import streaming_admission
from tests.runtime.test_state_provider import BufferProvider, load_patched, runner_for


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    return load_patched(tmp_path_factory)[1]


@pytest.mark.parametrize("backend", ["triton", "flashinfer"])
def test_strict_chunk_cannot_spin_below_native_alignment(monkeypatch, backend):
    monkeypatch.setenv("MEMT_EXPERIMENT_QUERY_CHUNKS", "1")
    for name in [
        "SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE",
        "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE",
    ]:
        monkeypatch.delenv(name, raising=False)
    args = SimpleNamespace(
        chunked_prefill_size=256,
        page_size=1,
        enable_deterministic_inference=True,
        attention_backend=backend,
    )
    with pytest.raises(ValueError, match="alignment 4096"):
        validate_query_chunks(args)
    args.chunked_prefill_size = 4096
    validate_query_chunks(args)


def test_each_provider_must_declare_chunk_capability_before_allocation(api):
    provider = BufferProvider(api)
    runner = runner_for(api, provider)
    runner.server_args = SimpleNamespace(chunked_prefill_size=4096)
    with pytest.raises(ValueError, match="Every state provider"):
        api.StateProviderManager.for_runner(runner)
    assert provider.values == []
    provider.plan = lambda runner: api.StateProviderPlan(
        "buffer", 64, supports_chunked_prefill=True
    )
    manager = api.StateProviderManager.for_runner(runner)
    assert manager.reserve_from(1000) == 936
    manager.initialize()
    manager.after_kv_initialized()
    assert manager.diagnostics()["chunked_prefill_support"] == {"buffer": True}
    manager.close()


def test_streaming_chunks_keep_commit_and_forward_workspace_bounded(api, monkeypatch):
    import memt_sglang.models.common.state_provider as provider

    monkeypatch.setenv("MEMT_EXPERIMENT_QUERY_CHUNKS", "1")
    monkeypatch.setattr(provider, "native_state_api", lambda: api)
    runtime = SimpleNamespace(
        matrix_hbm_bytes=1280 << 20, matrix_max_tokens=8192, max_sessions_per_rank=16
    )
    args = SimpleNamespace(
        chunked_prefill_size=4096,
        enable_mixed_chunk=False,
        enable_deterministic_inference=True,
        attention_backend="triton",
        page_size=1,
        max_running_requests=16,
        prefill_max_requests=16,
        max_prefill_tokens=8192,
    )
    admission = streaming_admission(args, runtime)
    assert admission["max_managed_tokens_per_forward"] == 8192
    assert admission["max_input_tokens_per_request"] == 8192
    args.chunked_prefill_size = 16384
    with pytest.raises(ValueError, match="workspace"):
        streaming_admission(args, runtime)


def test_legacy_api_cannot_silently_enable_streaming_chunks(monkeypatch):
    import memt_sglang.models.common.state_provider as provider

    monkeypatch.setenv("MEMT_EXPERIMENT_QUERY_CHUNKS", "1")
    monkeypatch.setattr(provider, "native_state_api", lambda: None)
    runtime = SimpleNamespace(matrix_hbm_bytes=1, matrix_max_tokens=8192)
    args = SimpleNamespace(
        chunked_prefill_size=4096, enable_mixed_chunk=False, page_size=1
    )
    with pytest.raises(ValueError, match="chunk-capable native"):
        streaming_admission(args, runtime)


def test_overlap_requires_every_provider_before_allocation(api):
    provider = BufferProvider(api)
    runner = runner_for(api, provider)
    runner.server_args = SimpleNamespace(disable_overlap_schedule=False)
    with pytest.raises(ValueError, match="Every state provider.*overlap"):
        api.StateProviderManager.for_runner(runner)
    assert provider.values == []
    provider.plan = lambda runner: api.StateProviderPlan(
        "buffer", 64, supports_overlap_schedule=True
    )
    manager = api.StateProviderManager.for_runner(runner)
    manager.initialize()
    manager.after_kv_initialized()
    with manager.forward_step(None):
        with pytest.raises(RuntimeError, match="not ready"):
            with manager.forward_step(None):
                pass
    assert not manager.active
    assert manager.diagnostics()["overlap_schedule_support"] == {"buffer": True}
    manager.close()


def test_streaming_overlap_requires_native_capability(monkeypatch):
    from memt_sglang.models.common import state_provider
    from memt_sglang.runtime.residency.config import validate_residency_server

    monkeypatch.setenv("MEMT_EXPERIMENT_OVERLAP", "1")
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_STREAM_OVERLAP", "1")
    monkeypatch.setattr(state_provider, "native_state_api", lambda: None)
    config = SimpleNamespace(matrix_hbm_bytes=1)
    args = SimpleNamespace(disable_overlap_schedule=False)
    with pytest.raises(ValueError, match="explicit native capability"):
        validate_residency_server(args, config)


def test_graph_capture_balances_failure_and_rejects_live_sessions(api):
    provider = BufferProvider(api)
    provider.supports_breakable_graph = True
    provider.plan = lambda runner: api.StateProviderPlan(
        "buffer", 96, supports_breakable_graph=True, graph_buffer_bytes=32
    )
    runner = runner_for(api, provider)
    runner.server_args = SimpleNamespace(
        cuda_graph_config={
            "prefill": {"backend": "disabled"},
            "decode": {"backend": "breakable"},
        }
    )
    manager = api.StateProviderManager.for_runner(runner)
    assert manager.reserve_from(1000) == 904
    manager.initialize()
    manager.after_kv_initialized()
    with pytest.raises(ValueError, match="live request"):
        with manager.capture_step(SimpleNamespace(rids=["live"])):
            pass
    assert not manager.active and manager.capture_forwards == 0
    with manager.capture_step(SimpleNamespace(rids=None)):
        assert manager.capturing
        provider.values[0] = 3
    with pytest.raises(RuntimeError, match="capture failed"):
        with manager.capture_step(SimpleNamespace(rids=None)):
            provider.values[0] = 99
            raise RuntimeError("capture failed")
    assert provider.values[0] == 3 and not manager.active and not manager.capturing
    assert manager.capture_forwards == manager.forwards_failed == 1
    assert manager.diagnostics()["graph_buffer_reservations"] == {"buffer": 32}
    manager.close()


def test_graph_replay_uses_fresh_provider_lifecycle(api):
    provider = BufferProvider(api)
    provider.plan = lambda runner: api.StateProviderPlan(
        "buffer", 64, supports_breakable_graph=True
    )
    manager = api.StateProviderManager.for_runner(runner_for(api, provider))
    manager.initialize()
    manager.after_kv_initialized()
    seen = []
    provider.begin_graph_forward = lambda batch: (
        seen.append(batch.rids),
        provider.begin_forward(batch),
    )
    for rid in ["session-a", "session-b"]:
        with manager.forward_step(SimpleNamespace(rids=[rid]), graph=True):
            provider.values[0] += 1
    assert seen == [["session-a"], ["session-b"]]
    assert provider.values[0] == 2 and manager.forwards_completed == 2
    manager.close()


def test_graph_class_and_plan_capabilities_both_required(api):
    provider = BufferProvider(api)
    provider.supports_breakable_graph = True
    runner = runner_for(api, provider)
    runner.server_args = SimpleNamespace(
        cuda_graph_config={
            "prefill": {"backend": "disabled"},
            "decode": {"backend": "breakable"},
        }
    )
    with pytest.raises(ValueError, match="Every state provider.*graph"):
        api.StateProviderManager.for_runner(runner)
    assert provider.values == []
    with pytest.raises(ValueError, match="covered"):
        api.StateProviderPlan("buffer", 64, graph_buffer_bytes=65)
    with pytest.raises(ValueError, match="boolean"):
        api.StateProviderPlan("buffer", 64, supports_breakable_graph=1)


def graph_memt_provider(api, monkeypatch):
    from dataclasses import asdict

    import torch

    from memt_sglang.models.common.state_provider import MemTStateProvider
    from memt_sglang.runtime.config import RuntimeConfig

    for name in ["PREFILL_GRAPH", "DECODE_GRAPH"]:
        monkeypatch.setenv("MEMT_EXPERIMENT_" + name, "1")
    monkeypatch.setenv("MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH", "0")
    model = SimpleNamespace(memt_state_shapes={0: (1, 8, 256, 256)})
    block = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    block.value_dim = 8
    provider = MemTStateProvider(SimpleNamespace(model=model, blocks={0: block}), api)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config={"memt_runtime": asdict(RuntimeConfig())}
        ),
        server_args=SimpleNamespace(
            disable_overlap_schedule=True,
            cuda_graph_config={
                "prefill": {"backend": "breakable", "bs": [64]},
                "decode": {"backend": "breakable", "bs": [1, 4, 16]},
            },
        ),
    )
    return provider, runner


def test_memt_graph_bridge_buffers_are_reserved_before_kv(api, monkeypatch):
    provider, runner = graph_memt_provider(api, monkeypatch)
    plan = provider.plan(runner)
    assert plan.graph_buffer_bytes == 16 << 20
    assert plan.supports_breakable_graph
    runner.server_args.cuda_graph_config = {
        name: {"backend": "disabled"} for name in ["prefill", "decode"]
    }
    eager = provider.plan(runner)
    assert plan.reserved_bytes == eager.reserved_bytes + (16 << 20)


@pytest.mark.parametrize("gears", [None, [], [1, 1], [0], [True], [1.5]])
def test_memt_graph_requires_explicit_bounded_capture_gears(api, monkeypatch, gears):
    provider, runner = graph_memt_provider(api, monkeypatch)
    runner.server_args.cuda_graph_config["decode"]["bs"] = gears
    with pytest.raises(ValueError, match="explicit finite capture gears"):
        provider.plan(runner)


def test_memt_graph_rejects_unvalidated_window_and_overlap(api, monkeypatch):
    provider, runner = graph_memt_provider(api, monkeypatch)
    runtime = runner.model_config.hf_config["memt_runtime"]
    runtime.update(
        matrix_hbm_bytes=16 << 20,
        matrix_window_bytes=4 << 20,
        matrix_host_bytes=512 << 20,
    )
    with pytest.raises(ValueError, match="graph backends require"):
        provider.plan(runner)
    runtime.update(matrix_hbm_bytes=0, matrix_window_bytes=0, matrix_host_bytes=0)
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_STREAM_OVERLAP", "1")
    runner.server_args.disable_overlap_schedule = False
    with pytest.raises(ValueError, match="serialized scheduling"):
        provider.plan(runner)


@pytest.mark.parametrize("combination", ["overlap", "graphs"])
def test_native_query_chunks_reject_unvalidated_combined_modes(
    api, monkeypatch, combination
):
    provider, runner = graph_memt_provider(api, monkeypatch)
    monkeypatch.setenv("MEMT_EXPERIMENT_QUERY_CHUNKS", "1")
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_STREAM_OVERLAP", "1")
    runner.server_args.chunked_prefill_size = 4096
    if combination == "overlap":
        runner.server_args.disable_overlap_schedule = False
    with pytest.raises(ValueError, match="not yet validated"):
        provider.plan(runner)


def test_window_graph_reserves_bridge_buffers_in_addition_to_workspace(
    api, monkeypatch
):
    from memt_sglang.models.common import state_provider

    provider, runner = graph_memt_provider(api, monkeypatch)
    monkeypatch.setattr(state_provider, "native_state_api", lambda: api)
    monkeypatch.setenv("MEMT_EXPERIMENT_NATIVE_STREAM_GRAPH", "1")
    runtime = runner.model_config.hf_config["memt_runtime"]
    runtime.update(
        matrix_hbm_bytes=16 << 20,
        matrix_window_bytes=4 << 20,
        matrix_host_bytes=512 << 20,
    )
    plan = provider.plan(runner)
    assert plan.reserved_bytes == (16 << 20) + plan.graph_buffer_bytes
    assert plan.graph_buffer_bytes == 16 << 20
    assert plan.supports_breakable_graph
