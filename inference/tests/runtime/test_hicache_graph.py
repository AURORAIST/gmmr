"""Explicit combination capability, successful replay evidence and live spans."""

from types import SimpleNamespace

import pytest

from memt_sglang.runtime.execution.prefill_graph import live_prefill_tokens
from tests.runtime.test_gdn_state_provider import make_runner
from tests.runtime.test_state_provider import BufferProvider, load_patched, runner_for


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    return load_patched(tmp_path_factory)[1]


def combined_runner(prefill="breakable", decode="breakable", **extra):
    runner = make_runner()
    runner.device = "cuda"
    runner.kv_cache_configurator.hybrid_gdn_config = object()
    args = dict(
        disable_radix_cache=False,
        enable_gdn_state_provider=True,
        enable_gdn_state_hicache=True,
        enable_hierarchical_cache=True,
        enable_gdn_hicache_graph=True,
        gdn_state_offload=True,
        mamba_radix_cache_strategy="no_buffer",
        chunked_prefill_size=-1,
        disable_overlap_schedule=True,
        max_running_requests=16,
        cuda_graph_config={
            "prefill": {"backend": prefill},
            "decode": {"backend": decode},
        },
    )
    args.update(extra)
    runner.server_args = SimpleNamespace(**args)
    return runner


@pytest.mark.parametrize(
    "prefill,decode",
    [("breakable", "disabled"), ("disabled", "breakable"), ("breakable", "breakable")],
)
def test_explicit_hicache_graph_modes_pass_native_admission(api, prefill, decode):
    api.gdn_provider_module._validate_mode(combined_runner(prefill, decode))


@pytest.mark.parametrize(
    "extra,reason",
    [
        ({"enable_gdn_hicache_graph": False}, "explicit"),
        ({"disable_overlap_schedule": False}, "serialized full prefill"),
        ({"chunked_prefill_size": 4096}, "serialized full prefill"),
        ({"tp_size": 2}, "one GPU rank"),
        ({"radix_cache_backend": "custom"}, "built-in cache"),
        ({"hicache_storage_backend": "external"}, "in-process L2"),
    ],
)
def test_combination_keeps_unsupported_modes_fail_closed(api, extra, reason):
    with pytest.raises(ValueError, match=reason):
        api.gdn_provider_module._validate_mode(combined_runner(**extra))


def test_combination_flag_requires_hicache_and_a_real_graph_phase(api):
    runner = combined_runner(enable_gdn_state_hicache=False)
    with pytest.raises(ValueError, match="native HiCache"):
        api.gdn_provider_module.setup_gdn_state_provider(runner)
    runner = combined_runner("disabled", "disabled")
    with pytest.raises(ValueError, match="breakable graph phase"):
        api.gdn_provider_module.setup_gdn_state_provider(runner)
    with pytest.raises(ValueError, match="eager or breakable"):
        api.gdn_provider_module._validate_mode(combined_runner("full"))


def manager(api):
    p = BufferProvider(api)
    m = api.StateProviderManager.for_runner(runner_for(api, p))
    m.initialize()
    m.after_kv_initialized()
    return m


def test_replay_acknowledgment_requires_provider_completion(api):
    m = manager(api)
    with m.forward_step(None):
        with pytest.raises(RuntimeError, match="before provider completion"):
            m.record_graph_replay("prefill", 1)
    assert m.diagnostics()["graph_replays_completed"] == {"prefill": 0, "decode": 0}
    m.record_graph_replay("prefill", 1)
    assert m.diagnostics()["graph_replay_keys"]["prefill"] == {1: 1}
    m.capturing = True
    m.record_graph_replay("decode", 1)
    assert m.diagnostics()["graph_replays_completed"]["decode"] == 0
    m.capturing = False
    m.close()
    with pytest.raises(RuntimeError):
        m.record_graph_replay("decode", 1)


def test_replay_shape_history_is_bounded(api):
    m = manager(api)
    for n in range(1, 201):
        m.record_graph_replay("prefill", n)
    d = m.diagnostics()
    assert d["graph_replays_completed"]["prefill"] == 200
    assert len(d["graph_replay_keys"]["prefill"]) == 128
    assert d["graph_replay_key_overflow"]["prefill"] == 72
    m.close()


@pytest.mark.parametrize("prefixes", [[4095, 63], [0, 17]])
def test_cached_prefill_spans_keep_live_lengths_and_absolute_positions(prefixes):
    positions = [prefixes[0], *range(prefixes[1], prefixes[1] + 3)]
    batch = SimpleNamespace(
        rids=["a", "b"],
        batch_size=2,
        extend_seq_lens_cpu=[1, 3],
        extend_prefix_lens_cpu=prefixes,
        input_ids=[1] * 4,
        extend_num_tokens=4,
        num_token_non_padded_cpu=4,
        positions=positions,
        out_cache_loc=[1, 2, 3, 4],
    )
    assert live_prefill_tokens(batch) == 4
    assert batch.extend_prefix_lens_cpu == prefixes and batch.positions == positions
    batch.extend_prefix_lens_cpu = [-1, 0]
    with pytest.raises(ValueError):
        live_prefill_tokens(batch)
