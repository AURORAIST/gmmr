"""Resource limits must be coherent before a streaming request reaches GPU."""

import asyncio
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from memt_sglang.models.common.workspace import memt_workspace_requirements
from memt_sglang.runtime.config import RuntimeConfig
from memt_sglang.runtime.matrix.workspace import plan_streaming_workspace
from memt_sglang.runtime.server.service import Session, SessionService
from memt_sglang.runtime.state.workspace import streaming_admission
from tests.fixtures.state_host_fixtures import PinnedHardwareTestCase

SHAPES = {3: (1, 8, 256, 256)}


def args(**changes):
    return SimpleNamespace(
        **{
            "max_prefill_tokens": 2048,
            "prefill_max_requests": None,
            "max_running_requests": 16,
            "chunked_prefill_size": -1,
            "enable_mixed_chunk": False,
            **changes,
        }
    )


def config(tokens=72, hbm=16 << 20):
    return RuntimeConfig(
        max_sessions_per_rank=16,
        max_inflight_commits_per_rank=2,
        matrix_hbm_bytes=hbm,
        matrix_host_bytes=512 << 20,
        matrix_window_bytes=4 << 20,
        matrix_max_tokens=tokens,
    )


def test_workspace_accounts_lanes_stage_snapshots_and_token_operands():
    requirements = memt_workspace_requirements(SHAPES, 4 << 20)
    plan = plan_streaming_workspace(requirements, 16 << 20, 4 << 20, 1, 256)
    assert plan.max_tokens == 72
    assert plan.peak_bytes == 16 << 20
    assert requirements.scratch_bytes(8192) + plan.lane_bytes > 828704768
    assert (
        plan_streaming_workspace(requirements, 16 << 20, 4 << 20, 2, 256).max_tokens
        == 16
    )
    with pytest.raises(ValueError, match="raise --matrix-hbm-bytes"):
        plan_streaming_workspace(requirements, 1 << 20, 4 << 20, 1, 256)


def test_larger_bounded_workspace_admits_full_prefill_batch():
    plan = plan_streaming_workspace(
        memt_workspace_requirements(SHAPES, 4 << 20), 576 << 20, 4 << 20, 1, 4096
    )
    assert plan.max_tokens == 4096
    admission = streaming_admission(
        args(max_prefill_tokens=4096, prefill_max_requests=16), config(4096, 576 << 20)
    )
    assert admission["max_input_tokens_per_request"] == 4096


def test_soft_native_prefill_budget_gets_a_hard_request_bound():
    native = args()
    admission = streaming_admission(native, config())
    assert native.prefill_max_requests == 1
    assert admission["max_input_tokens_per_request"] == 72
    assert (
        streaming_admission(args(prefill_max_requests=4), config())[
            "max_input_tokens_per_request"
        ]
        == 18
    )


def test_request_diagnostics_stay_bounded_without_losing_totals():
    from memt_sglang.runtime.matrix.ledger import Ledger

    ledger = Ledger()
    ledger.request_record_limit = 8
    for index in range(1000):
        ledger.record_transfer("slot", str(index), "h2d", 17)
    assert ledger.diagnostics()["request_records"] == 8
    assert ledger.diagnostics()["cost_records"] == 9
    assert ledger.snapshot()["totals"]["h2d_bytes"] == 17000


@pytest.mark.parametrize(
    "changes",
    [
        {"enable_mixed_chunk": True},
        {"chunked_prefill_size": 128},
        {"prefill_max_requests": 81},
    ],
)
def test_unsupported_batch_geometry_is_rejected_before_workers_start(changes):
    with pytest.raises(ValueError):
        streaming_admission(args(**changes), config())


def test_oversized_input_never_prepares_worker_or_marks_session_busy():
    asyncio.run(_check_oversized_input())


async def _check_oversized_input():
    channel = SimpleNamespace(call=AsyncMock(return_value={}))
    identity = {
        "memt_runtime": asdict(config()),
        "chunk_tokens": 2048,
        "max_prefill_tokens": 2048,
        "streaming_admission": {"max_input_tokens_per_request": 72},
    }
    service = SessionService(lambda: channel, identity, dp_size=1, clock=lambda: 0)
    state = service.sessions["alice"] = Session(0, token="lease", expires=100)
    payload = {
        "rid": "memt|alice|query|q",
        "input_ids": [1] * 73,
        "memt_lease": "lease",
        "sampling_params": {"max_new_tokens": 1},
    }
    with pytest.raises(ValueError, match="73 tokens.*72-token"):
        await service.prepare(payload)
    assert not state.busy and not state.uncertain
    channel.call.assert_not_awaited()
    payload["input_ids"] = [1] * 72
    await service.prepare(payload)
    assert channel.call.await_count == 1


def test_retained_query_bounds_only_the_new_prefill_tail():
    asyncio.run(_check_retained_tail())


async def _check_retained_tail():
    channel = SimpleNamespace(call=AsyncMock(return_value={}))
    service = SessionService(
        lambda: channel,
        {
            "memt_runtime": asdict(config()),
            "chunk_tokens": 2048,
            "max_prefill_tokens": 2048,
            "streaming_admission": {"max_input_tokens_per_request": 72},
        },
        dp_size=1,
        clock=lambda: 0,
    )
    service.sessions["alice"] = Session(
        0, token="lease", expires=100, retain_kv=True, context_ids=[1] * 2048
    )
    await service.prepare(
        {
            "rid": "memt|alice|query|tail",
            "memt_lease": "lease",
            "input_ids": [1] * 2048 + [2] * 72,
            "sampling_params": {"max_new_tokens": 1},
        }
    )
    assert channel.call.await_count == 1


class ManagedBatchTests(PinnedHardwareTestCase):
    def test_ordinary_rows_do_not_consume_managed_workspace(self):
        from memt_sglang.runtime.execution.executor import MemoryRuntime
        from memt_sglang.runtime.state.paged import PagedStatePool
        from tests.fixtures.state_fixtures import batch

        pool = PagedStatePool(
            {0: (1, 2, 4, 4)},
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
            device="cuda",
            matrix_hbm_bytes=2 << 20,
            matrix_host_bytes=64 << 20,
            matrix_window_bytes=256,
            matrix_buffers=1,
        )
        pool.matrix_max_tokens = 4
        runtime = MemoryRuntime(pool)
        try:
            runtime.worker_sessions.create("alice")
            rid = "memt|alice|query|small"
            runtime.worker_sessions.prepare(rid)
            plan = runtime.begin(batch(["ordinary", rid], [8192, 4]))
            assert plan.token_count == 8196
            assert sum(s.stop - s.start for s in plan.samples) == 4
            runtime.finish(False)
        finally:
            runtime.close()
