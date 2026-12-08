"""Frontend diagnosis remains available independently of the worker channel."""

import unittest
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

from memt_sglang.runtime.server.control import WorkerControl
from memt_sglang.runtime.server.http import install_http
from memt_sglang.runtime.server.service import Session, SessionService

IDENTITY = {
    "chunk_tokens": 64,
    "max_prefill_tokens": 72,
    "memt_runtime": dict(
        max_sessions_per_rank=3, max_inflight_commits_per_rank=2, min_kv_tokens=1
    ),
}


class HttpDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_request_and_mamba_slot_gauges_follow_real_allocators(self):
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        pool = ReqToTokenPool(
            size=2, max_context_len=4, device="cpu", enable_memory_saver=False
        )
        pool.mamba_allocator = MambaSlotAllocator(size=3, device="cpu")
        request = SimpleNamespace(req_pool_idx=None)
        pool.alloc([request])
        slots = pool.mamba_allocator.alloc(1)
        controller = SimpleNamespace(
            runtime=SimpleNamespace(metrics_snapshot=lambda: dict(gauges={})),
            scheduler=SimpleNamespace(req_to_token_pool=pool),
        )
        first = WorkerControl._metrics(controller, {})["gauges"]
        self.assertEqual(first["memt_native_request_slots_free"], 1)
        self.assertEqual(first["memt_native_mamba_slots_free"], 2)
        pool.free(request)
        pool.mamba_allocator.free(slots)
        last = WorkerControl._metrics(controller, {})["gauges"]
        self.assertEqual(
            last["memt_native_request_slots_free"],
            last["memt_native_request_slots_total"],
        )
        self.assertEqual(
            last["memt_native_mamba_slots_free"], last["memt_native_mamba_slots_total"]
        )

    async def test_diagnostics_without_worker_exposes_no_session_identifiers(self):
        class DeadWorker:
            async def call(self, *args, **kwargs):
                raise OSError("worker is unavailable")

        manager = SimpleNamespace(memt_control=DeadWorker())
        server = SimpleNamespace(
            app=FastAPI(),
            get_global_state=lambda: SimpleNamespace(tokenizer_manager=manager),
        )
        service = install_http(server, IDENTITY, dp_size=1)
        service.sessions["private-session"] = Session(
            rank=0, token="private-lease", busy=True, uncertain=True
        )
        service.http_metrics.increment(
            "memt_http_lifecycle_events_total", event="retirement_failed"
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://test"
        ) as client:
            response = await client.get("/memt/http_diagnostics")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private-session", response.text)
        self.assertNotIn("private-lease", response.text)
        data = response.json()
        self.assertEqual(data["gauges"]["http_busy_sessions"], 1)
        self.assertEqual(data["gauges"]["http_uncertain_sessions"], 1)
        self.assertEqual(data["gauges"]["http_cleanup_pending"], 0)
        self.assertEqual(
            data["counters"][
                'memt_http_lifecycle_events_total{event="retirement_failed"}'
            ],
            1,
        )

    async def test_frontend_metrics_are_exported_once_in_multi_rank_snapshots(self):
        class Worker:
            async def call(self, *args, **kwargs):
                return dict(counters={}, gauges={}, histograms={})

        service = SessionService(lambda: Worker(), IDENTITY, dp_size=2)
        service.http_metrics.increment(
            "memt_http_lifecycle_events_total", event="acknowledged"
        )
        snapshots = await service.metrics()
        key = 'memt_http_lifecycle_events_total{event="acknowledged"}'
        self.assertEqual(snapshots[0]["counters"][key], 1)
        self.assertNotIn(key, snapshots[1]["counters"])
