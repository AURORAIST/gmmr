"""Session KV swap-out: the committed prefix survives an eviction."""

import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.session.streaming_session import (
    SessionSlot,
    StreamingSession,
    _VirtualNode,
)

from memt_sglang.runtime.config import (
    host_kv_sessions,
    kv_sync,
)
from memt_sglang.runtime.session_kv import (
    capture,
    dropped,
    forget_dropped,
    kv_path,
    restore,
    swap_out,
)
from memt_sglang.runtime.snapshots import (
    defer_kv_write,
    staged,
    wait_kv_write,
)

IDENTITY = "identity-test"


class FakeKV:
    """Per-layer K/V rows, indexed exactly like MHATokenToKVPool."""

    def __init__(self, layers=2, size=32, heads=2, dim=4, dtype=torch.float32):
        self.start_layer = 0
        self.end_layer = layers - 1
        self.layer_num = layers
        self.dtype = dtype
        self.keys = [torch.zeros((size, heads, dim), dtype=dtype) for _ in range(layers)]
        self.values = [
            torch.zeros((size, heads, dim), dtype=dtype) for _ in range(layers)
        ]

    def get_kv_buffer(self, layer):
        return self.keys[layer], self.values[layer]


class FakeAllocator:
    def __init__(self, kvcache, pages=32):
        self._kvcache = kvcache
        self.free_pages = torch.arange(1, pages + 1, dtype=torch.int64)

    def get_kvcache(self):
        return self._kvcache

    def alloc(self, need_size):
        if need_size > len(self.free_pages):
            return None
        selected = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        return selected

    def free(self, indices):
        self.free_pages = torch.cat((self.free_pages, indices))


class FakeInner:
    """The PrefixCacheTrait surface StreamingSession forwards to."""

    def __init__(self, kvcache, sessions=4, context=64):
        self.req_to_token_pool = ReqToTokenPool(
            size=sessions,
            max_context_len=context,
            device="cpu",
            enable_memory_saver=False,
        )
        self.token_to_kv_pool_allocator = FakeAllocator(kvcache)
        self.page_size = 1

    @staticmethod
    def inc_lock_ref(node):
        return None

    @staticmethod
    def dec_lock_ref(node, params=None):
        return None


def build(layers=2, dtype=torch.float32):
    kvcache = FakeKV(layers=layers, dtype=dtype)
    cache = StreamingSession(inner=FakeInner(kvcache))
    return cache, kvcache, types.SimpleNamespace(tree_cache=cache)


def occupy(cache, kvcache, session, indices, committed, allocated=None):
    """Give ``session`` a slot whose rows hold one distinct value per token."""
    allocated = committed if allocated is None else allocated
    req_pool_idx = cache.req_to_token_pool.free_slots.pop(0)
    slot = SessionSlot(
        req_pool_idx=req_pool_idx,
        kv_committed_len=committed,
        kv=ReqKvInfo(kv_allocated_len=allocated, swa_evicted_seqlen=0),
        last_node=_VirtualNode(),
        cache_protected_len=0,
    )
    cache.slots[session] = slot
    row = torch.tensor(indices, dtype=torch.int32)
    cache.req_to_token_pool.req_to_token[req_pool_idx, : len(indices)] = row
    for position, index in enumerate(indices):
        for layer in range(len(kvcache.keys)):
            kvcache.keys[layer][index].fill_(float(position + 1))
            kvcache.values[layer][index].fill_(float(position + 1))
    # Take the rows out of the free list, exactly like a real allocate would.
    taken = set(indices)
    allocator = cache.token_to_kv_pool_allocator
    allocator.free_pages = torch.tensor(
        [index for index in allocator.free_pages.tolist() if index not in taken],
        dtype=torch.int64,
    )
    return slot


class CaptureTest(unittest.TestCase):
    def test_only_the_committed_prefix_is_copied(self):
        cache, kvcache, _ = build()
        occupy(cache, kvcache, "s", [7, 3, 9, 11, 13], committed=4)

        length, layers = capture(cache, "s")

        self.assertEqual(length, 4)
        self.assertEqual(set(layers), {"k.0", "v.0", "k.1", "v.1"})
        expected = torch.arange(1.0, 5.0).reshape(4, 1, 1).expand(4, 2, 4)
        self.assertTrue(torch.equal(layers["k.0"], expected))
        self.assertTrue(torch.equal(layers["v.0"], expected))

    def test_no_slot_or_no_kv_means_nothing_to_save(self):
        cache, kvcache, _ = build()
        self.assertIsNone(capture(cache, "absent"))

        occupy(cache, kvcache, "closed", [7], committed=1)
        cache.slots["closed"].kv = None
        self.assertIsNone(capture(cache, "closed"))

    def test_evicted_swa_window_is_not_saved(self):
        cache, kvcache, _ = build()
        slot = occupy(cache, kvcache, "swa", [7], committed=1)
        slot.kv.swa_evicted_seqlen = 1

        # Historical rows are gone, so a restored prefix would be wrong.
        self.assertIsNone(capture(cache, "swa"))

    def test_kv_pool_the_buffers_cannot_round_trip_is_skipped(self):
        cache, kvcache, _ = build(dtype=torch.uint8)
        occupy(cache, kvcache, "fp8", [7], committed=1)

        self.assertIsNone(capture(cache, "fp8"))


class RoundTripTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.key = "session-1.safetensors"
        # These tests exercise the capture/round-trip mechanics, not the online
        # cost decision, so pin the fixed policy for determinism.
        self._policy = mock.patch.dict(os.environ, {"MEMT_KV_POLICY": "fixed"})
        self._policy.start()

    def tearDown(self):
        self._policy.stop()
        self._temporary.cleanup()

    def swap(self, scheduler, session, **options):
        return swap_out(
            scheduler,
            session,
            key=self.key,
            directory=self.directory,
            identity=IDENTITY,
            rank=0,
            **options,
        )

    def test_restore_rebuilds_the_slot_and_the_indices(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3, 9, 11, 13], committed=4)

        self.swap(scheduler, "s", wait=True)
        self.assertTrue(kv_path(self.directory, "s", 0).is_file())
        cache.release_session("s")
        # release_session returned both the KV indices and the request slot.
        self.assertEqual(cache.req_to_token_pool.available_size(), 4)

        self.assertTrue(
            restore(
                scheduler,
                "s",
                key=self.key,
                directory=self.directory,
                identity=IDENTITY,
                rank=0,
            )
        )
        slot = cache.slots["s"]
        self.assertEqual(slot.kv_committed_len, 4)
        self.assertEqual(slot.kv.kv_allocated_len, 4)
        self.assertEqual(slot.cache_protected_len, 0)
        # The first four rows of the restored row map are the captured prefix.
        restored = cache.req_to_token_pool.req_to_token[slot.req_pool_idx, :4]
        for position, index in enumerate(restored.tolist()):
            self.assertEqual(
                kvcache.keys[0][index][0, 0].item(), float(position + 1)
            )
            self.assertEqual(
                kvcache.values[1][index][0, 0].item(), float(position + 1)
            )

    def test_eviction_appends_only_new_rows_to_the_host_copy(self):
        cache, kvcache, scheduler = build()
        slot = occupy(cache, kvcache, "s", [7, 3, 9], committed=3)
        self.swap(scheduler, "s", wait=True)
        first = staged(self.key)["kv"]
        self.assertEqual(first[0], 3)

        # The session grew in place (a resident turn appended 2 tokens).
        slot.kv_committed_len = 5
        slot.kv.kv_allocated_len = 5
        cache.req_to_token_pool.req_to_token[slot.req_pool_idx, 3:5] = torch.tensor(
            [11, 13], dtype=torch.int32
        )
        for layer in range(len(kvcache.keys)):
            kvcache.keys[layer][11].fill_(4.0)
            kvcache.keys[layer][13].fill_(5.0)
            kvcache.values[layer][11].fill_(4.0)
            kvcache.values[layer][13].fill_(5.0)
        self.swap(scheduler, "s", wait=True)

        length, layers = staged(self.key)["kv"]
        self.assertEqual(length, 5)
        self.assertEqual(layers["k.0"].shape[0], 5)
        self.assertEqual(
            [float(layers["k.0"][i][0, 0]) for i in range(5)],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        )

    def test_restore_is_a_miss_when_the_kv_pool_is_exhausted(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3, 9, 11], committed=4)
        self.swap(scheduler, "s", wait=True)
        cache.release_session("s")
        cache.token_to_kv_pool_allocator.free_pages = torch.empty(
            0, dtype=torch.int64
        )

        # Refusing is not an error: the session starts without KV.
        self.assertFalse(
            restore(
                scheduler,
                "s",
                key=self.key,
                directory=self.directory,
                identity=IDENTITY,
                rank=0,
            )
        )
        self.assertNotIn("s", cache.slots)

    def test_stale_copy_is_dropped_when_eviction_saves_no_kv(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7], committed=1)
        self.swap(scheduler, "s", wait=True)
        path = kv_path(self.directory, "s", 0)
        self.assertTrue(path.is_file())

        cache.release_session("s")
        self.swap(scheduler, "s", wait=True)

        # Otherwise the next restore would pair this KV with newer memory.
        self.assertFalse(path.exists())

    def test_cap_persists_memory_only_and_drops_the_old_copy(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3, 9], committed=3)
        self.swap(scheduler, "s", wait=True)
        path = kv_path(self.directory, "s", 0)
        self.assertTrue(path.is_file())

        with mock.patch.dict(os.environ, {"MEMT_KV_RETAIN_MAX_TOKENS": "2"}):
            self.assertIsNone(self.swap(scheduler, "s", wait=True))
            self.assertTrue(dropped("s"))

        # Above the cap the copy must not survive to pair with newer memory.
        self.assertFalse(path.exists())
        self.assertNotIn("kv", staged(self.key) or {})
        # A later non-cap eviction clears the marker, so only the restore that
        # follows the cap skip degrades to memory-only.
        self.swap(scheduler, "s", wait=True)
        self.assertFalse(dropped("s"))
        forget_dropped("s")

    def test_prefetch_serves_a_restore_after_the_file_is_gone(self):
        if host_kv_sessions() <= 0:
            self.skipTest("host staging is disabled")
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3], committed=2)
        self.swap(scheduler, "s", wait=True)
        self.assertIn("kv", staged(self.key))
        cache.release_session("s")
        kv_path(self.directory, "s", 0).unlink()

        self.assertTrue(
            restore(
                scheduler,
                "s",
                key=self.key,
                directory=self.directory,
                identity=IDENTITY,
                rank=0,
            )
        )
        self.assertEqual(cache.slots["s"].kv_committed_len, 2)

    def test_deferred_write_is_ordered_before_a_restore(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3], committed=2)
        done = self.swap(scheduler, "s")
        # The disk write may run off the scheduler thread, but it must not beat
        # the capture: release the rows only after the copy, as an eviction does.
        done.wait()
        cache.release_session("s")
        wait_kv_write(self.key)

        self.assertTrue(kv_path(self.directory, "s", 0).is_file())

    def test_deferred_write_is_staged_before_the_call_returns(self):
        if host_kv_sessions() <= 0:
            self.skipTest("host staging is disabled")
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3], committed=2)
        # Hold the single writer thread so the deferred job cannot start; the
        # KV write has its own key (memory writes never wait behind it).
        gate = threading.Event()
        defer_kv_write(self.key, gate.wait)
        try:
            self.assertIsNotNone(self.swap(scheduler, "s"))
            # The device-to-host capture runs on the scheduler thread; only the
            # disk write may wait behind the gate.
            self.assertIn("kv", staged(self.key) or {})
            self.assertFalse(kv_path(self.directory, "s", 0).is_file())
        finally:
            gate.set()
        wait_kv_write(self.key)

        self.assertTrue(kv_path(self.directory, "s", 0).is_file())

    def test_dropped_marker_survives_process_restart(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3, 9], committed=3)
        with mock.patch.dict(os.environ, {"MEMT_KV_RETAIN_MAX_TOKENS": "2"}):
            self.assertIsNone(self.swap(scheduler, "s", wait=True))

        # The in-process set is what a restarted worker loses; the sidecar must
        # still report the skip so the restore degrades instead of expecting KV.
        from memt_sglang.runtime import session_kv as session_kv_module

        session_kv_module._DROPPED.clear()
        self.assertTrue(dropped("s", self.directory, 0))
        forget_dropped("s", self.directory, 0)
        self.assertFalse(dropped("s", self.directory, 0))

    def test_capture_clears_a_previous_drop_marker(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3, 9], committed=3)
        with mock.patch.dict(os.environ, {"MEMT_KV_RETAIN_MAX_TOKENS": "2"}):
            self.swap(scheduler, "s", wait=True)
        self.assertTrue(dropped("s", self.directory, 0))

        # A later eviction below the cap captures, which supersedes the skip.
        self.swap(scheduler, "s", wait=True)
        self.assertFalse(dropped("s"))
        self.assertFalse(dropped("s", self.directory, 0))
        self.assertTrue(kv_path(self.directory, "s", 0).is_file())

    def test_restore_never_overwrites_a_live_slot(self):
        cache, kvcache, scheduler = build()
        occupy(cache, kvcache, "s", [7, 3], committed=2)
        self.swap(scheduler, "s", wait=True)
        live = occupy(cache, kvcache, "s", [5, 6], committed=2)

        self.assertFalse(
            restore(
                scheduler,
                "s",
                key=self.key,
                directory=self.directory,
                identity=IDENTITY,
                rank=0,
            )
        )
        self.assertEqual(cache.slots["s"].req_pool_idx, live.req_pool_idx)
        self.assertEqual(
            cache.req_to_token_pool.req_to_token[live.req_pool_idx, :2].tolist(),
            [5, 6],
        )


class PathTest(unittest.TestCase):
    def test_unsafe_session_ids_are_refused(self):
        self.assertIsNone(kv_path("/tmp/state", "../escape", 0))
        self.assertIsNone(kv_path("/tmp/state", "a/b", 0))
        self.assertIsNone(kv_path("", "session", 0))
        self.assertEqual(
            kv_path("/tmp/state", "session", 3),
            Path("/tmp/state/kv/rank-3/session.kv"),
        )


class PolicyTest(unittest.TestCase):
    def test_kv_disk_write_is_deferred_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEMT_KV_SYNC", None)
            self.assertFalse(kv_sync())
        with mock.patch.dict(os.environ, {"MEMT_KV_SYNC": "1"}):
            self.assertTrue(kv_sync())


if __name__ == "__main__":
    unittest.main()
