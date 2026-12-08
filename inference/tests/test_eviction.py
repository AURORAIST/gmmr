"""Capacity eviction: cheapest victim first, snapshot write off the create path."""

import tempfile
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from memt_sglang.runtime import snapshots
from memt_sglang.runtime.snapshots import (
    close_stores,
    defer_snapshot,
    load_snapshot,
    snapshot_key,
    wait_snapshot,
)
from memt_sglang.runtime.state import StatePool
from memt_sglang.runtime.worker_sessions import WorkerSessions

IDENTITY = "identity-test"


def make_pool(sessions=3):
    return StatePool(
        {15: (1, 2), 23: (1, 2)},
        max_sessions_per_rank=sessions,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )


class EvictionPolicyTest(unittest.TestCase):
    def test_pure_recency_ignores_published_memory(self):
        sessions = WorkerSessions(make_pool())
        for name in ("old", "new"):
            sessions.create(name)
        sessions.last_accessed["old"] = 1.0
        sessions.last_accessed["new"] = 2.0
        sessions.has_memory["new"] = True

        self.assertEqual(sessions.eviction_victim(), "old")

    def test_cost_prefers_the_session_that_publishes_nothing(self):
        sessions = WorkerSessions(make_pool())
        for name in ("old", "newest", "published"):
            sessions.create(name)
        sessions.last_accessed["old"] = 1.0
        sessions.last_accessed["newest"] = 3.0
        sessions.last_accessed["published"] = 2.0
        sessions.has_memory["old"] = True
        sessions.has_memory["published"] = True

        # Dropping a published session destroys memory that a restore would
        # have to write back, so the unpublished one wins even though it is the
        # most recently used.
        self.assertEqual(
            sessions.eviction_victim(cost=sessions.eviction_cost), "newest"
        )

    def test_equal_cost_falls_back_to_recency(self):
        sessions = WorkerSessions(make_pool())
        for name in ("a", "b"):
            sessions.create(name)
            sessions.has_memory[name] = True
        sessions.last_accessed["a"] = 1.0
        sessions.last_accessed["b"] = 2.0

        self.assertEqual(sessions.eviction_victim(cost=sessions.eviction_cost), "a")

    def test_cost_counts_one_slot_of_published_memory(self):
        sessions = WorkerSessions(make_pool())
        sessions.create("empty")
        sessions.create("published")
        sessions.has_memory["published"] = True

        self.assertEqual(sessions.eviction_cost("empty"), 0.0)
        # Two layers of (1, 2) FP32: one slot, not the whole pool.
        self.assertEqual(sessions.eviction_cost("published"), 2 * 2 * 4)

    def test_busy_and_excluded_sessions_are_never_victims(self):
        sessions = WorkerSessions(make_pool())
        sessions.create("idle")
        sessions.create("busy")
        # An open transaction makes a session busy, exactly like an active
        # request does.
        sessions.transactions["busy"] = object()

        self.assertEqual(sessions.eviction_victim(), "idle")
        self.assertIsNone(sessions.eviction_victim(exclude=("idle",)))


class QueryRetirementTest(unittest.TestCase):
    """A KV query retires from the native request lifecycle, not a message."""

    def sessions(self, probe):
        sessions = WorkerSessions(make_pool())
        sessions.create("s")
        if probe is not None:
            sessions.attach_native_idle(probe)
        return sessions

    def test_unstarted_query_blocks_even_when_native_is_idle(self):
        sessions = self.sessions(lambda session: True)
        sessions.prepare("memt|s|query|n1")
        self.assertTrue(sessions.has_active_request("s"))

    def test_started_and_inflight_query_blocks(self):
        sessions = self.sessions(lambda session: False)
        rid = "memt|s|query|n1"
        sessions.prepare(rid)
        sessions.started(rid)
        self.assertTrue(sessions.has_active_request("s"))

    def test_started_and_retired_query_is_evictable(self):
        sessions = self.sessions(lambda session: True)
        rid = "memt|s|query|n1"
        sessions.prepare(rid)
        sessions.started(rid)
        self.assertFalse(sessions.has_active_request("s"))
        self.assertEqual(sessions.eviction_victim(), "s")

    def test_memory_only_query_needs_the_explicit_mark(self):
        sessions = self.sessions(lambda session: None)
        rid = "memt|s|query|n1"
        sessions.prepare(rid)
        sessions.started(rid)
        self.assertTrue(sessions.has_active_request("s"))
        sessions.complete(rid)
        self.assertFalse(sessions.has_active_request("s"))

    def test_commit_always_owns_its_session(self):
        sessions = self.sessions(lambda session: True)
        sessions.begin("s", "t1")
        rid = "memt|s|commit:4|n1"
        sessions.prepare(rid, "t1")
        sessions.started(rid)
        self.assertTrue(sessions.has_active_request("s"))

    def test_lazy_prepare_refreshes_recency(self):
        sessions = self.sessions(lambda session: True)
        sessions.last_accessed["s"] = 0.0
        sessions.prepare_query("memt|s|query|n1")
        self.assertGreater(sessions.last_accessed["s"], 0.0)


class NativeIdleProbeTest(unittest.TestCase):
    def test_missing_controller_or_session_is_unknown(self):
        from types import SimpleNamespace

        from memt_sglang.runtime.kv import native_idle

        self.assertIsNone(native_idle(SimpleNamespace(), "s"))
        controller = SimpleNamespace(sessions={})
        self.assertIsNone(
            native_idle(SimpleNamespace(session_controller=controller), "s")
        )

    def test_inflight_flag_is_reflected(self):
        from types import SimpleNamespace

        from memt_sglang.runtime.kv import native_idle

        controller = SimpleNamespace(
            sessions={"s": SimpleNamespace(_inflight=True)}
        )
        scheduler = SimpleNamespace(session_controller=controller)
        self.assertFalse(native_idle(scheduler, "s"))
        controller.sessions["s"]._inflight = False
        self.assertTrue(native_idle(scheduler, "s"))


class DeferredSnapshotTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)

    def tearDown(self):
        if find_spec("gmmr_store") is not None:
            close_stores()
        self._temporary.cleanup()

    @staticmethod
    def key(name):
        """Auto-evicted snapshots are keyed by their file on the file backend."""
        return snapshot_key(name)

    def fill(self, pool, session, value):
        slot = pool.sessions[session]
        for data in pool.storage.values():
            data[slot].fill_(value)

    def test_slot_can_be_reused_before_the_write_finishes(self):
        pool = make_pool()
        pool.ensure("evicted")
        self.fill(pool, "evicted", 2.0)

        # Occupy the writer so the deferred write cannot start until the slot
        # has been zeroed and handed to another session.
        gate = threading.Event()
        snapshots._WRITER.submit("blocker", lambda: gate.wait(10))
        event = defer_snapshot(
            pool,
            pool.sessions["evicted"],
            self.key("evicted"),
            directory=self.directory,
            identity=IDENTITY,
            keep=0,
        )
        pool.release("evicted")
        pool.ensure("replacement")
        self.fill(pool, "replacement", 7.0)
        gate.set()
        wait_snapshot(self.key("evicted"))

        self.assertTrue(event.is_set())
        result = load_snapshot(
            pool,
            pool.sessions["replacement"],
            self.key("evicted"),
            directory=self.directory,
            identity=IDENTITY,
        )
        self.assertTrue(result["has_memory"])
        # The restored memory is the evicted session's, not the zeroed slot and
        # not the replacement session's.
        for data in pool.storage.values():
            restored = data[pool.sessions["replacement"]]
            self.assertTrue(torch.equal(restored, torch.full_like(restored, 2.0)))

    def test_unpublished_memory_is_recorded_as_such(self):
        pool = make_pool()
        pool.ensure("evicted")

        defer_snapshot(
            pool,
            pool.sessions["evicted"],
            self.key("evicted"),
            directory=self.directory,
            identity=IDENTITY,
            has_memory=False,
            keep=0,
        )
        wait_snapshot(self.key("evicted"))

        result = load_snapshot(
            pool,
            pool.sessions["evicted"],
            self.key("evicted"),
            directory=self.directory,
            identity=IDENTITY,
        )
        self.assertFalse(result["has_memory"])


if __name__ == "__main__":
    unittest.main()
