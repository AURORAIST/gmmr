"""Delta-append proofs, durable prefixes and the online KV cost policy."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memt_sglang.protocol import PrefixDigest, digest_tokens
from memt_sglang.runtime import continuation, metrics
from memt_sglang.runtime import policy as kv_policy
from memt_sglang.runtime.config import kv_policy as policy_name
from memt_sglang.runtime.config import lazy_prepare
from memt_sglang.runtime.placement import Cost, Placement, choose


class PlacementTest(unittest.TestCase):
    def test_exact_restore_wins(self):
        placement, _ = choose(
            0.5,
            Cost(capture_ms_per_token=1, restore_ms_per_token=10,
                 recompute_ms_per_token=100),
            exact_restore_available=True,
        )
        self.assertEqual(placement, Placement.EXACT_RESTORE)

    def test_offload_wins_when_recompute_is_expensive(self):
        placement, _ = choose(
            0.9,
            Cost(capture_ms_per_token=1, restore_ms_per_token=10,
                 recompute_ms_per_token=100),
            veto=2.0,
        )
        self.assertEqual(placement, Placement.OFFLOAD)

    def test_recompute_wins_when_restore_is_pathological(self):
        placement, _ = choose(
            0.9,
            Cost(capture_ms_per_token=1, restore_ms_per_token=1000,
                 recompute_ms_per_token=100),
            veto=2.0,
        )
        self.assertEqual(placement, Placement.RECOMPUTE)

    def test_low_reuse_recompute(self):
        placement, _ = choose(
            0.0,
            Cost(capture_ms_per_token=1, restore_ms_per_token=1,
                 recompute_ms_per_token=1000),
            veto=2.0,
        )
        self.assertEqual(placement, Placement.RECOMPUTE)


class DigestTest(unittest.TestCase):
    def test_incremental_matches_one_shot(self):
        prefix = [5, 9, 13, 17]
        incremental = PrefixDigest()
        incremental.update(prefix[:2])
        incremental.update(prefix[2:])
        self.assertEqual(incremental.hexdigest(), digest_tokens(prefix))
        self.assertEqual(incremental.hexdigest(), PrefixDigest(prefix).hexdigest())

    def test_empty_and_extension_differ(self):
        self.assertEqual(PrefixDigest().hexdigest(), digest_tokens([]))
        self.assertNotEqual(digest_tokens([1, 2]), digest_tokens([1, 2, 3]))

    def test_hexdigest_does_not_consume_the_running_state(self):
        digest = PrefixDigest([1, 2])
        self.assertEqual(digest.hexdigest(), digest.hexdigest())


class ContinuationFileTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)

    def tearDown(self):
        self._temporary.cleanup()

    def test_round_trip(self):
        tokens = [11, 22, 33, 44]
        self.assertTrue(continuation.save(self.directory, "session", tokens))
        self.assertEqual(continuation.load(self.directory, "session"), tokens)

    def test_tampered_prefix_is_rejected(self):
        continuation.save(self.directory, "session", [1, 2, 3])
        path = self.directory / "continuation" / "session.json"
        path.write_text(path.read_text().replace('"tokens":[1,2,3]', '"tokens":[1,2,4]'))
        self.assertIsNone(continuation.load(self.directory, "session"))

    def test_unsafe_ids_are_refused(self):
        self.assertFalse(continuation.save(self.directory, "../escape", [1]))
        self.assertIsNone(continuation.load(self.directory, "../escape"))

    def test_remove(self):
        continuation.save(self.directory, "session", [1])
        continuation.remove(self.directory, "session")
        self.assertIsNone(continuation.load(self.directory, "session"))


class PolicyTest(unittest.TestCase):
    def setUp(self):
        metrics.snapshot(reset=True)

    def tearDown(self):
        metrics.snapshot(reset=True)

    def measure(self, *, prefill, restore, capture):
        # One sample each; observe() stores totals and token counts separately.
        metrics.observe("forward.prefill_ms", prefill)
        metrics.observe("forward.prefill_tokens", 1000.0)
        if restore is not None:
            metrics.observe("restore.kv_ms", restore)
            metrics.observe("restore.kv_tokens", 1000.0)
        metrics.observe("kv.capture_ms", capture)
        metrics.observe("kv.capture_tokens", 1000.0)

    def test_fixed_policy_always_captures(self):
        with mock.patch.dict(os.environ, {"MEMT_KV_POLICY": "fixed"}):
            self.assertEqual(policy_name(), "fixed")
            self.assertTrue(kv_policy.decide(4096, has_memory=False, idle_ms=0)[0])

    def test_published_memory_makes_kv_redundant(self):
        self.measure(prefill=100.0, restore=10.0, capture=1.0)
        with mock.patch.dict(os.environ, {"MEMT_KV_POLICY": "cost"}):
            capture, reason = kv_policy.decide(4096, has_memory=True, idle_ms=0)
        self.assertFalse(capture)
        self.assertEqual(reason, "memory_snapshot")

    def test_captures_when_restore_is_cheaper_than_recompute(self):
        # 0.1 ms/token prefill vs 0.02 restore and 0.001 capture: a clear win.
        self.measure(prefill=100.0, restore=20.0, capture=1.0)
        with mock.patch.dict(
            os.environ,
            {"MEMT_KV_POLICY": "cost", "MEMT_KV_REUSE_HORIZON_MS": "1000"},
        ):
            self.assertTrue(kv_policy.decide(4096, has_memory=False, idle_ms=0)[0])

    def test_skips_when_restore_costs_more_than_recompute(self):
        self.measure(prefill=20.0, restore=100.0, capture=1.0)
        with mock.patch.dict(os.environ, {"MEMT_KV_POLICY": "cost"}):
            capture, reason = kv_policy.decide(4096, has_memory=False, idle_ms=0)
        self.assertFalse(capture)
        self.assertEqual(reason, "cost_negative")

    def test_veto_keeps_kv_when_restore_is_comparable_to_recompute(self):
        # Restore 1.5x a recompute is still accepted: replay queues behind other
        # sessions, which the per-token cost cannot see.
        self.measure(prefill=20.0, restore=30.0, capture=1.0)
        with mock.patch.dict(
            os.environ,
            {"MEMT_KV_POLICY": "cost", "MEMT_KV_RESTORE_VETO": "2"},
        ):
            self.assertTrue(kv_policy.decide(4096, has_memory=False, idle_ms=0)[0])

    def test_skips_when_reuse_is_unlikely(self):
        self.measure(prefill=100.0, restore=20.0, capture=1.0)
        with mock.patch.dict(
            os.environ,
            {"MEMT_KV_POLICY": "cost", "MEMT_KV_REUSE_HORIZON_MS": "100"},
        ):
            capture, reason = kv_policy.decide(
                4096, has_memory=False, idle_ms=10000.0
            )
        self.assertFalse(capture)
        self.assertEqual(reason, "cost_negative")

    def test_cold_registry_keeps_the_previous_behaviour(self):
        with mock.patch.dict(os.environ, {"MEMT_KV_POLICY": "cost"}):
            capture, reason = kv_policy.decide(4096, has_memory=False, idle_ms=0)
        self.assertTrue(capture)
        self.assertEqual(reason, "cold_start")


class LazyPrepareFlagTest(unittest.TestCase):
    def test_defaults_on(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEMT_LAZY_PREPARE", None)
            self.assertTrue(lazy_prepare())

    def test_off_values_disable_the_lazy_path(self):
        for value in ("0", "false", "no", "off", " FALSE "):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {"MEMT_LAZY_PREPARE": value}):
                    self.assertFalse(lazy_prepare())

    def test_on_values_keep_the_lazy_path(self):
        for value in ("1", "true", "yes", "on"):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {"MEMT_LAZY_PREPARE": value}):
                    self.assertTrue(lazy_prepare())


if __name__ == "__main__":
    unittest.main()
