"""Snapshot reclamation: only auto-evicted copies are retired, oldest first."""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from memt_sglang.runtime.config import snapshot_retention
from memt_sglang.runtime.snapshots import (
    close_stores,
    list_snapshots,
    load_snapshot,
    prune_snapshots,
    record_evicted,
    save_snapshot,
)

IDENTITY = "identity-test"


class Pool:
    """Minimal stand-in for the MemT state pool: layer -> [slots, *shape]."""

    def __init__(self, layers, slots=2):
        self.storage = {
            layer: torch.zeros((slots, *shape), dtype=torch.float32)
            for layer, shape in layers.items()
        }


class SnapshotPruneTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self.pool = Pool({15: (1, 2), 23: (1, 2)})

    def tearDown(self):
        if find_spec("gmmr_store") is not None:
            close_stores()
        self._temporary.cleanup()

    @staticmethod
    def key(name):
        """Snapshot names carry the file-backend suffix."""
        return f"{name}.safetensors"

    def save(self, name, *, slot=0, backend="file", overwrite=True):
        self.pool.storage[15][slot].fill_(float(slot + 1))
        return save_snapshot(
            self.pool,
            slot,
            name,
            directory=self.directory,
            identity=IDENTITY,
            backend=backend,
            overwrite=overwrite,
            has_memory=True,
        )

    def evict(self, name, *, slot=0, backend="file"):
        """Save and record in one step, as a capacity eviction does."""
        self.save(self.key(name), slot=slot, backend=backend)
        record_evicted(self.directory, 0, self.key(name))

    def prune(self, keep, *, protect=(), backend="file"):
        return prune_snapshots(
            self.pool,
            self.directory,
            identity=IDENTITY,
            backend=backend,
            keep=keep,
            protect=protect,
        )

    def ledger(self):
        return json.loads(
            (self.directory / ".memt-evicted-rank-0.json").read_text(encoding="utf-8")
        )["order"]

    def test_oldest_evicted_snapshots_are_reclaimed_first(self):
        for name in "abcde":
            self.evict(name)

        removed = self.prune(2)

        self.assertEqual(removed, [self.key(name) for name in "abc"])
        # list_snapshots reports bare ids, which is what the service matches
        # against a session name.
        self.assertEqual(sorted(list_snapshots(self.pool, self.directory)), ["d", "e"])
        self.assertEqual(self.ledger(), [self.key("d"), self.key("e")])

    def test_explicit_export_is_never_reclaimed(self):
        # A snapshot written without going through the ledger belongs to the
        # client; capacity evictions must not delete it.
        self.save(self.key("exported"))
        for name in "abc":
            self.evict(name)

        self.assertEqual(self.prune(1), [self.key("a"), self.key("b")])

        self.assertEqual(
            sorted(list_snapshots(self.pool, self.directory)),
            ["c", "exported"],
        )

    def test_protected_snapshot_survives_one_pass(self):
        for name in "abc":
            self.evict(name)

        # keep=1 with the oldest protected: the two unprotected copies go and
        # the protected one alone satisfies the quota.
        self.assertEqual(
            self.prune(1, protect=(self.key("a"),)),
            [self.key("b"), self.key("c")],
        )

        self.assertEqual(list_snapshots(self.pool, self.directory), ["a"])
        self.assertEqual(self.ledger(), [self.key("a")])

    def test_protection_can_exceed_the_retention_count(self):
        for name in "ab":
            self.evict(name)

        # Nothing may be deleted, so the pass leaves more than ``keep`` behind.
        self.assertEqual(
            self.prune(1, protect=(self.key("a"), self.key("b"))), []
        )
        self.assertEqual(sorted(list_snapshots(self.pool, self.directory)), ["a", "b"])

    def test_zero_retention_disables_reclamation(self):
        for name in "ab":
            self.evict(name)

        self.assertEqual(self.prune(0), [])
        self.assertEqual(len(list_snapshots(self.pool, self.directory)), 2)

    def test_ledger_forgets_ids_already_gone(self):
        self.evict("a")
        record_evicted(self.directory, 0, self.key("vanished"))

        self.assertEqual(self.prune(10), [])
        self.assertEqual(self.ledger(), [self.key("a")])

    def test_recording_twice_keeps_one_ordered_entry(self):
        self.evict("a")
        record_evicted(self.directory, 0, self.key("a"))

        self.assertEqual(self.ledger(), [self.key("a")])

    def test_reclaimed_snapshot_is_neither_listed_nor_loadable(self):
        for name in "ab":
            self.evict(name)

        self.assertEqual(self.prune(1), [self.key("a")])

        self.assertEqual(list_snapshots(self.pool, self.directory), ["b"])
        # The service lists before importing, so a reclaimed id is simply never
        # offered for restore; a direct read must fail rather than silently
        # return zeroed memory.
        with self.assertRaises(OSError):
            load_snapshot(
                self.pool,
                1,
                self.key("a"),
                directory=self.directory,
                identity=IDENTITY,
            )

    @unittest.skipUnless(find_spec("gmmr_store") is not None, "requires gmmr_store")
    def test_gmmr_backend_reclaims_through_the_store(self):
        for name in "abc":
            self.evict(name, backend="gmmr")

        removed = self.prune(1, backend="gmmr")

        self.assertEqual(removed, [self.key("a"), self.key("b")])
        self.assertEqual(
            list_snapshots(
                self.pool,
                self.directory,
                identity=IDENTITY,
                backend="gmmr",
            ),
            [self.key("c")],
        )
        # The reclaimed keys are gone from the store, not just from the ledger.
        with self.assertRaises(OSError):
            load_snapshot(
                self.pool,
                1,
                self.key("a"),
                directory=self.directory,
                identity=IDENTITY,
                backend="gmmr",
            )


class RetentionTest(unittest.TestCase):
    """The default retention follows capacity, not how long the process ran."""

    def setUp(self):
        self.previous = os.environ.pop("MEMT_SNAPSHOT_RETENTION", None)

    def tearDown(self):
        os.environ.pop("MEMT_SNAPSHOT_RETENTION", None)
        if self.previous is not None:
            os.environ["MEMT_SNAPSHOT_RETENTION"] = self.previous

    def test_unset_retention_is_a_multiple_of_session_capacity(self):
        self.assertEqual(snapshot_retention(2), 8)
        self.assertEqual(snapshot_retention(16), 64)
        # A caller without the capacity still gets the single-session floor.
        self.assertEqual(snapshot_retention(), 4)

    def test_explicit_retention_still_wins(self):
        os.environ["MEMT_SNAPSHOT_RETENTION"] = "3"
        self.assertEqual(snapshot_retention(16), 3)

    def test_invalid_retention_is_rejected(self):
        for value in ("-1", "many"):
            os.environ["MEMT_SNAPSHOT_RETENTION"] = value
            with self.assertRaises(ValueError):
                snapshot_retention(4)


if __name__ == "__main__":
    unittest.main()
