import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gmmr import (
    LayoutDescriptor, MatrixDescriptor, Runtime, StorageConfig, StorageInUse,
)
from gmmr.errors import DataCorruption


def descriptor(shape=(4, 4), page_shape=(2, 2), dtype="float32"):
    rank = len(shape)
    return MatrixDescriptor(
        dtype=dtype,
        shape=tuple(shape),
        page_shape=tuple(page_shape),
        layout=LayoutDescriptor("logical-c-order", tuple(range(rank)), 0),
    )


class InjectedCrash(RuntimeError):
    pass


class CrashOnce:
    """Raise once at a named durability fault point."""

    def __init__(self):
        self.point = None

    def __call__(self, point):
        if self.point == point:
            self.point = None
            raise InjectedCrash(point)


class DurabilityTestCase(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._temporary.name)
        self.store = self.root / "store"

    def tearDown(self):
        self._temporary.cleanup()

    def open_runtime(self, **kwargs):
        kwargs.setdefault("device", "cpu")
        kwargs.setdefault("storage", StorageConfig(directory=self.store, durable=True))
        return Runtime.open(**kwargs)

    def matrix(self, runtime, fill=0.0, shape=(4, 4), page_shape=(2, 2)):
        data = np.full(shape, fill, dtype=np.float32)
        return runtime.create_matrix(descriptor(shape, page_shape), data)


class DefaultModeTests(DurabilityTestCase):
    def test_default_mode_still_temporary(self):
        runtime = Runtime.open(device="cpu")
        directory = runtime.disk_store.directory
        handle = self.matrix(runtime)
        self.assertEqual(runtime.stats().storage_mode, "temporary")
        self.assertIsNone(runtime.recovery_report)
        self.assertEqual(runtime.stats().journal_bytes, 0)
        self.assertEqual(handle.read().sum(), 0.0)
        runtime.close()
        self.assertFalse(directory.exists())

    def test_path_argument_enables_durable_mode(self):
        runtime = Runtime.open(device="cpu", storage=self.store)
        self.assertEqual(runtime.stats().storage_mode, "durable")
        self.assertTrue((self.store / "journal" / "log").is_file())
        runtime.close()

    def test_directory_without_durable_keeps_data_but_no_journal(self):
        runtime = Runtime.open(
            device="cpu",
            storage=StorageConfig(directory=self.store, durable=False),
        )
        handle = self.matrix(runtime, fill=1.0)
        self.assertEqual(runtime.stats().storage_mode, "directory")
        self.assertEqual(handle.read().sum(), 16.0)
        runtime.close()
        self.assertTrue(self.store.exists())
        self.assertFalse((self.store / "journal").exists())


class CommitAndCheckpointTests(DurabilityTestCase):
    def test_checkpoint_then_replay_matches(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=2.0)
        object_id = handle.object_id
        self.assertGreater(runtime.stats().journal_bytes, 0)
        runtime.close()
        self.assertEqual((self.store / "state.json").stat().st_size > 0, True)

        runtime = self.open_runtime()
        self.assertTrue(runtime.recovery_report.checkpoint_loaded)
        self.assertEqual(runtime.recovery_report.replayed_records, 0)
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 2.0, np.float32))

        with handle.begin_transaction() as transaction:
            transaction.overwrite(np.full((4, 4), 5.0, dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.full((4, 4), 5.0, np.float32))
        runtime.close()

    def test_delete_is_durable(self):
        runtime = self.open_runtime()
        handle = self.matrix(runtime)
        object_id = handle.object_id
        runtime.delete_matrix(handle)
        runtime.close()

        runtime = self.open_runtime()
        with self.assertRaises(Exception):
            runtime.open_matrix(object_id)
        runtime.close()


class CrashRecoveryTests(DurabilityTestCase):
    def test_crash_before_journal_keeps_old_root(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        crash.point = "before_journal_write"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.zeros((4, 4), np.float32))
        self.assertGreaterEqual(runtime.recovery_report.orphans_removed, 1)
        runtime.close()

    def test_crash_after_journal_fsync_keeps_new_root(self):
        crash = CrashOnce()
        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        runtime = self.open_runtime()
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.ones((4, 4), np.float32))
        runtime.close()

    def test_partial_trailing_record_is_discarded(self):
        crash = CrashOnce()
        runtime = self.open_runtime()
        handle = self.matrix(runtime, fill=0.0)
        object_id = handle.object_id
        runtime.close()

        runtime = self.open_runtime(
            storage=StorageConfig(directory=self.store, durable=True, fault_hook=crash)
        )
        handle = runtime.open_matrix(object_id)
        crash.point = "after_journal_fsync"
        with self.assertRaises(InjectedCrash):
            transaction = handle.begin_transaction()
            transaction.overwrite(np.ones((4, 4), dtype=np.float32))
            transaction.commit()
        runtime.close()

        journal = self.store / "journal" / "log"
        payload = journal.read_bytes()
        self.assertGreater(len(payload), 8)
        journal.write_bytes(payload[:-8])

        runtime = self.open_runtime()
        self.assertEqual(runtime.recovery_report.discarded_records, 1)
        handle = runtime.open_matrix(object_id)
        np.testing.assert_array_equal(handle.read(), np.zeros((4, 4), np.float32))
        runtime.close()

    def test_missing_referenced_data_fails_closed(self):
        runtime = self.open_runtime()
        self.matrix(runtime)
        runtime.close()

        packs = sorted((self.store / "packs").glob("*.pack"))
        self.assertTrue(packs)
        packs[0].unlink()

        with self.assertRaises(DataCorruption) as caught:
            self.open_runtime()
        self.assertIn("missing data", str(caught.exception))
        self.assertIn("page-version-", str(caught.exception))

    def test_second_runtime_on_same_directory_rejected(self):
        runtime = self.open_runtime()
        try:
            with self.assertRaises(StorageInUse):
                self.open_runtime()
        finally:
            runtime.close()

    def test_durable_commit_survives_process_restart(self):
        script = (
            "import numpy as np\n"
            "from gmmr import LayoutDescriptor, MatrixDescriptor, Runtime\n"
            "import os, sys\n"
            "d = MatrixDescriptor('float32', (4, 4), (2, 2),"
            " LayoutDescriptor('logical-c-order', (0, 1), 0))\n"
            "runtime = Runtime.open(device='cpu', storage=" + repr(str(self.store)) + ")\n"
            "runtime.create_matrix(d, np.full((4, 4), 7.0, dtype=np.float32))\n"
            "sys.stdout.flush()\n"
            "os._exit(0)\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True)

        runtime = self.open_runtime()
        self.assertGreater(runtime.stats().page_version_count, 0)
        handles = [
            runtime.open_matrix(record.object_id)
            for record in runtime.object_store.all()
        ]
        self.assertEqual(len(handles), 1)
        np.testing.assert_array_equal(
            handles[0].read(), np.full((4, 4), 7.0, np.float32)
        )
        runtime.close()


if __name__ == "__main__":
    unittest.main()
