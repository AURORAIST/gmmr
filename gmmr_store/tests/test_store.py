import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gmmr_store import (
    INDEX_FORMAT,
    SnapshotConflict,
    SnapshotCorrupt,
    SnapshotNotFound,
    TensorSnapshotStore,
)

SPEC = {"layer.0": (np.float32, (4, 3)), "layer.1": (np.float32, (2, 2))}


def payload(seed=0):
    return {
        "layer.0": np.arange(12, dtype=np.float32).reshape(4, 3) + np.float32(seed),
        "layer.1": np.full((2, 2), seed, dtype=np.float32),
    }


class StoreTestCase(unittest.TestCase):
    tags = {"owner": "unit-test"}

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        self._stores = []

    def tearDown(self):
        for store in self._stores:
            store.close()
        self._temporary.cleanup()

    def open_store(self, *, spec=SPEC, metadata=None, **kwargs):
        store = TensorSnapshotStore(
            self.directory, spec=spec, metadata=self.tags if metadata is None else metadata, **kwargs
        )
        self._stores.append(store)
        return store

    def index(self):
        path = self.directory / "index.json"
        if not path.exists():
            return {"entries": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_index(self, payload):
        (self.directory / "index.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def object_count(self, store):
        return store._runtime.stats().object_count


class GenericStoreTest(StoreTestCase):
    def test_round_trip_with_spec(self):
        store = self.open_store()
        description = store.put("run-1", payload(3), metadata={"epoch": "3"})

        self.assertEqual(description["key"], "run-1")
        self.assertEqual(description["tensors"], ["layer.0", "layer.1"])
        self.assertEqual(description["metadata"], {"epoch": "3"})
        self.assertEqual(store.keys(), ["run-1"])
        self.assertTrue(store.contains("run-1"))

        snapshot = store.get("run-1")
        self.assertEqual(snapshot.key, "run-1")
        self.assertEqual(snapshot.metadata, {"epoch": "3"})
        for name, expected in payload(3).items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected)
            self.assertEqual(snapshot.tensors[name].dtype, np.float32)

    def test_round_trip_without_spec_keeps_dtypes(self):
        store = self.open_store(spec=None)
        tensors = {
            "weights": np.linspace(0, 1, 6, dtype=np.float64).reshape(3, 2),
            "indices": np.arange(4, dtype=np.int32),
            "mask": np.array([True, False, True]),
        }
        store.put("no-spec", tensors)

        snapshot = store.get("no-spec")
        self.assertEqual(snapshot.metadata, {})
        for name, expected in tensors.items():
            self.assertEqual(snapshot.tensors[name].dtype, expected.dtype)
            np.testing.assert_array_equal(snapshot.tensors[name], expected)

    def test_empty_snapshot_stores_no_group(self):
        store = self.open_store()
        store.put("empty", {}, metadata={"note": "no memory"})

        snapshot = store.get("empty")
        self.assertEqual(snapshot.tensors, {})
        self.assertEqual(snapshot.metadata, {"note": "no memory"})
        self.assertIsNone(self.index()["entries"]["empty"]["group_id"])
        self.assertEqual(self.object_count(store), 0)

    def test_survives_runtime_restart(self):
        store = self.open_store()
        store.put("durable", payload(7), metadata={"epoch": "7"})
        store.close()

        reopened = self.open_store()
        snapshot = reopened.get("durable")
        self.assertEqual(snapshot.metadata, {"epoch": "7"})
        for name, expected in payload(7).items():
            np.testing.assert_array_equal(snapshot.tensors[name], expected)

    def test_delete_drops_entry_and_reclaims_group(self):
        store = self.open_store()
        store.put("gone", payload())
        store.delete("gone")

        self.assertEqual(store.keys(), [])
        self.assertEqual(self.index()["entries"], {})
        self.assertEqual(self.object_count(store), 0)
        with self.assertRaises(SnapshotNotFound):
            store.get("gone")

    def test_unknown_key_is_reported(self):
        store = self.open_store()
        for call in (store.get, store.describe, store.delete):
            with self.assertRaises(SnapshotNotFound):
                call("missing")

    def test_page_shape_accepts_uniform_and_per_tensor_forms(self):
        uniform = self.open_store(page_shape=(2, 2))
        uniform.put("paged", payload(1))
        np.testing.assert_array_equal(uniform.get("paged").tensors["layer.0"], payload(1)["layer.0"])
        uniform.close()
        self._stores.remove(uniform)

        per_tensor = self.open_store(page_shape={"layer.0": (4, 3)})
        per_tensor.put("paged-2", payload(2))
        np.testing.assert_array_equal(
            per_tensor.get("paged-2").tensors["layer.1"], payload(2)["layer.1"]
        )


class OverwriteTest(StoreTestCase):
    def test_existing_key_requires_overwrite(self):
        store = self.open_store()
        store.put("same", payload(1), metadata={"epoch": "1"})
        with self.assertRaises(SnapshotConflict):
            store.put("same", payload(2))

        np.testing.assert_array_equal(store.get("same").tensors["layer.1"], payload(1)["layer.1"])
        self.assertEqual(store.get("same").metadata, {"epoch": "1"})

    def test_overwrite_replaces_group_and_reclaims_the_old_one(self):
        store = self.open_store()
        store.put("swap", payload(1))
        old_group = store.describe("swap")["group_id"]

        store.put("swap", payload(9), metadata={"epoch": "9"}, overwrite=True)
        new_group = store.describe("swap")["group_id"]

        self.assertNotEqual(old_group, new_group)
        np.testing.assert_array_equal(store.get("swap").tensors["layer.0"], payload(9)["layer.0"])
        self.assertEqual(store.get("swap").metadata, {"epoch": "9"})
        # Only the two live matrices of the new group remain.
        self.assertEqual(self.object_count(store), 2)


class ValidationTest(StoreTestCase):
    def check_rejected(self, store, tensors, **kwargs):
        with self.assertRaises(ValueError):
            store.put("bad", tensors, **kwargs)
        self.assertEqual(store.keys(), [])
        self.assertEqual(self.index()["entries"], {})
        self.assertEqual(self.object_count(store), 0)

    def test_rejects_incomplete_and_extra_tensors(self):
        store = self.open_store()
        self.check_rejected(store, {"layer.0": np.zeros((4, 3), np.float32)})
        extra = payload()
        extra["layer.9"] = np.zeros((1,), np.float32)
        self.check_rejected(store, extra)

    def test_rejects_wrong_dtype_and_shape(self):
        store = self.open_store()
        wrong_dtype = payload()
        wrong_dtype["layer.0"] = wrong_dtype["layer.0"].astype(np.float64)
        self.check_rejected(store, wrong_dtype)

        wrong_shape = payload()
        wrong_shape["layer.1"] = np.zeros((2, 3), np.float32)
        self.check_rejected(store, wrong_shape)

    def test_rejects_non_finite_values(self):
        store = self.open_store()
        nan = payload()
        nan["layer.0"][0, 0] = np.nan
        self.check_rejected(store, nan)

        infinite = payload()
        infinite["layer.1"][0, 0] = np.inf
        self.check_rejected(store, infinite)

    def test_rejects_non_numeric_tensors_without_spec(self):
        store = self.open_store(spec=None)
        self.check_rejected(store, {"labels": np.array(["a", "b"])})

    def test_rejects_scalar_and_unnamed_tensors(self):
        store = self.open_store(spec=None)
        self.check_rejected(store, {"scalar": np.float32(1.0)})
        self.check_rejected(store, {"": np.zeros((2,), np.float32)})

    def test_rejects_bad_keys(self):
        store = self.open_store()
        for key in ["", ".hidden", "with space", "a" * 121, 7, None]:
            with self.assertRaises(ValueError, msg=key):
                store.put(key, payload())

    def test_rejects_invalid_metadata(self):
        store = self.open_store()
        with self.assertRaises(TypeError):
            store.put("meta", payload(), metadata=["not", "a", "mapping"])
        with self.assertRaises(ValueError):
            store.put("meta", payload(), metadata={"epoch": 3})

    def test_rejects_page_shape_rank_mismatch(self):
        store = self.open_store(spec=None, page_shape=(2, 2))
        with self.assertRaises(ValueError):
            store.put("rank", {"tensor": np.zeros((2, 2, 2), np.float32)})

    def test_spec_and_page_shape_are_validated_at_construction(self):
        with self.assertRaises(ValueError):
            TensorSnapshotStore(self.directory / "spec-empty", spec={})
        with self.assertRaises(ValueError):
            TensorSnapshotStore(
                self.directory / "spec-dtype", spec={"x": ("not-a-dtype", (2,))}
            )
        with self.assertRaises(TypeError):
            TensorSnapshotStore(self.directory / "spec-type", spec=["x"])


class OwnershipAndCorruptionTest(StoreTestCase):
    def test_ownership_metadata_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.put("one", payload())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata={"owner": "other"})

    def test_spec_mismatch_fails_closed_on_open(self):
        store = self.open_store()
        store.put("one", payload())
        store.close()

        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(
                self.directory,
                spec={"layer.0": (np.float32, (4, 3))},
                metadata=self.tags,
            )

    def test_dangling_group_reference_fails_closed(self):
        store = self.open_store()
        store.put("dangling", payload())
        store.close()

        payload_index = self.index()
        payload_index["entries"]["dangling"]["group_id"] = "group-missing"
        self.write_index(payload_index)

        reopened = self.open_store()
        with self.assertRaises(SnapshotCorrupt):
            reopened.get("dangling")

    def test_missing_tensor_behind_index_fails_closed(self):
        store = self.open_store()
        store.put("shrunk", payload())
        store.close()

        payload_index = self.index()
        payload_index["entries"]["shrunk"]["tensors"].pop("layer.1")
        self.write_index(payload_index)

        reopened = self.open_store()
        with self.assertRaises(SnapshotCorrupt):
            reopened.get("shrunk")

    def test_malformed_index_fails_closed(self):
        (self.directory / "index.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata=self.tags)

        (self.directory / "index.json").write_text(
            json.dumps({"format": INDEX_FORMAT, "metadata": self.tags, "entries": []}),
            encoding="utf-8",
        )
        with self.assertRaises(SnapshotCorrupt):
            TensorSnapshotStore(self.directory, spec=SPEC, metadata=self.tags)

    def test_closed_store_rejects_operations(self):
        store = self.open_store()
        store.close()
        for call in (store.keys, lambda: store.get("x"), lambda: store.put("x", payload())):
            with self.assertRaises(Exception):
                call()


if __name__ == "__main__":
    unittest.main()
