from __future__ import annotations

from threading import RLock
from uuid import uuid4


class Snapshot:
    """A handle pinning one immutable Manifest for its lifetime."""

    def __init__(
        self,
        runtime_id: str,
        object_id: str,
        manifest_id: str,
        generation: int,
        release_callback,
    ):
        self.snapshot_id = f"snapshot-{uuid4().hex}"
        self.runtime_id = runtime_id
        self.object_id = object_id
        self.manifest_id = manifest_id
        self.generation = generation
        self._release_callback = release_callback
        self.closed = False

    def close(self) -> None:
        if not self.closed:
            self._release_callback(self.snapshot_id, self.manifest_id)
            self.closed = True

    def __enter__(self):
        if self.closed:
            raise RuntimeError("cannot enter a closed Snapshot")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"Snapshot(id={self.snapshot_id!r}, object_id={self.object_id!r}, "
            f"manifest_id={self.manifest_id!r}, generation={self.generation}, "
            f"closed={self.closed})"
        )


class SnapshotManager:
    def __init__(self, runtime_id: str):
        self.runtime_id = runtime_id
        self._active = {}
        self._manifest_refcounts = {}
        self._lock = RLock()

    def open(self, object_id: str, manifest_id: str, generation: int) -> Snapshot:
        with self._lock:
            snapshot = Snapshot(
                runtime_id=self.runtime_id,
                object_id=object_id,
                manifest_id=manifest_id,
                generation=generation,
                release_callback=self._release,
            )
            self._active[snapshot.snapshot_id] = manifest_id
            self._manifest_refcounts[manifest_id] = (
                self._manifest_refcounts.get(manifest_id, 0) + 1
            )
            return snapshot

    def _release(self, snapshot_id: str, manifest_id: str) -> None:
        with self._lock:
            active_manifest = self._active.get(snapshot_id)
            if active_manifest is None:
                return
            if active_manifest != manifest_id:
                raise RuntimeError("Snapshot reference bookkeeping mismatch")
            del self._active[snapshot_id]
            remaining = self._manifest_refcounts[manifest_id] - 1
            if remaining == 0:
                del self._manifest_refcounts[manifest_id]
            else:
                self._manifest_refcounts[manifest_id] = remaining

    def is_active(self, snapshot: Snapshot) -> bool:
        with self._lock:
            return (
                not snapshot.closed
                and snapshot.runtime_id == self.runtime_id
                and self._active.get(snapshot.snapshot_id) == snapshot.manifest_id
            )

    def refcount(self, manifest_id: str) -> int:
        with self._lock:
            return self._manifest_refcounts.get(manifest_id, 0)

    def active_manifest_ids(self):
        with self._lock:
            return frozenset(self._manifest_refcounts)

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)
