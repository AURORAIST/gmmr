"""Snapshot-bound, lazy PageVersion footprints for VABP."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Iterator

import numpy as np

from ..errors import DataCorruption
from ..core.metadata import PageKey
from .task import BatchSpec


@dataclass(frozen=True)
class PageVersionFootprint:
    """The immutable identity and transfer size of one logical Page version."""

    runtime_id: str
    page_version_id: str
    object_id: str
    coordinate: tuple[int, ...]
    content_generation: int
    dtype: str
    shape: tuple[int, ...]
    nbytes: int

    @property
    def key(self) -> tuple[str, str]:
        return self.runtime_id, self.page_version_id


@dataclass(frozen=True)
class ObjectReadFootprint:
    """A lazy view over the existing immutable PageMap of one Snapshot."""

    runtime: object
    handle: object
    snapshot: object
    descriptor: object
    segment_id: str
    page_entries: tuple

    @property
    def object_id(self) -> str:
        return self.handle.object_id

    def iter_pages(self) -> Iterator[PageVersionFootprint]:
        """Resolve PageVersion metadata on demand; do not copy the PageMap."""
        dtype = np.dtype(self.descriptor.dtype)
        for key, page_version_id in self.page_entries:
            if (
                not isinstance(key, PageKey)
                or key.object_id != self.object_id
                or key.segment_id != self.segment_id
            ):
                raise DataCorruption("PageMap contains a key outside its bound object/segment")
            page_version = self.runtime.page_version_store.get(page_version_id)
            if page_version.page_key != key:
                raise DataCorruption(
                    f"PageMap key does not match PageVersion {page_version_id}"
                )
            if page_version.dtype != self.descriptor.dtype:
                raise DataCorruption(
                    f"PageVersion dtype {page_version.dtype} != descriptor dtype "
                    f"{self.descriptor.dtype}"
                )
            expected_region = self.descriptor.page_valid_region(key.coordinate)
            if page_version.valid_region != expected_region:
                raise DataCorruption(
                    f"PageVersion valid region mismatch for {page_version_id}"
                )
            shape = tuple(page_version.valid_region.shape)
            yield PageVersionFootprint(
                runtime_id=self.runtime.runtime_id,
                page_version_id=page_version.page_version_id,
                object_id=self.object_id,
                coordinate=tuple(key.coordinate),
                content_generation=page_version.content_generation,
                dtype=page_version.dtype,
                shape=shape,
                nbytes=int(prod(shape) * dtype.itemsize),
            )


@dataclass(frozen=True)
class TaskFootprint:
    """Read footprint for a task, bound to batch-admission Snapshots."""

    task_id: str
    read_mode: str
    object_reads: tuple[ObjectReadFootprint, ...] = ()
    deferred_object_ids: tuple[str, ...] = ()

    @property
    def deferred(self) -> bool:
        return self.read_mode == "after_dependencies"

    def iter_pages(self) -> Iterator[PageVersionFootprint]:
        if self.deferred:
            raise RuntimeError(
                f"task {self.task_id!r} reads after dependencies; its PageVersions "
                "must be bound after predecessor commits"
            )
        seen = set()
        for object_read in self.object_reads:
            for page in object_read.iter_pages():
                if page.key not in seen:
                    seen.add(page.key)
                    yield page


class BatchBindings:
    """Own one admission Snapshot per distinct source object in a BatchSpec.

    Snapshots remain pinned until close(), so PageVersion IDs in the generated
    footprints cannot be reclaimed while a caller is planning. This object does
    not execute tasks and does not acquire Device/Page leases.
    """

    def __init__(self, runtime, batch: BatchSpec):
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        self.runtime = runtime
        self.batch = batch
        self._snapshots: dict[str, object] = {}
        self._task_snapshots: dict[tuple[str, str], object] = {}
        self._footprints: dict[str, TaskFootprint] = {}
        self._closed = False
        try:
            with runtime._metadata_lock:
                runtime._ensure_open()
                for task in batch.tasks:
                    for handle in task.sources:
                        self._validate_handle(handle)
                    if task.destination is not None:
                        self._validate_handle(task.destination)
                    if task.read_mode != "batch_snapshot":
                        continue
                    for handle in task.sources:
                        object_id = handle.object_id
                        snapshot = self._snapshots.get(object_id)
                        if snapshot is None:
                            snapshot = handle.snapshot()
                            self._snapshots[object_id] = snapshot
                        self._task_snapshots[(task.task_id, object_id)] = snapshot

                object_cache: dict[tuple[str, str], ObjectReadFootprint] = {}
                for task in batch.tasks:
                    if task.read_mode == "after_dependencies":
                        self._footprints[task.task_id] = TaskFootprint(
                            task_id=task.task_id,
                            read_mode=task.read_mode,
                            deferred_object_ids=tuple(dict.fromkeys(
                                handle.object_id for handle in task.sources
                            )),
                        )
                        continue

                    reads = []
                    seen_objects = set()
                    for handle in task.sources:
                        object_id = handle.object_id
                        if object_id in seen_objects:
                            continue
                        seen_objects.add(object_id)
                        snapshot = self._task_snapshots[(task.task_id, object_id)]
                        cache_key = (object_id, snapshot.manifest_id)
                        read = object_cache.get(cache_key)
                        if read is None:
                            manifest = runtime.manifest_store.get_manifest(snapshot.manifest_id)
                            segment = runtime.manifest_store.get_segment(
                                manifest.segment_version_id
                            )
                            descriptor = segment.require_descriptor()
                            read = ObjectReadFootprint(
                                runtime=runtime,
                                handle=handle,
                                snapshot=snapshot,
                                descriptor=descriptor,
                                segment_id=segment.segment_id,
                                page_entries=segment.page_map.entries,
                            )
                            object_cache[cache_key] = read
                        reads.append(read)
                    self._footprints[task.task_id] = TaskFootprint(
                        task_id=task.task_id,
                        read_mode=task.read_mode,
                        object_reads=tuple(reads),
                    )
        except BaseException:
            self.close()
            raise

    def _validate_handle(self, handle):
        if getattr(handle, "_runtime", None) is not self.runtime:
            raise ValueError("all task handles must belong to the bound Runtime")
        handle._ensure_open()
        if not isinstance(getattr(handle, "object_id", None), str):
            raise TypeError("task handles must expose a string object_id")

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("BatchBindings is closed")

    @property
    def snapshots(self) -> tuple:
        self._ensure_open()
        return tuple(self._snapshots.values())

    def snapshot_for(self, task_id: str, handle):
        """Return the caller-owned admission Snapshot, or None for deferred reads."""
        self._ensure_open()
        task = self.batch.by_id().get(task_id)
        if task is None:
            raise KeyError(task_id)
        if task.read_mode == "after_dependencies":
            return None
        if handle._runtime is not self.runtime:
            raise ValueError("handle belongs to another Runtime")
        try:
            return self._task_snapshots[(task_id, handle.object_id)]
        except KeyError as exc:
            raise ValueError(
                f"task {task_id!r} has no admission Snapshot for object {handle.object_id}"
            ) from exc

    def footprint_for(self, task_id: str) -> TaskFootprint:
        self._ensure_open()
        try:
            return self._footprints[task_id]
        except KeyError as exc:
            raise KeyError(f"unknown task_id {task_id!r}") from exc

    def close(self):
        if self._closed:
            return
        first_error = None
        for snapshot in reversed(tuple(self._snapshots.values())):
            try:
                snapshot.close()
            except Exception as exc:
                first_error = first_error or exc
        self._closed = True
        if first_error is not None:
            raise first_error

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


class VersionAwareCostModel:
    """Conservative H2D-byte estimate keyed by immutable PageVersion identity.

    Existing residency is queried through the Runtime manager. Pages loaded by
    earlier selected tasks are assumed reusable only while there is unoccupied
    residency capacity. The model never predicts eviction of existing replicas,
    so a full pool may lead to overestimation rather than invented cache hits.
    """

    def __init__(self, bindings: BatchBindings):
        if not isinstance(bindings, BatchBindings):
            raise TypeError("bindings must be BatchBindings")
        bindings._ensure_open()
        self.bindings = bindings
        self.runtime = bindings.runtime
        self.manager = self.runtime.device_residency
        self.capacity_bytes = (
            0 if self.manager is None else self.manager.capacity_bytes
        )
        self._assumed_resident: set[tuple[str, str]] = set()
        self._occupied_bytes = (
            0 if self.manager is None else self.manager.stats().resident_bytes
        )

    def _is_resident(self, page: PageVersionFootprint) -> bool:
        if page.key in self._assumed_resident:
            return True
        if self.manager is None:
            return False
        return self.manager.get_replica(page.page_version_id) is not None

    def __call__(self, task, completed) -> int:
        footprint = self.bindings.footprint_for(task.task_id)
        if footprint.deferred:
            raise RuntimeError(
                f"cannot estimate task {task.task_id!r} before its after-dependencies "
                "Snapshot is bound"
            )
        if self.manager is None:
            return 0
        transfer_bytes = 0
        for page in footprint.iter_pages():
            if not self._is_resident(page):
                transfer_bytes += page.nbytes
        return transfer_bytes

    def commit(self, task) -> None:
        """Update the planner's conservative residency model after selection."""
        if self.manager is None:
            return
        footprint = self.bindings.footprint_for(task.task_id)
        if footprint.deferred:
            raise RuntimeError(
                f"cannot commit deferred footprint for task {task.task_id!r}"
            )
        for page in footprint.iter_pages():
            if self._is_resident(page):
                continue
            if (
                page.nbytes <= self.capacity_bytes
                and self._occupied_bytes + page.nbytes <= self.capacity_bytes
            ):
                self._assumed_resident.add(page.key)
                self._occupied_bytes += page.nbytes
