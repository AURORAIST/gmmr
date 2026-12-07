from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Optional
from uuid import uuid4

import numpy as np

from .device_pool import DeviceBuffer, DevicePool
from .device_events import CompletedDeviceEvent
from ..errors import (
    DataCorruption,
    DeviceBufferLeased,
    DeviceOutOfMemory,
    DevicePoolBusy,
    PageResidencyBusy,
    PageResidencyClosed,
)
from ..core.metadata import PageVersion
from ..storage.storage import content_checksum


@dataclass(frozen=True)
class DeviceReplicaInfo:
    """Public, immutable description of one materialized device Page replica."""

    replica_id: str
    page_version_id: str
    allocation_id: str
    allocation_generation: int
    byte_offset: int
    byte_length: int
    dtype: str
    shape: tuple[int, ...]
    device: str
    content_checksum: Optional[str]
    state: str


@dataclass(frozen=True)
class DeviceResidencyStats:
    capacity_bytes: int
    resident_bytes: int
    peak_resident_bytes: int
    resident_pages: int
    active_page_leases: int
    pending_page_leases: int
    upload_count: int
    upload_bytes: int
    readback_count: int
    readback_bytes: int
    cache_hit_count: int
    cache_miss_count: int
    eviction_count: int
    retirement_count: int
    backend: str
    device: str
    closed: bool


@dataclass
class _DeviceReplica:
    info: DeviceReplicaInfo
    buffer: DeviceBuffer
    active_leases: int = 0
    state: str = "VALID"
    upload_event: object | None = None
    upload_staging_lease: object | None = None


class _PageStreamUse:
    def __init__(self, lease: "PageDeviceLease", stream):
        self._lease = lease
        self._scope = lease._device_lease.use_on(stream)

    def __enter__(self):
        self._scope.__enter__()
        return self._lease

    def __exit__(self, exc_type, exc, tb):
        return self._scope.__exit__(exc_type, exc, tb)


class PageDeviceLease:
    """Joint logical PageLease + physical DeviceLease for one immutable PageVersion.

    The logical PageLease is intentionally retained after ``close()`` until all
    DeviceLease completion events have been reaped. This couples PageVersion GC
    to actual device use rather than to the time Python submitted a kernel.
    """

    def __init__(self, manager, record: _DeviceReplica, page_lease, device_lease):
        self._manager = manager
        self._record = record
        self._page_lease = page_lease
        self._device_lease = device_lease
        self.page_version_id = record.info.page_version_id
        self.replica_id = record.info.replica_id
        self.allocation_id = record.info.allocation_id
        self.allocation_generation = record.info.allocation_generation
        self.device = record.info.device
        self.owner = device_lease.owner
        self._closed = False
        self._queued = False
        self._lock = RLock()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def pending_event_count(self) -> int:
        return self._device_lease.pending_event_count

    def view(self, dtype: str | None = None, shape=None, relative_offset: int = 0):
        """Borrow the resident Page view for read-only kernel use.

        Published PageVersions are immutable. NumPy test-backend views are
        marked read-only. PyTorch does not expose read-only CUDA tensors, so GPU
        callers must honor the same immutable-input contract.
        """
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            dtype = dtype or self._record.info.dtype
            shape = self._record.info.shape if shape is None else tuple(shape)
            view = self._device_lease.view(dtype, shape, relative_offset)
            if isinstance(view, np.ndarray):
                view.setflags(write=False)
            return view

    def use_on(self, stream=None) -> _PageStreamUse:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return _PageStreamUse(self, stream)

    def record_stream(self, stream=None):
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return self._device_lease.record_stream(stream)

    def track_event(self, event):
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            return self._device_lease.track_event(event)

    def wait_on(self, stream) -> None:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            self._device_lease.wait_on(stream)

    def wait_ready_on(self, stream) -> None:
        """Make a compute stream wait for the Page's asynchronous upload, if any."""
        self.wait_on(stream)

    def synchronize(self) -> None:
        with self._lock:
            if self._closed:
                raise PageResidencyBusy("PageDeviceLease is closed")
            self._device_lease.synchronize()

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._device_lease.close(wait=wait)
            except Exception:
                # DeviceLease may have closed its submission handle but retain
                # the allocation after an event-query error. In that case the
                # logical PageLease must move to the manager's deferred queue.
                if self._device_lease.closed:
                    self._closed = True
                    if not self._queued:
                        self._manager._defer_page_lease(self)
                        self._queued = True
                raise
            self._closed = True
            if not self._queued:
                self._manager._defer_page_lease(self)
                self._queued = True
        self._manager.reap(wait=wait)

    def __enter__(self):
        if self._closed:
            raise PageResidencyBusy("cannot enter a closed PageDeviceLease")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __repr__(self):
        return (
            f"PageDeviceLease(page_version_id={self.page_version_id!r}, "
            f"allocation_id={self.allocation_id!r}, closed={self.closed})"
        )


class PageResidencyManager:
    """Manages immutable PageVersion replicas in a bounded DevicePool.

    The manager supports both synchronous materialization and asynchronous
    pinned-staging H2D uploads. DeviceLease Events protect the physical replica;
    PageDeviceLease retains the logical PageVersion until those Events complete.
    """

    def __init__(self, runtime, pool: DevicePool, capacity_bytes: int | None = None):
        if not isinstance(pool, DevicePool):
            raise TypeError("pool must be a GMMR DevicePool")
        if capacity_bytes is None:
            capacity_bytes = pool.capacity_bytes
        if (
            not isinstance(capacity_bytes, int)
            or isinstance(capacity_bytes, bool)
            or capacity_bytes < 0
            or capacity_bytes > pool.capacity_bytes
        ):
            raise ValueError("capacity_bytes must be between 0 and DevicePool capacity")
        self.runtime = runtime
        self.pool = pool
        self.capacity_bytes = capacity_bytes
        self._lock = RLock()
        self._records: dict[str, _DeviceReplica] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._pending_page_leases: dict[str, tuple[str, object]] = {}
        self._resident_bytes = 0
        self._peak_resident_bytes = 0
        self._upload_count = 0
        self._upload_bytes = 0
        self._readback_count = 0
        self._readback_bytes = 0
        self._cache_hit_count = 0
        self._cache_miss_count = 0
        self._eviction_count = 0
        self._retirement_count = 0
        self._closed = False

    def _ensure_open(self):
        if self._closed:
            raise PageResidencyClosed("PageResidencyManager is closed")

    @staticmethod
    def _info(record: _DeviceReplica) -> DeviceReplicaInfo:
        info = record.info
        return DeviceReplicaInfo(
            replica_id=info.replica_id,
            page_version_id=info.page_version_id,
            allocation_id=info.allocation_id,
            allocation_generation=info.allocation_generation,
            byte_offset=info.byte_offset,
            byte_length=info.byte_length,
            dtype=info.dtype,
            shape=info.shape,
            device=info.device,
            content_checksum=info.content_checksum,
            state=record.state,
        )

    def _remove_record_locked(self, page_version_id: str) -> None:
        record = self._records.pop(page_version_id, None)
        self._lru.pop(page_version_id, None)
        if record is not None:
            self._resident_bytes -= record.info.byte_length
            if self._resident_bytes < 0:
                raise RuntimeError("Device residency byte accounting underflow")

    def _evict_one_locked(self) -> bool:
        for page_version_id in tuple(self._lru.keys()):
            record = self._records.get(page_version_id)
            if record is None:
                self._lru.pop(page_version_id, None)
                continue
            if record.state != "VALID" or record.active_leases:
                continue
            record.buffer.close()
            self._remove_record_locked(page_version_id)
            self._eviction_count += 1
            return True
        return False

    def _allocate_buffer_locked(self, page_version: PageVersion, payload: np.ndarray) -> DeviceBuffer:
        size = int(payload.nbytes)
        if size > self.capacity_bytes:
            pool_stats = self.pool.stats()
            raise DeviceOutOfMemory(
                size,
                max(0, self.capacity_bytes - self._resident_bytes),
                min(self.capacity_bytes, pool_stats.largest_free_block),
            )

        while self._resident_bytes + size > self.capacity_bytes:
            if not self._evict_one_locked():
                pool_stats = self.pool.stats()
                raise DeviceOutOfMemory(
                    size,
                    max(0, self.capacity_bytes - self._resident_bytes),
                    min(self.capacity_bytes, pool_stats.largest_free_block),
                )

        while True:
            try:
                return self.pool.allocate(
                    size, owner=f"page:{page_version.page_version_id}",
                    alignment=np.dtype(page_version.dtype).alignment,
                )
            except DeviceOutOfMemory:
                if not self._evict_one_locked():
                    raise

    def _ensure_resident_locked(self, page_version: PageVersion) -> _DeviceReplica:
        self._ensure_open()
        current = self.runtime.page_version_store.get(page_version.page_version_id)
        if current != page_version:
            raise DataCorruption(
                f"PageVersion metadata changed for {page_version.page_version_id}"
            )

        existing = self._records.get(page_version.page_version_id)
        if existing is not None and existing.state in ("VALID", "UPLOADING") and not existing.buffer.closed:
            # A synchronous consumer may encounter a replica first uploaded by
            # the overlapped path. It must not observe partially copied bytes.
            if existing.upload_event is not None:
                existing.upload_event.synchronize()
                if existing.upload_staging_lease is not None:
                    existing.upload_staging_lease.close()
                    existing.upload_staging_lease = None
                if existing.state == "UPLOADING":
                    existing.state = "VALID"
                    existing.info = DeviceReplicaInfo(
                        replica_id=existing.info.replica_id,
                        page_version_id=existing.info.page_version_id,
                        allocation_id=existing.info.allocation_id,
                        allocation_generation=existing.info.allocation_generation,
                        byte_offset=existing.info.byte_offset,
                        byte_length=existing.info.byte_length,
                        dtype=existing.info.dtype,
                        shape=existing.info.shape,
                        device=existing.info.device,
                        content_checksum=existing.info.content_checksum,
                        state="VALID",
                    )
            self._lru.move_to_end(page_version.page_version_id)
            self._cache_hit_count += 1
            return existing
        if existing is not None:
            if existing.active_leases:
                raise PageResidencyBusy(
                    f"PageVersion {page_version.page_version_id} has a retiring device replica in use"
                )
            self._remove_record_locked(page_version.page_version_id)

        self._cache_miss_count += 1
        payload = np.asarray(
            self.runtime.page_store.read_page(page_version),
            dtype=np.dtype(page_version.dtype),
        )
        if tuple(payload.shape) != page_version.valid_region.shape:
            raise DataCorruption(
                f"stored shape {tuple(payload.shape)} does not match "
                f"PageVersion region {page_version.valid_region.shape}"
            )
        # PageStore.read_page already verified this payload against
        # page_version.content_checksum, so skip a second full-page hash here.
        payload = np.ascontiguousarray(payload)

        buffer = self._allocate_buffer_locked(page_version, payload)
        try:
            buffer.write(payload)
        except Exception:
            buffer.close()
            raise

        info = DeviceReplicaInfo(
            replica_id=f"device-replica-{uuid4().hex}",
            page_version_id=page_version.page_version_id,
            allocation_id=buffer.allocation_id,
            allocation_generation=buffer.generation,
            byte_offset=buffer.offset,
            byte_length=buffer.byte_length,
            dtype=page_version.dtype,
            shape=tuple(payload.shape),
            device=self.pool.device,
            content_checksum=page_version.content_checksum,
            state="VALID",
        )
        record = _DeviceReplica(info=info, buffer=buffer)
        self._records[page_version.page_version_id] = record
        self._lru[page_version.page_version_id] = None
        self._resident_bytes += buffer.byte_length
        self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
        self._upload_count += 1
        self._upload_bytes += buffer.byte_length
        return record

    def _ensure_resident_async_locked(
        self, page_version: PageVersion, *, staging_pool, copy_stream, owner: str
    ):
        """Create or reuse a Page replica, scheduling H2D on the supplied copy Stream.

        Returns (replica, device_lease). The returned DeviceLease already tracks
        the upload completion Event, so closing it cannot free the allocation
        while the copy is still in flight.
        """
        self._ensure_open()
        current = self.runtime.page_version_store.get(page_version.page_version_id)
        if current != page_version:
            raise DataCorruption(
                f"PageVersion metadata changed for {page_version.page_version_id}"
            )

        existing = self._records.get(page_version.page_version_id)
        if existing is not None and existing.state in ("VALID", "UPLOADING") and not existing.buffer.closed:
            self._lru.move_to_end(page_version.page_version_id)
            self._cache_hit_count += 1
            device_lease = existing.buffer.lease(owner=owner)
            if existing.upload_event is not None:
                device_lease.track_event(existing.upload_event)
            return existing, device_lease
        if existing is not None:
            if existing.active_leases:
                raise PageResidencyBusy(
                    f"PageVersion {page_version.page_version_id} has a retiring device replica in use"
                )
            self._remove_record_locked(page_version.page_version_id)

        self._cache_miss_count += 1
        payload = np.asarray(
            self.runtime.page_store.read_page(page_version),
            dtype=np.dtype(page_version.dtype),
        )
        if tuple(payload.shape) != page_version.valid_region.shape:
            raise DataCorruption(
                f"stored shape {tuple(payload.shape)} does not match "
                f"PageVersion region {page_version.valid_region.shape}"
            )
        # PageStore.read_page already verified this payload against
        # page_version.content_checksum; re-hashing it here only re-proves the
        # same bytes and is a measurable per-Page cost.
        payload = np.ascontiguousarray(payload)

        buffer = self._allocate_buffer_locked(page_version, payload)
        device_lease = None
        staging_lease = None
        upload_event = None
        try:
            if self.pool.device.startswith("cuda"):
                device_lease = buffer.lease(owner=owner)
                staging_lease = staging_pool.acquire()
                staged_bytes = staging_lease.write_array(payload)
                if staged_bytes != buffer.byte_length:
                    raise DataCorruption("staging payload size does not match DeviceBuffer size")
                device_lease.retain_until_complete(staging_lease)
                upload_event = device_lease.copy_from_host_async(
                    staging_lease.host_buffer, staged_bytes, copy_stream
                )
            else:
                # CPU reference backend is synchronous; write before taking a
                # lease because ordinary DeviceBuffer.write rejects leased buffers.
                buffer.write(payload)
                device_lease = buffer.lease(owner=owner)
                upload_event = CompletedDeviceEvent()
                device_lease.track_event(upload_event)

            replica_state = "UPLOADING" if self.pool.device.startswith("cuda") else "VALID"
            info = DeviceReplicaInfo(
                replica_id=f"device-replica-{uuid4().hex}",
                page_version_id=page_version.page_version_id,
                allocation_id=buffer.allocation_id,
                allocation_generation=buffer.generation,
                byte_offset=buffer.offset,
                byte_length=buffer.byte_length,
                dtype=page_version.dtype,
                shape=tuple(payload.shape),
                device=self.pool.device,
                content_checksum=page_version.content_checksum,
                state=replica_state,
            )
            record = _DeviceReplica(
                info=info,
                buffer=buffer,
                state=replica_state,
                upload_event=upload_event,
                upload_staging_lease=staging_lease,
            )
            self._records[page_version.page_version_id] = record
            self._lru[page_version.page_version_id] = None
            self._resident_bytes += buffer.byte_length
            self._peak_resident_bytes = max(self._peak_resident_bytes, self._resident_bytes)
            self._upload_count += 1
            self._upload_bytes += buffer.byte_length
            return record, device_lease
        except Exception:
            # If an async copy was submitted, the DeviceLease keeps the buffer
            # reserved until its Event or conservative device sync completes.
            safe_to_release = device_lease is None
            try:
                if device_lease is not None and not device_lease.closed:
                    device_lease.close(wait=True)
                safe_to_release = device_lease is None or not self.pool.has_lease(device_lease.lease_id)
            finally:
                if staging_lease is not None and safe_to_release:
                    staging_lease.close()
                buffer.close()
            raise

    def lease_page_async(
        self, page_version: PageVersion, *, staging_pool, copy_stream, owner: str = "device-prefetch"
    ) -> PageDeviceLease:
        """Acquire a PageDeviceLease while scheduling a pinned H2D upload asynchronously."""
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(page_version, owner=owner)
            device_lease = None
            try:
                self.reap()
                with self._lock:
                    record, device_lease = self._ensure_resident_async_locked(
                        page_version,
                        staging_pool=staging_pool,
                        copy_stream=copy_stream,
                        owner=owner,
                    )
                    record.active_leases += 1
                    self._lru.move_to_end(page_version.page_version_id)
                    return PageDeviceLease(self, record, page_lease, device_lease)
            except Exception:
                if device_lease is not None and not device_lease.closed:
                    device_lease.close(wait=True)
                page_lease.close()
                raise

    def allocate_workspace_buffer(self, size_bytes: int, *, owner: str = "streaming-workspace",
                                  alignment=None) -> DeviceBuffer:
        """Allocate a transient DevicePool buffer, evicting only unleased replicas.

        Workspace allocations are not PageVersion replicas and are therefore not
        counted in ``resident_bytes``. They still consume the same physical pool
        capacity and are released by the caller after its completion Event.
        """
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
            raise ValueError("size_bytes must be a positive integer")
        with self._lock:
            self._ensure_open()
            while True:
                try:
                    return self.pool.allocate(size_bytes, owner=f"workspace:{owner}", alignment=alignment)
                except DeviceOutOfMemory:
                    if not self._evict_one_locked():
                        raise

    def prefetch(self, page_version: PageVersion) -> DeviceReplicaInfo:
        """Materialize one immutable PageVersion in the DevicePool."""
        # Serialize the logical lease + residency publication against Runtime GC.
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(
                page_version, owner="device-prefetch"
            )
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    return self._info(record)
            finally:
                page_lease.close()

    ensure_resident = prefetch

    def lease_page(self, page_version: PageVersion, *, owner: str = "device-kernel") -> PageDeviceLease:
        """Acquire a logical + physical lease for an already/potentially resident Page."""
        # The Runtime metadata lock orders this operation with Snapshot roots,
        # transaction publication, and GC retirement.
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(page_version, owner=owner)
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    device_lease = record.buffer.lease(owner=owner)
                    record.active_leases += 1
                    self._lru.move_to_end(page_version.page_version_id)
                    return PageDeviceLease(self, record, page_lease, device_lease)
            except Exception:
                page_lease.close()
                raise

    def _defer_page_lease(self, lease: PageDeviceLease) -> None:
        with self._lock:
            self._pending_page_leases[lease._device_lease.lease_id] = (
                lease.page_version_id,
                lease._page_lease,
            )

    def reap(self, *, wait: bool = False):
        """Reap completed transfers/leases and release their pinned staging slots."""
        first_error = None
        with self._lock:
            for record in tuple(self._records.values()):
                staging_lease = record.upload_staging_lease
                event = record.upload_event
                if staging_lease is None or event is None:
                    continue
                try:
                    if wait:
                        event.synchronize()
                        complete = True
                    else:
                        complete = bool(event.query())
                except Exception as exc:
                    first_error = first_error or exc
                    complete = False
                if complete:
                    staging_lease.close()
                    record.upload_staging_lease = None
                    if record.state == "UPLOADING":
                        record.state = "VALID"
                        record.info = DeviceReplicaInfo(
                            replica_id=record.info.replica_id,
                            page_version_id=record.info.page_version_id,
                            allocation_id=record.info.allocation_id,
                            allocation_generation=record.info.allocation_generation,
                            byte_offset=record.info.byte_offset,
                            byte_length=record.info.byte_length,
                            dtype=record.info.dtype,
                            shape=record.info.shape,
                            device=record.info.device,
                            content_checksum=record.info.content_checksum,
                            state="VALID",
                        )
        if first_error is not None:
            raise first_error
        pool_report = self.pool.reap(wait=wait)
        first_error = None
        with self._lock:
            for lease_id, (page_version_id, page_lease) in tuple(self._pending_page_leases.items()):
                if self.pool.has_lease(lease_id):
                    continue
                try:
                    page_lease.close()
                except Exception as exc:  # cleanup bookkeeping must still complete
                    first_error = first_error or exc
                self._pending_page_leases.pop(lease_id, None)
                record = self._records.get(page_version_id)
                if record is not None:
                    record.active_leases -= 1
                    if record.active_leases < 0:
                        raise RuntimeError("device Page lease accounting underflow")
                    if record.state == "RETIRING" and record.active_leases == 0:
                        self._remove_record_locked(page_version_id)
        if first_error is not None:
            raise first_error
        return pool_report

    def readback(self, page_version: PageVersion) -> np.ndarray:
        """Synchronously copy a resident immutable Page back to a caller-owned NumPy array."""
        with self.runtime._metadata_lock:
            page_lease = self.runtime._lease_page_version(
                page_version, owner="device-readback"
            )
            try:
                self.reap()
                with self._lock:
                    record = self._ensure_resident_locked(page_version)
                    if record.active_leases:
                        raise DeviceBufferLeased(
                            f"cannot synchronously read back PageVersion {page_version.page_version_id} "
                            "while a DeviceLease is active"
                        )
                    raw = record.buffer.read()
                    array = np.frombuffer(raw, dtype=np.dtype(page_version.dtype)).copy()
                    array = array.reshape(record.info.shape)
                    checksum = content_checksum(array)
                    if page_version.content_checksum is not None and checksum != page_version.content_checksum:
                        record.state = "INVALID"
                        record.buffer.close()
                        self._remove_record_locked(page_version.page_version_id)
                        raise DataCorruption(
                            f"device replica checksum mismatch for {page_version.page_version_id}"
                        )
                    self._readback_count += 1
                    self._readback_bytes += len(raw)
                    self._lru.move_to_end(page_version.page_version_id)
                    return array
            finally:
                page_lease.close()

    def evict(self, page_version_id: str) -> bool:
        """Evict a cached device replica without changing logical PageVersion data."""
        with self._lock:
            self._ensure_open()
            record = self._records.get(page_version_id)
            if record is None:
                return False
            if record.active_leases:
                raise PageResidencyBusy(
                    f"cannot evict PageVersion {page_version_id}: {record.active_leases} device lease(s) active"
                )
            record.buffer.close()
            self._remove_record_locked(page_version_id)
            self._eviction_count += 1
            return True

    def retire_page_version(self, page_version_id: str) -> bool:
        """Invalidate the device cache entry before Runtime GC retires its PageVersion."""
        with self.runtime._metadata_lock:
            with self._lock:
                record = self._records.get(page_version_id)
                if record is None:
                    return False
                if record.state == "RETIRING":
                    return False
                record.state = "RETIRING"
                self._lru.pop(page_version_id, None)
                record.buffer.close()
                self._retirement_count += 1
                if record.active_leases == 0:
                    self._remove_record_locked(page_version_id)
                return True

    def _lru_snapshot(self) -> tuple[tuple[str, int], ...]:
        """Return a read-only (PageVersionId, bytes) snapshot, oldest first.

        This is an internal observation hook for planning/diagnostics. Callers
        must not mutate the returned order or treat it as a reservation.
        """
        with self._lock:
            return tuple(
                (page_version_id, record.info.byte_length)
                for page_version_id in self._lru
                if (record := self._records.get(page_version_id)) is not None
                and record.state == "VALID"
            )

    def get_replica(self, page_version_id: str) -> DeviceReplicaInfo | None:
        with self._lock:
            record = self._records.get(page_version_id)
            if record is None or record.state != "VALID":
                return None
            return self._info(record)

    def stats(self) -> DeviceResidencyStats:
        with self._lock:
            return DeviceResidencyStats(
                capacity_bytes=self.capacity_bytes,
                resident_bytes=self._resident_bytes,
                peak_resident_bytes=self._peak_resident_bytes,
                resident_pages=sum(record.state in ("VALID", "UPLOADING") for record in self._records.values()),
                active_page_leases=sum(record.active_leases for record in self._records.values()),
                pending_page_leases=len(self._pending_page_leases),
                upload_count=self._upload_count,
                upload_bytes=self._upload_bytes,
                readback_count=self._readback_count,
                readback_bytes=self._readback_bytes,
                cache_hit_count=self._cache_hit_count,
                cache_miss_count=self._cache_miss_count,
                eviction_count=self._eviction_count,
                retirement_count=self._retirement_count,
                backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                device=self.pool.device,
                closed=self._closed,
            )

    def close(self, *, wait: bool = False) -> None:
        with self.runtime._metadata_lock:
            if self._closed:
                return
            self.reap(wait=wait)
            with self._lock:
                active = sum(record.active_leases for record in self._records.values())
                if active or self._pending_page_leases:
                    raise DevicePoolBusy(
                        f"cannot close PageResidencyManager with {active} active/deferred Page lease(s)"
                    )
                for page_version_id in tuple(self._records):
                    record = self._records[page_version_id]
                    record.buffer.close()
                    self._remove_record_locked(page_version_id)
                self._closed = True
