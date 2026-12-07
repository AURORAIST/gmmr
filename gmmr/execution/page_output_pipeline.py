"""Bound-transaction, two-slot asynchronous semantic Page execution.

No publication here. Each invocation drains its own bounded window before
returning, so model-layer operands can remain on the caller's compute stream.
Uses the existing allocator, asynchronous residency, events and pinned pools.
"""

from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field

import numpy as np

from .._internal import check_storage_room, host_window
from ..device.pinned_staging import PinnedHostStagingPool
from ..errors import StreamingPlanError
from .page_output_executor import TileInputs, _validate


@dataclass(frozen=True)
class PipelineAdmission:
    tile_count: int
    depth: int
    pool_bytes: int
    residency_bytes: int
    input_slot_bytes: int
    input_slots: int
    output_slot_bytes: int
    staging_bytes: int


def _tiles(plan, coordinates):
    if coordinates is None:
        yield from plan.iter_tiles()
    else:
        for coordinate in coordinates:
            yield plan.tile(coordinate)


def _coordinates(coordinates):
    if coordinates is None:
        return None
    result = tuple(tuple(c) for c in coordinates)
    if len(set(result)) != len(result):
        raise ValueError("Duplicate output coordinate in pipeline")
    return result


def _admit(plan, coordinates):
    """Conservative fresh-pool upper estimate; not a reservation.

    Count alignment padding for every allocation, and do not assume
    cross-tile sharing even if two tiles read the same immutable version.
    """
    rt = plan.runtime
    alignment = rt.device_pool.alignment
    count = max_tile = max_resident = max_inputs = max_input = max_output = 0
    for tile in _tiles(plan, coordinates):
        count += 1
        pairs = [(p.byte_length, np.dtype(p.dtype).alignment) for p in tile.input_pages]
        pairs += [(tile.output_bytes, np.dtype(plan.output.dtype).alignment),
                  (tile.workspace_bytes, 1)]
        padded = sum(size + max(alignment, a) - 1 for size, a in pairs if size)
        max_tile = max(max_tile, padded)
        max_resident = max(max_resident, tile.input_bytes)
        max_inputs = max(max_inputs, len(tile.input_pages))
        max_input = max(max_input, max((p.byte_length for p in tile.input_pages), default=0))
        max_output = max(max_output, tile.output_bytes)
    depth = min(2, count)
    # CPU test uploads are synchronous and need no input staging.
    cuda = rt.device_pool.device.startswith("cuda")
    input_slots = depth * max_inputs if cuda else 0
    staging = input_slots * max_input + depth * max_output
    result = PipelineAdmission(count, depth, depth * max_tile, depth * max_resident,
                               max_input, input_slots, max_output, staging)
    if result.pool_bytes > rt.device_pool.capacity_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds DevicePool capacity")
    if result.residency_bytes > rt.device_residency.capacity_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds residency capacity")
    if cuda and staging > rt.budget.pinned_bytes:
        raise StreamingPlanError("Two-slot Page pipeline exceeds pinned Host budget")
    window = host_window(rt)
    # At most one source read/assembly and one output staging operation
    # on the control thread; reserve conservatively for both.
    pageable = 3 * max_input + 4 * max_output + min(64 << 10, window // 4)
    if pageable + (0 if cuda else staging) > window and count:
        raise StreamingPlanError("Two-slot Page pipeline exceeds pageable Host window")
    return result


def admit_page_output_pipeline(plan, *, coordinates=None):
    """Read-only advisory admission, before model-side operand allocation."""
    return _admit(plan, _coordinates(coordinates))


@dataclass
class _Flight:
    tile: object
    inputs: list = field(default_factory=list)
    buffers: list = field(default_factory=list)
    leases: list = field(default_factory=list)
    output: object = None
    staging: object = None
    event: object = None


class _Pipeline:
    def __init__(self, tx, plan, admission, stream):
        self.tx, self.plan, self.admission = tx, plan, admission
        self.runtime = tx.runtime
        self.manager = self.runtime.device_residency
        self.pool = self.runtime.device_pool
        self.pending = deque()
        self.h2d_pool = self.d2h_pool = None
        self.h2d = self.d2h = self.compute = None
        self.active = False
        self.torch = None
        self.requested_stream = stream

    def open(self):
        a = self.admission
        if self.pool.device.startswith("cuda"):
            import torch
            self.torch = torch
            device = torch.device(self.pool.device)
            self.compute = (torch.cuda.current_stream(device)
                            if self.requested_stream is None else self.requested_stream)
            if torch.device(self.compute.device) != device:
                raise ValueError("Compute stream belongs to another device")
            self.h2d = torch.cuda.Stream(device=device)
            self.d2h = torch.cuda.Stream(device=device)
        elif self.requested_stream is not None:
            raise ValueError("CPU pipeline does not take a CUDA stream")
        if a.input_slots:
            self.h2d_pool = PinnedHostStagingPool(
                a.input_slot_bytes, slots=a.input_slots,
                pin_memory=True, device=self.pool.device)
        if a.depth:
            self.d2h_pool = PinnedHostStagingPool(
                a.output_slot_bytes, slots=a.depth,
                pin_memory=self.torch is not None, device=self.pool.device)

    def _allocate(self, item, size, alignment, owner):
        buffer = self.manager.allocate_workspace_buffer(size, owner=owner, alignment=alignment)
        item.buffers.append(buffer)
        lease = buffer.lease(owner=owner)
        item.leases.append(lease)
        return lease

    def launch(self, tile, kernel):
        # Install ownership before the first allocation. Even a partially
        # submitted tile stays reachable if exception cleanup cannot fence it.
        item = _Flight(tile)
        self.pending.append(item)
        for page in tile.input_pages:
            binding = self.plan.sources[page.source]
            lease = binding.handle.lease_device_page_async(
                page.coordinate, snapshot=binding.snapshot,
                staging_pool=self.h2d_pool, copy_stream=self.h2d,
                owner="page-pipeline-input")
            item.inputs.append(lease)
            if lease.page_version_id != page.page_version_id:
                raise RuntimeError("Input version changed since plan")
        item.output = self._allocate(item, tile.output_bytes,
                                    np.dtype(self.plan.output.dtype).alignment,
                                    "page-pipeline-output")
        scratch_lease = None
        if tile.workspace_bytes:
            scratch_lease = self._allocate(item, tile.workspace_bytes, 1, "page-pipeline-workspace")
        for lease in item.inputs:
            lease.wait_ready_on(self.compute)
        context = (nullcontext() if self.torch is None
                   else self.torch.cuda.stream(self.compute))
        with context, ExitStack() as uses:
            for lease in item.inputs:
                uses.enter_context(lease.use_on(self.compute))
            uses.enter_context(item.output.use_on(self.compute))
            if scratch_lease is not None:
                uses.enter_context(scratch_lease.use_on(self.compute))
            inputs = TileInputs(tuple(lease.view() for lease in item.inputs), tile)
            out = item.output.view(self.plan.output.dtype, tile.output.shape)
            scratch = (None if scratch_lease is None else
                       scratch_lease.view("uint8", (tile.workspace_bytes,)))
            if kernel(inputs, out, scratch, tile, self.compute) is not None:
                raise TypeError("Page kernel must write output and return None")

    def queue_readback(self, item):
        item.staging = self.d2h_pool.acquire()
        item.output.retain_until_complete(item.staging)
        item.output.wait_on(self.d2h)
        item.event = item.output.copy_to_host_async(
            item.staging.host_buffer, item.tile.output_bytes, self.d2h)

    def _release(self, item):
        # Call only after the item's completion has been fenced, or all
        # pipeline streams synchronized on failure. Do not wait on unrelated
        # later tiles during normal retirement.
        for lease in reversed(item.inputs):
            lease.close(wait=False)
        for lease in reversed(item.leases):
            lease.close(wait=False)
        for buffer in reversed(item.buffers):
            buffer.close()
        self.manager.reap(wait=False)
        if item.staging is not None:
            item.staging.close()

    def finalize_oldest(self):
        item = self.pending[0]
        self.queue_readback(item)
        item.event.synchronize()
        check_storage_room(self.runtime, item.tile.output_bytes)
        payload = item.staging._numpy_view(
            self.plan.output.dtype, item.tile.output.shape, item.tile.output_bytes)
        # The complete physical Page is staged synchronously before the
        # pinned buffer may be recycled. No old-page read/merge.
        self.tx._staged_pages.put(item.tile.coordinate, payload)
        del payload
        self._release(item)
        self.pending.popleft()

    def close(self):
        if self.active:
            raise RuntimeError("Cannot roll back inside an active Page pipeline")
        # On failure, fence even if an event could not be recorded. Retain
        # owners on the Transaction until this entire cleanup succeeds.
        for stream in (self.h2d, self.compute, self.d2h):
            if stream is not None:
                stream.synchronize()
        while self.pending:
            self._release(self.pending[0])
            self.pending.popleft()
        self.manager.reap(wait=True)
        if self.h2d_pool is not None:
            self.h2d_pool.close()
            self.h2d_pool = None
        if self.d2h_pool is not None:
            self.d2h_pool.close()
            self.d2h_pool = None


def execute_page_output_pipeline(tx, plan, kernel, *, coordinates=None, stream=None):
    """Stage a full plan or selected distinct Pages with at most two in flight.

    All callbacks are serial submissions on the caller's compute stream.
    The caller must keep external operands alive and order their dependencies
    on that stream. The call drains before returning. A failure poisons the
    entire transaction, including Pages staged by earlier invocations.
    """
    _validate(tx, plan)
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    rt = tx.runtime
    # Reuse the Runtime execution gate; external controllers must also
    # serialize direct Runtime/Transaction/device-pool access.
    with rt._execution_lock:
        _validate(tx, plan)
        try:
            coords = _coordinates(coordinates)
            admission = _admit(plan, coords)
            if not admission.tile_count:
                return admission
            pipeline = _Pipeline(tx, plan, admission, stream)
            tx._device_pipeline = pipeline
            pipeline.active = True
            pipeline.open()
            for tile in _tiles(plan, coords):
                pipeline.launch(tile, kernel)
                if len(pipeline.pending) >= admission.depth:
                    pipeline.finalize_oldest()
            while pipeline.pending:
                pipeline.finalize_oldest()
            pipeline.active = False
            pipeline.close()
            tx._device_pipeline = None
            return admission
        except BaseException as error:
            tx._device_candidate_failed = True
            pipeline = tx._device_pipeline
            if pipeline is not None:
                pipeline.active = False
                try:
                    pipeline.close()
                except BaseException as cleanup:
                    error.add_note(f"Page pipeline cleanup remains owned: {cleanup}")
                else:
                    tx._device_pipeline = None
            raise
