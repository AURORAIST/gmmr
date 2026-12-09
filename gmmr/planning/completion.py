"""Opt-in D0 fixed-geometry completion reservations and a cold single-slot path.

Payload limits are managed bytes, not filesystem preallocation. Metadata limits
count registered identities and declared staging entries, not Python heap bytes.
The window is one actual allocation from the existing DevicePool.
"""
from contextlib import nullcontext

import numpy as np

from .._internal import host_window
from ..errors import ResourceBudgetExceeded
from ..execution.page_output_executor import TileInputs


class CompletionReservation:
    def __init__(self, tx, coordinates, *, tile_entries=0):
        runtime = tx.runtime
        if runtime.budget is None or runtime._durability is not None:
            raise ValueError("completion reservations require a managed D0 Runtime")
        if tx.object_id in runtime._unpublished_roots or tx.descriptor != tx.base_descriptor:
            raise ValueError("completion reservations require a published fixed geometry")
        if tx._staged_pages.keys() or tx._completion is not None:
            raise ValueError("completion reservation requires a pristine transaction")
        if type(tile_entries) is not int or tile_entries < 0:
            raise ValueError("invalid reserved Tile metadata count")
        coords = set()
        payload_bytes = 0
        n = tx.descriptor.page_count
        # Bounded by both geometry and the configured entry budget.
        for coordinate in coordinates:
            q = tuple(coordinate)
            region = tx.descriptor.page_valid_region(q)
            if q in coords:
                raise ValueError("duplicate reserved coordinate")
            if len(coords) >= min(n, runtime.budget.cached_metadata_entries):
                raise ResourceBudgetExceeded("completion declaration exceeds entry budget")
            coords.add(q)
            payload_bytes += region.size * tx.descriptor.itemsize
        if not coords:
            raise ValueError("completion write set must not be empty")
        if len(tx.base_segment.page_map) != n:
            raise ValueError("completion reservation requires complete base PageMap")
        self.coordinates = frozenset(coords)
        self.runtime = runtime
        self.publish_entries = min(n, len(coords) * n.bit_length()) + len(coords) + 2
        # Declaration + staged extent/receipt identities remain reserved until close.
        self.staging_entries = 3 * len(coords) + 1
        self.tile_entries = tile_entries
        self.entries = self.publish_entries + self.staging_entries + tile_entries
        if not runtime._try_reserve_planning_entries(self.entries):
            raise ResourceBudgetExceeded("transaction metadata reservation exceeds budget")
        try:
            tx._staged_pages.reserve_payload(tx.transaction_id, payload_bytes)
        except BaseException:
            self.close()
            raise

    def validate_page(self, tx, coordinate, payload):
        q = tuple(coordinate)
        if (tx.descriptor != tx.base_descriptor or q not in self.coordinates
                or tx._staged_pages.contains(q)):
            raise ValueError("write outside reserved geometry or duplicate staged Page")
        array = np.asarray(payload)
        if (array.shape != tx.descriptor.page_valid_region(q).shape
                or array.dtype != np.dtype(tx.descriptor.dtype)):
            raise ValueError("reserved Page payload does not match descriptor")

    def validate_coverage(self, tx):
        if (tx.descriptor != tx.base_descriptor
                or frozenset(tx._staged_pages.keys()) != self.coordinates):
            raise ValueError("reserved update has incomplete or invalid coverage")

    def consume_publish(self, requested):
        # Called under the same Runtime metadata lock that protects publication.
        # Return only publication credits, leaving staging/declaration charged.
        if requested > self.publish_entries or self.publish_entries == 0:
            raise RuntimeError("publication exceeds reserved metadata")
        self.runtime._release_planning_entries(self.publish_entries)
        self.entries -= self.publish_entries
        self.publish_entries = 0

    def close(self):
        if self.entries:
            self.runtime._release_planning_entries(self.entries)
            self.entries = 0
            self.publish_entries = 0


class ProtectedWindow:
    """Real, reusable DevicePool extent; never adopted as a resident candidate."""
    def __init__(self, runtime, size, *, alignment=None):
        self.pool = runtime.device_pool
        self.buffer = runtime.device_residency.allocate_workspace_buffer(
            size, owner="protected-execution-window", alignment=alignment)
        self.lease = None
        self.unknown_transfer = False

    def fence(self):
        if self.unknown_transfer:
            self.pool._synchronize_device_after_event_error()
            self.unknown_transfer = False
        if self.lease is not None:
            self.lease.close(wait=True)
            if self.pool.has_lease(self.lease.lease_id):
                self.pool.reap(wait=True)
            if self.pool.has_lease(self.lease.lease_id):
                raise RuntimeError("protected window completion is unconfirmed")
            self.lease = None

    def close(self):
        self.fence()
        self.buffer.close()
        if self.pool.has_allocation(self.buffer.allocation_id, self.buffer.generation):
            self.pool.reap(wait=True)
        if self.pool.has_allocation(self.buffer.allocation_id, self.buffer.generation):
            raise RuntimeError("protected window still owns an allocation")

    def execute(self, tx, plan, tile, kernel, transition, stream):
        """Cold, blocking transfers, one stream; kernel contract is unchanged."""
        cursor = 0
        def place(size, alignment):
            nonlocal cursor
            alignment = max(alignment, self.pool.alignment)
            cursor += (-cursor) % alignment
            start = cursor
            cursor += size
            if cursor > self.buffer.byte_length:
                raise ResourceBudgetExceeded("Tile exceeds protected window")
            return start

        # DeviceBuffer's blocking copies require no active DeviceLease.
        # Any failed transfer is conservatively fenced before freeing W.
        offsets = []
        for page in tile.input_pages:
            if 4 * page.byte_length > host_window(tx.runtime):
                raise ResourceBudgetExceeded("protected input exceeds pageable Host window")
            offset = place(page.byte_length, np.dtype(page.dtype).alignment)
            binding = plan.sources[page.source]
            with binding.handle.lease_page(page.coordinate, snapshot=binding.snapshot,
                                           owner="protected-window-read") as page_lease:
                if page_lease.page_version_id != page.page_version_id:
                    raise RuntimeError("input PageVersion differs from plan")
                data = page_lease.read()
                if (data.nbytes != page.byte_length or data.shape != page.region.shape
                        or data.dtype != np.dtype(page.dtype)):
                    raise RuntimeError("input Page differs from plan")
                self.unknown_transfer = True
                self.buffer.write(data, relative_offset=offset)
                self.unknown_transfer = False
            del data
            offsets.append(offset)
        out_offset = place(tile.output_bytes, np.dtype(tx.descriptor.dtype).alignment)
        scratch_offset = place(tile.workspace_bytes, 1) if tile.workspace_bytes else None
        self.lease = self.buffer.lease(owner="protected-tile")
        views = tuple(self.lease.view(page.dtype, page.region.shape, offset)
                      for page, offset in zip(tile.input_pages, offsets))
        output = self.lease.view(tx.descriptor.dtype, tile.output.shape, out_offset)
        scratch = (None if scratch_offset is None else
                   self.lease.view("uint8", (tile.workspace_bytes,), scratch_offset))
        context = nullcontext()
        if self.pool.device.startswith("cuda"):
            import torch
            device = torch.device(self.pool.device)
            stream = torch.cuda.current_stream(device) if stream is None else stream
            if torch.device(stream.device) != device:
                raise ValueError("protected window stream device mismatch")
            context = torch.cuda.stream(stream)
        with context, self.lease.use_on(stream):
            if kernel(TileInputs(views, tile), output, scratch, tile, stream, transition) is not None:
                raise TypeError("Page kernel must write into output and return None")
        self.fence()
        self.unknown_transfer = True
        raw = self.buffer.read(tile.output_bytes, relative_offset=out_offset)
        self.unknown_transfer = False
        tx._put_staged_page(tile.coordinate, np.frombuffer(raw, dtype=tx.descriptor.dtype).reshape(tile.output.shape))


def stage_protected_update(tx, admission, kernel, *, stream=None):
    """First bounded single-slot implementation, only fixed full-Page writes.

    Reserves real storage entitlement and registered metadata before launch.
    Tile planning entries are also reserved; Host transfer scratch is checked,
    not physically reserved.
    """
    runtime = tx.runtime
    spec = admission.bound.geometry.spec
    if (spec.target != tx.base_descriptor or spec.sparse or spec.fill_new
            or not spec._full_page_writes):
        raise ValueError("protected updates require fixed geometry and full-Page writes")
    with runtime._execution_lock:
        tx._ensure_open()
        admission.bound.validate_transaction(tx)
        try:
            summary = admission.preflight()
            if not summary.tile_count:
                return summary
            # All page sizes and offsets are validated before any kernel starts.
            # Input reads are blocking, at most one materialized Page at a time.
            tile_entries = 0
            alignment = max(runtime.device_pool.alignment, np.dtype(spec.target.dtype).alignment)
            for tile in admission.iter_tiles():
                tile_entries = max(tile_entries, len(tile.reads) + 2 * len(tile.input_pages) + len(tile.fragments))
                for page in tile.input_pages:
                    alignment = max(alignment, np.dtype(page.dtype).alignment)
                    if 4 * page.byte_length > host_window(runtime):
                        raise ResourceBudgetExceeded("protected input exceeds pageable Host window")
            coordinates = (tuple(a // p for a, p in zip(region.starts, spec.target.page_shape))
                           for region in spec.writes)
            tx.reserve_update_pages(coordinates, _tile_entries=tile_entries)
            owner = ProtectedWindow(runtime, summary.minimum_pool_bytes, alignment=alignment)
            tx._device_tile_cleanup = owner
            try:
                for transition, plan in admission.iter_page_plans():
                    tile = plan.tile(transition.coordinate, _metadata_allowance=tx._completion.tile_entries)
                    owner.execute(tx, plan, tile, kernel, transition, stream)
            finally:
                owner.close()
                tx._device_tile_cleanup = None
            tx._completion.validate_coverage(tx)
            return summary
        except BaseException:
            tx._device_candidate_failed = True
            raise
