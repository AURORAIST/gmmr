"""Read-only resource obstruction checks for serial Page execution.

A candidate that passes is NOT guaranteed to allocate: the optimistic check
assumes all evictable replicas can be reclaimed and does not solve packing.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResourceObservation:
    alignment: int
    reclaimable_ranges: tuple[tuple[int, int], ...]
    protected_bytes: int
    protected_resident_bytes: int
    residency_capacity_bytes: int
    fixed_inputs: frozenset[str]
    valid_versions: frozenset[str]

    @property
    def available_bytes(self):
        return sum(length for _, length in self.reclaimable_ranges)

    def obstruction(self, tile, output_dtype, scratch_layout=None):
        """Return a current-ownership obstruction, or None (not ruled out)."""
        missing = [p for p in tile.input_pages if p.page_version_id not in self.fixed_inputs]
        if self.protected_resident_bytes + sum(p.byte_length for p in missing) > self.residency_capacity_bytes:
            return "residency capacity"
        requests = [(p.byte_length, np.dtype(p.dtype).alignment) for p in missing]
        requests.extend(((tile.output_bytes, np.dtype(output_dtype).alignment),
                         (tile.workspace_bytes, 1)))
        if scratch_layout is not None:
            requests.append((scratch_layout.arena_bytes, scratch_layout.alignment))
        requests = [(size, max(align, self.alignment)) for size, align in requests if size]
        if sum(size for size, _ in requests) > self.available_bytes:
            return "pool capacity"
        for size, align in requests:
            if not any(((start + align - 1) // align * align) + size <= start + length
                       for start, length in self.reclaimable_ranges):
                return "aligned contiguous range"
        return None


def observe_resources(manager):
    """Capture consistent allocator and residency metadata, without changing LRU.

    Use the existing manager -> pool lock order. Unowned free ranges and
    evictable VALID replicas form an optimistic free space. Everything else,
    including pending events, is protected for this observation. Active input
    replicas are reusable without double charging their allocation.
    """
    pool = manager.pool
    with manager._lock, pool._lock:
        manager._ensure_open()
        pool._ensure_open()
        evictable = set()
        fixed_inputs = set()
        valid = set()
        protected_resident = 0
        for version, record in manager._records.items():
            buffer = record.buffer
            key = buffer.allocation_id
            allocation = pool._allocations.get(key)
            if allocation is None or allocation.generation != buffer.generation:
                continue
            live = not buffer.closed and key not in pool._release_requested
            if record.state == "VALID" and live:
                valid.add(version)
                if (version in manager._lru and not record.active_leases
                        and not pool._allocation_leases.get(key)):
                    evictable.add(key)
                    continue
            protected_resident += allocation.length
            if live and record.state in ("VALID", "UPLOADING"):
                fixed_inputs.add(version)
        fixed = sorted((a.offset, a.length) for key, a in pool._allocations.items()
                       if key not in evictable)
        free = []
        cursor = 0
        for start, length in fixed:
            if cursor < start:
                free.append((cursor, start - cursor))
            cursor = start + length
        if cursor < pool.capacity_bytes:
            free.append((cursor, pool.capacity_bytes - cursor))
        return ResourceObservation(pool.alignment, tuple(free), sum(n for _, n in fixed),
                                   protected_resident, manager.capacity_bytes,
                                   frozenset(fixed_inputs), frozenset(valid))
