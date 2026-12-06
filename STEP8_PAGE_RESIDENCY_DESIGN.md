# GMMR Step 2.6 — PageVersion Device Residency Manager

**Release:** v0.8.0  
**Status:** Implemented and CPU-reference tested; real CUDA hardware validation pending.

## 1. Objective

Step 2.4 provided a fixed-capacity `DevicePool` and Step 2.5 protected its allocations with `DeviceLease` and completion events. Those components were still standalone: the matrix Runtime did not know which `PageVersion` occupied HBM, could not prefetch or evict a matrix Page, and could not connect logical Page lifetime to asynchronous device use.

Step 2.6 closes that gap by integrating PageVersion residency into `Runtime`.

The delivered capability is:

> Given a logical matrix Page in a specific Snapshot, GMMR can materialize its immutable PageVersion in a bounded DevicePool, expose it under a joint logical/physical lease, read it back with integrity verification, evict it without changing logical contents, and retire it safely when GC removes the PageVersion.

## 2. Scope and explicit boundaries

Included:

- PageVersion -> DeviceReplica mapping;
- bounded device-residency LRU;
- synchronous Host-to-Device upload and Device-to-Host readback;
- `PageDeviceLease`, which couples `PageLease` and `DeviceLease`;
- CUDA Event-aware retention of the logical PageVersion until device work completes;
- GC-driven invalidation of device replicas;
- device-residency accounting and transfer counters;
- `MemoryHandle` APIs for prefetch, lease, readback and explicit eviction.

Not included in this milestone:

- asynchronous H2D/D2H transfer queues;
- pinned Host staging pools;
- multi-stream copy/compute overlap;
- a general AccessPlan or sequential streaming scheduler;
- GPU kernel implementations for any memory algorithm;
- in-place mutation of a published PageVersion;
- cross-process residency coordination or crash recovery.

Transfers are synchronous in v0.8.0. GPU kernel use can be asynchronous and is protected by the Step 2.5 event mechanism. Sequential streaming and transfer/compute overlap are subsequent system-level milestones, not more sub-steps of this residency implementation.

## 3. Architecture

```text
MemoryHandle / Snapshot
          |
          | resolve logical coordinate -> PageVersion
          v
PageVersionStore + PageLifecycleManager
          |
          | PageLease protects logical content
          v
PageResidencyManager
          |
          +------------------------------+
          |                              |
          v                              v
Device Replica Map                  bounded LRU
PageVersion -> DeviceBuffer         evict only unleased pages
          |
          v
DevicePool
fixed HBM backing + aligned suballocations
          |
          v
DeviceLease + CUDA Events
physical allocation retained until all submitted work completes
```

The PageVersion remains the logical identity. The DeviceBuffer is only a physical replica. A device allocation ID or offset is never used as the identity of matrix contents.

## 4. Main objects

### 4.1 `DeviceReplicaInfo`

An immutable public description containing:

- `replica_id`;
- `page_version_id`;
- `allocation_id` and `allocation_generation`;
- byte offset and byte length;
- dtype, shape and device;
- content checksum and replica state.

The actual `DeviceBuffer` is deliberately not exposed through this public record. Callers receive a `PageDeviceLease` when they need to use the device view.

### 4.2 `PageResidencyManager`

Owns the PageVersion-to-DeviceBuffer mapping and a byte-bounded LRU. Its responsibilities are:

1. Load the authoritative Page payload through `PageStore`.
2. Validate shape, dtype and checksum.
3. Allocate a DeviceBuffer from the fixed DevicePool.
4. Upload the contiguous Page payload.
5. Track residency and transfer metrics.
6. Evict only replicas without active PageDeviceLeases.
7. Retire replicas when Runtime GC retires the corresponding PageVersion.

### 4.3 `PageDeviceLease`

Combines two independent protections:

- `PageLease`: prevents Snapshot-aware GC from deleting the PageVersion backing data;
- `DeviceLease`: prevents DevicePool from reusing the HBM allocation before device work completes.

The wrapper records CUDA completion events through the underlying DeviceLease. When the user closes the wrapper, the DeviceLease may become close-requested while its events remain pending. The manager retains the logical PageLease until `DevicePool.reap()` confirms that the physical DeviceLease has actually disappeared.

This is the critical cross-layer lifetime invariant:

**The logical PageVersion cannot be reclaimed before the physical GPU use of its replica has completed.**

## 5. Runtime integration

A DevicePool can be attached at Runtime construction:

```python
from gmmr import Runtime, DevicePool, TorchCudaBackend

pool = DevicePool(1 << 30, device="cuda:0")
runtime = Runtime(
    working_set_bytes=1 << 30,
    device_pool=pool,
    owns_device_pool=True,
)
```

Or attached to an existing Runtime:

```python
manager = runtime.attach_device_pool(
    pool,
    capacity_bytes=pool.capacity_bytes,
    owns_pool=False,
)
```

Ownership is explicit. By default, Runtime releases its own residency allocations but does not close an externally supplied DevicePool. Pass `owns_device_pool=True` / `owns_pool=True` only when Runtime is responsible for closing the pool.

## 6. Public matrix APIs

### Prefetch

```python
replica = handle.prefetch_device_page((layer, head))
print(replica.allocation_id, replica.byte_length, replica.device)
```

This resolves the current Snapshot's PageVersion, obtains a temporary PageLease, loads the authoritative PageStore payload, validates its checksum, and uploads it synchronously. Repeated prefetches of the same resident PageVersion return the same replica and update its LRU position.

### GPU use

```python
lease = handle.lease_device_page((layer, head), owner="memory-kernel")
try:
    with lease.use_on(stream):
        page_tensor = lease.view()
        launch_read_only_kernel(page_tensor, stream=stream)
finally:
    lease.close(wait=False)

runtime.device_residency.reap()
```

`PageDeviceLease.view()` defaults to the PageVersion dtype and valid shape. Published PageVersions are immutable inputs. NumPy test-backend views are marked read-only. PyTorch CUDA tensors do not provide a general read-only tensor flag, so CUDA consumers must obey the immutable-input contract. A future write path must create a new candidate PageVersion through the transaction mechanism rather than mutate a published replica.

### Readback

```python
page_array = handle.read_device_page((layer, head))
```

Readback is synchronous, returns a caller-owned NumPy array and verifies the checksum against the PageVersion metadata. It is rejected while a DeviceLease is active.

### Explicit device eviction

```python
handle.evict_device_page((layer, head))
```

This removes only the device cache replica. The PageVersion and its Host/Disk authoritative copies remain available and can be uploaded again later. Explicit eviction fails if a PageDeviceLease is active.

## 7. Residency policy

- Residency is indexed by `page_version_id`, not by mutable logical coordinate alone.
- Old and new versions of the same logical Page can coexist while Snapshots retain both versions.
- LRU order is maintained per resident PageVersion.
- The residency budget is measured in bytes and cannot exceed DevicePool capacity.
- LRU skips every PageVersion with an active or event-pending PageDeviceLease.
- If all resident pages are pinned, or the requested Page is larger than the residency budget, allocation fails explicitly with `DeviceOutOfMemory`; GMMR does not silently exceed the budget.
- DevicePool fragmentation can still cause OOM even if the residency byte budget has free capacity. DevicePool reports total free bytes and largest contiguous free block.

## 8. GC and retirement ordering

When `Runtime.collect_garbage()` discovers an unreachable PageVersion, it performs the following order:

1. `PageResidencyManager.retire_page_version()` marks any device replica RETIRING and requests its DeviceBuffer release.
2. `PageLifecycleManager.retire_page_version()` prevents new logical PageLeases.
3. If a PageDeviceLease is still active, its PageLease keeps the logical PageVersion alive.
4. When the caller closes the PageDeviceLease, the DeviceLease waits for or tracks its CUDA Events.
5. `PageResidencyManager.reap()` asks DevicePool to reap completed events.
6. Only after the DevicePool no longer tracks that DeviceLease does the manager close the corresponding PageLease.
7. The final PageLease release permits PageLifecycleManager to reclaim the PageVersion backing and metadata.

A cached device replica is not a strong logical root. It is invalidated by GC; only active device use temporarily retains the PageVersion through its PageLease.

## 9. Locking and ordering

- Matrix coordinate resolution, PageLease acquisition, prefetch and readback are serialized against Runtime GC with the Runtime metadata lock.
- Residency-map/LRU changes are protected by the PageResidencyManager lock.
- Physical allocation and DeviceLease/event bookkeeping remain protected by DevicePool's lock.
- Public Runtime paths acquire metadata lock before residency and lifecycle operations. DeviceLease close releases DevicePool internal locks before the manager processes the deferred PageLease.
- DevicePool completion polling is explicit; no background thread is created.

## 10. Metrics

`runtime.stats().device_residency` reports:

- capacity, resident and peak resident bytes;
- resident Page count;
- active and pending PageDeviceLeases;
- upload/readback counts and bytes;
- cache hits/misses and evictions;
- PageVersion retirement count;
- backend and device identifiers.

These metrics distinguish logical matrix size, Host working set and actual DevicePool residency.

## 11. Correctness invariants

1. A DeviceReplica maps to exactly one immutable PageVersion ID and one allocation generation.
2. Replacing a logical Page creates a new PageVersion; it does not overwrite an old resident replica.
3. A PageDeviceLease always owns both a PageLease and a DeviceLease.
4. Closing a PageDeviceLease does not release the PageLease until the DevicePool has reaped its DeviceLease.
5. A DeviceBuffer with an active or pending DeviceLease cannot be evicted or reused.
6. LRU eviction removes only a device replica, never the authoritative PageVersion.
7. GC retires the device replica before attempting logical PageVersion reclamation.
8. Readback verifies the PageVersion checksum; corruption invalidates and removes the device replica.
9. HBM residency never exceeds the configured manager byte budget, excluding external allocations made directly by other DevicePool clients.
10. Runtime close refuses active PageDeviceLeases; `close(wait=True)` waits only for already-closed leases and never silently closes open user handles.

## 12. Validation

CPU/bytearray reference tests cover:

- prefetch, cache hit and synchronous readback;
- PageVersion-to-DeviceBuffer identity and generation metadata;
- LRU eviction and reload from authoritative PageStore;
- byte-budget OOM when all pages are pinned;
- explicit eviction protection;
- Snapshot + COW coexistence;
- GC retirement while device events are pending;
- deferred logical reclamation after event completion;
- event-query failure and retry;
- checksum corruption detection;
- concurrent prefetch deduplication;
- Runtime/pool ownership and close behavior.

The current development environment is CPU-only. `BytearrayDeviceBackend` and `ManualDeviceEvent` are deterministic test primitives, not GPU simulators. `examples/page_residency_cuda.py` is provided for real CUDA hardware validation.

## 13. Next complete system milestone

The next milestone should be **Sequential GPU Streaming**, not another collection of isolated helper classes. It should consume PageResidencyManager as its storage substrate and implement one complete bounded-workset execution path:

1. derive the set/order of Pages needed by one operation;
2. ensure each Page is resident before use;
3. execute the operation on one Stream;
4. retain PageDeviceLeases until the operation's completion Event;
5. release/reuse buffers as the stream advances;
6. prove that a matrix larger than the HBM pool completes correctly without exceeding the configured device working-set budget.

Only after this sequential path is correct should transfer/compute overlap be introduced.
