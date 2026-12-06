# GMMR Step 2.4 — Fixed-Capacity DevicePool

## 1. Goal

Add a bounded, contiguous device-memory region and a suballocator that gives
GMMR explicit control over its own HBM allocations.

This step is deliberately smaller than a GPU execution runtime. It establishes
the allocation contract and can be tested without a physical GPU.

## 2. Architecture

```text
                  DevicePool(capacity_bytes)
                              |
                   one backing allocation
                              |
               +--------------+--------------+
               |                             |
          Free Ranges                  Allocated Ranges
          (offset, bytes)               DeviceBuffer
                                             |
                                  +----------+----------+
                                  |          |          |
                              offset      length    generation
```

The real backend allocates one contiguous `torch.uint8` CUDA tensor for the
whole pool. GMMR suballocates slices of this backing tensor; individual
DeviceBuffer allocations do not call `cudaMalloc` or `torch.empty` again.

## 3. Allocation policy

- Algorithm: pool-aligned first-fit over a sorted free-range list.
- Default pool alignment: 256 bytes; it applies to every suballocation.
- Configure a larger pool-wide alignment when a backend or kernel requires it.
- The backend reserves padding and aligns the logical pool base to at least
  256 bytes, so offsets are aligned in the actual device address space.
- On allocation, a free range is split into prefix / allocated range / suffix.
- On release, adjacent free ranges are coalesced.
- Allocations never move. Therefore existing DeviceBuffer offsets remain stable.
- If total free bytes are sufficient but the largest contiguous free range is
  too small, allocation fails with `DeviceOutOfMemory`; no implicit compaction
  or relocation is attempted.

This keeps the allocator deterministic and avoids introducing data movement
before PageVersion-to-device residency and DeviceLease semantics exist.

## 4. DeviceBuffer identity and stale-handle protection

Every successful allocation receives:
- `pool_id`
- `allocation_id`
- `byte_offset`
- `byte_length`
- monotonically increasing `generation`
- optional `owner` label for diagnostics

The generation is incremented for every allocation, including when a previously
freed offset is reused. Every read/write/view/release operation validates the
allocation ID, generation, offset and length against the active allocation
table. A stale handle therefore cannot silently access a new allocation that
happens to occupy the same offset.

`DeviceBuffer.close()` is idempotent and returns the range to the free list.
`DevicePool.close()` refuses to release the backing allocation while any
DeviceBuffer remains active.

## 5. Backend contract

### TorchCudaBackend

- Imports PyTorch lazily.
- Requires an available CUDA device.
- Allocates exactly one contiguous CUDA `uint8` backing tensor of the configured
  pool capacity.
- DeviceBuffer typed views are slices/reinterpreted views into that tensor.
- `write()` and `read()` are synchronous host/device copies in this step.
- Closing the pool synchronizes the selected CUDA device before dropping the
  owning tensor.

The configured capacity is a GMMR-owned logical pool budget. PyTorch's caching
allocator and CUDA context may retain driver-visible reserved memory after the
pool tensor is released; this is not another live GMMR DeviceBuffer allocation.

### BytearrayDeviceBackend

This is a deterministic CPU test backend. It uses a bytearray as the backing
region and exercises the same allocator, alignment, generation, read/write,
view, and release logic. It is not a GPU performance simulator.

## 6. API

```python
import numpy as np
from gmmr import DevicePool

pool = DevicePool(1024 * 1024 * 1024, device="cuda:0")
try:
    buffer = pool.allocate(4096, owner="tenant-a")
    try:
        buffer.write(np.zeros(1024, dtype=np.float32))
        tensor = buffer.view("float32", (1024,))
        assert tensor.numel() == 1024
        raw = buffer.read()
    finally:
        buffer.close()
    print(pool.stats())
finally:
    pool.close()
```

CPU-only allocator tests:

```python
from gmmr import BytearrayDeviceBackend, DevicePool

pool = DevicePool(
    4096,
    backend=BytearrayDeviceBackend(),
    alignment=256,
)
with pool.allocate(1024, owner="test") as buffer:
    buffer.write(b"hello")
    assert buffer.read(5) == b"hello"
pool.close()
```

A Typed views include common integer / floating-point types and `bfloat16`.
The CUDA backend returns a native `torch.bfloat16` tensor; because NumPy has no
built-in `bfloat16`, the bytearray test backend exposes the same two-byte
representation as `uint16`.

`DeviceBuffer.view()` is a raw view. The caller must not release the buffer
while the view is being used. Only the synchronous `write()` / `read()` copies
are lifecycle-safe in this step. Do not submit asynchronous kernels or DMA that
use the view until Step 2.5; if experimenting outside this contract, synchronize
the relevant CUDA work before releasing the buffer.

## 7. Metrics

`DevicePool.stats()` reports:
- configured capacity and current allocated/free bytes;
- peak allocated bytes;
- active allocations and cumulative allocation/free counts;
- free-range count and largest contiguous free range;
- external fragmentation (`free_bytes - largest_free_block`);
- backend and device identifiers.

These metrics distinguish true capacity exhaustion from fragmentation.

## 8. Correctness invariants

1. Every active allocation is fully contained in the backing pool.
2. Active allocations never overlap.
3. Every allocated offset satisfies its requested alignment.
4. Allocated bytes plus free bytes equal configured capacity while the pool is open.
5. Free ranges are disjoint, sorted and maximally coalesced.
6. An allocation can only be released by its owning pool and matching generation.
7. Reusing an offset always creates a new generation and allocation ID.
8. Buffer read/write ranges cannot cross allocation boundaries.
9. A pool cannot close while allocations remain active.
10. The real backend owns one backing CUDA tensor; suballocation does not allocate
    a separate CUDA tensor per Page.

## 9. Boundaries and next step

This step implements the pool and synchronous buffer access only. It does not
yet implement:
- PageVersion-to-DeviceBuffer residency mapping;
- DeviceLease / GPU Page pinning;
- CUDA Stream or Event tracking;
- asynchronous H2D / D2H transfer;
- pinned Host staging;
- GPU kernel execution or numerical equivalence.

The next step is Step 2.5: introduce DeviceLease and event-aware lifetime so a
DeviceBuffer cannot be reused while an asynchronous transfer or kernel is still
using its memory.
