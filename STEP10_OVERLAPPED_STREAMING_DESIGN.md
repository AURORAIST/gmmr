# GMMR Step 4 — Overlapped GPU Streaming (v1.0.0)

## 1. Goal

v1.0 extends the v0.9 sequential executor with a bounded two-slot pipeline for
page-local matrix map/update operations. The target is to overlap:

- H2D upload of the next immutable input Page;
- GPU computation on the current Page;
- D2H readback of the previous Page's output.

The implementation preserves the v0.9 transaction model: outputs are written to
disk-backed candidate staging and one Manifest is published only after every
tile succeeds.

This is a performance milestone, not a new matrix semantic model. It reuses
MatrixDescriptor, PageResolver, PageVersion, Snapshot, Transaction,
PageResidencyManager, DevicePool and DeviceLease.

## 2. Execution architecture

```text
Host PageStore
     |
     v
H2D Pinned Staging Slots (bounded, 2 x number_of_inputs)
     |
     v
H2D Copy Stream  --------------------------+
     |                                     |
     | upload Event                        |
     v                                     |
PageDeviceLease                            |
     | wait_on(compute_stream)              |
     v                                     |
Compute Stream                             |
     | process_tile()                      |
     | compute Event                       |
     v                                     |
Output DeviceBuffer                         |
     | wait_on(D2H stream)                  |
     v                                     |
D2H Copy Stream                            |
     | copy_to_host_async()                 |
     | D2H Event                            |
     v                                     |
D2H Pinned Staging Slots (2 slots)          |
     | Event.synchronize()                  |
     v                                     |
Disk-backed Transaction Staging            |
     |                                     |
     +---- all tiles successful -----------+
                       |
                       v
              Atomic Manifest Commit
```

The three CUDA streams are independent:

1. `h2d_stream` performs asynchronous copies from pinned Host staging to HBM.
2. `compute_stream` waits on each input Page's upload Event and launches the
   operation.
3. `d2h_stream` waits on the output's compute Event and copies the result to
   pinned Host staging.

The executor queues H2D for tile i+1 before queuing D2H for tile i. This lets the
next upload run while tile i computes on a GPU with a shared copy engine. If
D2H enters that engine's queue first, its dependency on compute can delay the
independent upload behind it. The final Tile queues its readback during drain.

## 3. Bounded double buffering

The executor fixes `pipeline_depth=2` in v1.0. It never creates an unbounded
queue of tiles or pinned buffers.

At steady state, at most two tile contexts are in flight. Before a third tile
is launched, the oldest output's D2H Event is synchronized, its data is written
to transaction staging, and its pinned slot is released. The oldest input and
output allocations can then be reaped and reused.

For N aligned input matrices, maximum per-tile input bytes `I`, output bytes `O`,
workspace bytes `W`, and allocator alignment `A`, the preflight pool requirement
is conservatively calculated for two simultaneous slots:

\[
B_{pool} \ge \operatorname{AlignedAllocBytes}
  ([I_1,\ldots,I_N,O,W] \times 2)
\]

The PageResidency budget must hold two sets of input Pages:

\[
B_{residency} \ge 2\sum_{j=1}^{N} I_j
\]

The exact plan uses each input descriptor's maximum valid Page size and includes
allocator and dtype alignment gaps. It rejects an insufficient pool before creating an
output matrix or opening a destination transaction.

## 4. Pinned Host staging

`PinnedHostStagingPool` preallocates a fixed number of equal-sized slots.

- H2D pool: `2 * number_of_inputs` slots.
- D2H pool: `2` slots.
- CUDA mode: each slot is a pinned CPU `torch.uint8` tensor.
- CPU reference mode: each slot is a bytearray; this validates slot ownership
  and byte bounds, but does not emulate pinned memory or CUDA overlap.

A staging lease cannot be returned to the pool until its associated transfer
Event is complete. The PageResidencyManager retains H2D staging in the device
replica record and releases it after the upload Event completes. The DevicePool
retains each Host transfer buffer before submission. The executors also retain
the owning staging lease, including when recording a completion Event fails.
The executor returns a D2H slot after synchronizing its Event and writing the
borrowed Host view into transaction staging. If synchronization fails, recovery
checks completion before the slot can be recycled.

Pinned staging has its own explicit capacity and is not counted as HBM. The
DevicePool remains the bound for allocations managed by GMMR on the device.

## 5. Async transfer and Page residency

`DeviceLease.copy_from_host_async()` and `copy_to_host_async()` delegate to
backend-specific transfer methods and automatically attach completion Events
to the lease.

`TorchCudaBackend` requires contiguous pinned CPU `torch.uint8` buffers and
uses `non_blocking=True` copies on the requested stream.

`PageResidencyManager.lease_page_async()`:

1. Acquires the logical PageLease under the Runtime metadata lock.
2. Reuses a valid replica or reads and checksum-validates the PageVersion.
3. Allocates a DeviceBuffer from DevicePool.
4. For CUDA, copies the payload into a pinned H2D slot and enqueues H2D.
5. Marks the replica `UPLOADING`, attaches the upload Event to the DeviceLease
   and records the staging lease.
6. Returns a PageDeviceLease coupling logical and physical lifetimes.
7. Only after the upload Event completes does PageResidencyManager transition
   the replica to `VALID` and release its pinned H2D staging slot.

The compute stream calls `PageDeviceLease.wait_ready_on(compute_stream)`.
A synchronous reader encountering an asynchronously uploaded replica must
synchronize the upload Event before reading it.

## 6. Lease and Event ordering

For each input Page:

- upload Event is recorded on H2D stream;
- compute stream waits for upload Event;
- `PageDeviceLease.use_on(compute_stream)` records the compute completion Event;
- closing the PageDeviceLease requests deferred release;
- the logical PageLease remains held until all DeviceLease Events complete.

For each output buffer:

- compute Event is recorded on compute stream;
- D2H stream waits on that Event;
- D2H copy is enqueued and a D2H Event is attached;
- output DeviceLease and DeviceBuffer are closed with deferred release;
- allocation is reusable only after both compute and D2H Events complete.

Workspace allocations are protected by the compute Event and can be released
after computation completes.

No stream may use a buffer after its lease is closed. No allocator operation may
reuse a suballocation while any tracked Event remains incomplete.

## 7. Transaction and failure behavior

The output is never published tile-by-tile.

- Each completed D2H tile is copied from pinned staging into the transaction's
  disk-backed staging workspace.
- The destination Manifest is committed once, after all tiles finish.
- Both executors capture the input Snapshots at one Runtime metadata observation
  point. If Manifest publication succeeds and transaction cleanup then fails,
  the report records a committed result and its `cleanup_errors`.
- If an operation, H2D/D2H transfer, staging write, or concurrent destination
  commit fails, the transaction is rolled back.
- Outstanding Events are synchronized before their pinned staging slots can be
  be reused.
- DevicePool allocations with pending Events remain reserved even when the
  Python-side buffer/lease has requested close.

If Event query/synchronization fails, cleanup is fail-closed: pinned or device
memory is not recycled unless completion can be established.

## 8. API

```python
from gmmr import OverlappedStreamingExecutor, AffineOperation

with OverlappedStreamingExecutor(runtime) as executor:
    result = executor.transform(
        source,
        AffineOperation(scale=0.75, bias=-1.5),
        destination=None,
    )

print(result.report)
```

v1.0 currently fixes `pipeline_depth=2`; other depths are rejected rather than
silently applying an unvalidated memory formula.

`OverlappedStreamingExecutor.reduce()` deliberately delegates to the v0.9
sequential reducer. General reducers may contain global dependencies or return
host partials that synchronize the GPU. An asynchronous reducer contract is a
separate extension and is not claimed by v1.0.

## 9. Metrics

`StreamingExecutionReport` now includes:

- `overlap_enabled`: true only when using the CUDA backend;
- `pipeline_depth`: 2 for the overlapped executor;
- `d2h_bytes`: bytes copied from DevicePool to Host output staging;
- `host_staging_capacity_bytes` / `host_staging_peak_bytes`: total fixed H2D +
  D2H staging capacity and peak leased capacity in both backends;
- `pinned_staging_capacity_bytes` / `pinned_staging_peak_bytes`: the same values
  only when the CUDA backend actually uses pinned Host memory (zero in CPU tests).

Existing fields continue to report processed input/output bytes, H2D bytes,
device evictions, DevicePool peak allocation, Page residency peak, transaction
generation and elapsed wall time.

The report's DevicePool bytes do not include CUDA context, model weights,
unrelated CUDA allocations or unaccounted allocations inside a custom
operation. Custom operations must write into supplied output/workspace views
and declare all scratch through `workspace_bytes`.

## 10. Supported operations and limits

v1.0 overlapped path supports:

- page-local unary maps;
- aligned multi-input page-local maps;
- transactional creation of a new output matrix;
- COW update of an existing destination, including source-equals-destination.

The reducer path remains sequential.

The executor does not automatically make arbitrary matrix algorithms streamable.
Cross-Page halo/neighbor access, global normalization, arbitrary gathers,
dynamic append, sparse write plans and operations requiring the entire matrix
simultaneously need a richer AccessPlan or an algorithm-specific adapter.
No mathematical dependency is silently removed to force overlap.

## 11. Validation

CPU tests use BytearrayDeviceBackend and non-pinned staging. They validate:

- two-slot plan accounting and early rejection of insufficient capacity;
- output correctness for unary and two-input transforms;
- bounded DevicePool allocation;
- H2D/D2H lease copy APIs on the synchronous backend;
- fixed staging capacity and slot reuse;
- same-source/destination COW and old Snapshot stability;
- rollback after a tile failure;
- no leaked DeviceLease or deferred DevicePool allocation.

These tests validate the pipeline ownership and transaction protocol, not GPU
concurrency.

The real CUDA example is `examples.overlapped_streaming_cuda`. It compares
sequential and overlapped transforms, checks exact output, and records timing,
pool peak, residency peak and transfer metrics. [VALIDATION.md](VALIDATION.md)
includes the RTX 4060 Laptop GPU benchmark and device activity traces.

## 12. Next work

After v1.0 hardware validation, the next work should be driven by measured
bottlenecks rather than additional abstractions:

1. measure Host Page reads, submission and transaction writeback for small Tiles;
2. tune staging slot size and transfer batching;
3. add asynchronous reduction only if its query semantics justify it;
4. add richer cross-Page AccessPlan dependencies and memory adapters.
