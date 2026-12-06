# GMMR Step 3 — Sequential GPU Streaming (v0.9.0)

## 1. Goal

v0.9.0 adds the first complete bounded-workset execution path on top of the
v0.8.0 PageResidencyManager. It processes a matrix one logical Page at a time
using a single execution Stream and reuses a fixed DevicePool. The matrix may be
larger than the DevicePool because the complete matrix is never materialized in
HBM by the executor.

The release provides two execution forms:

1. **Tile map/update:** one or more aligned input matrices are read page by page;
   a caller-supplied operation writes one output tile into a preallocated DevicePool
   buffer; the output is copied to disk-backed transaction staging; all output
   Pages are published together through one Manifest commit.
2. **Tile reduction/query:** a caller-supplied reducer consumes one input Page at
   a time and combines a small host-side accumulator. The reference `SumReducer`
   implements a full-matrix sum without assembling the matrix.

This is a sequential correctness milestone, not an overlapped transfer/compute
engine.

## 2. Architecture

```text
MemoryHandle / fixed Snapshot(s)
              |
              v
          AccessPlan
   lazy Page coordinate iterator
   per-tile input/output/scratch bytes
   preflight HBM + residency budget check
              |
              v
      StreamingExecutor
       one CUDA Stream
              |
       +------+------+
       |             |
       v             v
  input Pages    output/scratch
  PageDeviceLease DevicePool buffers
       |             |
       +------+------+
              v
       process_tile(...)
              |
       completion Events
              |
       wait before reuse
              |
       output readback (one tile)
              |
       Transaction.write(Region, tile)
              |
       disk-backed staging
              |
       one atomic Manifest commit
```

The executor uses existing v0.8 mechanisms rather than duplicating them:

- `PageResidencyManager` resolves and materializes immutable PageVersions;
- `PageDeviceLease` protects the logical PageVersion and physical allocation;
- `DeviceLease` and CUDA Events protect the actual GPU use;
- `DevicePool` allocates output and operation workspace buffers;
- `Transaction` stages output tiles and atomically publishes the result.

## 3. AccessPlan

`AccessPlan` is a lazy description of the tile sequence. It does not store a
Python list containing every Page coordinate.

For a page-local map it records:

- input MatrixDescriptors;
- output MatrixDescriptor;
- tile count and traversal order;
- maximum bytes for each input Page;
- maximum output Page bytes;
- operation workspace bytes;
- PageResidency cache budget;
- DevicePool capacity and alignment;
- minimum pool capacity required for the simultaneously-live tile buffers.

All input matrices must have the same logical shape and `page_shape`. Output
must preserve shape and `page_shape`; output dtype may differ. Tile coordinates
are generated in the first input descriptor's `layout.axis_order`.

For each tile, the plan calculates exact boundary Page sizes. Before creating an
output matrix or beginning a transaction, it checks:

```text
sum(input Page bytes) <= PageResidency capacity
sum(input Page bytes) + output Page bytes + workspace bytes
    + required alignment gaps <= DevicePool capacity
```

The alignment calculation is exact for sequential allocations from a fresh,
unfragmented linear pool. Existing fragmentation and unrelated external pool
allocations can still cause a runtime allocation failure; that failure is
reported and the destination transaction is rolled back.

## 4. Operation contract

A page-local operation implements:

```python
class MyOperation:
    workspace_bytes = 0

    def process_tile(self, inputs, output, workspace, tile, stream):
        # Read inputs; write into the preallocated output view.
        # Use workspace only for declared scratch bytes.
        return None
```

The executor preallocates output and declared workspace from the same DevicePool.
The callback must write into the supplied output view and return `None`.

Built-ins:

- `AffineOperation(scale, bias)`: `output = input * scale + bias`, using in-place
  operations on the provided output view;
- `AddOperation()`: elementwise addition of two page-aligned inputs.

Custom operations must not allocate unaccounted full-tile GPU temporaries. Such
temporaries live outside DevicePool and invalidate the claim that the operation's
GPU working set is bounded by the plan. Any scratch that the operation needs
must be declared in `workspace_bytes` and accessed through the supplied workspace
view. Kernel-internal registers/shared memory are not DevicePool allocations.

## 5. Map/update execution

`StreamingExecutor.transform(sources, operation, destination=None,
output_descriptor=None)` performs:

1. Open stable Snapshots for all inputs.
2. Resolve descriptors and build/preflight AccessPlan.
3. Create an empty output matrix shell (when no destination is supplied), or
   begin a COW transaction on the supplied destination.
4. For each tile, acquire PageDeviceLeases for the matching input coordinates.
5. Allocate output and optional scratch buffers from DevicePool. The residency
   manager may evict only unleased cached Page replicas to make room.
6. Obtain typed views and call `process_tile` on the single execution Stream.
7. Record completion Events through the leases and wait at the tile boundary.
8. Read back only the completed output tile and call `Transaction.write()` for
   that tile's logical Region.
9. Release temporary output/workspace allocations before advancing.
10. Commit one new Manifest after all tiles complete.

If any tile fails, all active leases are closed safely and the transaction is
rolled back. A newly-created output shell is removed. If the destination is an
existing matrix, its published root remains unchanged. If another writer commits
concurrently, the final root compare-and-swap fails with `TransactionConflict`;
GMMR does not publish a partially computed result.

The source may equal the destination. The executor reads from a fixed Snapshot
and writes a COW candidate version. The source Snapshot and transaction base
Manifest must match at transaction start.

## 6. Reduction/query execution

A reducer implements:

```python
class MyReducer:
    workspace_bytes = 0

    def initial(self): ...
    def consume_tile(self, page, workspace, tile, stream): ...
    def combine(self, accumulator, partial): ...
    def finalize(self, accumulator): ...
```

`SumReducer` is provided as a reference implementation. It accumulates partial
sums in float64 on the host and does not assemble the full matrix. A custom
reducer may use declared DevicePool workspace; its `consume_tile` must return a
host-side partial result before the input lease is released.

## 7. Memory bound

For page-local map with N input matrices, the planned live DevicePool set per
tile is:

```text
one Page replica per input
+ one output tile buffer
+ declared operation workspace
+ allocator alignment gaps
```

After the operation's completion Event is confirmed, input leases can close and
temporary output/workspace buffers can be reused. PageResidency may retain
unleased input replicas in its LRU, but it must evict them before a new allocation
would exceed the pool capacity. The current implementation does not use
multi-stream overlap; only one tile's output and declared workspace are live at
a time.

The report includes:

- tiles planned and processed;
- input and output bytes processed;
- declared workspace per tile;
- minimum planned pool capacity and actual pool capacity;
- peak DevicePool allocated bytes observed during the operation;
- peak Page residency bytes;
- H2D upload bytes and device evictions;
- maximum Host output tile and transaction-staging tile sizes;
- elapsed time and transaction generation.

`peak_pool_allocated_bytes` covers allocations made from the GMMR DevicePool.
It does not include CUDA context memory, model weights, unrelated allocations,
or unaccounted allocations made inside a custom operation.

## 8. Current supported computation class and limits

v0.9.0 supports:

- unary page-local transforms;
- aligned multi-input page-local transforms;
- page-wise reductions with a caller-defined accumulator;
- same-shape transactional updates, including source-equals-destination COW.

It does not automatically make every matrix algorithm streamable. Operations
with cross-page dependencies, halo/neighbor reads, global normalization, arbitrary
sparse gathers, dynamic append, or an algorithm that requires the full matrix at
once need a richer AccessPlan/reducer or algorithm-specific adapter. The manager
must not silently change the mathematics to force such operations into the
page-local interface.

v0.9.0 also deliberately uses synchronous tile boundaries: H2D materialization,
compute completion and output readback are completed before the next tile is
advanced. Pinned Host staging, asynchronous transfer queues, double buffering and
transfer/compute overlap belong to the next performance milestone.

## 9. Validation

The CPU reference tests use `BytearrayDeviceBackend`. They validate the same
DevicePool allocation, PageResidency, lease, transaction and tile scheduling
contracts, but they are not a CUDA simulator.

The v0.9 test suite includes:

- lazy AccessPlan generation and layout traversal;
- preflight rejection when one tile cannot fit;
- matrices larger than the DevicePool;
- full matrix affine update and sum query;
- two-input addition;
- rank-3 boundary Pages;
- output dtype conversion;
- declared operation/reducer workspace;
- strict pool alignment accounting;
- destination COW and old Snapshot stability;
- rollback on tile failure;
- concurrent destination commit conflict;
- zero-sized matrices.

`examples/sequential_streaming_cuda.py` is the real-GPU hardware smoke test. It
uses a 1 MiB matrix and 64 KiB DevicePool. The current development environment
has CPU-only PyTorch, so this CUDA example can only report SKIP here; it must be
run on a CUDA-enabled machine before claiming hardware validation.

## 10. Next milestone

The next complete milestone is overlapped streaming: pinned Host staging,
separate copy/compute streams, event dependency graph, bounded double buffering,
and end-to-end performance measurement. It must preserve the exact v0.9
correctness and memory-bound invariants. Algorithm adapters and MemT integration
follow after the sequential and overlapped generic execution paths are stable.
