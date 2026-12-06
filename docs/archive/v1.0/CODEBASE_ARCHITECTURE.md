# GMMR Codebase Architecture — 1.0.1.dev0

## 1. Product boundary

GMMR V1 is an independently installable **Python library/runtime**, not a
remote service. Applications such as MemT or an SGLang integration call the
library in-process. A service/RPC wrapper may be added later, but it is not a
V1 prerequisite.

The intended experience is similar to using an inference framework: the
application supplies its memory description and algorithm-specific semantics;
GMMR owns logical versions, physical residency, resource admission, data
movement, execution lifetime and publication.

## 2. Current package layout

```text
gmmr/
├── core/
│   ├── descriptor.py       # MatrixDescriptor, LayoutDescriptor
│   ├── region.py           # logical rectangular regions
│   ├── page_resolver.py    # logical Region -> Page fragments
│   ├── metadata.py         # PageKey, PageVersion, PageMap, Manifest, SegmentVersion
│   ├── metadata_store.py   # in-memory object/manifest/page-version indexes
│   ├── snapshot.py         # immutable read-version pinning
│   └── lifecycle.py        # PageLease, pending publication, deferred GC
│
├── transactions/
│   └── transaction.py     # COW update, candidate construction, commit/rollback
│
├── storage/
│   ├── catalog.py          # Replica and ReplicaCatalog
│   ├── checksum.py         # Page payload checksums
│   ├── host.py             # HostStore allocations
│   ├── disk.py             # immutable file-backed Page replicas
│   ├── cache.py            # byte-bounded Host LRU
│   ├── page_store.py       # Host cache + backing-store coordinator
│   └── staging.py          # disk-backed transaction staging
│
├── resources/
│   ├── backends.py         # bytearray and Torch CUDA allocation/transfer backends
│   ├── pool.py             # fixed-capacity DevicePool and DeviceBuffer allocator
│   ├── lease.py            # DeviceLease and asynchronous-use tracking
│   ├── page_lease.py       # joint logical PageLease + physical DeviceLease
│   ├── events.py           # completion-event abstraction
│   ├── residency.py        # PageVersion -> HBM replica manager
│   └── pinned_staging.py   # bounded pinned-Host transfer slots
│
├── execution/
│   ├── plan.py             # TileAccess and byte-bounded AccessPlan
│   ├── operations.py       # operation protocol, dtype helpers, Affine/Add
│   ├── reducers.py         # reducer protocol and exact/typed SumReducer
│   ├── executor.py         # sequential executor, result and report types
│   ├── overlap.py          # bounded two-slot H2D/compute/D2H executor
│   └── streaming.py        # compatibility re-exports for old import paths
│
├── runtime.py              # Runtime orchestration
├── memory.py               # MemoryHandle façade
├── errors.py               # shared error hierarchy
└── __init__.py              # package-level exports
```

The old flat implementation paths (`gmmr.device_pool`, `gmmr.streaming`,
`gmmr.storage`, etc.) are compatibility re-export modules. New internal imports
should use the domain packages. This preserves existing imports while making
the intended dependency direction visible.

## 3. Responsibility boundaries

| Boundary | Owns | Must not own |
|---|---|---|
| `core` | Logical matrix identity, Page/version metadata, Snapshot and Page lifecycle | CUDA pointers, Stream scheduling or algorithm-specific kernels |
| `transactions` | Candidate construction, COW updates, commit/rollback and publication cleanup | Device allocation policy or algorithm-specific compute |
| `storage` | Host/Disk Page payloads, replica catalog, cache and transaction staging | Logical publication policy or GPU execution order |
| `resources` | Physical allocation, Lease/Event lifetime, Page residency and pinned staging | Matrix algorithm semantics or arbitrary operator scheduling |
| `execution` | AccessPlan, tile operation contract, sequential/overlapped execution | Authoritative logical versions or storage metadata |
| `runtime.py` | Construction and coordination of the managers; public MemoryHandle | Becoming the implementation of every manager |
| `adapters` (future) | Describe algorithm memory/operator semantics and supply compute callbacks | Reimplementing Page storage, DevicePool, Lease or transactions |

## 4. Current public surface versus intended public surface

### Present in the code

- `Runtime(...)`, `create_matrix`, `create_empty_matrix`, `open_matrix`,
  `delete_matrix`, `stats`, `collect_garbage`, `close`.
- `MemoryHandle.descriptor`, `snapshot`, `read`, `iter_pages`,
  `begin_transaction`, device-page access methods.
- `Transaction.write`, `write_sparse`, `overwrite`, `append`, `read`,
  `commit`, `rollback`.
- `StreamingExecutor.transform` and `reduce`.
- `OverlappedStreamingExecutor.transform` for page-local map/update; `reduce`
  falls back to the sequential path.

### Defined by the Interface Specification but not yet implemented as a stable API

- `Runtime.open(config)` and a validated `RuntimeConfig`.
- Adapter and Backend registration/selection.
- `create_matrix(..., adapter=...)` and a formal MemoryAdapter SPI.
- Adapter-driven operator registration and `Transaction.execute(...)`.
- A semantic execution graph and general Plan Compiler/Planner.
- A Runtime Dispatcher that advances general dependency graphs.
- General async task handles with `query`, `wait`, `cancel` and status.
- Stable resource, Page and replica status query APIs.

The target API is specified in
[`GMMR_Interface_Specification_v1.0.md`](architecture/GMMR_Interface_Specification_v1.0.md).
The current code must not be described as already implementing these missing
interfaces.

## 5. Current oversized implementation modules

The package-level reorganization is complete. Sequential execution, pool
backends, storage components and MemoryHandle have been separated into clearer
modules. Several managers still combine multiple responsibilities and should
be split without changing semantics:

| File | Approx. LOC | Next split boundary |
|---|---:|---|
| `resources/pool.py` | 778 | Allocator and DeviceBuffer/DevicePool lifecycle |
| `resources/residency.py` | 650 | PageResidencyManager sync/async state, eviction and accounting |
| `transactions/transaction.py` | 529 | Update staging vs candidate publication/commit; only if the boundary stays simple |
| `execution/executor.py` | 503 | Sequential executor lifecycle vs per-task helper state |
| `execution/overlap.py` | 479 | Pipeline orchestration vs pending-tile lifecycle, if it reduces coupling |

Do not split files merely to reduce line counts. Split only when the resulting
module has one clear owner and a smaller import surface.

## 6. Public API stability policy

The package root currently exports some low-level types for compatibility,
including Page metadata, DevicePool, DeviceLease and residency objects. These
are implementation-facing interfaces, not all intended for ordinary users.

The next API pass should classify exports into:

1. **Stable user API:** Runtime, RuntimeConfig, MemoryHandle, descriptors,
   Snapshot, Transaction, adapter contracts, high-level operations/results and
   documented errors.
2. **Advanced API:** explicit DevicePool/Backend configuration, low-level
   residency and custom execution hooks.
3. **Internal API:** Page/Replica records, lifecycle bookkeeping, allocator
   records, transfer tickets and dispatcher state.

Existing root imports should be retained through a deprecation window. New
internal imports must not depend on compatibility shims.

## 7. Invariants that the refactor must preserve

- Published PageVersions are immutable; updates write Candidate state.
- A Snapshot pins one Manifest generation for its entire lifetime.
- Commit's root switch is the linearization point; cleanup after publication
  must not turn a successful commit into an apparent retryable failure.
- Page leases and Device leases outlive all DMA/Kernel Events that can access
  their payloads.
- A physical allocation is not reused while any old lease/event can reference
  it.
- HBM Page eviction does not delete the logical PageVersion.
- AccessPlan accounts for all in-flight inputs, outputs and declared workspace.
- The overlapped path must preserve sequential numerical semantics and
  Snapshot consistency.
- CPU protocol tests are not evidence of physical CUDA overlap.
