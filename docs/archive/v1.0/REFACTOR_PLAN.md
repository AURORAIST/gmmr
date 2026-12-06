# GMMR Code Refactor Plan — From Runtime Prototype to Usable Framework

## Goal

Deliver an independently installable and directly usable matrix-memory runtime
library. The application should describe its memory and operator semantics;
GMMR should hide Page allocation, HBM admission, residency, DMA/Events,
transaction publication and resource reclamation.

V1 remains a library. Do not introduce RPC, a daemon, distributed storage,
multi-GPU coordination or learned scheduling before a concrete use case needs
them.

## Phase 0 — Reconcile the source of truth (done in 1.0.1.dev0)

- Start from v0.9.1 for the latest sequential correctness and transaction code.
- Bring in v1.0.0 pinned staging and overlapped streaming.
- Preserve dtype promotion, exact integer reduction, coherent input Snapshot
  capture and post-CAS cleanup reporting.
- Merge the regression suites and add a mixed-dtype overlapped regression.
- Result: 187 CPU tests pass.

## Phase 1 — Establish package boundaries (first pass done)

- `core`: logical data model, Snapshot and Page lifecycle.
- `transactions`: COW updates, candidate construction and publication.
- `storage`: Host/Disk page payloads, replica catalog, cache and staging.
- `resources`: DevicePool, backend implementations, Lease/Event and residency.
- `execution`: AccessPlan, sequential and overlapped execution.
- Keep top-level compatibility re-exports while moving internal imports to the
  domain packages.

The package boundaries are present. Sequential execution, CPU/CUDA pool
backends, storage components and MemoryHandle have been split into focused
modules. The old import paths remain as compatibility re-exports.

## Phase 2 — Split large modules without changing behavior

Completed in this pass:

1. Split sequential execution into planning, operations, reducers and executor.
2. Split Bytearray/Torch CUDA backends from the DevicePool allocator.
3. Split storage into catalog, checksum, HostStore, DiskStore, PageCache and
   PageStore coordinator.
4. Split MemoryHandle from Runtime orchestration.
5. Split PageDeviceLease from PageResidencyManager.

Remaining recommended order:

1. Split `resources/residency.py` sync/async upload state and eviction only if
   the resulting interfaces remain smaller and explicit.
2. Split `transactions/transaction.py` only if candidate construction and
   commit/recovery can be separated without creating a dependency maze.
3. Split `execution/overlap.py` only if pending-tile ownership can be isolated
   without hiding Event/Lease lifetimes.

After each move: preserve compatibility imports, run the full CPU suite, build
and install a wheel, and run the affected examples. Do not combine this phase
with behavior changes.

## Phase 3 — Freeze the user-facing API

Implement the already-specified interface, rather than inventing a second one:

- `Runtime.open(config)` and a validated `RuntimeConfig`;
- backend selection and ownership rules;
- `create_matrix(..., adapter=...)` and `open_matrix`;
- formal `MemoryAdapter`/Operator contracts;
- stable `MemoryHandle`, Snapshot and Transaction methods;
- resource usage and status queries;
- consistent sync/async completion and error semantics.

Do not expose DeviceBuffer, raw CUDA pointers or PageResidencyManager in the
ordinary quickstart. Keep them available as advanced APIs.

## Phase 4 — Add the minimum Adapter SPI

The Adapter describes, but does not reimplement:

- memory descriptor and layout;
- read/write/preserve/update regions;
- legal decomposition axes and dependencies;
- numerical policy and accumulation requirements;
- workspace and minimum working set;
- operator callbacks and output coverage.

Start with one real adapter (MemT) and one simple reference adapter. Do not add
speculative graph compilers, schedulers or plugin systems before an Adapter
requires them.

## Phase 5 — General execution planning and dispatch

Only after a concrete Adapter requires it, implement the specified layers:

- semantic task/dependency representation;
- decomposition legality checks;
- Working Set Plan and atomic resource admission;
- immutable ExecutionPlan;
- Runtime Dispatcher and completion state machine.

The current page-wise AccessPlan remains the supported baseline until this
work is implemented. Halo, cross-Page dependencies, global reductions,
gather/scatter and streaming append must be declared unsupported rather than
silently treated as page-local.

## Phase 6 — Framework acceptance and release

- CPU conformance and fault-injection tests;
- real CUDA allocation, transfer, Event and overlap validation;
- Nsight trace for H2D/compute/D2H overlap;
- exact output/state comparison with the source algorithm;
- installable wheel tested in an isolated environment;
- stable API docs, quickstart, examples and resource-accounting docs;
- explicit persistence/recovery guarantees.

## Definition of done

A new algorithm can be integrated by implementing its Adapter and compute
callbacks, without modifying GMMR Core, Storage, Resource or Transaction
Manager. The framework must expose enough metrics to audit memory residency,
transfer volume, peak working set, transaction status and execution latency.
