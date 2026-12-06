# GMMR Change Log

## v1.2.0 — Public release hardening

- Fixed `PageCache` spinning forever when every resident Page was pinned; the
  cache now serves only replicas it admitted. `HostStore.create_host_replica`
  remains available as a raw primitive.
- Enforced the storage budget on the non-packed Page path.
- Counted metadata identities once in the budget; PageMap entries are
  references and are no longer double counted.
- Reported real staging disk usage, including intermediate extents left by
  repeated rewrites of the same candidate Page.
- Recorded cleanup failures from overlapped execution in `cleanup_errors`
  instead of swallowing them.
- `Runtime.close()` reports every blocker in one `RuntimeCloseError` and stays
  usable for a retry; `__exit__` no longer masks the original exception.
- A failed `Transaction` constructor no longer leaks its base Snapshot.
- Single-sourced `gmmr.__version__`, Apache-2.0 package metadata, CUDA and dev
  extras, a console entry point, `py.typed`, and a CI workflow.
- Added a bounded checksum verification cache (Host, Disk and region paths),
  `Runtime.metrics()`, and `python -m benchmarks` for reproducible results.

## v1.1.0 — Standalone matrix runtime

- Added a default Runtime entry point, installer smoke command and resource budget.
- Publish sealed candidate extents directly and keep new output objects private until publish.
- Execute independent logical Regions, including grouped Pages and oversized logical Pages.
- Added transactional resize with preserved overlap and explicit fill values.
- Verified A/B/C workflows, a matched CUDA storage comparison, and a 4 GiB CUDA matrix.

## v1.0.0 — Step 4 Overlapped GPU Streaming

- Added fixed-capacity `PinnedHostStagingPool` with leased slots and separate
  H2D/D2H staging budgets.
- Added lease-checked asynchronous H2D and D2H copy methods to DevicePool and
  DeviceLease.
- Added CUDA backend non-blocking pinned-memory transfers on explicit Streams.
- Added `PageResidencyManager.lease_page_async()` and retained upload staging
  until the H2D Event completes.
- Added synchronous-reader protection when a Page replica is still uploading.
- Extended AccessPlan with fixed pipeline-depth accounting and two-slot
  PageResidency/DevicePool preflight.
- Added `OverlappedStreamingExecutor` with independent H2D, compute and D2H
  Streams, bounded two-slot scheduling and Event-based dependencies.
- Kept output writeback in disk-backed transaction staging and retained one
  atomic Manifest publication.
- Added explicit overlap and pinned-staging metrics to StreamingExecutionReport.
- Added CPU reference example, real-CUDA sequential-vs-overlap benchmark and
  tests for staging ownership, async copy APIs, COW, rollback and pool bounds.
- Carried v0.9.1 numeric, Snapshot, reducer partial and commit fixes into v1.0.
- Queue the next H2D before the dependent D2H, and retain transferred Host
  buffers through Event recording and synchronization failures.
- Verified overlap on the RTX 4060 Laptop GPU with a longer-kernel diagnostic.
  Reduction remains on the sequential path. See VALIDATION.md for the affine
  benchmark.

## v0.9.0 — Step 3 Sequential GPU Streaming

- Added lazy, byte-accounted AccessPlan and page-wise map/reduce execution.
- Added single-Stream execution, output/workspace buffers, rollback and atomic
  Manifest publication for matrices larger than the DevicePool.
- Added CPU reference and optional CUDA examples.

## v0.8.0 — Runtime-integrated PageVersion Device Residency

- Added PageResidencyManager, DeviceReplicaInfo, PageDeviceLease, bounded device
  LRU, upload/readback, checksum verification and GC retirement.

## v0.7.0 — DeviceLease / CUDA Event Lifetime

- Added DeviceLease, multi-Stream Event tracking, deferred release and DevicePool.reap().

## v0.6.0 — DevicePool

- Added fixed-capacity DevicePool, aligned suballocation, generations, metrics
  and deterministic BytearrayDeviceBackend.

## v0.5.0 — Page Lifecycle

- Added PageLease, pending publication protection, Snapshot-aware GC, deferred
  reclamation and LRU pin protection.

## v0.4.0 — Bounded Host Working Set

- Added immutable DiskStore backing, byte-bounded Host PageCache and disk-backed
  transaction staging.
