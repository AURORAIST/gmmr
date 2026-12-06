# GMMR Step 2.1–2.3 — Page Lifecycle Management

## 1. Scope

This step implements the CPU-reference lifecycle contract required before
introducing CUDA allocations and asynchronous DMA:

1. Logical reachability: whether a PageVersion is still referenced by a live
   MemoryObject root or an active Snapshot.
2. Pending publication: whether a newly created PageVersion belongs to a
   transaction/create operation that has not yet published its Manifest.
3. Physical use: whether an operation currently holds a PageLease on the
   PageVersion.

These are independent dimensions. A Snapshot is not a physical pin, and a
physical lease is not a logical reference.

## 2. Lifecycle state

```text
                 collect_garbage()
 LIVE --------------------------------------> RETIRING
  ^                                               |
  | new lease allowed                             | lease_count > 0
  |                                               v
  |                                         wait for last lease
  |                                               |
  |                                               | lease_count == 0
  |                                               v
  |                                          RECLAIMING
  |                                               |
  |                                      backing + metadata removed
  |                                               v
  +------------------------------------------ UNREGISTERED

Pending publication is an independent protection count:
- pending_count > 0: GC must not retire the PageVersion.
- publication succeeds: release pending protection; Manifest becomes a root.
- publication fails: remove private storage and forget the unpublished version.

LRU eviction is separate from PageVersion retirement:
- it removes only a Host cache replica;
- it does not remove Disk backing or PageVersion metadata;
- an atomic EVICTING reservation prevents a concurrent PageLease from racing
  with physical cache eviction.
```

## 3. Root tracing and GC

`Runtime.collect_garbage()` runs under the Runtime metadata lock.

Strong roots:
- every current `ObjectRecord.published_manifest_id`;
- every Manifest referenced by an active Snapshot;
- every PageVersion with a pending-publication protection count.

Reachability:
- root Manifest -> SegmentVersion -> PageMap -> PageVersion.

The Manifest `parent_manifest_id` is a historical/weak link, not a strong data
reference. Retaining the full parent chain would prevent old versions from
being reclaimed. A future explicit history-retention policy can add selected
historical Manifest roots.

Sweep:
- remove unreachable Manifest metadata;
- remove SegmentVersions not referenced by a root Manifest;
- retire unreachable PageVersions;
- reclaim a PageVersion immediately if no PageLease exists;
- otherwise mark it RETIRING and defer physical deletion until the final lease
  closes.

A lease can continue reading its immutable PageVersion while it is RETIRING.
New leases are rejected after retirement begins.

## 4. PageLease API

```python
lease = handle.lease_page((layer, head), owner="gpu-kernel")
try:
    page = lease.read()       # returns a caller-owned NumPy copy
    submit_work(page)
finally:
    lease.close()
```

Or use a context manager:

```python
with handle.lease_page((0, 0), owner="prefetch") as lease:
    page = lease.read()
```

`PageLease` protects the PageVersion from both:
- PageCache LRU eviction while the lease is active;
- Snapshot-aware GC reclamation after its Manifest is no longer a root.

The CPU reference backend performs synchronous reads. A CUDA backend must hold
the same lease until its completion CUDA Event reports completion, not merely
until DMA is submitted.

## 5. Concurrency and ordering

- Snapshot open and root publication are serialized against GC by the Runtime
  metadata lock.
- Transaction commit is serialized against GC from candidate PageVersion
  creation through root CAS and pending-reference release.
- Matrix creation is serialized against GC until its initial Manifest becomes
  the Object root.
- PageLease acquisition and LRU eviction use an atomic EVICTING reservation.
  A racing acquisition waits until eviction finishes, then either leases the
  live PageVersion or observes that it has entered RETIRING.
- PageLifecycleManager releases its internal lock before invoking storage
  reclamation callbacks, avoiding lifecycle-lock / PageCache-lock inversion.

## 6. Correctness invariants

1. A current Object root always keeps its Manifest, SegmentVersion and all
   PageVersions reachable through its PageMap.
2. An active Snapshot keeps its exact Manifest and all its PageVersions alive.
3. A pending PageVersion cannot be collected before publish or rollback.
4. Once a PageVersion enters RETIRING, no new PageLease can be acquired.
5. A PageVersion with an active Lease cannot be physically reclaimed.
6. A PageLease prevents the corresponding resident Host replica from LRU
   eviction; if all cache entries are leased, new reads bypass cache admission.
7. Closing the final Lease triggers deferred reclamation.
8. Releasing a Lease twice is harmless.
9. Failed initial creation and failed transaction publication remove all
   unpublished backing files and lifecycle records.
10. GC is idempotent and never deletes a PageVersion reachable from a current
    root, active Snapshot, or pending publication.
11. Host LRU eviction removes only a cache replica, never the authoritative
    backing PageVersion.
12. Runtime close is rejected while Snapshots, PageLeases, pending publications,
    or deferred reclamations remain active.

## 7. Metrics and API

`Runtime.stats()` adds:
- `active_page_lease_count`
- `pending_page_version_count`
- `retiring_page_version_count`
- `gc_run_count`
- `gc_total_reclaimed_page_versions`

`Runtime.collect_garbage()` returns `GCReport`:
- `active_root_manifests`
- `manifests_removed`
- `segments_removed`
- `page_versions_reclaimed`
- `page_versions_deferred`
- `pending_page_versions`

## 8. Boundaries

This step is a CPU/NumPy correctness reference. It does not yet implement:
- CUDA/HBM allocations;
- CUDA stream/event integration;
- pinned Host DMA staging;
- asynchronous transfer cancellation;
- cross-process reference tracking or crash recovery.

For CUDA integration, the PageLease must be attached to a transfer/compute
completion event and released only after that event completes. Device buffer
leases will be a physical-allocation-specific layer built on this PageVersion
lifecycle contract.
