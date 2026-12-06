# Step 4 Design Notes — Bounded Working Set

## Problem

Step 3's HostStore retained every PageVersion payload in process memory. The
logical page abstraction therefore did not yet provide a bounded physical
working set.

## Decision

Keep the existing logical/version model unchanged. Add a byte-bounded LRU
residency layer over a complete file-backed PageVersion tier.

- PageVersion remains the immutable data identity.
- PageMap and Manifest continue to define logical visibility.
- DiskStore is the complete backing copy for every committed PageVersion.
- PageCache decides which pages are resident in HostStore.
- Eviction removes only the Host replica; it never deletes the backing Page.
- A cache miss reloads the exact PageVersion from DiskStore and verifies its
  content checksum before returning it.
- Transaction dirty pages use a separate temporary staging workspace, not the
  resident cache, so a large update does not accumulate all dirty arrays in RAM.
- `iter_pages()` gives callers a streaming read API; `read()` remains a
  convenience API that allocates the requested output region.

## Correctness invariants

1. Every published PageVersion has a backing replica before its Manifest can be
   published.
2. Eviction never changes PageMap, PageVersion identity, or Snapshot visibility.
3. A cache hit returns a checksum-verified copy of the exact PageVersion.
4. A cache miss loads the exact immutable version from backing storage.
5. Missing or checksum-corrupt Host cache copies are discarded and recovered
   from the authoritative backing replica; recovery is counted.
6. The sum of PageCache resident Page payload bytes never exceeds the configured
   budget (except `None`, which means unlimited).
7. A Page larger than the budget is never inserted into Host cache.
8. Transaction staging does not retain all modified Page arrays in a Python
   dictionary; staged payloads are file-backed.
9. Synchronous cache reads copy the resident payload while holding the cache
   lock, preventing concurrent LRU eviction during the copy.
10. A failed transaction removes its unpublished backing files and metadata.
11. Old PageVersions remain available while old Snapshots may refer to them.
12. Streaming reads and transaction writes resolve Page fragments lazily.
13. PageMap lookup uses binary search over its immutable sorted tuple.

## Why this is the right next abstraction

The same separation will later map to:
- DiskStore -> SSD / persistent host tier
- HostStore -> pinned host-memory pool
- PageCache -> HBM residency manager
- PageStore -> tier-aware page movement and routing

The current code validates the semantics on CPU before introducing CUDA
asynchrony and device-specific allocation rules.


## Observed LRU behavior

The included 1 MiB / 64 KiB example performs a complete sequential scan. It
reports zero cache hits because the scan is larger than the resident capacity
and each newly loaded Page displaces a Page that will not be revisited during
that pass. This is expected for plain LRU, not a correctness failure. Scan-aware
admission, prefetch, and transfer batching are intentionally deferred rather
than added without a measured workload requirement.
