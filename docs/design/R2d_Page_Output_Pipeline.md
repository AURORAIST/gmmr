# R2d — Bound-transaction two-slot pipeline (experimental)

This is not a new allocator or replacement for the existing map executor.
The ordinary OverlappedStreamingExecutor owns its transaction and publishes
it on return. MemT needs one transaction across multiple memory layers, so
execute_page_output_pipeline reuses the existing asynchronous residency,
DeviceLease events, PinnedHostStagingPool and packed staging without committing.

A tile owns immutable input leases, a private output allocation and optional
workspace. H2D uses a separate stream; the caller compute stream waits on
upload events. D2H waits on output compute events and writes into a fixed
staging slot. The first output readback is queued after the next tile is
submitted (avoids prematurely blocking the copy engine). At most two tiles
are live; the oldest is fenced, staged and retired before a third is
admitted. Each call drains, including selected-page calls for one model layer.
A CUDA implementation can overlap work but actual overlap is not measured.

Admission conservatively charges two maximum tile footprints (including
per-allocation alignment overhead), two input sets, fixed pinned upload and
output slots, and the pageable source/output working window. The CPU backend
charges bytearray staging to pageable Host. No cross-tile sharing assumed.
This estimate is not a reservation or whole-process bound. Fragmentation,
other owners, metadata and storage pressure can still cause failure. Explicit
pipeline requests reject insufficient budget, rather than silently changing
the execution mode. Existing serial path is unchanged.

Transaction blocks read/write/commit while the pipeline owns candidate
buffers. Any error poisons the whole transaction; rollback retries cleanup
after stream fencing. The caller must keep source snapshots and external
operands alive and use the chosen compute stream. No external callback
reentrancy or parallel direct device-pool operations. A fatal CUDA fence or
existing residency upload cleanup failure can leave resources reserved;
no guarantee of recovery from a broken device. Query-only execution and
model scratch admission are not included.

Focused CPU ownership tests were added, not executed here. CUDA numerical
conformance and transfer overlap remain unverified.
