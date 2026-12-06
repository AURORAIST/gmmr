# GMMR v1.1.0 — Generic Matrix Memory Runtime

GMMR is an algorithm-independent management/runtime layer for matrix-shaped
memory state. It separates logical matrix and Page semantics from physical
Host/HBM storage, immutable versions, transactions, residency and bounded GPU
execution.

**Version:** 1.2.0 · **License:** Apache-2.0 · [English](README.en.md) ·
[Specification](docs/spec/v1.2/GMMR_Specification_v1.2.md) ·
[Roadmap](docs/ROADMAP.md)

**Current release:** generic matrix CPU reference runtime + bounded Host backing
+ fixed-capacity DevicePool + DeviceLease/Event lifetime + PageVersion device
residency + sequential streaming + bounded two-slot overlapped map/update,
hardened for public use: single-sourced version, packaged entry point, CI,
verification cache, `Runtime.metrics()` and `python -m benchmarks`.

```bash
python -m pip install .
python -m gmmr --device cpu
```

Use `python -m gmmr --device cuda:0` with CUDA-enabled PyTorch for GPU execution.
The command exercises overwrite, append, dense and sparse updates, an old
Snapshot, and reduction through the installed package.

```python
import numpy as np
from gmmr import AffineOperation, Runtime

with Runtime.open() as runtime:
    state = runtime.create_matrix(np.arange(16, dtype=np.float32).reshape(4, 4))
    with state.snapshot() as before:
        result = runtime.map(AffineOperation(2, 1), state, destination=state)
        total = runtime.reduce(state).value
        previous_values = state.read(snapshot=before)
    print(total, result.report.commit_seconds)
```

`Runtime.open()` owns the DevicePool and uses automatic planning and packed
publication. The low-level Runtime constructor and the explicit executors
remain available for reproducible reference comparisons. See
[the running system](docs/standalone.md), [the architecture](docs/runtime-design.md)
and [the glossary](CONTEXT.md).

## 1. Current capabilities

| Layer | Capability | Status |
|---|---|---|
| Logical matrix | Rank-N descriptors, layout metadata, logical Page/Tiling and Region resolver | Implemented |
| Versioning | PageVersion, PageMap, SegmentVersion, Manifest and Snapshot | Implemented |
| Updates | COW transactions, overwrite, append, dense Region and sparse writes | Implemented |
| CPU storage | Immutable DiskStore backing, bounded Host PageCache and staging workspace | Implemented |
| Page lifetime | PageLease, pending publication, Snapshot-aware GC and deferred reclamation | Implemented |
| Device allocation | Fixed-capacity DevicePool, aligned suballocation and generation checks | Implemented |
| Device lifetime | DeviceLease, multi-Stream Events and deferred release | Implemented |
| Page residency | PageVersion-to-DeviceBuffer mapping, bounded device LRU, sync/async upload and readback | CPU and CUDA validated |
| Sequential streaming | Single-Stream page-wise map/reduce and atomic transaction publication | CPU and CUDA validated |
| Overlapped streaming | Pinned staging, H2D/compute/D2H streams and bounded two-slot map pipeline | CPU and CUDA validated with workload-dependent overlap |
| Algorithm adapter | MemT and other matrix-memory adapters | Not yet implemented |

## 2. Install and run CPU reference tests

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Examples:

```bash
python -m examples.abcs_quickstart
python -m examples.bounded_working_set
python -m examples.page_lifecycle
python -m examples.device_pool
python -m examples.device_lease
python -m examples.page_residency
python -m examples.sequential_streaming
python -m examples.overlapped_streaming
```

`BytearrayDeviceBackend` and `ManualDeviceEvent` are deterministic CPU test
primitives. They do not simulate CUDA execution, pinned memory, bandwidth or
physical transfer/compute overlap.

## 3. Sequential streaming

`StreamingExecutor` remains the correctness baseline. It processes one logical
Page at a time, runs one operation, waits for completion, writes output to
disk-backed transaction staging and atomically publishes the new Manifest.

```python
from gmmr import StreamingExecutor, AffineOperation, SumReducer

with StreamingExecutor(runtime) as executor:
    transformed = executor.transform(
        source, AffineOperation(scale=2.0, bias=1.0)
    )
    total = executor.reduce(source, SumReducer()).value
```

## 4. Overlapped streaming

`OverlappedStreamingExecutor` adds a fixed two-slot pipeline:

- H2D copy Stream uploads the next Page from pinned Host staging;
- compute Stream waits on the upload Event and processes the current Page;
- D2H copy Stream waits on the compute Event and copies the previous output;
- the CPU commits each completed output tile to disk-backed transaction staging;
- all output Pages become visible in one Manifest commit.

```python
from gmmr import OverlappedStreamingExecutor, AffineOperation

with OverlappedStreamingExecutor(runtime) as executor:
    result = executor.transform(
        source, AffineOperation(scale=0.75, bias=-1.5)
    )

print(result.report.overlap_enabled)
print(result.report.pipeline_depth)
print(result.report.pinned_staging_capacity_bytes)  # zero on CPU test backend
print(result.report.host_staging_capacity_bytes)
```

The pipeline depth is fixed at two. Preflight planning reserves enough
DevicePool and PageResidency capacity for two simultaneous tile contexts.
Pinned Host staging has a separate fixed byte capacity.

The overlapped executor supports page-local unary and aligned multi-input
map/update operations. `reduce()` deliberately falls back to the proven v0.9
sequential reducer path. Global dependencies, halo/neighbor access, arbitrary
gathers, streaming append and sparse update plans are not automatically made
streamable.

## 5. CUDA hardware validation

Install CUDA-enabled PyTorch and run on a working NVIDIA GPU:

```bash
python -m examples.device_lease_cuda
python -m examples.page_residency_cuda
python -m examples.sequential_streaming_cuda
python -m examples.overlapped_streaming_cuda
```

The overlapped CUDA example compares sequential and overlapped execution,
checks exact output and prints timings and resource metrics. It is a reproducible
benchmark, not a promise that overlap wins for every matrix shape.

Use `--repeats 3` for alternating-order timing comparisons. The RTX 4060
Laptop GPU results and the CUPTI device-timeline reproduction command are in
[VALIDATION.md](VALIDATION.md).

## 6. Memory accounting

The DevicePool report covers GMMR-managed device suballocations only. It does
not include CUDA context, model weights, unrelated application allocations or
unaccounted allocations created inside custom operations.

The pinned staging budget is reported separately. Custom operations must write
into the supplied output view and use only the declared `workspace_bytes`;
unaccounted full-tile GPU temporaries invalidate the bounded-pool guarantee.

## 7. Project records

- [`docs/spec/v1.2/GMMR_Specification_v1.2.md`](docs/spec/v1.2/GMMR_Specification_v1.2.md) — normative contract: invariants, public API, budgets, concurrency and persistence boundary.
- [`docs/spec/v1.2/Acceptance_Matrix.md`](docs/spec/v1.2/Acceptance_Matrix.md) — capability → implementation → test → milestone mapping.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — milestones M0–M8 and the release train.
- [`docs/archive/README.md`](docs/archive/README.md) — archived v1.0 design specifications.
- `GMMR_PROJECT_BACKUP_v1.0.0.md` — single current project design/progress backup.
- `STEP10_OVERLAPPED_STREAMING_DESIGN.md` — v1.0 pipeline architecture and invariants.
- `STEP9_SEQUENTIAL_STREAMING_DESIGN.md` — v0.9 bounded sequential execution.
- `STEP8_PAGE_RESIDENCY_DESIGN.md` — PageVersion-to-Device residency.
- `STEP7_DEVICE_LEASE_DESIGN.md` — DeviceLease and Event lifetime.
- `STEP6_DEVICE_POOL_DESIGN.md` — fixed-capacity device allocation.
- `STEP5_DESIGN.md` — Page lifecycle, Snapshot-aware GC and PageLease.
- `MILESTONE_STATUS.md` — current project status.
- `VALIDATION.md` — reproducible tests and validation boundaries.
- `CHANGELOG.md` — release history.

## 8. Current boundary

v1.0 provides a hardware-validated two-slot pipeline for page-local map/update.
The device trace confirms copy/compute overlap under a diagnostic longer
kernel. See [VALIDATION.md](VALIDATION.md) for the separate end-to-end affine
benchmark. Reduction uses the sequential path. The generic matrix runtime is
not yet integrated with MemT or another production memory algorithm.
