# GMMR Validation Record

## v1.2.0 — current reproducible result

- `python -m unittest discover -s tests` → 228 tests, 226 passed, 2 skipped
  (PyTorch/CUDA unavailable on this host).
- `python -m pyflakes gmmr` → clean.
- `python -m gmmr --device cpu` → `STANDALONE RUNTIME A/B/C PASSED`.
- `python -m build --wheel` → `gmmr-1.2.0-py3-none-any.whl`.
- `python -m benchmarks --run scan --size-mib 16 --repeats 2` writes JSON under
  `benchmarks/results/`; the first record is committed there.

CUDA numbers below are historical runs from the v1.1.0 host and are not
reproduced by CI. They are kept as evidence, not as a current gate.

## v1.1.0 standalone runtime

On the CPU test host, the full suite collected 211 tests. 210 passed and the
CUDA-only case was skipped. All 11 standalone conformance cases passed in the
CUDA environment, including native overlap and a logical Page larger than the
device pool. The suite covers out-of-order import with complete coverage,
append and resize, sparse changes, mixed Page layouts, hidden candidates,
storage rejection, release of unused packs, corruption checking and conflicts
both before opening an output transaction and at commit.

On the RTX 4060 Laptop GPU with PyTorch 2.0.1+cu118, the standalone API imported
and transformed a 4 GiB float32 matrix under a 1 GiB DevicePool. All 256 output
Pages matched the reference. The earlier Snapshot's first and last Pages were
still readable, the reduction returned `351834057211904.0`, and after closing
the Snapshot, collection released the old 4 GiB pack. The transform reported
exactly 4 GiB of candidate payload writes and 4 GiB of published payload.

The matched 16 MiB affine benchmark used a 64 KiB DevicePool, 64 × 64 logical
Pages, the same dual-slot execution path, exact output verification and five
alternating pairs on this machine. It excludes source import and reference
readback from the reported transform time.

| Storage path | Median transform | Median commit | Backing files after the transform |
|---|---:|---:|---:|
| Per-Page staging and publication | 9.866 s | 3.683 s | 2,048 |
| Packed candidate publication | 2.601 s | 0.058 s | 2 |

Both paths stayed within 64 KiB in the DevicePool. The packed path achieved
3.79× the logical throughput on this workload. The benchmark measures the
storage and publication path under the same GPU configuration.

## v1.0.0 baseline

## Windows CUDA validation

The hardware checks ran on an NVIDIA GeForce RTX 4060 Laptop GPU with driver
610.91 in WDDM mode, PyTorch 2.0.1+cu118 and CUDA 11.8. The CUDA driver reported
one asynchronous copy engine. The independent copy-engine control overlapped
each copy direction with a kernel and recorded zero simultaneous three-way
overlap.

The 16 MiB float32 affine case used a 2048 × 2048 matrix, 64 × 64 Pages and
the same 64 KiB DevicePool capacity for both executors. Each run used a fresh
Runtime, checked exact output and moved 16 MiB in each direction. Timings
include transform, transaction staging and Manifest commit. They exclude
source creation and reference output comparison. The three unprofiled pairs
alternated execution order.

| Executor | 3 unprofiled times (s) | Median (s) | Logical throughput (MiB/s) | Live DevicePool peak in the final run |
|---|---|---:|---:|---:|
| Sequential | 10.140, 8.324, 8.937 | 8.937 | 1.79 | 48 KiB |
| Two-slot | 10.316, 10.386, 8.832 | 10.316 | 1.55 | 64 KiB |

The median throughput ratio was 0.866× on this configuration. The two-slot
run had a 64 KiB pinned staging capacity. The trace recorded distinct
H2D/compute/D2H streams and zero copy/compute timestamp intersection for
this small-Tile affine workload. The GPU kernels themselves totaled roughly
2 ms across the 1,024 Tiles.

The separate diagnostic inserted a longer synthetic kernel at the start of
each Tile. Before the submission-order fix, the three streams showed zero
device overlap with this diagnostic. Queuing the next upload before the prior
readback produced approximately 0.442 ms of H2D/compute overlap and 0.368 ms of
D2H/compute overlap across 64 Tiles. The sequential diagnostic recorded zero
overlap and the dual-slot diagnostic recorded zero three-way overlap. These
are intersections of CUPTI device timestamps, with exact H2D and D2H byte
totals checked for each range.

The current regression suite includes the v0.9.1 correctness checks for both
executors, the copy submission order, H2D Event-recording failure, and D2H
wait recovery. Mixed-dtype workspace and Event/transaction cleanup remain
part of the same bounded execution path.

Reproduce the unprofiled benchmark on CUDA:

```powershell
python -m examples.overlapped_streaming_cuda --repeats 3
```

Reproduce the device trace in Windows x64 with the CUDA 12.6 CUPTI DLL:

```powershell
$cupti = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\extras\CUPTI\lib64\cupti64_2024.3.2.dll'
python -m examples.overlapped_streaming_cuda --cupti-dll $cupti --trace-output cuda-device-trace.json
```

## Original CPU-only submission

## Environment

- Python: 3.13.5
- NumPy: installed
- PyTorch: 2.10.0+cpu
- CUDA availability: false
- CUDA device count: 0
- CPU device backend: `BytearrayDeviceBackend`
- CPU staging backend: fixed bytearray slots

## Results

| Check | Result |
|---|---|
| Python compile check | PASS |
| Full regression suite | PASS — 177 tests |
| A/B/C quickstart | PASS |
| Bounded working-set example | PASS |
| Page lifecycle example | PASS |
| DevicePool example | PASS |
| DeviceLease example | PASS |
| Page residency example | PASS |
| Sequential streaming CPU example | PASS |
| Overlapped streaming CPU example | PASS |
| CUDA overlapped example | SKIP — CUDA unavailable |
| Wheel build | PASS — `gmmr-1.0.0-py3-none-any.whl` |
| Wheel isolated install | PASS |
| ZIP extracted regression suite | PASS — 177 tests |
| ZIP extracted CPU overlap/sequential examples | PASS |
| ZIP archive cleanliness | PASS — 59 files; no build, egg-info, bytecode, temp or log artifacts |

## Step 4 coverage

- fixed-size H2D and D2H staging slots;
- PageResidency replica remains `UPLOADING` until its manually controlled upload Event completes, then transitions to `VALID`;
- PageResidency upload staging remains leased until that Event completes;
- DevicePool lease keeps D2H staging strongly referenced until all tracked Events complete;
- bounded staging slot acquisition/release and reuse;
- DeviceLease asynchronous H2D/D2H API round-trip on synchronous test backend;
- AccessPlan two-slot input residency and DevicePool capacity accounting;
- early rejection when the pool fits one slot but not two;
- unary and two-input overlapped-map output correctness;
- source-equals-destination COW and old Snapshot stability;
- tile failure rollback without partially publishing destination Manifest;
- DevicePool allocation and PageResidency budgets remain bounded;
- no active DeviceLease or deferred allocation remains after successful/failing CPU tests.

## What CPU results establish

The CPU reference backend validates pipeline scheduling, bounded slot ownership,
Event API wiring, DevicePool allocation accounting, COW publication, rollback,
and cleanup. It does not emulate CUDA scheduling.

## What remains unverified

The current environment is CPU-only. The following have NOT been verified on
real GPU hardware:

- pinned Host allocation and lifetime on the actual CUDA runtime;
- non-blocking H2D/D2H behavior;
- independent CUDA Stream scheduling;
- Event dependencies across the three streams;
- physical overlap of H2D, compute and D2H;
- numerical correctness of the pipeline under real asynchronous execution;
- measured throughput or speedup;
- total process GPU memory outside DevicePool.

## Hardware validation command

On a CUDA-enabled host:

```bash
python -m pip install -e .
python -m examples.overlapped_streaming_cuda
```

The example compares sequential and overlapped paths on the same matrix shape,
checks exact numerical output, checks DevicePool and PageResidency bounds, and
prints GPU model, PyTorch/CUDA version, elapsed times, speedup, transfer bytes
and staging metrics.

The benchmark uses a 2048 x 2048 float32 matrix (16 MiB), 64 x 64 Pages
(16 KiB each), and a 64 KiB DevicePool. The two-slot minimum is 64 KiB for one
input and one output Page in each slot. This is a hardware validation workload,
not a result measured in the current sandbox.


## Final package hashes

Wheel SHA-256:

`df95edce941ee17670707178336217f2e69ba1db6c29230d55cef9eaf229b770`

The final source ZIP was extracted into a clean directory and its full 177-test
suite and CPU overlap/sequential examples were rerun successfully.
