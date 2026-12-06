# GMMR

GMMR is an algorithm-independent management/runtime layer for matrix-shaped
memory state. It separates logical matrix and Page semantics from physical
Host/HBM storage, immutable versions, transactions, residency and bounded GPU
execution.

- [Quickstart (Chinese README)](https://github.com/gmmr-project/gmmr/blob/main/README.md)
- [Normative specification](spec/v2.0/GMMR_Specification_v2.0.md)
- [Acceptance matrix](spec/v2.0/Acceptance_Matrix.md)
- [Roadmap](ROADMAP.md)
- [API reference](api.md)

## Guarantees

1. Published `PageVersion` objects are immutable.
2. A commit is a single compare-and-swap publication point.
3. Snapshots are GC roots; old versions stay readable until closed.
4. Device memory comes from a fixed-capacity pool; leases and events own lifetime.
5. Budgets cover every managed allocation; exceeding one fails explicitly.

## Non-goals (v2.0)

Async/out-of-order reduction (Q9), multi-process writes to one durable
directory, arbitrary DAG dependency scheduling, and real-CUDA re-validation on
this host (`cuda-pending`). See the specification §12.2 for the exact boundary
and the roadmap for when each gap is reconsidered.
