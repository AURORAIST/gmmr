# GMMR

GMMR is an algorithm-independent management/runtime layer for matrix-shaped
memory state. It separates logical matrix and Page semantics from physical
Host/HBM storage, immutable versions, transactions, residency and bounded GPU
execution.

- [Quickstart (Chinese README)](../README.md)
- [Normative specification](spec/v1.2/GMMR_Specification_v1.2.md)
- [Acceptance matrix](spec/v1.2/Acceptance_Matrix.md)
- [Roadmap](ROADMAP.md)
- [API reference](api.md)

## Guarantees

1. Published `PageVersion` objects are immutable.
2. A commit is a single compare-and-swap publication point.
3. Snapshots are GC roots; old versions stay readable until closed.
4. Device memory comes from a fixed-capacity pool; leases and events own lifetime.
5. Budgets cover every managed allocation; exceeding one fails explicitly.

## Non-goals (v1.2)

Crash consistency, multi-process sharing, arbitrary operator auto-decomposition
and cross-object atomic publication. See the specification for the exact
boundary and the roadmap for when each gap closes.
