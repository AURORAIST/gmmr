# Design and contribution scope

This document fixes *what this repository claims* and *what it does not*. It is
the reference for the paper and for the public release: every later change
should either strengthen one of the claims below or stay out of scope.

## Thesis

Existing LLM serving systems manage **request or prefix caches**. Agent sessions
need **durable, mutable, bounded session state**. MemT makes session state a
first-class scheduling resource instead of a best-effort cache entry.

The unit of management is the session, not the request. A session owns latent
state across turns, has a committed boundary, can be evicted and restored, and
must not silently change meaning when that happens.

## The mismatch with current systems

1. **Unit.** Prefix/KV caches (HiCache, vLLM APC, LMCache, Mooncake) key on
   token prefixes and treat entries as immutable and disposable. An agent
   session is mutable, owned by one client at a time, and its state is part of
   the answer, not an optimisation: losing it is a correctness failure, not a
   slow path.
2. **Cost.** Offloading native KV costs O(context) bytes to move and restore, so
   capacity elasticity degrades exactly when contexts get long. Elastic session
   capacity requires a state whose size does not grow with the conversation.
3. **Layer.** Application memory frameworks (MemGPT-style paging, retrieval or
   summarisation memories) sit above serving and have no capacity, SLO or
   durability contract. Serving systems sit below them and have no notion of
   committed session state. The layer in between is empty.

## Contributions

**C1. A placement abstraction for heterogeneous session state.**
A session can hold native KV, a latent recurrent state, or only the
acknowledged tokens. Evicting it is one decision over
`RESIDENT / EXACT_RESTORE / OFFLOAD / RECOMPUTE`, with a component reporting
measured per-token costs and an expected return probability
(`memt_sglang/runtime/placement.py`). The decision surface is shared by all
state kinds; storage backends stay behind it.

**C2. An online policy whose default inverts the obvious rule.**
Under capacity pressure, keeping KV for a session that was already evicted is a
net loss: the restore is O(context) and the session may not return. The policy
therefore persists memory-only for spilled sessions and keeps KV for resident
or short-context ones (`runtime/policy.py`). The rule is derived from measured
capture/restore/prefill costs and reuse probability, not from a token
threshold. This is a design finding, not a tuning trick: it defines where KV
retention is worth its cost.

**C3. A protocol that makes eviction and restart semantically safe.**
Committed boundaries, digest-checked delta continuation, an explicit
`degraded` answer when KV was dropped, and durable per-session skip markers
across process restarts (`runtime/control.py`, `runtime/session_kv.py`). The
client always knows whether it must resend a prefix or may send only new
tokens. Cache-style best effort is not enough once state is part of the answer.

**C4. A substrate for O(1) session snapshots.**
Latent state is captured with one device-to-host copy, staged in host memory,
written asynchronously, and restored locally before falling back to the shared
file (`runtime/snapshots.py`, `runtime/session_kv.py`). Snapshot and KV writes
are separated so a create waits for the small memory snapshot, not an unrelated
O(context) KV fsync. Per-rank storage backends (`file`, `gmmr`) and bounded
retention keep the directory finite.

**C5. The model enabler, kept behind the abstraction.**
A small trained memory block gives a fixed-size, exactly restorable state
(`docs/ADAPTED_CHECKPOINTS.md`). The serving contract does not require a
particular backbone: the same placement, protocol and storage paths drive a
stock KV session and a latent-state session. The contribution is the resource
abstraction; the memory block is how it becomes cheap.

## What this is not

- Not a new attention kernel, KV compression scheme, or scheduler for a single
  sequence.
- Not "faster than HiCache on every workload". In the resident short-context
  case p50 is slightly worse; at 16 resident sessions it is parity or mixed.
  Those rows define the operating envelope, they are not hidden.
- Not a replacement for prefix caching. Residency still benefits from it; the
  claims are about what happens when the working set does not fit.

## Positioning

| line of work | unit | semantics | what it does not provide |
| --- | --- | --- | --- |
| prefix/KV cache (HiCache, APC) | token prefix | best-effort, immutable | session ownership, commits, durable state |
| KV store/offload (LMCache, Mooncake) | block/prefix pool | best-effort transfer | O(1) state, eviction/restore contract |
| instance migration (ServerlessLLM-style) | engine instance | checkpoint/restore | per-session placement at turn granularity |
| agent memory (MemGPT-style) | application records | lossy retrieval | capacity, SLO, serving integration |
| recurrent/compressed state (Mamba/GDN, KV compression) | model internals | fixed or reduced state | multi-tenant capacity policy, protocol |
| **this work** | **session** | **durable, mutable, bounded** | — |

## Falsifiable claims

| claim | design question | evidence |
| --- | --- | --- |
| H1 capacity elasticity | at fixed GPU memory and a p95 SLO, how many more sessions fit when state is O(1) instead of KV-sized? | sweep sessions vs context, compare memory-only, KV offload, recompute |
| H2 inversion | is KV retention for spilled sessions ever net-positive? | measured cost model plus end-to-end goodput |
| H3 quality under a bounded state | what does the latent state cost in task quality, and how does that scale with state budget? | **blocked:** bundled adaptations ship an untrained memory block; harness is `tools/experiments/e4b_recall.py` |
| H4 safety | can eviction and restart change an answer silently? | `tools/experiments/verify.py` contract checks |

H1/H2 have single-GPU evidence today; H3 is the open question that decides
whether "bounded" is a feature or a limitation, and H4 is implemented and
tested.

H3 status: the two bundled adapted checkpoints initialize the memory block to
(near) zero (`f_down` is exactly zero, `g_down` std is 1e-3), so a memory-only
session behaves like a context-free model. The first run of `e4b_recall` shows
KV and replay answering 3/3 while memory-only answers 0/3, with and without
eviction. This is a checkpoint limitation, not an eviction bug: the state round
trip is exact, but there is no trained state to round-trip. No memory-only
quality claim can be made until a trained block exists.

## Operating envelope

- **Strong:** long context, sessions greater than resident slots, capacity
  pressure, session returns within the reuse horizon. p50 and tail both drop
  because the turn no longer replays the context.
- **Neutral:** resident short-context sessions (8k), where HiCache's stateless
  batch prefill is competitive; throughput still favours MemT.
- **Weak:** one-shot requests with no session identity; nothing here applies.

## What would falsify the thesis

- The latent state cannot preserve agent-task quality at a useful size; then
  memory-only becomes a latency trick and the durable-state claim weakens.
- KV offload becomes cheap enough at scale (very fast interconnect, large host
  tiers) that O(1) state stops mattering; then the placement abstraction still
  holds but its payoff shrinks.
- Real agent traces are dominated by short, disposable sessions; then prefix
  caching is sufficient.

## Roadmap

1. **Positioning (this document).** Freeze the claims; make docs and code say the
   same thing.
2. **Quality.** Define exact versus bounded precisely; produce the
   quality/capacity curve (H3). This is the gating experiment for the thesis.
3. **Scale.** At least a 7B-class backbone, tensor parallelism, 100+ sessions,
   real agent traces.
4. **Baselines.** LMCache, Mooncake, vLLM APC, HiCache, stateless.
5. **Artifact.** Public repository, adapted-checkpoint path or weights, CI
   (`ruff`, unit tests, `verify`), one-command reproduction.
6. **Paper.** Systems framing (MLSys/OSDI-class): abstraction, policy,
   protocol, substrate; evaluation follows the claims above.

## Code map

| concept | module |
| --- | --- |
| placement decision | `memt_sglang/runtime/placement.py` |
| online retention policy | `memt_sglang/runtime/policy.py` |
| session/KV capture and restore | `memt_sglang/runtime/session_kv.py` |
| snapshots, staging, async writes | `memt_sglang/runtime/snapshots.py` |
| control plane and degradation | `memt_sglang/runtime/control.py` |
| worker session table | `memt_sglang/runtime/worker_sessions.py` |
| contract checks | `tools/experiments/verify.py` |
| capacity experiments | `tools/experiments/p1_pressure.py` |
