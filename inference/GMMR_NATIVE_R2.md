# R2b — MemT head-aligned decomposition

GMMR dependency: research/r2-device-candidate at
1f91f0550316982e97eb899addec34782a028603. This branch preserves the
R1 reference backend and adds a planning-only integration.

Use the existing flat slot geometry, but choose page_bytes equal to
4*K*V for uniform FP32 heads. HeadPagePolicy checks that no Page crosses
head boundaries, that all heads have identical geometry, and that the
destination matches the declared layout. It binds a whole source head
to each full output Page and passes an explicitly supplied scratch bound
to GMMR PageOutputPlan. It refuses a mismatched layout rather than guessing
a smaller K dependency.

The native MemT staged implementation already separates heads. Preserve
the original sample-start snapshot read, WY recurrence, final normalization
and output projection. R2c still needs to connect real source/output leases
to kernels with destination pointers. A concrete workspace bound must
account for projection tensors, token/chunk-dependent WY scratch, accumulated
read outputs and other concurrently live storage; this module does not
supply a made-up numerical value. The state update plan is not an end-to-end
forward budget or a query plan.

No change to the default MemoryRuntime path. No execution or CUDA conformance
claim; GMMR package and repository are unavailable in the local sandbox.


## R2c implementation checkpoint

GMMR dependency: research/r2-device-candidate commit
40d36e6ad1d63c8e8e5f62f0e2d737460916ddb8.

The shared state-scan kernels now have a default-on STORE_SNAPS constexpr.
The new prepared-head entry point passes distinct dense h0 and ht pointers
and sets STORE_SNAPS=False, so neither intermediate matrix snapshots nor
an indirect address table are needed for one head. Existing callers keep
the previous default. Both Qwen (fused and nonfused) and DeepSeek nonfused
recurrences are exposed. The entry point uses the original recurrence,
not a new numerical algorithm.

GMMRMemoryStep writer.write_native_head stages one whole head using the
same input Snapshot, candidate Transaction and declared coverage. A failure
invalidates the step. Callers must supply prepared, contiguous, single-head
operands from the trusted existing writer/chunk plan on the same stream.
No per-head final-state Torch allocation is performed by the scan itself.
This is a native state-update primitive, not a complete native forward:
MemoryRuntime still uses the R1 reference route; query residual, projection,
WY preparation, output normalization and all external operand lifetimes
remain to be wired. A zero managed scan workspace is not an end-to-end
HBM budget; internal kernel resources and external tensors are not included.
No numerical equivalence, CUDA performance or integration execution result
has been established. The next step must connect actual model preparation
and residual execution before implementing overlap.
