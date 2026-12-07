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
