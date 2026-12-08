"""Public update orchestration, separate from the low-level stage executor."""
from contextlib import ExitStack
from dataclasses import dataclass

from ..adapters.contract import OperatorDescriptor
from ..adapters.update import UpdateExecutionOptions, build_update_operator
from ..core.runtime import MemoryHandle
from ..execution.page_output_plan import BoundSource
from .update_compiler import compile_snapshot_update
from .update_admission import UpdateAdmission
from .update_executor import stage_update
from .successor_hint import SuccessorHint


@dataclass(frozen=True)
class UpdateResult:
    commit: object
    execution: object


def execute_update(runtime, handle, operator, *, sources=(), options=None,
                   successor_regions=None, stream=None):
    """Execute one ordinary destination transaction and commit on success.

    Source 0 is the destination base, followed by explicit extra sources.
    Repeated objects share one snapshot. No implicit retry after failure.
    """
    if not isinstance(operator, OperatorDescriptor) or operator.kind != "update":
        raise TypeError("expected update OperatorDescriptor")
    options = UpdateExecutionOptions() if options is None else options
    if not isinstance(options, UpdateExecutionOptions):
        raise TypeError("expected UpdateExecutionOptions")
    sources = tuple(sources)
    if operator.input_count != 1 + len(sources):
        raise ValueError("operator input count includes destination base")
    for h in (handle,) + sources:
        if not isinstance(h, MemoryHandle) or h._runtime is not runtime:
            raise ValueError("all handles must belong to this Runtime")
    with runtime._execution_lock, ExitStack() as owners:
        with runtime._metadata_lock:
            runtime._ensure_open()
            for h in (handle,) + sources:
                h._ensure_open()
            tx = owners.enter_context(handle.begin_transaction())
            snapshots = {handle.object_id: tx.base_snapshot}
            for h in sources:
                if h.object_id not in snapshots:
                    snapshots[h.object_id] = owners.enter_context(h.snapshot())
            extra = tuple(BoundSource(h, snapshots[h.object_id]) for h in sources)
            descriptors = tuple(b.handle.descriptor(b.snapshot) for b in extra)
        spec, policy, kernel = build_update_operator(
            operator, tx.base_descriptor, descriptors
        )
        bound = compile_snapshot_update(spec, handle, tx.base_snapshot)
        admission = UpdateAdmission(bound, policy, extra)
        hint = (None if successor_regions is None else
                SuccessorHint.for_update(bound, successor_regions))
        report = stage_update(
            tx, admission, kernel, stream=stream, schedule=options.schedule,
            ready_window=options.ready_window, pipeline_depth=options.pipeline_depth,
            scratch=options.scratch, successor_hint=hint,
        )
        return UpdateResult(tx.commit(), report)


def stage_bound_pages(tx, spec, policy, kernel, *, sources=(), options=None, stream=None):
    """Stage a fixed-geometry full-Page subset in a caller-owned transaction.

    Unlike execute_update, this never commits. Layer barriers remain under
    the caller's control; repeated staging calls may overwrite previously
    staged payloads (e.g. a cross-object pre-copy). All reads refer to frozen
    snapshots, never the private staged state.
    """
    from ..core.transaction import Transaction
    from .update_pipeline import stage_update_pipeline

    if type(tx) is not Transaction:
        raise TypeError("expected ordinary Transaction")
    options = UpdateExecutionOptions(pipeline_depth=2) if options is None else options
    if not isinstance(options, UpdateExecutionOptions) or options.pipeline_depth != 2:
        raise ValueError("bound page staging requires depth 2")
    with tx.runtime._execution_lock:
        tx._ensure_open()
        try:
            if spec.target != tx.base_descriptor or tx.descriptor != tx.base_descriptor:
                raise ValueError("bound page staging requires fixed geometry")
            bound = compile_snapshot_update(spec, tx.handle, tx.base_snapshot)
            admission = UpdateAdmission(bound, policy, tuple(sources))
            for transition in bound.geometry.transitions():
                if transition.kind not in ("INHERIT", "PRODUCE"):
                    raise ValueError("bound page staging requires complete output Pages")
            return stage_update_pipeline(
                tx, admission, kernel, stream=stream, schedule=options.schedule,
                ready_window=options.ready_window, scratch=options.scratch,
            )
        except BaseException:
            tx._device_candidate_failed = True
            raise
