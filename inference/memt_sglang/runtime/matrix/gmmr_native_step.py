"""R2c: stage one native recurrent head in the existing MemoryStep."""

from memt_sglang.runtime.matrix.coverage import covers
from memt_sglang.runtime.matrix.gmmr_head_plan import build_head_commit_plan


def stage_prepared_head(writer, matrix_id, prepared, *, stream=None, read_callback=None):
    """Write one head into its existing candidate, without committing the slot.

    The caller supplies already prepared, stream-ordered model operands.
    This primitive manages state input/output only. The rest of the model
    forward remains the caller's responsibility.
    """
    from gmmr.execution.page_output_executor import execute_page_tile
    from memt_sglang.models.common.gmmr_head_scan import launch_prepared_head

    step = writer.step
    step._ensure_active()
    try:
        if step._writer is not writer:
            raise ValueError("Writer is not the active candidate")
        backend = step.pool
        region = backend.contract.descriptors[matrix_id].region
        if (
            not covers(writer.plan.writes, region)
            or not covers(step.access.writes, region)
            or not covers(step.access.reads, region)
        ):
            raise ValueError("Native head exceeds declared access")
        if any(r.matrix_id == matrix_id for r in writer.written):
            raise ValueError("Head already written in this step")
        head = backend._heads[matrix_id]
        source = step._source
        snapshot = step._readers[source].snapshot
        # The scan itself allocates no explicit global scratch tensor.
        # Prepared operands, Triton internal resources, residual and model
        # temporaries are NOT accounted for by this zero workspace value.
        plan = build_head_commit_plan(
            backend, source, snapshot, writer.target, writer.transaction,
            workspace_for_head=lambda mid, shape: 0,
        )
        coordinate = (head.start // (head.rows * head.columns),)
        def kernel(inputs, out, workspace, tile, active_stream):
            if len(inputs.pages) != 1 or workspace is not None:
                raise RuntimeError("Native head plan requires exactly one input Page")
            shape = (head.rows, head.columns)
            source_view = inputs.pages[0].view(shape)
            if read_callback is not None:
                read_callback(source_view)
            launch_prepared_head(prepared, source_view, out.view(shape))
        tile = execute_page_tile(writer.transaction, plan, coordinate, kernel, stream=stream)
        writer.written.append(region)
        return tile
    except BaseException:
        step._failed = True
        raise
