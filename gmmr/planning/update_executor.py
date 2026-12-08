"""Serial managed update execution for independent fixed-geometry Pages.

The caller owns the transaction and snapshots. No publication occurs here.
Geometry changes require a separate transaction preparation protocol.
"""
from ..core.transaction import Transaction
from ..errors import ResourceBudgetExceeded
from ..execution.page_output_executor import execute_page_tile
from .update_admission import UpdateAdmission


def stage_update(tx, admission, kernel, *, stream=None):
    """Stage changed Pages; leave inherited Pages untouched.

    kernel(inputs, output, workspace, tile, stream, transition) must write
    every output element, honoring declared write and preserve regions,
    without changing inputs or retaining borrowed views. This is a trusted
    adapter contract, not a proof of kernel semantics.
    """
    if type(tx) is not Transaction or not isinstance(admission, UpdateAdmission):
        raise TypeError("expected ordinary Transaction and UpdateAdmission")
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    with tx.runtime._execution_lock:
        admission.bound.validate_transaction(tx)
        if tx.descriptor != tx.base_descriptor or tx._staged_pages.keys():
            raise ValueError("update execution requires a pristine transaction")
        if admission.output != tx.base_descriptor:
            raise NotImplementedError("geometry-changing execution is not yet supported")
        try:
            summary = admission.preflight()
            for transition, plan in admission.iter_page_plans():
                tile = plan.tile(transition.coordinate)
                reason = admission.obstruction(tile)
                if reason is not None:
                    raise ResourceBudgetExceeded(
                        f"Update Page {tile.coordinate} blocked: {reason}"
                    )

                def invoke(inputs, output, workspace, tile, stream):
                    return kernel(inputs, output, workspace, tile, stream, transition)

                execute_page_tile(tx, plan, transition.coordinate, invoke, stream=stream)
            return summary
        except BaseException:
            tx._device_candidate_failed = True
            raise
