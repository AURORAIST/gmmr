"""R3.1 live PageVersion-aware selection over independent semantic output Pages.

This is a bounded ready-window scheduler for an existing bound transaction,
not a new executor or allocator. Only policies whose output Pages are
independent and whose callback is order-independent may opt in.
"""

from dataclasses import dataclass
from itertools import islice
from time import perf_counter

from ..errors import ResourceBudgetExceeded
from ..execution.compute_scope import DeviceComputeScope, ScratchLifetimePlan

from ..execution.page_output_executor import _validate, execute_page_tile
from .resource_availability import observe_resources
from .tile_scratch import TileScratchAdmission, _page_upper, preflight_tile_scratch
from .vabp import choose_ready


@dataclass(frozen=True)
class LivePageReport:
    completed_tiles: int
    candidate_count: int
    max_ready_tiles: int
    estimated_missing_input_bytes: int
    observed_upload_bytes: int
    observed_upload_count: int
    observed_evictions: int
    selection_seconds: float
    scratch_admission: TileScratchAdmission | None = None
    resource_blocked_candidates: int = 0


def execute_live_page_plan(tx, plan, kernel, *, ready_window=8, stream=None, scratch=None):
    """Stage independent output Pages with a bounded, live ready window.

    No output publication. Caller owns snapshots and transaction; callback
    order must be unobservable except for its independent destination Page.
    No layer/head reordering of adapters with fixed scratch phases.
    With TileScratch, kernel receives an extra final argument: the active
    DeviceComputeScope. Its phases and borrowed views are local to each Tile.
    """
    _validate(tx, plan)
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if not callable(kernel):
        raise TypeError("kernel must be callable")
    rt = tx.runtime
    manager = rt.device_residency
    with rt._execution_lock:
        _validate(tx, plan)
        try:
            # Full feasibility check before staging any output. The real
            # DevicePool still enforces its capacity on every allocation.
            plan.preflight()
            scratch_admission = None if scratch is None else preflight_tile_scratch(plan, scratch)
            scratch_layout = None if scratch is None else ScratchLifetimePlan.build(
                scratch.specs, scratch.lifetimes, alignment=rt.device_pool.alignment)
            before = manager.stats()
            pending = iter(enumerate(plan.iter_tiles()))
            ready = list(islice(pending, ready_window))
            completed = candidates = maximum = predicted = 0
            seconds = 0.0
            blocked_count = 0
            while ready:
                started = perf_counter()
                # Nonblocking maintenance, then one consistent observation
                # per ready window. Do not reserve or evict during scoring.
                manager.reap()
                observation = observe_resources(manager)
                eligible = []
                blocked = []
                for item in ready:
                    reason = observation.obstruction(item[1], plan.output.dtype, scratch_layout)
                    if reason is None:
                        eligible.append(item)
                    else:
                        blocked.append((item[1].coordinate, reason))
                blocked_count += len(blocked)
                if not eligible:
                    raise ResourceBudgetExceeded(
                        f"All ready Tiles blocked in current window under current ownership: {blocked}")

                def cost(item):
                    return sum(p.byte_length for p in item[1].input_pages
                               if p.page_version_id not in observation.valid_versions)

                selected, missing = choose_ready(
                    eligible, cost=cost, tie_break=lambda item: item[0])
                seconds += perf_counter() - started
                candidates += len(ready)
                maximum = max(maximum, len(ready))
                predicted += missing
                # Reuse serial R2 execution; leases, fencing, allocation,
                # staging, and failure ownership remain in that executor.
                tile = selected[1]
                if scratch is None:
                    execute_page_tile(tx, plan, tile.coordinate, kernel, stream=stream)
                else:
                    # Each Tile owns a fresh scope; phases never span Tiles.
                    # Scope fences and releases the arena before the next choice.
                    with DeviceComputeScope(rt, scratch.specs, lifetimes=scratch.lifetimes,
                                            page_working_bytes=_page_upper(tile, plan),
                                            stream=stream) as scope:
                        def scoped_kernel(inputs, output, workspace, tile, stream):
                            return kernel(inputs, output, workspace, tile, stream, scope)
                        execute_page_tile(tx, plan, tile.coordinate, scoped_kernel, stream=scope.stream)
                completed += 1
                ready.remove(selected)
                ready.extend(islice(pending, 1))
            after = manager.stats()
            return LivePageReport(
                completed, candidates, maximum, predicted,
                after.upload_bytes - before.upload_bytes,
                after.upload_count - before.upload_count,
                after.eviction_count - before.eviction_count,
                seconds, scratch_admission, blocked_count,
            )
        except BaseException:
            tx._device_candidate_failed = True
            raise
