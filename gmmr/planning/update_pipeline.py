"""Shared two-slot execution for dynamic updates; no new allocator or streams."""
from ..execution.page_output_plan import PageOutputPlan, BoundSource
from ..execution.page_output_pipeline import execute_page_output_pipeline
from ..execution.compute_scope import ScratchLifetimePlan
from ..errors import ResourceBudgetExceeded
from .resource_availability import observe_resources
from .vabp import choose_ready


class _ChangedPagePlan(PageOutputPlan):
    """Restrict the physical planner to changed target coordinates lazily."""
    def __init__(self, admission):
        self.admission = admission
        self.geometry = admission.bound.geometry
        self.index = self.geometry.sparse_index()
        super().__init__(
            admission.runtime,
            (BoundSource(admission.bound.handle, admission.bound.snapshot),)
            + admission.extra_sources,
            admission.output,
            admission.policy,
        )

    def transition(self, coordinate):
        self.admission.bound._validate()
        return self.geometry.transition_at(coordinate, sparse_index=self.index)

    def tile(self, coordinate):
        transition = self.transition(coordinate)
        return self.admission.page_plan(transition).tile(coordinate)

    def iter_tiles(self):
        for transition in self.geometry.transitions():
            if transition.kind in ("MERGE", "PRODUCE"):
                yield self.tile(transition.coordinate)


def stage_update_pipeline(tx, admission, kernel, *, stream=None,
                          schedule="fifo", ready_window=8, scratch=None):
    """Stage only changed pages, with optional live VABP and tile-local scratch.

    Transaction geometry must already be prepared. The original pipeline
    owns all in-flight resources. VE-VABP discovery is deliberately not
    silently substituted with ordinary VABP.
    """
    if schedule not in ("fifo", "vabp"):
        raise ValueError("pipeline currently supports fifo and vabp only")
    plan = _ChangedPagePlan(admission)
    runtime = admission.runtime
    manager = runtime.device_residency
    layout = (None if scratch is None else ScratchLifetimePlan.build(
        scratch.specs, scratch.lifetimes, alignment=runtime.device_pool.alignment))

    def select(ready):
        manager.reap(wait=False)
        observation = observe_resources(manager)
        eligible = [(i, tile) for i, tile in enumerate(ready)
                    if observation.obstruction(tile, plan.output.dtype, layout) is None]
        if not eligible:
            raise ResourceBudgetExceeded("All ready update pipeline Pages are blocked")
        chosen, _ = choose_ready(
            eligible,
            cost=lambda item: sum(p.byte_length for p in item[1].input_pages
                                  if p.page_version_id not in observation.available_versions),
            tie_break=lambda item: item[0],
        )
        return chosen[1].coordinate

    def invoke(inputs, output, workspace, tile, stream, *scope):
        transition = plan.transition(tile.coordinate)
        return kernel(inputs, output, workspace, tile, stream, transition, *scope)

    return execute_page_output_pipeline(
        tx, plan, invoke, stream=stream,
        selector=None if schedule == "fifo" else select,
        ready_window=ready_window, scratch=scratch,
    )
