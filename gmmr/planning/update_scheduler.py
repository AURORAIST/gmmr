"""Bounded VABP baseline for independent dynamic update Pages."""
from dataclasses import dataclass
from itertools import product

from ..errors import ResourceBudgetExceeded
from ..execution.ready_window import DeferredReadyWindow
from .resource_availability import observe_resources
from .vabp import choose_ready


@dataclass(frozen=True)
class UpdateCandidate:
    transition: object
    plan: object
    physical: object

    @property
    def coordinate(self):
        return self.transition.coordinate


class _UpdateCandidatePlan:
    def __init__(self, admission):
        self.admission = admission
        self.geometry = admission.bound.geometry
        self.sparse_index = self.geometry.sparse_index()

    def tile(self, coordinate):
        transition = self.geometry.transition_at(coordinate, sparse_index=self.sparse_index)
        plan = self.admission.page_plan(transition)
        return UpdateCandidate(transition, plan, plan.tile(coordinate))

    def iter_tiles(self):
        for coordinate in product(*(range(n) for n in self.admission.output.page_grid)):
            transition = self.geometry.transition_at(coordinate, sparse_index=self.sparse_index)
            if transition.kind in ("MERGE", "PRODUCE"):
                plan = self.admission.page_plan(transition)
                yield UpdateCandidate(transition, plan, plan.tile(coordinate))


def iter_vabp_candidates(admission, *, ready_window=8):
    """Choose one candidate per completed serial dispatch, with bounded scans.

    No residency discovery outside the canonical window except when the
    entire ready window is blocked. Caller must complete or abort each Tile
    before resuming. Device allocation remains authoritative.
    """
    plan = _UpdateCandidatePlan(admission)
    cursor = DeferredReadyWindow(plan, plan.iter_tiles(), window=ready_window)
    manager = admission.runtime.device_residency

    def select(candidates):
        manager.reap()
        observation = observe_resources(manager)
        eligible = []
        for i, candidate in enumerate(candidates):
            reason = observation.obstruction(candidate.physical, admission.output.dtype)
            if reason is None:
                eligible.append((i, candidate))
        if not eligible:
            raise ResourceBudgetExceeded("All ready update Pages are blocked")

        def missing(item):
            return sum(page.byte_length for page in item[1].physical.input_pages
                       if page.page_version_id not in observation.available_versions)

        chosen, _ = choose_ready(eligible, cost=missing, tie_break=lambda item: item[0])
        return chosen[1].coordinate

    while cursor.ready:
        try:
            coordinate = select(tuple(cursor.ready))
            candidate = cursor.pop_selected(coordinate)
        except ResourceBudgetExceeded as error:
            candidate, _ = cursor.scan_after_blocked(select, error)
        yield candidate
        cursor.refill()
