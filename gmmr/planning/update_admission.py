"""Resource planning for changed pages, using the existing PageOutputPlan.

This is read-only admission, not execution or an allocation reservation.
The adapter certifies independence and declares all algorithm-specific reads.
"""
from dataclasses import dataclass

from ..execution.page_output_plan import BoundSource, PageOutputPlan, ReadRegion, PagePlanSummary
from .resource_availability import observe_resources
from .update_compiler import BoundUpdatePlan


class _UpdateReadPolicy:
    def __init__(self, policy, transition):
        self.policy = policy
        self.transition = transition

    def validate_output(self, descriptor):
        self.policy.validate_output(descriptor)

    def read_regions(self, output):
        if output != self.transition.new_region:
            raise ValueError("transition output mismatch")
        return tuple(ReadRegion(0, r) for r in self.transition.preserve) + tuple(
            self.policy.read_regions(output)
        )

    def workspace_bytes(self, output):
        return self.policy.workspace_bytes(output)

    def validate_tile(self, tile):
        validator = getattr(self.policy, 'validate_tile', None)
        if validator is not None:
            validator(tile)


@dataclass(frozen=True)
class UpdateAdmission:
    """Adapter read source 0 is the old destination; extra sources start at 1."""
    bound: BoundUpdatePlan
    policy: object
    extra_sources: tuple = ()

    def __post_init__(self):
        if not isinstance(self.bound, BoundUpdatePlan):
            raise TypeError("expected BoundUpdatePlan")
        object.__setattr__(self, "extra_sources", tuple(self.extra_sources))
        if any(not isinstance(s, BoundSource) for s in self.extra_sources):
            raise TypeError("extra sources must be BoundSource")
        self.bound._validate()
        self.policy.validate_output(self.output)

    @property
    def runtime(self):
        return self.bound.handle._runtime

    @property
    def output(self):
        return self.bound.geometry.spec.target

    def page_plan(self, transition):
        self.bound._validate()
        if transition.kind not in ("MERGE", "PRODUCE"):
            raise ValueError("only changed target Pages can execute")
        return PageOutputPlan(
            self.runtime,
            (BoundSource(self.bound.handle, self.bound.snapshot),) + self.extra_sources,
            self.output,
            _UpdateReadPolicy(self.policy, transition),
        )

    def iter_page_plans(self):
        """Yield changed transitions and their existing physical page planners."""
        for transition, _ in self.bound.transitions():
            if transition.kind not in ("INHERIT", "DROP"):
                yield transition, self.page_plan(transition)

    def iter_tiles(self):
        """Only changed target Pages require device working sets."""
        for transition, plan in self.iter_page_plans():
            yield plan.tile(transition.coordinate)

    def preflight(self):
        """Static cold-pool feasibility; no allocation or mutation."""
        count = inputs = outputs = workspace = minimum = 0
        for tile in self.iter_tiles():
            count += 1
            inputs = max(inputs, tile.input_bytes)
            outputs = max(outputs, tile.output_bytes)
            workspace = max(workspace, tile.workspace_bytes)
            minimum = max(minimum, tile.minimum_pool_bytes)
        return PagePlanSummary(count, inputs, outputs, workspace, minimum)

    def obstruction(self, tile, scratch_layout=None):
        """Fresh optimistic observation; executor must still acquire real leases."""
        self.bound._validate()
        return observe_resources(self.runtime.device_residency).obstruction(
            tile, self.output.dtype, scratch_layout
        )
