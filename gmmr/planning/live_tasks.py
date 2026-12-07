"""Bounded task-level selection over actual, published PageVersions."""
from dataclasses import dataclass
from itertools import islice
from time import perf_counter

from ..errors import ResourceBudgetExceeded
from .vabp import choose_ready


@dataclass(frozen=True)
class TaskPrefixScore:
    missing_bytes: int
    tile_count: int
    obstructions: tuple

    @property
    def blocked(self):
        return self.tile_count > 0 and len(self.obstructions) == self.tile_count


class TaskWindowBlocked(ResourceBudgetExceeded):
    """No candidate in the observed bounded task window can start."""

    def __init__(self, blocked_tasks, ready_count):
        self.blocked_tasks = tuple(blocked_tasks)
        self.blocked_task_ids = tuple(task_id for task_id, _ in self.blocked_tasks)
        self.ready_count = ready_count
        super().__init__(f"All Tasks blocked in current window ({len(self.blocked_tasks)} of "
                         f"{ready_count} ready): {self.blocked_tasks}")


@dataclass(frozen=True)
class LiveTaskChoice:
    task_id: str
    source_manifest_ids: tuple[str, ...]
    prefix_missing_bytes: int
    ready_count: int
    scored_count: int
    blocked_task_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LiveTaskReport:
    choices: tuple[LiveTaskChoice, ...]
    selection_seconds: float

    @property
    def candidate_count(self):
        return sum(choice.scored_count for choice in self.choices)

    @property
    def resource_blocked_candidates(self):
        return sum(len(choice.blocked_task_ids) for choice in self.choices)

    @property
    def prefix_missing_bytes(self):
        return sum(choice.prefix_missing_bytes for choice in self.choices)


class LiveTaskScheduler:
    """Select only dependency-ready tasks; never simulate a future commit."""

    def __init__(self, dependencies, score, *, window, observe):
        if type(window) is not int or window <= 0:
            raise ValueError("live task window must be a positive integer")
        self.dependencies = dependencies
        self.score = score
        self.observe = observe
        self.window = window
        self.choices = []
        self.seconds = 0.0

    def select(self, completed):
        started = perf_counter()
        completed = set(completed)
        ready = sorted(task_id for task_id, deps in self.dependencies.items()
                       if task_id not in completed and deps <= completed)
        if not ready:
            raise ValueError("No dependency-ready tasks")
        candidates = ready[:self.window]
        observation = self.observe()
        scores = {task_id: self.score(task_id, observation) for task_id in candidates}
        blocked = tuple(task_id for task_id in candidates if scores[task_id][0].blocked)
        eligible = [task_id for task_id in candidates if not scores[task_id][0].blocked]
        if not eligible:
            raise TaskWindowBlocked(((key, scores[key][0].obstructions) for key in blocked), len(ready))
        chosen, missing = choose_ready(eligible, cost=lambda key: scores[key][0].missing_bytes,
                                       tie_break=lambda key: key)
        self.choices.append(LiveTaskChoice(chosen, scores[chosen][1], missing,
                                           len(ready), len(candidates), blocked))
        self.seconds += perf_counter() - started
        return chosen

    def report(self):
        return LiveTaskReport(tuple(self.choices), self.seconds)


def prefix_cost(plan, residency, *, tile_window):
    """Unique cold input bytes of a bounded declaration-order Tile prefix.

    This is a local ranking signal, not a prediction of total task traffic.
    A full plan is not materialized and no Page is uploaded or pinned here.
    """
    seen = set()
    missing = 0
    for tile in islice(plan.iter_tiles(), tile_window):
        for page in tile.input_pages:
            key = page.page_version_id
            if key not in seen:
                seen.add(key)
                if residency.get_replica(key) is None:
                    missing += page.byte_length
    return missing


def score_prefix(plan, observation, *, tile_window, scratch_layout=None):
    """Evaluate one bounded initial Tile window against one resource observation.

    A partly blocked window may start; this is not whole-task admission.
    Preserve the original unique cold-byte score over the entire prefix.
    """
    seen = set()
    missing = count = 0
    blocked = []
    for tile in islice(plan.iter_tiles(), tile_window):
        count += 1
        reason = observation.obstruction(tile, plan.output.dtype, scratch_layout)
        if reason is not None:
            blocked.append((tile.coordinate, reason))
        for page in tile.input_pages:
            key = page.page_version_id
            if key not in seen:
                seen.add(key)
                if key not in observation.available_versions:
                    missing += page.byte_length
    return TaskPrefixScore(missing, count, tuple(blocked))
