"""Bounded task-level selection over actual, published PageVersions."""
from dataclasses import dataclass
from itertools import islice
from time import perf_counter

from .vabp import choose_ready


@dataclass(frozen=True)
class LiveTaskChoice:
    task_id: str
    source_manifest_ids: tuple[str, ...]
    prefix_missing_bytes: int
    ready_count: int
    scored_count: int


@dataclass(frozen=True)
class LiveTaskReport:
    choices: tuple[LiveTaskChoice, ...]
    selection_seconds: float

    @property
    def candidate_count(self):
        return sum(choice.scored_count for choice in self.choices)

    @property
    def prefix_missing_bytes(self):
        return sum(choice.prefix_missing_bytes for choice in self.choices)


class LiveTaskScheduler:
    """Select only dependency-ready tasks; never simulate a future commit."""

    def __init__(self, dependencies, score, *, window):
        if type(window) is not int or window <= 0:
            raise ValueError("live task window must be a positive integer")
        self.dependencies = dependencies
        self.score = score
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
        scores = {task_id: self.score(task_id) for task_id in candidates}
        chosen, missing = choose_ready(candidates, cost=lambda key: scores[key][0],
                                       tie_break=lambda key: key)
        self.choices.append(LiveTaskChoice(chosen, scores[chosen][1], missing,
                                           len(ready), len(candidates)))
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
