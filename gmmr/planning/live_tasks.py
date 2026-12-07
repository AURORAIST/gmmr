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
    complete: bool = False

    @property
    def blocked(self):
        # A blocked prefix is not proof that a larger Task has no feasible Tile.
        return (self.complete and self.tile_count > 0
                and len(self.obstructions) == self.tile_count)


class TaskWindowBlocked(ResourceBudgetExceeded):
    """No dependency-ready Task can start after a complete bounded-chunk scan."""

    def __init__(self, blocked_tasks, ready_count, *, scanned_count=None):
        self.blocked_tasks = tuple(blocked_tasks)
        self.blocked_task_ids = tuple(task_id for task_id, _ in self.blocked_tasks)
        self.ready_count = ready_count
        self.scanned_count = (len(self.blocked_tasks) if scanned_count is None
                              else scanned_count)
        super().__init__(f"All dependency-ready Tasks blocked after scanning "
                         f"{self.scanned_count} of {ready_count}: {self.blocked_tasks}")


@dataclass(frozen=True)
class LiveTaskChoice:
    task_id: str
    source_manifest_ids: tuple[str, ...]
    prefix_missing_bytes: int
    ready_count: int
    scored_count: int
    blocked_task_ids: tuple[str, ...] = ()
    deferred_scan_count: int = 0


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
    """Select dependency-ready Tasks; scan beyond a fully blocked window.

    The scheduler remains sequential and never simulates a future Commit.
    """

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

        observation = self.observe()
        scored = {}
        blocked = []
        eligible = []
        scored_count = 0
        deferred_scan_count = 0

        def score_chunk(task_ids):
            nonlocal scored_count
            chunk_eligible = []
            for task_id in task_ids:
                score, manifests = self.score(task_id, observation)
                scored[task_id] = (score, manifests)
                scored_count += 1
                if score.blocked:
                    blocked.append((task_id, score.obstructions))
                else:
                    chunk_eligible.append(task_id)
            return chunk_eligible

        # Preserve the normal bounded policy. Only when the entire initial
        # window is blocked do we scan later dependency-ready Tasks.
        eligible = score_chunk(ready[:self.window])
        if not eligible:
            for offset in range(self.window, len(ready), self.window):
                chunk = ready[offset:offset + self.window]
                deferred_scan_count += len(chunk)
                eligible = score_chunk(chunk)
                if eligible:
                    break

        if not eligible:
            raise TaskWindowBlocked(
                blocked, len(ready), scanned_count=scored_count
            )

        chosen, missing = choose_ready(
            eligible, cost=lambda key: scored[key][0].missing_bytes,
            tie_break=lambda key: key,
        )
        self.choices.append(LiveTaskChoice(
            chosen, scored[chosen][1], missing, len(ready), scored_count,
            tuple(task_id for task_id, _ in blocked), deferred_scan_count,
        ))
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
    """Score a bounded prefix without treating it as whole-Task admission.

    A Task is proven blocked only when the inspected prefix is the entire Task
    and every Tile in it is obstructed. If more Tiles remain, Tile-level
    deferred scanning is responsible for finding a feasible later coordinate.
    """
    tiles_iter = iter(plan.iter_tiles())
    tiles = list(islice(tiles_iter, tile_window))
    complete = next(tiles_iter, None) is None
    seen = set()
    missing = count = 0
    blocked = []
    for tile in tiles:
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
    return TaskPrefixScore(missing, count, tuple(blocked), complete)

