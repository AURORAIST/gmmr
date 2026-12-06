"""Deterministic dependency-constrained ready-set planner (experimental)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from .task import BatchSpec


@dataclass(frozen=True)
class PlanReport:
    order: tuple[str, ...]
    estimated_transfer_bytes: int
    scheduler_seconds: float
    candidate_count: int
    policy: str
    fallback_reason: str | None = None


class VABPPlanner:
    """Choose a legal serial task order using a caller-supplied incremental cost.

    The cost callback is advisory. If it exposes a `commit(task)` method, the
    planner calls it only after selecting that task, allowing a stateful but
    deterministic cost model to account for reuse across the chosen order.
    """

    def __init__(self, *, cost=None):
        self._cost = cost or (lambda task, completed: 0)

    @staticmethod
    def _dependencies(batch: BatchSpec):
        tasks = batch.by_id()
        deps = {task_id: set(task.after) for task_id, task in tasks.items()}

        # Conservative write ordering: preserve declaration order for tasks
        # that touch the same object and where at least one task writes it.
        previous = {}
        for task in batch.tasks:
            touched = {getattr(h, "object_id", id(h)) for h in task.sources}
            if task.destination is not None:
                touched.add(getattr(task.destination, "object_id", id(task.destination)))
            writes = task.destination is not None
            for object_id in touched:
                prior = previous.get(object_id)
                if prior is not None and (writes or prior[1]):
                    deps[task.task_id].add(prior[0])
                previous[object_id] = (task.task_id, writes)
        return tasks, deps

    def plan(self, batch: BatchSpec) -> PlanReport:
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        started = perf_counter()
        tasks, deps = self._dependencies(batch)
        completed = set()
        order = []
        estimated = 0
        candidates = 0

        while len(completed) < len(tasks):
            ready = [
                task_id for task_id in tasks
                if task_id not in completed and deps[task_id] <= completed
            ]
            if not ready:
                blocked = sorted(set(tasks) - completed)
                raise ValueError(f"dependency cycle detected among tasks: {blocked}")
            candidates += len(ready)
            scored = []
            for task_id in ready:
                cost = self._cost(tasks[task_id], frozenset(completed))
                if not isinstance(cost, int) or isinstance(cost, bool) or cost < 0:
                    raise ValueError("planner cost callback must return a non-negative integer")
                scored.append((cost, task_id))
            cost, chosen = min(scored)
            estimated += cost
            order.append(chosen)
            completed.add(chosen)
            commit = getattr(self._cost, "commit", None)
            if callable(commit):
                commit(tasks[chosen])

        return PlanReport(
            order=tuple(order),
            estimated_transfer_bytes=estimated,
            scheduler_seconds=perf_counter() - started,
            candidate_count=candidates,
            policy="dependency-constrained-greedy",
        )
