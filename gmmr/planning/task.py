"""Declarative task model for experimental VABP batch planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TaskSpec:
    """One declared operation; execution remains owned by GMMR Runtime."""

    task_id: str
    kind: Literal["map", "reduce"]
    sources: tuple[object, ...]
    operation: object
    destination: object | None = None
    after: tuple[str, ...] = ()
    read_mode: Literal["batch_snapshot", "after_dependencies"] = "batch_snapshot"

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a non-empty string")
        if self.kind not in ("map", "reduce"):
            raise ValueError("kind must be 'map' or 'reduce'")
        object.__setattr__(self, "sources", tuple(self.sources))
        if isinstance(self.after, str):
            raise TypeError("after must be a sequence of task IDs, not one string")
        object.__setattr__(self, "after", tuple(self.after))
        if any(not isinstance(task_id, str) or not task_id for task_id in self.after):
            raise ValueError("after entries must be non-empty task ID strings")
        if not self.sources:
            raise ValueError("a task must have at least one source")
        if self.kind == "reduce" and (len(self.sources) != 1 or self.destination is not None):
            raise ValueError("reduce requires one source and no destination")
        if self.kind == "map" and not callable(getattr(self.operation, "process_tile", None)):
            if not callable(getattr(self.operation, "process_tile_with_dependencies", None)):
                raise TypeError("map operation must implement the GMMR StreamingOperation contract")
        if self.kind == "reduce" and not callable(getattr(self.operation, "consume_tile", None)):
            raise TypeError("reduce operation must implement the GMMR reducer contract")
        if self.read_mode not in ("batch_snapshot", "after_dependencies"):
            raise ValueError("unsupported read_mode")
        if len(set(self.after)) != len(self.after):
            raise ValueError("after contains duplicate task IDs")
        if self.task_id in self.after:
            raise ValueError("a task cannot depend on itself")


@dataclass(frozen=True)
class BatchSpec:
    """An immutable set of tasks targeting one Runtime."""

    tasks: tuple[TaskSpec, ...]

    def __post_init__(self):
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if any(not isinstance(task, TaskSpec) for task in self.tasks):
            raise TypeError("tasks must contain only TaskSpec instances")
        if not self.tasks:
            raise ValueError("batch must contain at least one task")
        ids = [task.task_id for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("task_id values must be unique within a batch")
        known = set(ids)
        for task in self.tasks:
            unknown = set(task.after) - known
            if unknown:
                raise ValueError(f"task {task.task_id!r} has unknown dependencies: {sorted(unknown)}")

    def by_id(self):
        return {task.task_id: task for task in self.tasks}
