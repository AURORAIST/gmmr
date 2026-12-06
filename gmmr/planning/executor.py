"""Serial VABP batch executor using GMMR's existing streaming runtime."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from types import MappingProxyType

from ..core.managed import execute_map, execute_reduce
from .footprint import BatchBindings, VersionAwareCostModel
from .task import BatchSpec
from .vabp import PlanReport, VABPPlanner


@dataclass(frozen=True)
class BatchExecutionResult:
    """Results from a fully completed serial batch."""

    plan: PlanReport
    results: object
    completed_task_ids: tuple[str, ...]
    committed_task_ids: tuple[str, ...]


class BatchExecutionError(RuntimeError):
    """A task failed after zero or more earlier tasks had completed."""

    def __init__(
        self,
        task_id: str,
        completed_task_ids,
        committed_task_ids,
        completed_results,
        cause: Exception,
    ):
        self.task_id = task_id
        self.completed_task_ids = tuple(completed_task_ids)
        self.committed_task_ids = tuple(committed_task_ids)
        self.completed_results = MappingProxyType(dict(completed_results))
        self.cause = cause
        super().__init__(
            f"VABP batch stopped at task {task_id!r}; "
            f"{len(self.completed_task_ids)} task(s) completed and "
            f"{len(self.committed_task_ids)} task(s) committed: {cause}"
        )


class VABPExecutor:
    """Execute a dependency-constrained batch serially through GMMR.

    This is an experimental planner entry point, not a second storage or
    execution engine. Each map/reduce task is delegated to GMMR's managed
    streaming path. A task's commit is its visibility barrier for successors.

    Batch execution is fail-fast but not batch-atomic: successful earlier
    transactions remain committed if a later task fails.
    """

    def __init__(self, runtime, *, planner=None):
        self.runtime = runtime
        self.planner = planner

    def _validate_in_place_modes(self, batch: BatchSpec):
        prior_writers = set()
        for task in batch.tasks:
            if task.destination is not None:
                destination_id = task.destination.object_id
                source_ids = {handle.object_id for handle in task.sources}
                if destination_id in source_ids and destination_id in prior_writers:
                    if task.read_mode != "after_dependencies":
                        raise ValueError(
                            f"in-place task {task.task_id!r} follows an earlier write "
                            f"to {destination_id!r}; use read_mode='after_dependencies'"
                        )
                prior_writers.add(destination_id)

    def _source_snapshots(self, task, bindings, stack):
        if task.read_mode == "batch_snapshot":
            return tuple(
                bindings.snapshot_for(task.task_id, handle)
                for handle in task.sources
            )

        snapshots_by_object = {}
        with self.runtime._metadata_lock:
            for handle in task.sources:
                handle._ensure_open()
                if handle.object_id not in snapshots_by_object:
                    snapshots_by_object[handle.object_id] = stack.enter_context(
                        handle.snapshot()
                    )
        return tuple(
            snapshots_by_object[handle.object_id] for handle in task.sources
        )

    def _destination_snapshot(self, task, source_snapshots, stack):
        destination = task.destination
        if destination is None:
            return None
        matches = [
            snapshot
            for handle, snapshot in zip(task.sources, source_snapshots)
            if handle.object_id == destination.object_id
        ]
        if matches:
            first = matches[0]
            if any(item.manifest_id != first.manifest_id for item in matches[1:]):
                raise ValueError("aliased sources do not share one destination Snapshot")
            return first
        with self.runtime._metadata_lock:
            destination._ensure_open()
            return stack.enter_context(destination.snapshot())

    def execute(self, batch: BatchSpec) -> BatchExecutionResult:
        if not isinstance(batch, BatchSpec):
            raise TypeError("batch must be a BatchSpec")
        completed = []
        committed = []
        results = {}

        # A Runtime still admits one compute task at a time. Holding its
        # reentrant execution lock across the batch prevents another managed
        # map/reduce from interleaving between a task's commit and its successor.
        with self.runtime._execution_lock:
            with BatchBindings(self.runtime, batch) as bindings:
                self._validate_in_place_modes(batch)
                planner = self.planner or VABPPlanner(
                    cost=VersionAwareCostModel(bindings)
                )
                plan = planner.plan(batch)
                tasks = batch.by_id()

                for task_id in plan.order:
                    task = tasks[task_id]
                    try:
                        with ExitStack() as stack:
                            source_snapshots = self._source_snapshots(
                                task, bindings, stack
                            )
                            if task.kind == "map":
                                destination_snapshot = self._destination_snapshot(
                                    task, source_snapshots, stack
                                )
                                result = execute_map(
                                    self.runtime,
                                    task.operation,
                                    task.sources,
                                    task.destination,
                                    None,
                                    "sequential",
                                    None,
                                    bound_snapshots=source_snapshots,
                                    destination_snapshot=destination_snapshot,
                                )
                            else:
                                result = execute_reduce(
                                    self.runtime,
                                    task.sources[0],
                                    task.operation,
                                    bound_snapshot=source_snapshots[0],
                                )
                        results[task_id] = result
                        completed.append(task_id)
                        report = getattr(result, "report", None)
                        if report is not None and bool(getattr(report, "committed", False)):
                            committed.append(task_id)
                        bindings.release_task(task_id)
                    except Exception as exc:
                        raise BatchExecutionError(
                            task_id,
                            completed,
                            committed,
                            results,
                            exc,
                        ) from exc

        return BatchExecutionResult(
            plan=plan,
            results=MappingProxyType(dict(results)),
            completed_task_ids=tuple(completed),
            committed_task_ids=tuple(committed),
        )


def execute_batch(runtime, batch: BatchSpec, *, planner=None) -> BatchExecutionResult:
    """Convenience wrapper for one experimental VABP batch."""
    return VABPExecutor(runtime, planner=planner).execute(batch)
