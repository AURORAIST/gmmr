"""Serial VABP batch executor using GMMR's existing streaming runtime."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from math import prod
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


class _ProfiledOperation:
    """Apply adapter resource/dependency declarations to a concrete operator."""

    def __init__(self, operation, workspace_bytes, decomposition):
        self._operation = operation
        self.workspace_bytes = workspace_bytes
        self._decomposition = decomposition

    def dependencies(self, tile):
        dependencies = []
        operator_dependencies = getattr(self._operation, "dependencies", None)
        if callable(operator_dependencies):
            declared = operator_dependencies(tile)
            if declared:
                dependencies.extend(declared)
        adapter_dependencies = self._decomposition.dependencies(tile)
        if adapter_dependencies:
            dependencies.extend(adapter_dependencies)
        return tuple(dependencies)

    def dependency_mode(self):
        mode = getattr(self._operation, "dependency_mode", None)
        return mode() if callable(mode) else (mode or "snapshot-input")

    def __getattr__(self, name):
        return getattr(self._operation, name)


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

    def _build_operation(self, task, source_snapshots):
        operation = task.build_operation()
        descriptor = task.operator_descriptor
        if descriptor is None:
            return operation

        if not callable(getattr(descriptor.decomposition, "tile_shape", None)) or not callable(
            getattr(descriptor.decomposition, "dependencies", None)
        ):
            raise TypeError("adapter decomposition must implement tile_shape/dependencies")

        adapter_memory = task.adapter_contract.describe(task.sources[0])
        source_descriptors = tuple(
            handle.descriptor(snapshot)
            for handle, snapshot in zip(task.sources, source_snapshots)
        )
        source_descriptor = source_descriptors[0]
        if any(
            item.shape != source_descriptor.shape
            or item.page_shape != source_descriptor.page_shape
            for item in source_descriptors[1:]
        ):
            raise ValueError("adapter map inputs must share shape and logical Page shape")

        tile_shape = tuple(
            descriptor.decomposition.tile_shape(adapter_memory, self.runtime.budget)
        )
        if len(tile_shape) != source_descriptor.rank or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
            for dim in tile_shape
        ):
            raise ValueError("adapter decomposition returned an invalid Tile shape")
        if tile_shape != source_descriptor.page_shape:
            raise ValueError(
                f"adapter operator {descriptor.name!r} selected Tile shape {tile_shape}, "
                f"but this VABP executor currently requires complete logical Pages "
                f"{source_descriptor.page_shape}"
            )

        tile_elements = prod(
            min(dim, tile) for dim, tile in zip(source_descriptor.shape, tile_shape)
        )
        tile_bytes = max(
            tile_elements * item.itemsize for item in source_descriptors
        )
        if task.destination is not None:
            destination_descriptor = task.destination.descriptor(
                next(
                    (
                        snapshot
                        for handle, snapshot in zip(task.sources, source_snapshots)
                        if handle.object_id == task.destination.object_id
                    ),
                    None,
                )
            ) if any(
                handle.object_id == task.destination.object_id for handle in task.sources
            ) else task.destination.descriptor()
            tile_bytes = max(tile_bytes, tile_elements * destination_descriptor.itemsize)
        if tile_bytes > descriptor.resource.max_tile_bytes:
            raise ValueError(
                f"adapter operator {descriptor.name!r} Page Tile requires {tile_bytes} "
                f"bytes, exceeding its declared max_tile_bytes "
                f"{descriptor.resource.max_tile_bytes}"
            )

        workspace_bytes = descriptor.resource.workspace_for(tile_shape)
        return _ProfiledOperation(
            operation, workspace_bytes, descriptor.decomposition
        )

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
                            operation = self._build_operation(task, source_snapshots)
                            if task.kind == "map":
                                destination_snapshot = self._destination_snapshot(
                                    task, source_snapshots, stack
                                )
                                result = execute_map(
                                    self.runtime,
                                    operation,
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
                                    operation,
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
