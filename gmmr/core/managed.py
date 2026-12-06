"""Admission and default dispatch for the standalone Runtime API."""

from math import prod

import numpy as np

from .._internal import (
    build_map_plan, build_reduce_plan, check_metadata_room, check_storage_room,
    executor_uses_cuda, host_window, staged_store,
)
from .descriptor import LayoutDescriptor, MatrixDescriptor
from ..errors import ResourceBudgetExceeded, StreamingPlanError
from ..execution.overlap import OverlappedStreamingExecutor
from .page_resolver import PageResolver
from .region import Region
from ..execution.streaming import StreamingExecutor, SumReducer


def _slices(region):
    return tuple(slice(a, b) for a, b in zip(region.starts, region.stops))


def _page_bytes(descriptor):
    return prod(min(dim, page) for dim, page in zip(descriptor.shape, descriptor.page_shape)) * descriptor.itemsize


def _default_page_shape(shape, itemsize, budget, window):
    target = max(1, min(256 << 10, budget.device_bytes // 8, window // 4) // itemsize)
    pages = [1] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        pages[axis] = min(max(1, shape[axis]), target)
        target = max(1, target // pages[axis])
    return tuple(pages)


def create_matrix(runtime, descriptor, initial_data, chunks):
    if isinstance(descriptor, MatrixDescriptor):
        array = None if initial_data is None else np.asarray(initial_data)
    else:
        if initial_data is not None or chunks is not None:
            raise TypeError("chunked imports require an explicit MatrixDescriptor")
        array = np.asarray(descriptor)
        pages = _default_page_shape(array.shape, array.itemsize, runtime.budget, host_window(runtime))
        descriptor = MatrixDescriptor(
            array.dtype.name, array.shape, pages,
            LayoutDescriptor("logical-c", tuple(range(array.ndim)), 0),
        )
    if np.dtype(descriptor.dtype).kind not in "biufc":
        raise TypeError("the managed runtime requires a primitive numeric dtype")
    if array is not None and array.shape != descriptor.shape:
        raise ValueError("initial data shape does not match MatrixDescriptor")
    if chunks is not None and array is not None:
        raise ValueError("supply either initial_data or chunks")
    if 3 * _page_bytes(descriptor) > host_window(runtime):
        raise ResourceBudgetExceeded("one logical Page does not fit the Host assembly window")
    check_metadata_room(runtime, 2 * descriptor.page_count + 4)
    check_storage_room(runtime, descriptor.logical_nbytes)

    handle = runtime.create_empty_matrix(descriptor)
    try:
        with handle.begin_transaction() as tx:
            if chunks is None:
                pages = PageResolver.enumerate_pages(handle.object_id, tx.base_segment.segment_id, descriptor)
                for info in pages:
                    region = info.valid_region
                    data = (np.zeros(region.shape, dtype=descriptor.dtype) if array is None
                            else np.asarray(array[_slices(region)], dtype=descriptor.dtype))
                    tx.write(region, data)
            else:
                for region, data in chunks:
                    if not isinstance(region, Region) or region.is_empty:
                        raise ValueError("each import chunk must cover a nonempty logical Page")
                    fragments = PageResolver.iter_resolve(
                        handle.object_id, tx.base_segment.segment_id, region, descriptor,
                    )
                    fragment = next(fragments)
                    coordinate = fragment.page_key.coordinate
                    if (region != descriptor.page_valid_region(coordinate)
                            or next(fragments, None) is not None):
                        raise ValueError("each import chunk must cover exactly one logical Page")
                    if staged_store(tx).contains(coordinate):
                        raise ValueError(f"duplicate import Page {coordinate}")
                    tx.write(region, data)
            tx.commit()
        return handle
    except BaseException:
        if handle.object_id in runtime._unpublished_roots:
            runtime.delete_matrix(handle)
        raise


def _descriptors(
    runtime, sources, destination, output, *,
    bound_snapshots=None, destination_snapshot=None,
):
    if not sources:
        raise ValueError("at least one source matrix is required")
    if any(source._runtime is not runtime for source in sources):
        raise ValueError("all source matrices must belong to the executor Runtime")
    if destination is not None and destination._runtime is not runtime:
        raise ValueError("destination must belong to the executor Runtime")
    with runtime._metadata_lock:
        if bound_snapshots is None:
            descriptors = tuple(source.descriptor() for source in sources)
            actual = None if destination is None else destination.descriptor()
        else:
            bound_snapshots = tuple(bound_snapshots)
            if len(bound_snapshots) != len(sources):
                raise ValueError("bound_snapshots must contain one Snapshot per source")
            descriptors = tuple(
                source.descriptor(snapshot)
                for source, snapshot in zip(sources, bound_snapshots)
            )
            actual = None
            if destination is not None:
                matching = [
                    snapshot
                    for source, snapshot in zip(sources, bound_snapshots)
                    if source.object_id == destination.object_id
                ]
                if destination_snapshot is None:
                    if not matching:
                        raise ValueError(
                            "bound map requires a destination_snapshot when destination "
                            "is not one of its sources"
                        )
                    destination_snapshot = matching[0]
                if matching and any(
                    snapshot.manifest_id != destination_snapshot.manifest_id
                    for snapshot in matching
                ):
                    raise StreamingPlanError(
                        "in-place destination must use the same Snapshot as its source"
                    )
                actual = destination.descriptor(destination_snapshot)
            elif destination_snapshot is not None:
                raise ValueError("destination_snapshot requires a destination")
        if destination is not None:
            if output is not None and output != actual:
                raise StreamingPlanError("output_descriptor must match the destination descriptor")
            output = actual
    output = descriptors[0] if output is None else output
    if any(item.shape != output.shape for item in descriptors):
        raise StreamingPlanError("map sources and output must have identical logical shapes")
    return descriptors, output


def _native_host_bytes(plan, *, cuda):
    read_window = 3 * max(plan.max_input_page_bytes, default=0)
    write_window = 2 * plan.max_output_page_bytes
    staging = _pinned_bytes(plan) if plan.pipeline_depth == 2 and not cuda and plan.tile_count else 0
    return read_window + write_window + staging


def _pinned_bytes(plan):
    return plan.pipeline_depth * (
        len(plan.input_descriptors) * max(1, *plan.max_input_page_bytes)
        + max(1, plan.max_output_page_bytes)
    )


def validate_native_budget(executor, plan):
    runtime = executor.runtime
    if runtime.budget is not None:
        cuda = executor_uses_cuda(executor)
        if plan.tile_count and plan.pipeline_depth == 2 and cuda:
            if _pinned_bytes(plan) > runtime.budget.pinned_bytes:
                raise StreamingPlanError("two slots exceed the pinned Host budget")
        if _native_host_bytes(plan, cuda=cuda) > host_window(runtime):
            raise StreamingPlanError("native Tiles exceed the pageable Host window")


def _native_plan(executor, descriptors, output, operation, depth):
    validate_native_budget(
        executor, build_map_plan(executor, descriptors, output, operation, pipeline_depth=depth),
    )


def execute_map(
    runtime, operation, sources, destination, output, execution, tile_shape, *,
    bound_snapshots=None, destination_snapshot=None,
):
    from .region_execution import map_regions

    if execution not in ("auto", "sequential", "overlapped"):
        raise ValueError("execution must be 'auto', 'sequential', or 'overlapped'")
    descriptors, output = _descriptors(
        runtime, sources, destination, output,
        bound_snapshots=bound_snapshots,
        destination_snapshot=destination_snapshot,
    )
    native_layout = all(item.page_shape == output.page_shape for item in descriptors)
    if runtime.budget is not None:
        check_storage_room(runtime, output.logical_nbytes)
        check_metadata_room(runtime, 2 * output.page_count + 4)
    if bound_snapshots is not None:
        if tile_shape is not None or not native_layout:
            raise StreamingPlanError(
                "VABP bound execution currently requires aligned complete Page Tiles"
            )
        # Batch-bound execution starts with the sequential executor. This keeps
        # task-level Snapshot ownership explicit; per-task H2D/compute overlap
        # can be enabled later without changing the batch dependency contract.
        with StreamingExecutor(runtime) as executor:
            _native_plan(executor, descriptors, output, operation, 1)
            return executor._transform_bound(
                sources,
                operation,
                source_snapshots=bound_snapshots,
                destination=destination,
                destination_snapshot=destination_snapshot,
                output_descriptor=output,
                reverse_scan=False,
            )

    if tile_shape is not None or not native_layout:
        if execution == "overlapped":
            raise StreamingPlanError("overlapped execution requires aligned complete Page Tiles")
        return map_regions(runtime, operation, sources, destination, output, tile_shape)

    cuda = runtime.device_pool is not None and runtime.device_pool.device.startswith("cuda")
    if execution == "overlapped" or (execution == "auto" and cuda):
        with OverlappedStreamingExecutor(runtime) as executor:
            try:
                _native_plan(executor, descriptors, output, operation, 2)
                # A zero-sized result needs no staging slots.
                if output.page_count:
                    return executor.transform(sources, operation, destination=destination, output_descriptor=output)
            except StreamingPlanError:
                if execution == "overlapped":
                    raise
    with StreamingExecutor(runtime) as executor:
        try:
            _native_plan(executor, descriptors, output, operation, 1)
        except StreamingPlanError:
            pass
        else:
            return executor.transform(sources, operation, destination=destination, output_descriptor=output)
    return map_regions(runtime, operation, sources, destination, output, tile_shape)


def execute_reduce(runtime, source, reducer, *, bound_snapshot=None):
    from .region_execution import reduce_regions

    reducer = SumReducer() if reducer is None else reducer
    if source._runtime is not runtime:
        raise ValueError("source must belong to the executor Runtime")
    descriptor = (
        source.descriptor()
        if bound_snapshot is None
        else source.descriptor(bound_snapshot)
    )
    with StreamingExecutor(runtime) as executor:
        try:
            build_reduce_plan(executor, descriptor, reducer)
            if runtime.budget is not None and 3 * _page_bytes(descriptor) > host_window(runtime):
                raise StreamingPlanError("native reduction Page exceeds the pageable Host window")
        except StreamingPlanError:
            if bound_snapshot is not None:
                raise
        else:
            if bound_snapshot is None:
                return executor.reduce(source, reducer)
            return executor._reduce_bound(source, reducer, snapshot=bound_snapshot)
    if bound_snapshot is not None:
        raise StreamingPlanError(
            "VABP bound reduction requires a native complete-Page plan"
        )
    if type(reducer) is not SumReducer:
        raise StreamingPlanError("a custom reducer requires complete Page Tiles")
    return reduce_regions(runtime, source, reducer)
