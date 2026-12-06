from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod
from time import perf_counter
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from .descriptor import MatrixDescriptor
from .errors import StreamingExecutionError, StreamingPlanError, TransactionConflict
from .region import Region


@dataclass(frozen=True)
class TileAccess:
    """One logical tile in a sequential execution plan."""

    coordinate: tuple[int, ...]
    region: Region
    input_bytes: tuple[int, ...]
    output_bytes: int


@dataclass(frozen=True)
class AccessPlan:
    """Lazy, byte-accounted plan for a page-wise map or reduction.

    The plan does not materialize a list of every Page. It stores only matrix
    descriptors and generates TileAccess records on demand. ``minimum_pool_bytes``
    is the capacity needed for the planned simultaneously-live input, output and
    workspace buffers in a fresh, unfragmented pool, including alignment gaps.
    Existing fragmentation or unrelated external pool allocations can still
    cause a later allocation to fail explicitly.
    """

    input_descriptors: tuple[MatrixDescriptor, ...]
    output_descriptor: Optional[MatrixDescriptor]
    workspace_bytes: int
    tile_count: int
    max_input_page_bytes: tuple[int, ...]
    max_output_page_bytes: int
    minimum_pool_bytes: int
    pool_capacity_bytes: int
    residency_capacity_bytes: int
    alignment: int
    operation_kind: str
    pipeline_depth: int = 1

    @staticmethod
    def _align_requirement(sizes: Sequence[int], alignment: int, buffer_alignments: Sequence[int]) -> int:
        offset = 0
        for size, requested_alignment in zip(sizes, buffer_alignments):
            if size:
                required = max(alignment, requested_alignment)
                offset += (-offset) % required + size
        return offset

    @classmethod
    def for_map(
        cls,
        input_descriptors: Sequence[MatrixDescriptor],
        output_descriptor: MatrixDescriptor,
        *,
        workspace_bytes: int,
        pool_capacity_bytes: int,
        residency_capacity_bytes: int,
        alignment: int,
        pipeline_depth: int = 1,
    ) -> "AccessPlan":
        descriptors = tuple(input_descriptors)
        if not descriptors:
            raise StreamingPlanError("map plan requires at least one input matrix")
        if not isinstance(output_descriptor, MatrixDescriptor):
            raise TypeError("output_descriptor must be a MatrixDescriptor")
        first = descriptors[0]
        for index, descriptor in enumerate(descriptors[1:], start=1):
            if descriptor.shape != first.shape or descriptor.page_shape != first.page_shape:
                raise StreamingPlanError(
                    f"input matrix {index} must have the same shape and page_shape as input 0"
                )
        if output_descriptor.shape != first.shape or output_descriptor.page_shape != first.page_shape:
            raise StreamingPlanError(
                "output descriptor must preserve the input shape and page_shape"
            )
        cls._validate_budgets(workspace_bytes, pool_capacity_bytes, residency_capacity_bytes, alignment)
        if not isinstance(pipeline_depth, int) or isinstance(pipeline_depth, bool) or pipeline_depth <= 0:
            raise ValueError("pipeline_depth must be a positive integer")
        max_shape = tuple(min(dim, page) for dim, page in zip(first.shape, first.page_shape))
        max_input = tuple(int(prod(max_shape) * item.itemsize) for item in descriptors)
        max_output = int(prod(max_shape) * output_descriptor.itemsize)
        input_live = sum(max_input)
        pipeline_input_live = input_live * pipeline_depth
        if pipeline_input_live > residency_capacity_bytes:
            raise StreamingPlanError(
                f"{pipeline_depth} in-flight input tile(s) require {pipeline_input_live} bytes, "
                f"exceeding the PageResidency budget {residency_capacity_bytes}"
            )
        one_slot_sizes = list(max_input) + [max_output]
        one_slot_alignments = [np.dtype(item.dtype).alignment for item in (*descriptors, output_descriptor)]
        if workspace_bytes:
            one_slot_sizes.append(workspace_bytes)
            one_slot_alignments.append(1)
        sizes = one_slot_sizes * pipeline_depth
        minimum = cls._align_requirement(sizes, alignment, one_slot_alignments * pipeline_depth)
        if minimum > pool_capacity_bytes:
            raise StreamingPlanError(
                f"one execution tile requires at least {minimum} DevicePool bytes "
                f"(inputs={input_live}, output={max_output}, workspace={workspace_bytes}, "
                f"alignment={alignment}), but pool capacity is {pool_capacity_bytes}"
            )
        return cls(
            input_descriptors=descriptors,
            output_descriptor=output_descriptor,
            workspace_bytes=workspace_bytes,
            tile_count=first.page_count,
            max_input_page_bytes=max_input,
            max_output_page_bytes=max_output,
            minimum_pool_bytes=minimum,
            pool_capacity_bytes=pool_capacity_bytes,
            residency_capacity_bytes=residency_capacity_bytes,
            alignment=alignment,
            operation_kind="map",
            pipeline_depth=pipeline_depth,
        )

    @classmethod
    def for_reduce(
        cls,
        input_descriptor: MatrixDescriptor,
        *,
        workspace_bytes: int,
        pool_capacity_bytes: int,
        residency_capacity_bytes: int,
        alignment: int,
    ) -> "AccessPlan":
        cls._validate_budgets(workspace_bytes, pool_capacity_bytes, residency_capacity_bytes, alignment)
        max_shape = tuple(
            min(dim, page)
            for dim, page in zip(input_descriptor.shape, input_descriptor.page_shape)
        )
        max_input = int(prod(max_shape) * input_descriptor.itemsize)
        if max_input > residency_capacity_bytes:
            raise StreamingPlanError(
                f"one input Page requires {max_input} bytes, exceeding PageResidency "
                f"budget {residency_capacity_bytes}"
            )
        sizes = [max_input]
        buffer_alignments = [np.dtype(input_descriptor.dtype).alignment]
        if workspace_bytes:
            sizes.append(workspace_bytes)
            buffer_alignments.append(1)
        minimum = cls._align_requirement(sizes, alignment, buffer_alignments)
        if minimum > pool_capacity_bytes:
            raise StreamingPlanError(
                f"one reduction tile requires at least {minimum} DevicePool bytes, "
                f"but pool capacity is {pool_capacity_bytes}"
            )
        return cls(
            input_descriptors=(input_descriptor,),
            output_descriptor=None,
            workspace_bytes=workspace_bytes,
            tile_count=input_descriptor.page_count,
            max_input_page_bytes=(max_input,),
            max_output_page_bytes=0,
            minimum_pool_bytes=minimum,
            pool_capacity_bytes=pool_capacity_bytes,
            residency_capacity_bytes=residency_capacity_bytes,
            alignment=alignment,
            operation_kind="reduce",
        )

    @staticmethod
    def _validate_budgets(workspace, pool_capacity, residency_capacity, alignment):
        for name, value in (
            ("workspace_bytes", workspace),
            ("pool_capacity_bytes", pool_capacity),
            ("residency_capacity_bytes", residency_capacity),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
            raise ValueError("alignment must be a positive integer")
        if pool_capacity <= 0:
            raise StreamingPlanError("DevicePool capacity must be positive")

    def iter_tiles(self):
        """Yield tiles lazily in the first input descriptor's declared axis order."""
        descriptor = self.input_descriptors[0]
        if self.tile_count == 0:
            return
        axes = descriptor.layout.axis_order
        ranges = [range(descriptor.page_grid[axis]) for axis in axes]
        for ordered_coordinate in product(*ranges):
            coordinate = [0] * descriptor.rank
            for axis, value in zip(axes, ordered_coordinate):
                coordinate[axis] = value
            coordinate = tuple(coordinate)
            region = descriptor.page_valid_region(coordinate)
            input_bytes = tuple(
                int(prod(region.shape) * item.itemsize)
                for item in self.input_descriptors
            )
            output_bytes = (
                int(prod(region.shape) * self.output_descriptor.itemsize)
                if self.output_descriptor is not None else 0
            )
            yield TileAccess(coordinate, region, input_bytes, output_bytes)


class StreamingOperation(Protocol):
    """Operation contract for one tile.

    Implementations must write into the provided output view and return None.
    Any scratch storage must fit in ``workspace_bytes`` and use the supplied
    workspace view. Avoid unaccounted full-tile GPU temporaries: they are outside
    the DevicePool budget and invalidate the bounded-working-set guarantee.
    """

    workspace_bytes: int

    def process_tile(
        self,
        inputs: Sequence[Any],
        output: Any,
        workspace: Any,
        tile: TileAccess,
        stream: Any,
    ) -> None: ...


def _array_dtype(array):
    return np.dtype(str(array.dtype).removeprefix("torch."))


def _map_dtype(*dtypes):
    dtype = np.result_type(*dtypes)
    if dtype == np.dtype("float16"):
        return np.dtype("float32")
    return dtype


def _max_page_elements(descriptor):
    return prod(min(dim, page) for dim, page in zip(descriptor.shape, descriptor.page_shape))


def _typed_workspace_bytes(descriptor, dtype, cuda_alignment):
    elements = _max_page_elements(descriptor)
    if not elements or dtype == descriptor.dtype:
        return 0
    padding = 0 if cuda_alignment is None else max(0, dtype.itemsize - cuda_alignment)
    return elements * dtype.itemsize + padding


def _typed_tile(array, workspace, dtype):
    if _array_dtype(array) == dtype:
        return array
    size = prod(array.shape) * dtype.itemsize
    if workspace is None:
        raise ValueError(f"computation requires {size} bytes of declared workspace")
    if isinstance(workspace, np.ndarray):
        return workspace[:size].view(dtype).reshape(array.shape)
    import torch

    offset = -workspace.data_ptr() % dtype.itemsize
    raw = workspace[offset:offset + size]
    return raw.view(getattr(torch, dtype.name)).view(tuple(array.shape))


def _copy_tile(destination, source):
    if isinstance(destination, np.ndarray):
        np.copyto(destination, source, casting="unsafe")
    else:
        destination.copy_(source)


def _store_tile(output, calculated):
    if output is calculated:
        return
    output_kind = _array_dtype(output).kind
    if _array_dtype(calculated).kind == "c" and output_kind != "c":
        calculated = calculated.real
    if _array_dtype(calculated).kind == "f" and output_kind in "iu":
        bounds = np.iinfo(_array_dtype(output))
        low, high = calculated.min().item(), calculated.max().item()
        if not (isfinite(low) and isfinite(high)
                and int(low) >= bounds.min and int(high) <= bounds.max):
            raise ValueError("floating result cannot be represented by the integer output dtype")
    _copy_tile(output, calculated)


def _integral_scalar(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and isfinite(value) and value == np.trunc(value):
        return int(value)
    return None


def _affine_scalar(value, dtype):
    if dtype.kind in "iu":
        bounds = np.iinfo(dtype)
        value = (_integral_scalar(value) - bounds.min) % (bounds.max - bounds.min + 1) + bounds.min
    return dtype.type(value).item()


class AffineOperation:
    """Evaluate an affine tile in a common dtype, then cast into the output."""

    workspace_bytes = 0

    def __init__(self, scale: float = 1.0, bias: float = 0.0):
        self.scale = scale
        self.bias = bias

    def _compute_dtype(self, source_dtype, output_dtype):
        dtype = _map_dtype(source_dtype, output_dtype)
        if np.iscomplexobj(self.scale) or np.iscomplexobj(self.bias):
            return _map_dtype(dtype, np.dtype("complex64"))
        if dtype.kind in "biu":
            if _integral_scalar(self.scale) is None or _integral_scalar(self.bias) is None:
                return np.dtype("float64")
            if dtype.kind == "b":
                return np.dtype("int64")
        return dtype

    def _map_workspace_bytes(self, descriptors, output_descriptor, *, cuda_alignment):
        dtype = self._compute_dtype(descriptors[0].dtype, output_descriptor.dtype)
        return _typed_workspace_bytes(output_descriptor, dtype, cuda_alignment)

    def process_tile(self, inputs, output, workspace, tile, stream):
        if len(inputs) != 1:
            raise ValueError("AffineOperation requires exactly one input")
        source = inputs[0]
        dtype = self._compute_dtype(_array_dtype(source), _array_dtype(output))
        target = _typed_tile(output, workspace, dtype)
        _copy_tile(target, source)
        scale, bias = _affine_scalar(self.scale, dtype), _affine_scalar(self.bias, dtype)
        if isinstance(target, np.ndarray):
            np.multiply(target, scale, out=target, dtype=dtype)
            np.add(target, bias, out=target, dtype=dtype)
        else:
            target.mul_(scale)
            target.add_(bias)
        _store_tile(output, target)


class AddOperation:
    """Add two aligned inputs in a common dtype, then cast into the output."""

    workspace_bytes = 0

    def _map_workspace_bytes(self, descriptors, output_descriptor, *, cuda_alignment):
        dtype = _map_dtype(*(item.dtype for item in descriptors), output_descriptor.dtype)
        return _typed_workspace_bytes(output_descriptor, dtype, cuda_alignment)

    def process_tile(self, inputs, output, workspace, tile, stream):
        if len(inputs) != 2:
            raise ValueError("AddOperation requires exactly two inputs")
        left, right = inputs
        dtype = _map_dtype(_array_dtype(left), _array_dtype(right), _array_dtype(output))
        target = _typed_tile(output, workspace, dtype)
        _copy_tile(target, left)
        if isinstance(target, np.ndarray):
            np.add(target, right, out=target, dtype=dtype)
        else:
            target.add_(right)
        _store_tile(output, target)


def _sum_dtype(dtype):
    if dtype.kind in "biu":
        return np.dtype("int64")
    return np.dtype("complex128" if dtype.kind == "c" else "float64")


def _integer_sum_fits_int64(page):
    size = prod(page.shape)
    bounds = np.iinfo(np.int64)
    low, high = int(page.min().item()), int(page.max().item())
    return low * size >= bounds.min and high * size <= bounds.max


class SumReducer:
    """Exact integer sum, or float64/complex128 accumulation in Page order."""

    workspace_bytes = 0
    name = "sum"

    def initial(self):
        return 0

    def _reduce_workspace_bytes(self, descriptor, *, cuda_alignment):
        dtype = _sum_dtype(np.dtype(descriptor.dtype))
        if cuda_alignment is None:
            return 0
        return _typed_workspace_bytes(descriptor, dtype, cuda_alignment)

    def consume_tile(self, page, workspace, tile: TileAccess, stream):
        dtype = _array_dtype(page)
        on_host = isinstance(page, np.ndarray)
        if dtype.kind in "biu" and not _integer_sum_fits_int64(page):
            host = page if on_host else page.cpu().numpy()
            return sum(map(int, host.flat))
        sum_dtype = _sum_dtype(dtype)
        if on_host:
            return page.sum(dtype=sum_dtype).item()
        target = _typed_tile(page, workspace, sum_dtype)
        if target is not page:
            _copy_tile(target, page)
        return target.sum().item()

    def combine(self, accumulator, partial):
        return accumulator + partial

    def finalize(self, accumulator):
        return accumulator


def _validate_host_partial(partial, page, workspace):
    # Plain containers are checked recursively so a borrowed view cannot be
    # retained indirectly in an otherwise valid partial result.
    pending = [partial]
    seen_containers = set()
    borrowed = tuple(item for item in (page, workspace) if isinstance(item, np.ndarray))
    while pending:
        value = pending.pop()
        value_type = type(value)
        if value_type in (tuple, list, dict):
            if id(value) not in seen_containers:
                seen_containers.add(id(value))
                pending.extend(value)
                if value_type is dict:
                    pending.extend(value.values())
            continue
        if value_type in (type(None), bool, int, float, complex, str, bytes):
            continue
        if isinstance(value, np.generic) and value.dtype.kind in "biufcSU":
            continue
        if value_type.__module__.startswith("torch"):
            if value.device.type != "cpu" or value.requires_grad:
                raise TypeError("reducer partial must contain detached host values")
            value = value.numpy()
        if type(value) is not np.ndarray or value.dtype.hasobject:
            raise TypeError("reducer partial must contain host scalars, plain containers, or host arrays")
        if any(np.may_share_memory(value, buffer) for buffer in borrowed):
            raise TypeError("reducer partial must not borrow the input Page or workspace")


@dataclass(frozen=True)
class StreamingExecutionReport:
    operation: str
    source_object_ids: tuple[str, ...]
    destination_object_id: Optional[str]
    tile_count: int
    tiles_processed: int
    input_bytes_processed: int
    output_bytes_written: int
    workspace_bytes_per_tile: int
    minimum_pool_bytes: int
    pool_capacity_bytes: int
    peak_pool_allocated_bytes: int
    peak_resident_page_bytes: int
    h2d_bytes: int
    device_evictions: int
    max_host_output_page_bytes: int
    max_staged_page_bytes: int
    elapsed_seconds: float
    commit_generation: Optional[int]
    committed: bool
    backend: str
    overlap_enabled: bool = False
    pipeline_depth: int = 1
    d2h_bytes: int = 0
    pinned_staging_capacity_bytes: int = 0
    pinned_staging_peak_bytes: int = 0
    host_staging_capacity_bytes: int = 0
    host_staging_peak_bytes: int = 0
    cleanup_errors: tuple[str, ...] = ()
    logical_page_shape: tuple[int, ...] = ()
    execution_tile_shape: tuple[int, ...] = ()
    candidate_payload_bytes_written: int = 0
    published_payload_bytes: int = 0
    staging_disk_bytes: int = 0
    commit_seconds: float = 0.0


@dataclass(frozen=True)
class StreamingResult:
    handle: Any
    report: StreamingExecutionReport


@dataclass(frozen=True)
class StreamingReductionResult:
    value: Any
    report: StreamingExecutionReport


class StreamingExecutor:
    """Single-stream, bounded-working-set matrix execution engine.

    Each tile is processed in this order: acquire immutable input Page replicas,
    allocate output/scratch buffers from the same DevicePool, run the callback on
    one stream, wait for completion, copy the output tile to bounded Host staging,
    and release temporary device allocations before advancing to the next tile.
    The destination Transaction publishes all output Pages atomically at the end.
    """

    def __init__(self, runtime, *, stream=None):
        if runtime.device_residency is None or runtime.device_pool is None:
            raise RuntimeError("StreamingExecutor requires a Runtime with an attached DevicePool")
        self.runtime = runtime
        self.manager = runtime.device_residency
        self.pool = runtime.device_pool
        self._torch = None
        self._owns_stream = False
        if self.pool.device.startswith("cuda"):
            try:
                import torch
            except ImportError as exc:  # pragma: no cover - CUDA environment only
                raise RuntimeError("CUDA streaming requires PyTorch") from exc
            if not torch.cuda.is_available():  # pragma: no cover - CUDA environment only
                raise RuntimeError("CUDA DevicePool is attached but CUDA is unavailable")
            self._torch = torch
            if stream is None:
                stream = torch.cuda.Stream(device=self.pool.device)
                self._owns_stream = True
            stream_device = getattr(stream, "device", self.pool.device)
            if torch.device(stream_device) != torch.device(self.pool.device):
                raise ValueError("stream device does not match the attached DevicePool")
        self.stream = stream

    def _stream_context(self):
        if self._torch is None:
            return nullcontext()
        return self._torch.cuda.stream(self.stream)

    @staticmethod
    def _workspace_size(operation) -> int:
        value = getattr(operation, "workspace_bytes", 0)
        if callable(value):
            value = value()
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise StreamingPlanError("operation.workspace_bytes must be a non-negative integer")
        return value

    def _build_map_plan(self, descriptors, output_descriptor, operation, *, pipeline_depth=1):
        workspace = self._workspace_size(operation)
        planned_workspace = getattr(operation, "_map_workspace_bytes", None)
        if planned_workspace is not None:
            cuda_alignment = self.pool.alignment if self._torch is not None else None
            workspace = max(workspace, planned_workspace(
                descriptors, output_descriptor, cuda_alignment=cuda_alignment,
            ))
        return AccessPlan.for_map(
            descriptors,
            output_descriptor,
            workspace_bytes=workspace,
            pool_capacity_bytes=self.pool.capacity_bytes,
            residency_capacity_bytes=self.manager.capacity_bytes,
            alignment=self.pool.alignment,
            pipeline_depth=pipeline_depth,
        )

    def _capture_input_snapshots(self, source_handles, stack):
        snapshots = {}
        with self.runtime._metadata_lock:
            for handle in source_handles:
                handle._ensure_open()
                if handle.object_id not in snapshots:
                    snapshots[handle.object_id] = stack.enter_context(handle.snapshot())
        return tuple(snapshots[handle.object_id] for handle in source_handles)

    def _bind_map(self, sources, destination, output_descriptor, stack):
        handles = sources if destination is None else (*sources, destination)
        snapshots = self._capture_input_snapshots(handles, stack)
        target = None if destination is None else snapshots[-1]
        inputs = snapshots[:len(sources)]
        descriptors = tuple(handle.descriptor(snap) for handle, snap in zip(sources, inputs))
        if destination is not None:
            target_descriptor = destination.descriptor(target)
            if output_descriptor is not None and output_descriptor != target_descriptor:
                raise StreamingPlanError("output_descriptor must match the destination descriptor")
            output_descriptor = target_descriptor
        elif output_descriptor is None:
            output_descriptor = descriptors[0]
        return inputs, descriptors, target, output_descriptor

    def _build_reduce_plan(self, descriptor, reducer):
        workspace = self._workspace_size(reducer)
        planned_workspace = getattr(reducer, "_reduce_workspace_bytes", None)
        if planned_workspace is not None:
            cuda_alignment = self.pool.alignment if self._torch is not None else None
            workspace = max(workspace, planned_workspace(descriptor, cuda_alignment=cuda_alignment))
        return AccessPlan.for_reduce(
            descriptor,
            workspace_bytes=workspace,
            pool_capacity_bytes=self.pool.capacity_bytes,
            residency_capacity_bytes=self.manager.capacity_bytes,
            alignment=self.pool.alignment,
        )

    def _allocate_workspace(self, size, owner, *, alignment=None):
        if size <= 0:
            return None
        return self.manager.allocate_workspace_buffer(size, owner=owner, alignment=alignment)

    def _view_workspace(self, lease, size):
        if lease is None:
            return None
        return lease.view("uint8", (size,))

    @staticmethod
    def _close_page_leases(leases):
        first_error = None
        for lease in reversed(leases):
            if lease is not None and not lease.closed:
                try:
                    lease.close(wait=True)
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    @staticmethod
    def _close_device_leases(leases):
        first_error = None
        for lease in reversed(leases):
            if lease is not None and not lease.closed:
                try:
                    lease.close(wait=True)
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    @staticmethod
    def _close_buffers(buffers):
        first_error = None
        for buffer in reversed(buffers):
            if buffer is not None and not buffer.closed:
                try:
                    buffer.close()
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def _cleanup_tile(self, page_leases=(), device_leases=(), buffers=()):
        """Attempt every cleanup action; never skip safe releases after one error."""
        first_error = None
        for cleanup in (
            lambda: self._close_page_leases(page_leases),
            lambda: self._close_device_leases(device_leases),
            lambda: self._close_buffers(buffers),
            lambda: self.manager.reap(wait=True),
        ):
            try:
                cleanup()
            except Exception as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error

    def _tile_metrics(self):
        pool_stats = self.pool.stats()
        residency_stats = self.manager.stats()
        return pool_stats.allocated_bytes, residency_stats.resident_bytes

    def transform(
        self,
        sources: Any | Sequence[Any],
        operation: StreamingOperation,
        *,
        destination=None,
        output_descriptor: MatrixDescriptor | None = None,
    ) -> StreamingResult:
        """Apply a page-local operation to one or more matrices.

        If ``destination`` is omitted, an empty output matrix is created and
        populated transactionally. If a destination is supplied, it is updated
        in-place at the logical-object level using COW and one atomic Manifest
        publication. Inputs are read from fixed Snapshots, so source and
        destination may be the same MemoryHandle.
        """
        if hasattr(sources, "object_id"):
            source_handles = (sources,)
        else:
            source_handles = tuple(sources)
        if not source_handles:
            raise ValueError("at least one source matrix is required")
        if any(handle._runtime is not self.runtime for handle in source_handles):
            raise ValueError("all source matrices must belong to the executor Runtime")
        if destination is not None and destination._runtime is not self.runtime:
            raise ValueError("destination must belong to the executor Runtime")
        if not callable(getattr(operation, "process_tile", None)):
            raise TypeError("operation must implement process_tile(inputs, output, workspace, tile, stream)")

        from contextlib import ExitStack

        started = perf_counter()
        output_handle = destination
        created_output = False
        transaction = None
        committed = False
        try:
            with ExitStack() as stack:
                snapshots, input_descriptors, target, output_descriptor = self._bind_map(
                    source_handles, destination, output_descriptor, stack,
                )

                plan = self._build_map_plan(input_descriptors, output_descriptor, operation)
                if self.runtime.budget is not None:
                    from .managed import validate_native_budget

                    validate_native_budget(self, plan)
                if destination is None:
                    output_handle = self.runtime.create_empty_matrix(output_descriptor)
                    created_output = True
                transaction = output_handle.begin_transaction()
                if target is not None and transaction.base_snapshot.manifest_id != target.manifest_id:
                    raise TransactionConflict("destination changed before the output transaction opened")
                if transaction.descriptor != output_descriptor:
                    raise StreamingPlanError(
                        "destination descriptor changed while the streaming transaction was opening"
                    )

                start_residency = self.manager.stats()
                peak_pool_allocated = self.pool.stats().allocated_bytes
                peak_resident = start_residency.resident_bytes
                input_bytes_processed = 0
                output_bytes_written = 0
                max_host_output = 0
                tiles_processed = 0

                for tile in plan.iter_tiles():
                    page_leases = []
                    device_leases = []
                    buffers = []
                    try:
                        for handle, snapshot in zip(source_handles, snapshots):
                            page_lease = handle.lease_device_page(
                                tile.coordinate,
                                snapshot=snapshot,
                                owner=f"streaming-input:{tile.coordinate}",
                            )
                            page_leases.append(page_lease)
                        output_buffer = self._allocate_workspace(
                            tile.output_bytes, f"streaming-output:{tile.coordinate}",
                            alignment=np.dtype(output_descriptor.dtype).alignment,
                        )
                        buffers.append(output_buffer)
                        output_lease = output_buffer.lease(owner=f"streaming-output:{tile.coordinate}")
                        device_leases.append(output_lease)
                        workspace_buffer = self._allocate_workspace(
                            plan.workspace_bytes, f"streaming-scratch:{tile.coordinate}"
                        )
                        if workspace_buffer is not None:
                            buffers.append(workspace_buffer)
                            workspace_lease = workspace_buffer.lease(
                                owner=f"streaming-scratch:{tile.coordinate}"
                            )
                            device_leases.append(workspace_lease)
                        else:
                            workspace_lease = None

                        input_views = [lease.view() for lease in page_leases]
                        output_view = output_lease.view(
                            output_descriptor.dtype, tile.region.shape
                        )
                        workspace_view = self._view_workspace(
                            workspace_lease, plan.workspace_bytes
                        )
                        with self._stream_context():
                            with ExitStack() as uses:
                                for lease in page_leases:
                                    uses.enter_context(lease.use_on(self.stream))
                                uses.enter_context(output_lease.use_on(self.stream))
                                if workspace_lease is not None:
                                    uses.enter_context(workspace_lease.use_on(self.stream))
                                returned = operation.process_tile(
                                    input_views, output_view, workspace_view, tile, self.stream
                                )
                                if returned is not None:
                                    raise TypeError(
                                        "process_tile must write into output and return None"
                                    )

                        # The single-stream execution is intentionally synchronous
                        # at each tile boundary. This makes buffer reuse and the
                        # transaction's Host staging lifetime straightforward.
                        self._close_page_leases(page_leases)
                        self._close_device_leases(device_leases)

                        raw = output_buffer.read()
                        output_array = np.frombuffer(
                            raw, dtype=np.dtype(output_descriptor.dtype)
                        ).copy().reshape(tile.region.shape)
                        max_host_output = max(max_host_output, int(output_array.nbytes))
                        transaction.write(tile.region, output_array)
                        input_bytes_processed += sum(tile.input_bytes)
                        output_bytes_written += tile.output_bytes
                        tiles_processed += 1
                        pool_allocated, resident = self._tile_metrics()
                        peak_pool_allocated = max(peak_pool_allocated, pool_allocated)
                        peak_resident = max(peak_resident, resident)
                    except Exception as exc:
                        raise StreamingExecutionError(
                            f"streaming map failed at Page coordinate {tile.coordinate}: {exc}"
                        ) from exc
                    finally:
                        # Close requests are idempotent. If event completion fails,
                        # the underlying DevicePool retains the allocation safely.
                        self._cleanup_tile(page_leases, device_leases, buffers)

                end_residency = self.manager.stats()
                operation_name = getattr(operation, "name", type(operation).__name__)
                commit_started = perf_counter()
                commit_result = transaction.commit()
                commit_seconds = perf_counter() - commit_started
                committed = True
                report = StreamingExecutionReport(
                    operation=operation_name,
                    source_object_ids=tuple(handle.object_id for handle in source_handles),
                    destination_object_id=output_handle.object_id,
                    tile_count=plan.tile_count,
                    tiles_processed=tiles_processed,
                    input_bytes_processed=input_bytes_processed,
                    output_bytes_written=output_bytes_written,
                    workspace_bytes_per_tile=plan.workspace_bytes,
                    minimum_pool_bytes=plan.minimum_pool_bytes,
                    pool_capacity_bytes=self.pool.capacity_bytes,
                    peak_pool_allocated_bytes=peak_pool_allocated,
                    peak_resident_page_bytes=peak_resident,
                    h2d_bytes=max(0, end_residency.upload_bytes - start_residency.upload_bytes),
                    device_evictions=max(0, end_residency.eviction_count - start_residency.eviction_count),
                    max_host_output_page_bytes=max_host_output,
                    max_staged_page_bytes=transaction.staging_max_page_buffer_bytes,
                    staging_disk_bytes=transaction.staging_disk_bytes,
                    elapsed_seconds=perf_counter() - started,
                    commit_generation=commit_result.generation,
                    committed=commit_result.committed,
                    backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                    cleanup_errors=commit_result.cleanup_errors,
                    logical_page_shape=output_descriptor.page_shape,
                    execution_tile_shape=output_descriptor.page_shape,
                    candidate_payload_bytes_written=commit_result.candidate_payload_bytes_written,
                    published_payload_bytes=commit_result.published_payload_bytes,
                    commit_seconds=commit_seconds,
                    overlap_enabled=False,
                    pipeline_depth=1,
                    d2h_bytes=output_bytes_written,
                )
            return StreamingResult(output_handle, report)
        except Exception:
            if transaction is not None and not transaction._closed:
                transaction.rollback()
            if created_output and output_handle is not None and not committed:
                self.runtime.delete_matrix(output_handle)
            raise

    def reduce(self, source, reducer=None) -> StreamingReductionResult:
        """Run a streaming reduction over a full matrix without assembling it."""
        reducer = SumReducer() if reducer is None else reducer
        if source._runtime is not self.runtime:
            raise ValueError("source must belong to the executor Runtime")
        if not callable(getattr(reducer, "consume_tile", None)):
            raise TypeError("reducer must implement consume_tile(page, workspace, tile, stream)")
        started = perf_counter()
        with source.snapshot() as snapshot:
            descriptor = source.descriptor(snapshot=snapshot)
            plan = self._build_reduce_plan(descriptor, reducer)
            if self.runtime.budget is not None:
                from .managed import validate_native_budget

                validate_native_budget(self, plan)
            accumulator = reducer.initial() if callable(getattr(reducer, "initial", None)) else None
            start_residency = self.manager.stats()
            peak_pool_allocated = self.pool.stats().allocated_bytes
            peak_resident = start_residency.resident_bytes
            input_bytes_processed = 0
            tiles_processed = 0
            for tile in plan.iter_tiles():
                lease = None
                workspace_buffer = None
                workspace_lease = None
                try:
                    lease = source.lease_device_page(
                        tile.coordinate, snapshot=snapshot,
                        owner=f"streaming-reduce:{tile.coordinate}",
                    )
                    if plan.workspace_bytes:
                        workspace_buffer = self._allocate_workspace(
                            plan.workspace_bytes, f"streaming-reduce-scratch:{tile.coordinate}"
                        )
                        workspace_lease = workspace_buffer.lease(
                            owner=f"streaming-reduce-scratch:{tile.coordinate}"
                        )
                    view = lease.view()
                    workspace_view = self._view_workspace(workspace_lease, plan.workspace_bytes)
                    with self._stream_context():
                        with ExitStack() as uses:
                            uses.enter_context(lease.use_on(self.stream))
                            if workspace_lease is not None:
                                uses.enter_context(workspace_lease.use_on(self.stream))
                            partial = reducer.consume_tile(view, workspace_view, tile, self.stream)
                            _validate_host_partial(partial, view, workspace_view)
                    lease.close(wait=True)
                    if workspace_lease is not None:
                        workspace_lease.close(wait=True)
                    if callable(getattr(reducer, "combine", None)):
                        accumulator = reducer.combine(accumulator, partial)
                    else:
                        accumulator = partial
                    input_bytes_processed += tile.input_bytes[0]
                    tiles_processed += 1
                    pool_allocated, resident = self._tile_metrics()
                    peak_pool_allocated = max(peak_pool_allocated, pool_allocated)
                    peak_resident = max(peak_resident, resident)
                except Exception as exc:
                    raise StreamingExecutionError(
                        f"streaming reduction failed at Page coordinate {tile.coordinate}: {exc}"
                    ) from exc
                finally:
                    self._cleanup_tile(
                        (lease,) if lease is not None else (),
                        (workspace_lease,) if workspace_lease is not None else (),
                        (workspace_buffer,) if workspace_buffer is not None else (),
                    )
            value = reducer.finalize(accumulator) if callable(getattr(reducer, "finalize", None)) else accumulator
            end_residency = self.manager.stats()
            report = StreamingExecutionReport(
                operation=getattr(reducer, "name", type(reducer).__name__),
                source_object_ids=(source.object_id,),
                destination_object_id=None,
                tile_count=plan.tile_count,
                tiles_processed=tiles_processed,
                input_bytes_processed=input_bytes_processed,
                output_bytes_written=0,
                workspace_bytes_per_tile=plan.workspace_bytes,
                minimum_pool_bytes=plan.minimum_pool_bytes,
                pool_capacity_bytes=self.pool.capacity_bytes,
                peak_pool_allocated_bytes=peak_pool_allocated,
                peak_resident_page_bytes=peak_resident,
                h2d_bytes=max(0, end_residency.upload_bytes - start_residency.upload_bytes),
                device_evictions=max(0, end_residency.eviction_count - start_residency.eviction_count),
                max_host_output_page_bytes=0,
                max_staged_page_bytes=0,
                elapsed_seconds=perf_counter() - started,
                commit_generation=None,
                committed=False,
                backend=str(getattr(self.pool._backend, "name", type(self.pool._backend).__name__)),
                logical_page_shape=descriptor.page_shape,
                execution_tile_shape=descriptor.page_shape,
            )
            return StreamingReductionResult(value, report)

    def close(self):
        """Synchronize an internally-created stream; caller-owned streams stay owned by caller."""
        if self._owns_stream and self.stream is not None:
            self.stream.synchronize()
            self._owns_stream = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
