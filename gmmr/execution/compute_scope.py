"""Experimental layer-scoped managed scratch and external CUDA admission.

Managed scratch uses DevicePool allocations, not a second CUDA allocator.
External CUDA admission is a caller-declared envelope and boundary check,
not an allocation interceptor or a hard whole-process GPU limit.
"""

from dataclasses import dataclass
from math import prod

import numpy as np

from ..errors import ResourceBudgetExceeded


@dataclass(frozen=True)
class ScratchSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Scratch name must be nonempty")
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("Scratch shape must have positive integer dimensions")
        if self.dtype != "bfloat16" and np.dtype(self.dtype).kind not in "biufc":
            raise ValueError("Scratch requires a primitive numeric dtype")

    @property
    def itemsize(self):
        return 2 if self.dtype == "bfloat16" else np.dtype(self.dtype).itemsize

    @property
    def alignment(self):
        return 2 if self.dtype == "bfloat16" else np.dtype(self.dtype).alignment

    @property
    def nbytes(self):
        return prod(self.shape) * self.itemsize


@dataclass(frozen=True)
class ExternalCudaEnvelope:
    """Allocator-reserved limit including model, pool and allocator cache.

    incremental_bytes is a conservative caller declaration for all external
    allocations during this scope, including escaped residuals. Unknown
    vendor workspace must be included by the caller; this is not inferred.
    """
    reserved_limit_bytes: int
    incremental_bytes: int

    def __post_init__(self):
        if (
            type(self.reserved_limit_bytes) is not int
            or type(self.incremental_bytes) is not int
            or self.reserved_limit_bytes <= 0
            or not 0 <= self.incremental_bytes <= self.reserved_limit_bytes
        ):
            raise ValueError("Invalid external CUDA envelope")


@dataclass(frozen=True)
class ComputeAdmission:
    scratch_bytes: int
    scratch_aligned_upper_bytes: int
    page_working_bytes: int
    managed_working_upper_bytes: int
    external_incremental_bytes: int | None
    reserved_before_bytes: int | None


class DeviceComputeScope:
    """One serial layer's borrowed scratch, retained until its stream fences.

    The caller must serialize direct device/transaction operations and must
    not retain scratch views or dispatch them to a different stream.
    page_working_bytes is an advisory upper estimate of concurrently needed
    input/output/workspace allocations, including alignment. Allocations
    still use the normal bounded allocator and can fail due to fragmentation
    or other owners. Only one such scope per Runtime is supported.
    """

    def __init__(self, runtime, specs, *, page_working_bytes, stream=None, external=None):
        if type(page_working_bytes) is not int or page_working_bytes < 0:
            raise ValueError("page_working_bytes must be a nonnegative integer")
        if external is not None and not isinstance(external, ExternalCudaEnvelope):
            raise TypeError("external must be an ExternalCudaEnvelope")
        self.runtime = runtime
        self.specs = tuple(specs)
        if any(not isinstance(s, ScratchSpec) for s in self.specs):
            raise TypeError("Expected ScratchSpec values")
        if len({s.name for s in self.specs}) != len(self.specs):
            raise ValueError("Duplicate scratch name")
        self.page_working_bytes = page_working_bytes
        self.stream = stream
        self.external = external
        self._owners = []
        self._views = {}
        self._used = False
        self._active = False
        self._torch = None
        self._device = None
        self.admission = None
        self.reserved_after_bytes = None

    def _observe_entry(self):
        if self.external is None:
            return None
        torch = self._torch
        reserved = int(torch.cuda.memory_reserved(self._device))
        free, _ = torch.cuda.mem_get_info(self._device)
        extra = self.external.incremental_bytes
        # memory_reserved already includes the preallocated DevicePool.
        # Do not add its logical capacity again.
        if reserved + extra > self.external.reserved_limit_bytes:
            raise ResourceBudgetExceeded("Declared external CUDA envelope exceeds allocator-reserved limit")
        if extra > free:
            raise ResourceBudgetExceeded("Declared external CUDA growth exceeds observed free device memory")
        return reserved

    def open(self):
        rt = self.runtime
        with rt._execution_lock:
            rt._ensure_open()
            if self._used or rt._compute_scope is not None:
                raise RuntimeError("Only one active, single-use compute scope is allowed")
            if rt.budget is None or rt.device_residency is None:
                raise ValueError("Managed compute scope requires a budgeted DevicePool")
            self._used = True
            pool = rt.device_pool
            cuda = pool.device.startswith("cuda")
            if cuda:
                import torch
                self._torch = torch
                self._device = torch.device(pool.device)
                current = torch.cuda.current_stream(self._device)
                self.stream = current if self.stream is None else self.stream
                if self.stream != current:
                    raise ValueError("Compute scope must use the caller's current stream")
            elif self.external is not None or self.stream is not None:
                raise ValueError("CUDA envelope/stream requires CUDA")
            if not cuda and any(s.dtype == "bfloat16" for s in self.specs):
                raise ValueError("BF16 scratch requires the CUDA backend")
            scratch = sum(s.nbytes for s in self.specs)
            aligned = sum(s.nbytes + max(pool.alignment, s.alignment) - 1 for s in self.specs)
            total = aligned + self.page_working_bytes
            if total > pool.capacity_bytes:
                raise ResourceBudgetExceeded("Layer scratch and page working set exceed DevicePool")
            before = self._observe_entry()
            self.admission = ComputeAdmission(
                scratch, aligned, self.page_working_bytes, total,
                None if self.external is None else self.external.incremental_bytes, before,
            )
            # Publish owner before allocation; close() can retry a failed
            # fence or release without dropping the final ownership token.
            with rt._metadata_lock:
                rt._ensure_open()
                rt._compute_scope = self
            self._active = True
            try:
                for spec in self.specs:
                    buffer = rt.device_residency.allocate_workspace_buffer(
                        spec.nbytes, alignment=spec.alignment, owner="compute:" + spec.name)
                    self._owners.append([buffer, None])
                    lease = buffer.lease(owner="compute:" + spec.name)
                    self._owners[-1][1] = lease
                    self._views[spec.name] = lease.view(spec.dtype, spec.shape)
                return self
            except BaseException as error:
                try:
                    self.close()
                except BaseException as cleanup:
                    error.add_note(f"Compute scope cleanup remains owned: {cleanup}")
                raise

    def view(self, name):
        if not self._active:
            raise RuntimeError("Compute scope is not active")
        return self._views[name]

    def check_external(self):
        """Boundary observation, not a measurement of transient peak."""
        if self.external is not None:
            self.reserved_after_bytes = int(self._torch.cuda.memory_reserved(self._device))
            if self.reserved_after_bytes > self.external.reserved_limit_bytes:
                raise ResourceBudgetExceeded("Observed CUDA allocator reservation exceeds declared limit")
            if self.reserved_after_bytes - self.admission.reserved_before_bytes > self.external.incremental_bytes:
                raise ResourceBudgetExceeded("Observed CUDA reservation growth exceeds declared increment")

    def close(self):
        if not self._active:
            return
        rt = self.runtime
        with rt._execution_lock:
            # Synchronize before relinquishing ANY scratch: raw Torch views
            # can have been used even when a model operation raised.
            if self.stream is not None:
                self.stream.synchronize()
            self._views.clear()
            while self._owners:
                buffer, lease = self._owners[-1]
                if lease is not None:
                    lease.close(wait=True)
                buffer.close()
                rt.device_residency.reap(wait=True)
                if rt.device_pool.has_allocation(buffer.allocation_id, buffer.generation):
                    raise RuntimeError("Compute scratch allocation still owned")
                self._owners.pop()
            with rt._metadata_lock:
                if rt._compute_scope is not self:
                    raise RuntimeError("Compute scope ownership mismatch")
                rt._compute_scope = None
            self._active = False

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            try:
                self.check_external()
            except BaseException as error:
                try:
                    self.close()
                except BaseException as cleanup:
                    error.add_note(f"Compute scope cleanup remains owned: {cleanup}")
                raise
            self.close()
        else:
            try:
                self.close()
            except BaseException as cleanup:
                exc.add_note(f"Compute scope cleanup remains owned: {cleanup}")
        return False
