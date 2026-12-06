"""Run trusted adapters through declared regions and bounded scratch leases."""

from contextlib import ExitStack

import torch

from memt_sglang.runtime.matrix.compatibility import require_compatible
from memt_sglang.runtime.matrix.coverage import covers
from memt_sglang.runtime.matrix.plans import ExecutionMode
from memt_sglang.runtime.matrix.reuse import (
    ReusingSegmentManager,
    ReusingTransactionManager,
)
from memt_sglang.runtime.matrix.window import WindowBindings


class _ImmediateCompletion:
    def query(self):
        return True


class _DeferredCompletion:
    def __init__(self):
        self.event = None

    def set(self, event):
        if self.event is None:
            self.event = event

    def query(self):
        return self.event is not None and self.event.query()


def _is_padding(object_id):
    return object_id is None or (type(object_id) is int and object_id < 0)


class MatrixBindings:
    def __init__(
        self, segments, snapshot, access, transaction=None, *, completion=None,
        object_id=None, request_id=None,
    ):
        self.segments, self.snapshot = segments, snapshot
        self.access, self.transaction = access, transaction
        self.completion = completion
        self._attribution = (object_id, request_id)
        self._stack = ExitStack()
        self._allocated = 0

    def read(self, region):
        if not covers(self.access.reads, region):
            raise ValueError("Adapter read exceeds its declared set")
        count = region.shape[0] * region.shape[1] * 4
        if self._allocated + count > self.access.scratch_bytes:
            raise MemoryError("Adapter exceeded its declared scratch requirement")
        output = self._stack.enter_context(
            self.segments.pages.scratch(region.shape, attribution=self._attribution)
        )
        self._allocated += count
        self.segments.read_into(
            self.snapshot, region, output, attribution=self._attribution
        )
        return output

    def write(self, region, value):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write(region, value)

    def write_sparse(self, matrix_id, coordinates, values):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot write")
        self.transaction.write_sparse(matrix_id, coordinates, values)

    def read_page_table(self, keys, device):
        return torch.tensor(
            self._addresses(keys, write=False), dtype=torch.int64, device=device
        )

    def write_page_table(self, keys, device):
        if self.transaction is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return torch.tensor(
            self._addresses(keys, write=True), dtype=torch.int64, device=device
        )

    def _addresses(self, keys, *, write):
        table = self.transaction.owned if write else self.snapshot.table
        refs = self._resolve_refs(table, keys)
        return self._stack.enter_context(
            self.segments.pages.pinned_addresses(
                refs, completion=self.completion, attribution=self._attribution
            )
        )

    def _resolve_refs(self, table, keys):
        refs = []
        for key in keys:
            ref = table.get(key)
            if ref is None:
                raise ValueError(f"No page is mapped for tile {key}")
            refs.append(ref)
        return refs

    def close(self):
        self._stack.close()


class MatrixBatchBindings:
    """Combine independent object bindings into one padded execution batch."""

    def __init__(self, readers, writers=None):
        self.readers, self.writers = tuple(readers), writers

    def read_page_table(self, keys, device):
        return self._page_table(self.readers, keys, device, write=False)

    def write_page_table(self, keys, device):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot provide write pages")
        return self._page_table(self.writers, keys, device, write=True)

    def _page_table(self, bindings, keys, device, *, write):
        addresses = []
        for binding in bindings:
            if binding is None:
                addresses.extend([0] * len(keys))
            else:
                addresses.extend(binding._addresses(keys, write=write))
        return torch.tensor(addresses, dtype=torch.int64, device=device).view(
            len(bindings), len(keys)
        )

    def mark_written(self, keys):
        if self.writers is None:
            raise RuntimeError("Read-only execution cannot mark writes")
        for binding in dict.fromkeys(x for x in self.writers if x is not None):
            transaction = binding.transaction
            transaction.mark_written_many(
                transaction.descriptors[key.matrix_id].region for key in keys
            )


class MatrixStep:
    """Keep snapshots and candidate writers alive across an execution graph."""

    def __init__(self, runtime, access, *, request_id=None):
        self.runtime, self.access = runtime, access
        self.request_id = request_id
        self._stack = ExitStack()
        self._binding_stack = ExitStack()
        self._readers = {}
        self._writers = {}
        self._sources = {}
        self._transactions = []
        self._closed = False
        self._completion = (
            _DeferredCompletion() if runtime.pages.device.type == "cuda" else None
        )

    def add_reader(self, object_id, *, consumer=None):
        if object_id in self._readers:
            return
        snapshot = self._stack.enter_context(
            self.runtime.segments.snapshot(
                object_id, consumer=consumer, fence=self._completion is None
            )
        )
        bindings = MatrixBindings(
            self.runtime.segments,
            snapshot,
            self.access,
            completion=self._completion,
            object_id=object_id,
            request_id=self.request_id,
        )
        self._readers[object_id] = bindings
        self._binding_stack.callback(bindings.close)

    def add_writer(self, source, target, plan, *, consumer=None, owner=None):
        if target in self._writers:
            if source != self._sources[target]:
                raise RuntimeError("Conflicting source for a candidate writer")
            return
        self._sources[target] = source
        self.add_reader(source, consumer=consumer)
        transaction = self._stack.enter_context(
            self.runtime.transactions.begin_from(
                source,
                target,
                self._readers[source].snapshot,
                plan,
                consumer=consumer,
                owner=owner,
                request_id=self.request_id,
            )
        )
        self._transactions.append(transaction)
        bindings = MatrixBindings(
            self.runtime.segments,
            transaction.base,
            self.access,
            transaction,
            completion=self._completion,
            object_id=target,
            request_id=self.request_id,
        )
        self._writers[target] = bindings
        self._binding_stack.callback(bindings.close)

    def bindings(self, reads, writes=None):
        readers = [
            None if _is_padding(object_id) else self._readers[object_id]
            for object_id in reads
        ]
        if writes is None:
            return MatrixBatchBindings(readers)
        writers = [
            None if _is_padding(object_id) else self._writers[object_id]
            for object_id in writes
        ]
        return MatrixBatchBindings(readers, writers)

    def run_tiled(self, adapter, read_id, write_id, request):
        """Drive one object's TILED plan on this step's snapshot/transaction.

        Reuses the snapshot and candidate writer already acquired by
        ``add_reader``/``add_writer``, so the live step keeps ownership of
        fencing, completion and the final commit. Only the per-stage windowed
        reads/writes are driven here; ``MatrixStep.commit`` still publishes the
        candidates. This keeps the live path off the separate
        ``MatrixRuntime.execute`` transaction lifecycle.
        """
        if not hasattr(adapter, "execute_stage"):
            raise ValueError("Adapter does not implement staged (TILED) execution")
        if write_id is not None:
            transaction = self._writers[write_id].transaction
            source = transaction.base
        else:
            transaction = None
            source = self._readers[read_id].snapshot
        plan = adapter.plan(source.descriptors, request)
        access = plan.access
        if access.mode != ExecutionMode.TILED:
            raise ValueError("run_tiled requires a TILED access plan")
        self.last_window_peak = 0
        for stage in access.stages:
            window = WindowBindings(
                self.runtime.segments,
                source,
                access,
                stage,
                transaction,
                completion=None,
                object_id=write_id if write_id is not None else read_id,
                request_id=self.request_id,
            )
            self.last_window_peak = max(self.last_window_peak, window.nbytes)
            try:
                adapter.execute_stage(window, request, stage)
            finally:
                window.close()

    def _set_completion(self, event):
        if self._completion is None:
            return
        if event is None:
            self.runtime.pages.fence()
            event = _ImmediateCompletion()
        self._completion.set(event)
        self.runtime.pages.poll()

    def commit(self, completion=None, *, fenced=False):
        """Publish candidates after an optional completion has been confirmed.

        ``fenced`` reports that the caller already synchronized the completion
        on this stream, so the transaction does not synchronize a second time.
        """
        self._set_completion(completion)
        self._binding_stack.close()
        for transaction in self._transactions:
            transaction.commit(fence=not fenced)

    def close(self, completion=None):
        if self._closed:
            return
        self._closed = True
        self._set_completion(completion)
        try:
            self._binding_stack.close()
        finally:
            self._stack.close()


class MatrixRuntime:
    def __init__(self, pages, segments=None, *, ledger=None):
        self.pages = pages
        if ledger is None:
            ledger = getattr(pages, "_ledger", None)
        self.ledger = ledger
        self.segments = segments or ReusingSegmentManager(pages, ledger=ledger)
        if self.segments.pages is not pages:
            raise ValueError("Segment and execution page managers differ")
        self.transactions = ReusingTransactionManager(self.segments)

    def execute(self, object_id, adapter, request, *, request_id=None):
        contract = adapter.contract
        with self.segments.snapshot(
            object_id, consumer=contract.compatibility
        ) as source:
            plan = adapter.plan(source.descriptors, request)
            target = dict(source.descriptors)
            if plan.update is not None:
                target.update({d.matrix_id: d for d in plan.update.descriptors})
            plan.access.validate(source.descriptors, target)
            if plan.access.mode not in contract.modes:
                raise ValueError("Adapter did not declare this execution capability")
            if plan.access.mode == ExecutionMode.TILED:
                if plan.access.scratch_bytes > self.pages.scratch_capacity:
                    raise MemoryError("TILED execution exceeds its scratch budget")
                if (
                    plan.access.window_bytes + plan.access.scratch_bytes
                    > self.pages.max_bytes
                ):
                    raise MemoryError(
                        "TILED window and scratch exceed the managed byte budget"
                    )
                # Compatibility is checked again when acquiring the writer snapshot.
                require_compatible(
                    self.segments.policy, source.compatibility, contract.compatibility
                )
                return self._run_tiled(
                    object_id, adapter, request, source, plan, request_id=request_id
                )
            if plan.access.mode != ExecutionMode.FULL_WORKING_SET:
                raise ValueError("This executor only supports full working sets")
            if plan.access.scratch_bytes > self.pages.scratch_capacity:
                raise MemoryError(
                    "Full-working-set execution exceeds its scratch budget"
                )
            # Compatibility is checked again when acquiring the writer snapshot.
            require_compatible(
                self.segments.policy, source.compatibility, contract.compatibility
            )
            if plan.update is None:
                return self._run(
                    object_id, adapter, request, source, plan.access,
                    request_id=request_id,
                )
            with self.transactions.begin(
                object_id, plan.update, consumer=contract.compatibility,
                request_id=request_id,
            ) as transaction:
                if transaction.base is not source:
                    raise RuntimeError("Plan base changed before write admission")
                result = self._run(
                    object_id, adapter, request, source, plan.access, transaction,
                    request_id=request_id,
                )
                transaction.commit()
                return result

    def _run(
        self, object_id, adapter, request, source, access, transaction=None,
        *, request_id=None,
    ):
        bindings = MatrixBindings(
            self.segments, source, access, transaction,
            object_id=object_id, request_id=request_id,
        )
        try:
            return adapter.execute(bindings, request)
        finally:
            bindings.close()

    def _run_tiled(self, object_id, adapter, request, source, plan, *, request_id=None):
        """Drive a TILED plan stage by stage, one bounded window at a time.

        Each stage opens a :class:`WindowBindings` pinned only to that stage's
        declared tiles, closes it before the next stage starts, so peak pinned
        bytes never exceed ``access.window_bytes``. On CUDA the synchronous
        ``close`` fences before releasing, which serializes stages (the
        budget-preserving baseline; double-buffering is a later optimization).
        """
        access = plan.access
        if not hasattr(adapter, "execute_stage"):
            raise ValueError("Adapter does not implement staged (TILED) execution")
        self.last_window_peak = 0

        def run_stages(transaction=None):
            for stage in access.stages:
                bindings = WindowBindings(
                    self.segments,
                    source,
                    access,
                    stage,
                    transaction,
                    completion=None,
                    object_id=object_id,
                    request_id=request_id,
                )
                self.last_window_peak = max(self.last_window_peak, bindings.nbytes)
                try:
                    adapter.execute_stage(bindings, request, stage)
                finally:
                    bindings.close()

        if plan.update is None:
            run_stages()
            return None
        with self.transactions.begin(
            object_id, plan.update, consumer=adapter.contract.compatibility,
            request_id=request_id,
        ) as transaction:
            if transaction.base is not source:
                raise RuntimeError("Plan base changed before write admission")
            run_stages(transaction)
            transaction.commit()
            return None
