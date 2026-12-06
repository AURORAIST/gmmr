# 在一次模型前向中按会话分组运行各层的记忆读写，将增量填回原 token 行，并更新提交进度。

"""Eager baseline: execute independent samples with one shared step lifecycle."""

import os
from contextlib import nullcontext
from copy import copy

import torch

from memt_sglang.protocol import SessionError
from memt_sglang.runtime.features import enabled
from memt_sglang.runtime.metrics import RuntimeMetrics
from memt_sglang.runtime.rank.agreement import RankAgreement
from memt_sglang.runtime.rank.forward import abort_failed_commits, admission_signature
from memt_sglang.runtime.residency.events import record_completion
from memt_sglang.runtime.residency.manager import MemoryResidencyManager
from memt_sglang.runtime.residency.types import ResidencyRequest
from memt_sglang.runtime.session.plan import StepPlan
from memt_sglang.runtime.session.prepared import ResolvedStateBinding, prepare_group
from memt_sglang.runtime.session.worker_sessions import WorkerSessions
from memt_sglang.runtime.state.device import StatePool
from memt_sglang.runtime.state.registry import state_locked
from memt_sglang.runtime.tracing import RuntimeTracer


def _metadata_stream(device):
    """Partition every device metadata buffer by its actual creation stream."""
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


class MemoryRuntime:
    def __init__(
        self,
        pool: StatePool,
        *,
        host_pool=None,
        transfer_engine=None,
        ranks=None,
        metrics=None,
        tracer=None,
        matrix_contract=True,
    ):
        self.pool = pool
        if pool.state_layout == "paged" and enabled("MEMORY_DECODE_GRAPH"):
            raise ValueError("Paged state layout requires eager Memory execution")
        self.host_pool = host_pool
        self.metrics = metrics or RuntimeMetrics()
        self.tracer = tracer or RuntimeTracer()
        self.ranks = ranks if ranks is not None else RankAgreement()
        self.plan: StepPlan | None = None
        self._layers: set[int] = set()
        self.worker_sessions = WorkerSessions(
            pool, host_pool=host_pool, metrics=self.metrics, tracer=self.tracer
        )
        self._state_lock = self.worker_sessions._state_lock
        self._execution_stream = None
        self.residency = MemoryResidencyManager(
            self.worker_sessions.states,
            host_pool=host_pool,
            transfer_engine=transfer_engine,
            metrics=self.metrics,
            tracer=self.tracer,
        )
        self._residency_lease = None
        self.kv_sessions = set()
        self.metadata_cache = enabled("METADATA_CACHE")
        self.slot_read = enabled("SLOT_READ")
        self.padded_decode_query = enabled("PADDED_DECODE_QUERY")
        self._prepared_groups = {}
        self._resolved_states: dict[str, ResolvedStateBinding] = {}
        self._write_operations = {}
        self.matrix_contract = matrix_contract
        self._matrix_adapters = {}
        # Opt-in TILED head-subset streaming window budget (bytes). 0 disables
        # it and keeps the FULL_WORKING_SET path byte-for-byte unchanged.
        self._tiled_window_bytes = int(os.environ.get("MEMT_TILED_WINDOW_BYTES", "0") or 0)
        self._matrix_bridge = None
        self._matrix_contract = None
        self._matrix_step = None
        self._matrix_ledger = None
        if matrix_contract and pool.state_layout == "paged":
            from memt_sglang.runtime.matrix.compatibility import (
                CompatibilityDescriptor,
            )
            from memt_sglang.runtime.matrix.contract import MemoryContract
            from memt_sglang.runtime.matrix.descriptor import MatrixDescriptor
            from memt_sglang.runtime.matrix.ledger import Ledger
            from memt_sglang.runtime.matrix.pool import MatrixPoolBridge

            self._matrix_ledger = Ledger()

            descriptors = []
            groups = {}
            for layer, shape in pool.geometry.layer_shapes.items():
                _, width, rows, columns = shape
                groups[layer] = tuple(
                    f"layer.{layer}.head.{head}" for head in range(width)
                )
                descriptors.extend(
                    MatrixDescriptor(matrix_id, (rows, columns), (rows, columns))
                    for matrix_id in groups[layer]
                )
            self._matrix_contract = MemoryContract(
                tuple(descriptors),
                CompatibilityDescriptor(
                    "MemT",
                    "native-matrix-fp32-v1",
                    "native-packed-memory-v1",
                    (("memory_runtime", "native-page-contract-v1"),),
                ),
            )
            self._matrix_bridge = MatrixPoolBridge(
                pool,
                self._matrix_contract,
                groups,
                ledger=self._matrix_ledger,
                # TILED windows read stage tiles through the shared scratch pool;
                # size it to the configured window budget (0 when TILED is off).
                scratch_bytes=self._tiled_window_bytes * 16,
            )
            pool.install_matrix_delegate(self._matrix_bridge)

    @state_locked
    def begin(self, forward_batch, *, graph=False) -> StepPlan:
        self.ranks.ensure_ready("admission")
        previous = self.plan
        try:
            with self.tracer.span(
                "memt.step.begin",
                rids=len(forward_batch.rids or ()),
                graph=graph,
                status="admitting",
            ):
                return self.ranks.run(
                    "admission",
                    lambda: self._begin_local(forward_batch, graph),
                    signature=lambda plan: admission_signature(self, plan, graph),
                )
        except BaseException:
            if previous is None and self.plan is not None:
                for op in self._write_operations.values():
                    self.worker_sessions.states.cancel_write(op.handle, op)
                if self._residency_lease is not None:
                    self.residency.cancel(self._residency_lease)
                self._clear_step()
            raise

    def _begin_local(self, forward_batch, graph) -> StepPlan:
        if self.plan is not None:
            raise SessionError("Previous step has not finished")
        batch = copy(forward_batch)
        batch.rids = [
            rid
            if rid in self.worker_sessions.requests
            and not self.worker_sessions.requests[rid].complete
            else "retired"
            for rid in (forward_batch.rids or [])
        ]
        plan = StepPlan.from_batch(batch)
        # Validate every prepared binding before any admission or metadata change.
        for sample in plan.samples:
            request = self.worker_sessions.requests[sample.request.rid]
            self.worker_sessions.require(sample.request.session)
            self.worker_sessions.validate_incarnation(
                sample.request.session, request.incarnation
            )
            commit = sample.request.operation == "commit"
            expected = (
                self.worker_sessions.transactions[sample.request.session].candidate
                if commit
                else self.worker_sessions.sessions[sample.request.session]
            )
            if request.state_handle != expected:
                raise SessionError("Prepared request has a stale state binding")
            if commit:
                self.worker_sessions.validate_advance(
                    sample.request.rid, sample.stop - sample.start
                )
        requests = tuple(
            admission
            for sample in plan.samples
            for admission in self._admission_requests(sample)
        )
        lease = self.residency.acquire(requests, graph=graph) if requests else None
        resolved = {}
        writes = {}
        matrix_step = None
        try:
            bindings = (
                {} if lease is None else {state.handle: state for state in lease.states}
            )
            for sample in plan.samples:
                request = self.worker_sessions.requests[sample.request.rid]
                if sample.request.operation == "commit":
                    source = bindings[
                        self.worker_sessions.commit_source(sample.request.rid)
                    ]
                    target = bindings[request.state_handle]
                    resolved[sample.request.rid] = ResolvedStateBinding(
                        source.handle,
                        source.physical.slot_id,
                        source.physical.generation,
                        source.content_version,
                        request.state_handle,
                        target.physical.slot_id,
                        target.physical.generation,
                    )
                else:
                    state = bindings[request.state_handle]
                    resolved[sample.request.rid] = ResolvedStateBinding(
                        state.handle,
                        state.physical.slot_id,
                        state.physical.generation,
                        state.content_version,
                    )
            for sample in plan.samples:
                if sample.request.operation == "commit":
                    handle = resolved[sample.request.rid].write_handle
                    writes[sample.request.rid] = (
                        self.worker_sessions.states.begin_write(
                            handle, owner=lease.owner
                        )
                    )
            if self._matrix_bridge is not None:
                from memt_sglang.runtime.matrix.plans import AccessPlan, UpdatePlan

                regions = tuple(
                    descriptor.region for descriptor in self._matrix_contract.matrices
                )
                commits = any(
                    sample.request.operation == "commit" for sample in plan.samples
                )
                access = AccessPlan(regions, regions if commits else ())
                update = UpdatePlan(regions) if commits else None
                batch_request_id = ",".join(
                    sample.request.rid for sample in plan.samples
                ) or None
                matrix_step = self._matrix_bridge.step(
                    access, request_id=batch_request_id
                )
                for sample in plan.samples:
                    binding = resolved[sample.request.rid]
                    if sample.request.operation == "commit":
                        matrix_step.add_writer(
                            binding.slot_id,
                            binding.write_slot_id,
                            update,
                            consumer=self._matrix_contract.compatibility,
                        )
                    else:
                        matrix_step.add_reader(
                            binding.slot_id,
                            consumer=self._matrix_contract.compatibility,
                        )
        except BaseException:
            # No model layer has started, so cancellation can preserve contents.
            if matrix_step is not None:
                matrix_step.close()
            for operation in writes.values():
                self.worker_sessions.states.cancel_write(operation.handle, operation)
            if lease is not None:
                self.residency.cancel(lease)
            raise
        # Only publish a step once every handle has successfully resolved.
        self._resolved_states = resolved
        self._write_operations = writes
        self._matrix_step = matrix_step
        self._residency_lease = lease
        self.plan = plan
        self._execution_stream = _metadata_stream(
            next(iter(self.pool.storage.values())).device
        )
        self.metrics.increment(
            "memt_forward_total",
            commits=sum(
                sample.request.operation == "commit" for sample in plan.samples
            ),
        )
        self.metrics.increment("memt_forward_tokens_total", plan.token_count)
        return plan

    def metrics_snapshot(self):
        """Live gauges plus accumulated counters served by the metrics endpoint."""
        migration = self.residency.migration
        registry = self.worker_sessions.states
        gauges = {
            "memt_sessions": len(self.worker_sessions.sessions),
            "memt_open_transactions": len(self.worker_sessions.transactions),
            "memt_active_requests": len(self.worker_sessions.requests),
            "memt_states": len(registry.records),
            "memt_retired_states": len(registry.reclaimer.retired),
            "memt_gpu_slots_total": self.pool.capacity,
            "memt_gpu_slots_free": self.pool.free_slots,
            "memt_pinned_slots": sum(
                len(lease.states) for lease in self.residency.pins.active
            ),
            "memt_pending_transfers": 0
            if migration is None
            else len(migration.pending),
        }
        if self.pool.state_layout == "paged":
            gauges["memt_gpu_pages_total"] = sum(
                p.capacity for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_pages_free"] = sum(
                p.slots.free_slots for p in self.pool.page_pools.values()
            )
            gauges["memt_gpu_state_allocated_bytes"] = self.pool.nbytes
        if self.host_pool is not None:
            gauges["memt_host_slots_total"] = self.host_pool.capacity
            gauges["memt_host_slots_free"] = self.host_pool.free_slots
            gauges["memt_staging_bytes"] = self.host_pool.staging_nbytes
            gauges["memt_host_bytes_total"] = self.host_pool.nbytes
            gauges["memt_host_ssd_backed"] = int(
                self.host_pool.config.backing_path is not None
            )
        matrix_ledger_snapshot = None
        if self._matrix_bridge is not None and self._matrix_ledger is not None:
            matrix_ledger_snapshot = self._matrix_ledger.snapshot()
            totals = matrix_ledger_snapshot["totals"]
            gauges["memt_ledger_hbm_byte_seconds"] = totals[
                "logical_hbm_byte_seconds"
            ]
            gauges["memt_ledger_physical_hbm_byte_seconds"] = totals[
                "physical_hbm_byte_seconds"
            ]
            gauges["memt_ledger_peak_bytes"] = totals["peak_bytes"]
            gauges["memt_ledger_copied_bytes"] = totals["copied_bytes"]
            gauges["memt_ledger_generated_bytes"] = totals["generated_bytes"]
            gauges["memt_ledger_h2d_bytes"] = totals["h2d_bytes"]
            gauges["memt_ledger_d2h_bytes"] = totals["d2h_bytes"]
            gauges["memt_ledger_scratch_peak_bytes"] = totals["scratch_peak_bytes"]
            gauges["memt_ledger_manifest_nodes"] = totals["manifest_nodes"]
        snapshot = self.metrics.snapshot(gauges)
        if matrix_ledger_snapshot is not None:
            snapshot["matrix_ledger"] = matrix_ledger_snapshot
        return snapshot

    def _admission_requests(self, sample):
        """Admit the readable source plus, for commits, the write destination."""
        request = self.worker_sessions.requests[sample.request.rid]
        if request.request.operation != "commit":
            return (ResidencyRequest(request.state_handle),)
        source = self.worker_sessions.commit_source(sample.request.rid)
        if source == request.state_handle:
            return (ResidencyRequest(request.state_handle, True),)
        return (ResidencyRequest(source), ResidencyRequest(request.state_handle, True))

    @torch.no_grad()
    @state_locked
    def run_layer(
        self, layer: int, hidden: torch.Tensor, output: torch.Tensor, compute
    ) -> torch.Tensor:
        """Execute prepared samples and fill caller-owned residual rows."""
        if self.plan is None or layer in self._layers or layer not in self.pool.storage:
            raise SessionError("Each registered memory layer must run once per step")
        if (
            hidden.ndim != 2
            or output.ndim != 2
            or len(hidden) != len(output)
            or len(hidden) < self.plan.token_count
        ):
            raise ValueError("Expected token-row hidden and residual buffers")
        if hidden.device != output.device or hidden.dtype != output.dtype:
            raise ValueError("Residual buffer must match hidden dtype and device")
        if (
            hidden.numel()
            and output.numel()
            and hidden.untyped_storage().data_ptr()
            == output.untyped_storage().data_ptr()
        ):
            raise ValueError("Residual buffer must not alias hidden states")
        if _metadata_stream(hidden.device) != self._execution_stream:
            raise SessionError(
                "Memory layers must execute on the admitted forward stream"
            )
        output.zero_()
        with self.tracer.span(
            "memt.step.layer", layer=layer, tokens=len(hidden), status="running"
        ):
            self._run_prepared(layer, hidden, output, compute)
        self._layers.add(layer)
        return output

    def _run_prepared(self, layer, hidden, output, compute):
        if (
            self.padded_decode_query
            and self.slot_read
            and self.plan.samples
            and all(
                s.decode and s.request.operation == "query" for s in self.plan.samples
            )
        ):
            self._run_padded_query(layer, hidden, output, compute)
            return
        baseline_layout = not (self.metadata_cache or self.slot_read)
        for commit in (False, True):
            key = (commit, hidden.device, _metadata_stream(hidden.device))
            if not self.metadata_cache or key not in self._prepared_groups:
                group = prepare_group(
                    self.plan,
                    self.worker_sessions,
                    hidden.device,
                    resolved_states=self._resolved_states,
                    commit=commit,
                    slot_read=self.slot_read,
                    contiguous_reads=not baseline_layout,
                )
                if self.metadata_cache:
                    self._prepared_groups[key] = group
            else:
                group = self._prepared_groups[key]
            if group is None:
                continue
            rows = (
                hidden[slice(*group.span)]
                if group.span is not None
                else hidden.index_select(0, group.indices)
            )
            slot_reader = getattr(compute, "packed_query_slots", None)
            writer = getattr(compute, "packed_commit_slots", None)
            paged = self.pool.state_layout == "paged"
            in_place = commit and (paged or callable(writer))
            if paged:
                if commit and len(set(group.write_slot_ids)) != len(
                    group.write_slot_ids
                ):
                    raise SessionError("Each writer requires exclusive candidate pages")
                if self._matrix_step is not None:
                    residual, final = self._execute_matrix(
                        layer,
                        compute,
                        rows,
                        group.slot_ids,
                        group.lengths,
                        group.write_slot_ids if commit else None,
                    )
                else:
                    read_pages = self._page_table(layer, group.slot_ids, hidden.device)
                    write_pages = (
                        self._page_table(layer, group.write_slot_ids, hidden.device)
                        if commit
                        else None
                    )
                    residual, final = self._execute_pages(
                        layer, compute, rows, read_pages, group.lengths, write_pages
                    )
                if final is not None:
                    raise RuntimeError("Paged execution returned a dense final state")
            elif in_place:
                if len(set(group.write_slot_ids)) != len(group.write_slot_ids):
                    raise SessionError(
                        "Each writer requires an exclusive candidate slot"
                    )
                residual, final = writer(
                    rows,
                    self.pool.storage[layer][:, 0],
                    group.slots,
                    group.write_slots,
                    lengths=group.lengths,
                )
                if final is not None:
                    raise RuntimeError("In-place writer returned a final state")
            elif not commit and self.slot_read and callable(slot_reader):
                residual, final = slot_reader(
                    rows,
                    self.pool.storage[layer][:, 0],
                    group.slots,
                    lengths=group.lengths,
                )
            else:
                # Writers read the confirmed transaction source and scatter into
                # their private candidate. Queries may share one published snapshot,
                # which readers never mutate.
                states = (
                    self.pool.storage[layer][group.slot_ids[0]]
                    if not baseline_layout and not commit and len(group.slot_ids) == 1
                    else torch.cat(
                        [self.pool.storage[layer][slot] for slot in group.slot_ids]
                    )
                )
                residual, final = compute.packed(
                    rows,
                    states,
                    lengths=list(group.lengths) if baseline_layout else group.lengths,
                    commit=commit,
                    write_states=states,
                )
            if (
                residual.shape != (group.token_count, output.shape[1])
                or residual.dtype != output.dtype
            ):
                raise RuntimeError("Packed memory output invariant violated")
            if group.span is not None:
                output[slice(*group.span)].copy_(residual)
            else:
                output.index_copy_(0, group.indices, residual)
            if commit and not in_place:
                self.pool.storage[layer].index_copy_(
                    0, group.write_slots, final.unsqueeze(1)
                )

    def _execute_pages(
        self, layer, compute, rows, read_pages, lengths, write_pages=None
    ):
        if not self.matrix_contract:
            if write_pages is None:
                return compute.packed_query_pages(rows, read_pages, lengths=lengths)
            return compute.packed_commit_pages(
                rows, read_pages, write_pages, lengths=lengths
            )
        from memt_sglang.models.common.matrix_adapter import (
            MemTMatrixAdapter,
            NativePageBindings,
            NativeRequest,
        )

        adapter = self._matrix_adapters.get(layer)
        if adapter is None or adapter.block is not compute:
            adapter = MemTMatrixAdapter(self.pool, layer, compute)
            self._matrix_adapters[layer] = adapter
        return adapter.execute(
            NativePageBindings(read_pages, write_pages),
            NativeRequest(rows, tuple(lengths), write_pages is not None),
        )

    def _execute_matrix(
        self, layer, compute, rows, read_slots, lengths, write_slots=None
    ):
        from memt_sglang.models.common.matrix_adapter import (
            MemTMatrixAdapter,
            NativeRequest,
        )
        from memt_sglang.runtime.matrix.contract import MemoryContract

        adapter = self._matrix_adapters.get(layer)
        if adapter is None or adapter.block is not compute:
            matrix_ids = {
                f"layer.{layer}.head.{head}"
                for head in range(self.pool.geometry.layer_shapes[layer][1])
            }
            contract = MemoryContract(
                tuple(
                    descriptor
                    for descriptor in self._matrix_contract.matrices
                    if descriptor.matrix_id in matrix_ids
                ),
                self._matrix_contract.compatibility,
            )
            adapter = MemTMatrixAdapter(
                self.pool,
                layer,
                compute,
                contract=contract,
                tiled_window_bytes=self._tiled_window_bytes,
            )
            self._matrix_adapters[layer] = adapter
        request = NativeRequest(rows, tuple(lengths), write_slots is not None)
        if (
            adapter._tiled_enabled
            and len(read_slots) == 1
            and isinstance(read_slots[0], int)
            and read_slots[0] >= 0
        ):
            write_id = write_slots[0] if write_slots is not None else None
            self._matrix_step.run_tiled(adapter, read_slots[0], write_id, request)
            return adapter.take_tiled_output()
        bindings = self._matrix_step.bindings(read_slots, write_slots)
        return adapter.execute(bindings, request)

    def _page_table(self, layer, slots, device):
        key = ("pages", layer, slots, _metadata_stream(device))
        if not self.metadata_cache or key not in self._prepared_groups:
            table = self.pool.page_table(layer, slots)
            if self.metadata_cache:
                self._prepared_groups[key] = table
            return table
        return self._prepared_groups[key]

    def _run_padded_query(self, layer, hidden, output, compute):
        """Keep the native decode row geometry in the compiled reference too."""
        key = (False, hidden.device, _metadata_stream(hidden.device))
        if not self.metadata_cache or key not in self._prepared_groups:
            group = prepare_group(
                self.plan,
                self.worker_sessions,
                hidden.device,
                resolved_states=self._resolved_states,
                commit=False,
                slot_read=True,
            )
            if self.metadata_cache:
                self._prepared_groups[key] = group
        else:
            group = self._prepared_groups[key]
        if group is None:
            return
        if self.pool.state_layout == "paged":
            ids = [-1] * len(hidden)
            live = iter(group.slot_ids)
            for sample in self.plan.samples:
                if self.worker_sessions.memory_read[sample.request.session]:
                    ids[sample.start] = next(live)
            if self._matrix_step is not None:
                residual, final = self._execute_matrix(
                    layer, compute, hidden, ids, (1,) * len(hidden)
                )
                mask = torch.tensor(ids, device=hidden.device)[:, None] >= 0
            else:
                pages = self._page_table(layer, tuple(ids), hidden.device)
                residual, final = self._execute_pages(
                    layer, compute, hidden, pages, (1,) * len(hidden)
                )
                mask = pages[:, :1] != 0
            if (
                final is not None
                or residual.shape != output.shape
                or residual.dtype != output.dtype
            ):
                raise RuntimeError("Paged padded query invariant violated")
            output.copy_(torch.where(mask, residual, 0))
            return
        reader = getattr(compute, "packed_query_slots", None)
        if not callable(reader):
            raise RuntimeError("Padded decode query requires a masked slot reader")
        slot_key = (
            "padded_decode",
            hidden.device,
            len(hidden),
            _metadata_stream(hidden.device),
        )
        if not self.metadata_cache or slot_key not in self._prepared_groups:
            slots = torch.full(
                (len(hidden),), -1, dtype=torch.int64, device=hidden.device
            )
            if group.span is not None:
                slots[slice(*group.span)].copy_(group.slots)
            else:
                slots.index_copy_(0, group.indices, group.slots)
            if self.metadata_cache:
                self._prepared_groups[slot_key] = slots
        else:
            slots = self._prepared_groups[slot_key]
        residual, final = reader(
            hidden, self.pool.storage[layer][:, 0], slots, lengths=(1,) * len(hidden)
        )
        if (
            final is not None
            or residual.shape != output.shape
            or residual.dtype != output.dtype
        ):
            raise RuntimeError("Padded read-only decode invariant violated")
        output.copy_(torch.where(slots[:, None] >= 0, residual, 0))

    @state_locked
    def finish(self, success: bool) -> None:
        if self.plan is None:
            raise SessionError("No active memory step")
        with self.tracer.span("memt.step.finish", success=success, status="finishing"):
            return self._finish(success)

    def _finish(self, success: bool) -> None:
        if self.ranks.size == 1:
            return self._finish_local(success)
        self.ranks.ensure_ready("forward completion")
        sessions = self.worker_sessions
        transactions = [
            (s.request.session, sessions.transactions[s.request.session].id)
            for s in self.plan.samples
            if s.request.operation == "commit"
        ]
        try:
            self._finish_local(success)
        except SessionError:
            if transactions:
                for session, transaction in transactions:
                    self.ranks.decide(
                        "abort",
                        session=session,
                        transaction=transaction,
                        payload={
                            "reason": "forward failed",
                            "receipts": [
                                [receipt, str(status)]
                                for receipt, status in sorted(
                                    sessions.transactions[session].receipts.items()
                                )
                            ],
                        },
                    )
                self.ranks.run(
                    "abort failed commits",
                    lambda: abort_failed_commits(self, transactions),
                    decided=True,
                )
            raise

    def _finish_local(self, success):
        context = (
            nullcontext()
            if self._execution_stream is None
            else torch.cuda.stream(self._execution_stream)
        )
        with context:
            return self._finish_on_stream(success)

    def _commit_receipts(self):
        """Acknowledgements grouped per transaction, in agreed plan order."""
        grouped = {}
        for sample in self.plan.samples:
            if sample.request.operation != "commit":
                continue
            request = self.worker_sessions.requests[sample.request.rid]
            key = (
                sample.request.session,
                self.worker_sessions.transactions[sample.request.session].id,
            )
            grouped.setdefault(key, []).append([request.receipt, "applied"])
        return [
            (session, transaction, sorted(receipts))
            for (session, transaction), receipts in grouped.items()
        ]

    def _finish_on_stream(self, success):
        completion = None

        def prepare():
            nonlocal completion
            if not success:
                raise SessionError("Model forward failed")
            if self.plan.samples and self._layers != self.pool.storage.keys():
                raise SessionError("Not all memory layers executed")
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.validate_advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )
            if self._write_operations or self._matrix_step is not None:
                completion = record_completion(self.pool)
                if self._write_operations:
                    completion.synchronize()
            if self._matrix_step is not None:
                # Write operations synchronize the completion above; avoid a
                # second full-stream fence in the generic commit path.
                self._matrix_step.commit(
                    completion, fenced=bool(self._write_operations)
                )

        def acknowledge():
            for sample in self.plan.samples:
                if sample.request.operation == "commit":
                    self.worker_sessions.advance(
                        sample.request.rid,
                        sample.stop - sample.start,
                        operation=self._write_operations[sample.request.rid],
                    )

        try:
            if self.ranks.size == 1 and not success:
                return
            self.ranks.run("forward completion", prepare)
            if self._write_operations:
                for session, transaction, receipts in self._commit_receipts():
                    self.ranks.decide(
                        "commit receipts",
                        session=session,
                        transaction=transaction,
                        payload={"receipts": receipts},
                    )
                self.ranks.run("commit receipts", acknowledge, decided=True)
        finally:
            try:
                for operation in self._write_operations.values():
                    record = self.worker_sessions.states.inspect(operation.handle)
                    if record.pending == operation:
                        self.worker_sessions.states.fail_write(
                            operation.handle, operation
                        )
            finally:
                try:
                    if self._residency_lease is not None:
                        if completion is None:
                            completion = record_completion(self.pool)
                        self.residency.release(self._residency_lease, completion)
                finally:
                    self._clear_step(completion)

    def _clear_step(self, completion=None):
        matrix_step = self._matrix_step
        self._matrix_step = None
        if matrix_step is not None:
            matrix_step.close(completion)
        self.plan = None
        self._execution_stream = None
        self._layers.clear()
        self._prepared_groups = {}
        self._resolved_states = {}
        self._write_operations = {}
        self._residency_lease = None

    @state_locked
    def close(self):
        """Normal worker shutdown; a failed drain retains all remaining owners."""
        if self.plan is not None:
            raise SessionError("Cannot close a runtime during a model forward")
        self.residency.drain()
        for session in tuple(self.worker_sessions.sessions):
            self.worker_sessions.reset(session, close=True)
        registry = self.worker_sessions.states
        registry.reclaimer.poll(raise_errors=True)
        for handle in tuple(registry.records):
            registry.release(handle)
        self.residency.close()
        if self._matrix_bridge is not None:
            self._matrix_bridge.collect()
        device = next(iter(self.pool.storage.values())).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
