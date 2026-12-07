"""Opt-in R2c single-sample CUDA memory-layer forward.

Use native projections and WY preparation, lease a head only when needed,
and run the recurrence directly into the transaction-owned candidate.
Only state input/output Pages are managed in this revision; other tensors
are ordinary model workspace. Numerical conformance requires CUDA testing.
"""
from contextlib import nullcontext

import torch

from memt_sglang.models.common.gmmr_head_scan import PreparedHead
from memt_sglang.models.common.plan_cache import writer_plan
from memt_sglang.runtime.matrix.coverage import covers
from memt_sglang.runtime.matrix.gmmr_head_plan import HeadPagePolicy


def _head(tensor, index):
    return tensor[:, :, index:index + 1, :].contiguous()


def _prepare_qwen(adapter, hidden, commit, lengths, *, head_copy=None):
    from memt_sglang._vendor.fla.ops.gdn2.chunk_intra import chunk_gdn2_fwd_intra
    from memt_sglang._vendor.fla.ops.utils.constant import RCP_LN2
    from memt_sglang._vendor.fla.ops.utils.cumsum import chunk_local_cumsum
    from memt_sglang.models.common.constants import WY_TILE_TOKENS
    from memt_sglang.models.qwen.ops.normalization import l2norm
    from memt_sglang.models.qwen.ops.packed import packed_plan
    from memt_sglang.models.qwen.ops.query_plan import query_plan
    from memt_sglang.models.qwen.ops.read import memt_gdn2_read_fwd
    from memt_sglang.runtime.features import enabled

    block = adapter.block
    copy_head = head_copy or (lambda role, index, tensor: _head(tensor, index))
    (q, k, v, gate), gates, _, _ = adapter.project_context(hidden, commit, lengths)
    prepared = None
    if commit:
        erase, write, decay = gates
        q, k, erase = block._symmetric_inputs(q, k, erase)
        q, k, v, erase, write, decay = (
            x.contiguous() for x in (q, k, v, erase, write, decay)
        )
        plan = writer_plan(packed_plan, lengths, hidden.device, chunk_tokens=block.chunk_tokens)
        g = chunk_local_cumsum(
            g=decay, scale=RCP_LN2, chunk_size=WY_TILE_TOKENS,
            cu_seqlens=plan.event_slice, chunk_indices=plan.chunk_indices,
        )
        fused = enabled("FUSED_WY_U")
        w, u, _, kg, _, akk = chunk_gdn2_fwd_intra(
            q=q, k=k, v=v, gk=g, b=erase, w_gate=write, scale=block.read_scale,
            cu_seqlens=plan.event_slice, chunk_size=WY_TILE_TOKENS,
            chunk_indices=plan.chunk_indices, safe_gate=False,
            disable_recompute=False, wy_aux=not fused,
        )
        def prepared(index):
            if fused:
                return PreparedHead("qwen", plan, _head(g, index), copy_head("key", index, k),
                                    _head(v, index), _head(write, index), _head(akk, index))
            return PreparedHead("qwen", plan, _head(g, index), copy_head("key", index, kg),
                                _head(u, index), _head(w, index))
    else:
        q = l2norm(q.contiguous())
        plan = query_plan(lengths, hidden.device)

    def read(index, state):
        return memt_gdn2_read_fwd(
            copy_head("query", index, q), state.view(1, 1, *state.shape),
            plan, block.read_scale, out_dtype=v.dtype,
        )

    def output(reads):
        return block.o_norm(
            reads.reshape(-1, block.head_dim), gate.reshape(-1, block.head_dim)
        ).view(len(hidden), block.value_dim)
    return read, prepared, output, v.dtype


def _prepare_deepseek(adapter, hidden, commit, lengths, *, state_scratch=None, head_copy=None):
    from memt_sglang.models.deepseek.ops.packed import packed_plan
    from memt_sglang.models.deepseek.ops.read import packed_snapshot_read, snapshot_read

    block = adapter.block
    copy_head = head_copy or (lambda role, index, tensor: _head(tensor, index))
    (_, _, v, gate), _, (q, _), transforms = adapter.project_context(hidden, commit, lengths)
    prepared = None
    if commit:
        w, u, kg, decay = transforms
        plan = writer_plan(packed_plan, lengths, hidden.device, chunk_tokens=block.chunk_tokens)
        def prepared(index):
            return PreparedHead("deepseek", plan, _head(decay, index),
                                copy_head("key", index, kg), _head(u, index), _head(w, index))

    def read(index, state):
        # In managed mode the cast lives only during this head's read phase.
        query = copy_head("query", index, q)
        if state_scratch is not None:
            if query.dtype != torch.bfloat16:
                raise ValueError("Managed DeepSeek read requires BF16 query")
            scratch = state_scratch(index)
            scratch.copy_(state)
            state = scratch
        state = state.view(1, 1, *state.shape)
        if commit:
            return snapshot_read(query, state, lengths, block.read_scale,
                                 bf16_accumulator_output=True)
        return packed_snapshot_read(query, state, lengths, block.read_scale)

    def output(reads):
        return block.o_norm(reads, gate).reshape(len(hidden), block.value_dim)
    return read, prepared, output, v.dtype


def _query_head(reader, matrix_id, callback, stream):
    step = reader.step
    step._ensure_active()
    backend = step.pool
    region = backend.contract.descriptors[matrix_id].region
    if not covers(step.access.reads, region):
        raise ValueError("Native query exceeds declared access")
    head = backend._heads[matrix_id]
    coordinate = (head.start // (head.rows * head.columns),)
    handle = backend._slot(reader.object_id).handle
    lease = handle.lease_device_page(coordinate, snapshot=reader.snapshot,
                                     owner="memt-native-query")
    # Keep the owner on the step until close succeeds; a failed fence must
    # not drop its only retryable reference.
    step._native_query_leases.append(lease)
    try:
        with lease.use_on(stream):
            callback(lease.view().view(head.rows, head.columns))
    finally:
        lease.close(wait=True)
        backend.runtime.device_residency.reap(wait=True)
        step._native_query_leases.remove(lease)


def _managed_scope(adapter, step, writer, descriptors, hidden, stream, pipeline, envelope, deepseek):
    """Admit actual state tiles and named scratch before projection."""
    import numpy as np

    from gmmr.execution.compute_scope import DeviceComputeScope, ScratchLifetime, ScratchSpec
    from gmmr.execution.page_output_pipeline import admit_page_output_pipeline
    from memt_sglang.runtime.matrix.gmmr_head_plan import build_head_commit_plan

    backend = step.pool
    rt = backend.runtime
    heads = tuple(backend._heads[d.matrix_id] for d in descriptors)
    if not heads:
        raise ValueError("Managed memory layer has no heads")
    coordinates = tuple((h.start // (h.rows * h.columns),) for h in heads)
    alignment = rt.device_pool.alignment

    if writer is None:
        page_bytes = max(4 * h.rows * h.columns for h in heads)
        if page_bytes > rt.device_residency.capacity_bytes:
            raise MemoryError("Managed query head exceeds residency capacity")
        page_working = page_bytes + max(alignment, 4) - 1
    else:
        source = step._source
        plan = build_head_commit_plan(
            backend, source, step._readers[source].snapshot, writer.target,
            writer.transaction, workspace_for_head=lambda mid, shape: 0,
        )
        if pipeline:
            page_working = admit_page_output_pipeline(
                plan, coordinates=coordinates).pool_bytes
        else:
            page_working = 0
            for coordinate in coordinates:
                tile = plan.tile(coordinate)
                pairs = [(p.byte_length, np.dtype(p.dtype).alignment)
                         for p in tile.input_pages]
                pairs += [(tile.output_bytes, np.dtype(plan.output.dtype).alignment),
                          (tile.workspace_bytes, 1)]
                page_working = max(page_working, sum(
                    n + max(alignment, a) - 1 for n, a in pairs if n
                ))
    specs = [ScratchSpec("reads", "bfloat16",
                         (1, len(hidden), len(descriptors), adapter._head_cols))]
    lifetimes = [ScratchLifetime("reads", 0, 2 * len(heads) + 1)]
    # Stage one contiguous head operand without changing its original dtype.
    # FP32 is the largest supported item size. Query and scan key lifetimes
    # are disjoint; the planner may reuse their address across heads/phases.
    for index, head in enumerate(heads):
        read_phase = 2 * index + 1
        for role, phase in (("query", read_phase), ("key", read_phase + 1)):
            if role == "key" and writer is None:
                continue
            name = f"{role}_{index}"
            specs.append(ScratchSpec(name, "uint8", (4 * len(hidden) * head.rows,)))
            lifetimes.append(ScratchLifetime(name, phase, phase))
        if deepseek:
            name = f"cast_{index}"
            specs.append(ScratchSpec(name, "bfloat16", (head.rows, head.columns)))
            lifetimes.append(ScratchLifetime(name, read_phase, read_phase))
    return DeviceComputeScope(rt, specs, page_working_bytes=page_working,
                              stream=stream, external=envelope, lifetimes=lifetimes)


def _copy_managed_head(scope, role, index, tensor):
    # Same dtype and contiguous layout as _head(...).contiguous().
    # Raw capacity is conservative; typed view never changes numerical dtype.
    source = tensor[:, :, index:index + 1, :]
    if source.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Unsupported managed head operand dtype")
    raw = scope.view(f"{role}_{index}")
    nbytes = source.numel() * source.element_size()
    if nbytes > raw.numel():
        raise ValueError("Head operand exceeds declared scratch capacity")
    output = raw[:nbytes].view(source.dtype).view(source.shape)
    output.copy_(source)
    return output


@torch.no_grad()
def execute_native_forward(adapter, bindings, request, *, pipeline=False, compute_envelope=None):
    from memt_sglang.models.qwen.layer import QwenMemoryBlock
    from memt_sglang.models.deepseek.layer import DeepSeekMemoryBlock

    hidden, block = request.hidden, adapter.block
    if (
        not isinstance(hidden, torch.Tensor) or hidden.ndim != 2
        or hidden.device.type != "cuda" or hidden.dtype != torch.bfloat16
        or len(hidden) == 0 or hidden.shape[1] != block.hidden_size
        or tuple(request.lengths) != (len(hidden),)
        or len(bindings.readers) != 1
        or request.projection is not None
    ):
        raise ValueError("Native GMMR requires one nonempty CUDA BF16 sample")
    if not getattr(bindings, "reference_only", False) or adapter._tiled_enabled:
        raise ValueError("Expected GMMR external bindings, not legacy TILED mode")
    step = bindings.step
    step._ensure_active()
    backend = step.pool
    if torch.device(backend.runtime.device_pool.device) != hidden.device:
        raise ValueError("Compute device does not match GMMR DevicePool")
    HeadPagePolicy(backend, lambda mid, shape: 0)
    reader = bindings.readers[0]
    if request.commit:
        if reader is None or bindings.writers is None or len(bindings.writers) != 1:
            raise ValueError("Native commit requires its pinned source and candidate")
        writer = bindings.writers[0]
        if writer is None or writer is not step._writer or reader.object_id != step._source:
            raise ValueError("Native commit source/candidate mismatch")
    else:
        if bindings.writers is not None:
            raise ValueError("Native query cannot bind writers")
        if reader is None:
            return hidden.new_zeros((len(hidden), block.value_dim)), None
        writer = None
    if isinstance(block, QwenMemoryBlock):
        prepare = _prepare_qwen
    elif isinstance(block, DeepSeekMemoryBlock):
        prepare = _prepare_deepseek
    else:
        raise ValueError("Native GMMR model family is unsupported")
    stream = torch.cuda.current_stream(hidden.device)
    lengths = tuple(request.lengths)
    descriptors = adapter.contract.matrices
    deepseek = isinstance(block, DeepSeekMemoryBlock)
    scope = None
    if compute_envelope is not None:
        scope = _managed_scope(adapter, step, writer, descriptors, hidden,
                               stream, pipeline, compute_envelope, deepseek)
        # Retain the owner before allocation, so a failed fence remains
        # retryable through the existing MemoryStep cleanup.
        step._compute_scopes.append(scope)
    try:
        with (nullcontext() if scope is None else scope):
            options = {}
            if scope is not None:
                options["head_copy"] = lambda role, index, tensor: _copy_managed_head(
                    scope, role, index, tensor)
                if deepseek:
                    options["state_scratch"] = lambda index: scope.view(f"cast_{index}")
            read, prepared, finish, dtype = prepare(
                adapter, hidden, request.commit, lengths, **options)
            if scope is not None:
                if dtype != torch.bfloat16:
                    raise ValueError("Managed read assembly requires BF16 model output")
                reads = scope.view("reads")
            else:
                reads = torch.empty((1, len(hidden), len(descriptors), adapter._head_cols),
                                    device=hidden.device, dtype=dtype)

            def consume(index, state):
                if scope is not None:
                    scope.advance(2 * index + 1)
                reads[:, :, index:index + 1, :].copy_(read(index, state))

            def prepare_scan(index):
                if scope is not None:
                    scope.advance(2 * index + 2)
                return prepared(index)

            if writer is not None and pipeline:
                writer.write_native_heads(
                    (descriptor.matrix_id for descriptor in descriptors),
                    prepare_scan, consume, stream=stream,
                )
            else:
                for index, descriptor in enumerate(descriptors):
                    def consume_one(state):
                        consume(index, state)
                    if writer is not None:
                        # In lifetime mode, prepare the scan only after
                        # the read is submitted on the owning stream.
                        operand = (prepared(index) if scope is None else
                                   lambda index=index: prepare_scan(index))
                        writer.write_native_head(descriptor.matrix_id, operand,
                                                 stream=stream, read_callback=consume_one)
                    else:
                        _query_head(reader, descriptor.matrix_id, consume_one, stream)
            if scope is not None:
                scope.advance(2 * len(descriptors) + 1)
                # All head submissions have drained. Release the closures
                # retaining Q/K/WY operands before normalization (not a
                # guarantee that PyTorch returns allocator cache to CUDA).
                del read, prepared, consume, prepare_scan
            residual = finish(reads)
            if (residual.shape != (len(hidden), block.value_dim)
                    or residual.dtype != hidden.dtype or residual.device != hidden.device):
                raise RuntimeError("Native memory output violates model contract")
            # The residual belongs to the model, not the borrowed arena.
            # Normalization normally allocates output; defensively detach
            # any alias of the pool backing before releasing the arena.
            if scope is not None and residual.untyped_storage().data_ptr() == reads.untyped_storage().data_ptr():
                residual = residual.clone()
        return residual, None
    finally:
        if scope is not None and step.pool.runtime._compute_scope is not scope:
            step._compute_scopes.remove(scope)
