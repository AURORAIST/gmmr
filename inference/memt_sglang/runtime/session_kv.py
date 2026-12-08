"""Swap a streaming session's native KV rows out to host storage and back.

A memory snapshot carries MemT's latent state only, so before this module an
eviction dropped the session's KV cache and the next turn re-prefilled the
whole conversation. Now the committed prefix travels with the memory snapshot.

Capture runs *before* ``close_kv``: freeing a session returns its KV indices to
the allocator, and the next allocation can write into them immediately, so the
device-to-host copy is the last moment the rows still belong to this session.
The deferred path below relies on exactly that ordering -- it keeps the rows
allocated until the copy lands, so the copy itself can run off the scheduler
thread and only the release stays on it.

Storage is one file per rank (``kv/rank-<r>/<session>.kv``) for the committed
prefix. Ranks own different KV shards, so they cannot share a file, and the
name deliberately does not end in ``.safetensors`` so ``list_snapshots`` never
reports KV as a memory snapshot. KV always uses the file path: the GMMR store's
schema is fixed layer geometry, which a context-length-shaped KV tensor does
not satisfy.
"""

import os
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import torch

from memt_sglang.runtime import metrics
from memt_sglang.runtime import policy as retention_policy
from memt_sglang.runtime.config import (
    MAX_SNAPSHOT_NAME_LENGTH,
    kv_retain_max_tokens,
    snapshot_retention,
)
from memt_sglang.runtime.kv import session_cache
from memt_sglang.runtime.snapshots import (
    defer_kv_write,
    stage,
    staged,
    unstage,
    wait_kv_write,
)

KV_FORMAT = "memt-session-kv-v1"
# Read and write both go through the pool's buffer accessors, which only hand
# back the live tensor for these dtypes. FP8 KV is stored as uint8 and read
# back dequantized into a temporary, so a writeback would be silently lost.
_SAVEABLE = (torch.float16, torch.bfloat16, torch.float32)
# Sessions whose latest eviction skipped KV by policy or retention cap. Only
# these restores must fall back to memory-only; a session that simply had no KV
# yet (evicted before its first turn) must keep its native session. The set is
# bounded because an id is only needed until its next restore attempt.
_DROPPED = OrderedDict()
_DROPPED_LIMIT = 1024


def _marker_path(directory, session, rank):
    """Sidecar recording a policy/cap skip across a process restart."""
    root = _kv_root(directory, rank)
    return root / f"{session}.dropped"


def _remember_dropped(session, directory=None, rank=None):
    _DROPPED[session] = None
    _DROPPED.move_to_end(session)
    while len(_DROPPED) > _DROPPED_LIMIT:
        _DROPPED.popitem(last=False)
    path = _marker_path(directory, session, rank) if directory else None
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(KV_FORMAT, encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        # Losing the marker only downgrades a restart to a cold KV attempt;
        # the in-process set still drives this run.
        metrics.inc("kv.marker_failed")


def dropped(session, directory=None, rank=None):
    """Whether the latest eviction of ``session`` skipped KV.

    The in-process marker covers the current run; the sidecar makes the same
    verdict survive a restart, where an empty ``_DROPPED`` would otherwise
    mistake an evicted-before-KV session for one whose copy was dropped.
    """
    if session in _DROPPED:
        return True
    if directory:
        try:
            return _marker_path(directory, session, rank).is_file()
        except OSError:
            return False
    return False


def forget_dropped(session, directory=None, rank=None):
    """Forget a skip once it has been consumed or superseded."""
    _DROPPED.pop(session, None)
    if directory:
        try:
            _marker_path(directory, session, rank).unlink(missing_ok=True)
        except OSError:
            pass


def _cache(scheduler):
    """The streaming session cache, or ``None`` when KV is not retained.

    Memory-only deployments (no ``--enable-streaming-session``) still evict, so
    a missing cache is a normal state rather than an error here.
    """
    from memt_sglang.protocol import SessionError

    try:
        return session_cache(scheduler)
    except SessionError:
        return None


def _kv_root(directory, rank):
    return Path(directory).resolve() / "kv" / f"rank-{rank}"


def kv_path(directory, session, rank):
    """Absolute path of ``session``'s KV copy, or ``None`` when unusable."""
    if not directory or not isinstance(session, str):
        return None
    if not session or len(session) > MAX_SNAPSHOT_NAME_LENGTH:
        return None
    if any(
        character not in "._-" and not character.isalnum() for character in session
    ):
        return None
    return _kv_root(directory, rank) / f"{session}.kv"


def _supported(cache, kvcache):
    """Whether this deployment's KV rows can round-trip through host memory."""
    # A paged allocator addresses whole pages; the session contract here is one
    # index per token. Hybrid GDN pools (Qwen3.5 dense/MoE) keep full-attention
    # and mamba storage separately and have no flat ``layer_num``, so this
    # tile-level copy cannot address them; those sessions restore memory only.
    return (
        cache.page_size == 1
        and kvcache is not None
        and kvcache.dtype in _SAVEABLE
        and getattr(kvcache, "layer_num", 0) > 0
    )


def _layers(kvcache):
    """Global ids of the layers this pool holds.

    ``k_buffer`` is indexed by ``layer_id - start_layer`` and has exactly
    ``layer_num`` entries, which end_layer does not always mirror: a pool can
    hold only the effective layers of its span.
    """
    return range(kvcache.start_layer, kvcache.start_layer + kvcache.layer_num)


def _committed_length(cache, session):
    """Committed prefix length this session would capture, or ``0``."""
    if cache is None:
        return 0
    slot = cache.slots.get(session)
    if slot is None or not slot.is_holding_kv:
        return 0
    return min(slot.kv_committed_len, slot.kv.kv_allocated_len)


def _capture(cache, session, start):
    """Copy committed KV rows ``[start, length)`` to host memory.

    Returns ``(length, layers)`` where each layer covers the requested range,
    or ``None`` when there is nothing worth restoring.
    """
    if cache is None:
        return None
    slot = cache.slots.get(session)
    if slot is None or not slot.is_holding_kv:
        return None
    kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
    if not _supported(cache, kvcache):
        return None
    if getattr(slot.kv, "swa_evicted_seqlen", 0) > 0:
        return None
    # Only the committed prefix is guaranteed to hold this session's KV; the
    # allocated tail belongs to decode or speculation that never finished.
    length = min(slot.kv_committed_len, slot.kv.kv_allocated_len)
    if length <= 0 or start < 0 or start >= length:
        return None
    indices = cache.req_to_token_pool.req_to_token[slot.req_pool_idx, start:length].to(
        torch.int64
    )
    layer_ids = list(_layers(kvcache))
    first_key, _ = kvcache.get_kv_buffer(layer_ids[0])
    rows = length - start
    # Gather every layer into one device buffer and copy it to the host once.
    # A copy per layer serializes on a stream sync each time; 48 of them are
    # most of an eviction's cost at 8k tokens. One transfer is latency-bound
    # rather than 48 times latency-bound.
    flat = torch.empty(
        (2 * len(layer_ids), rows, *first_key.shape[1:]),
        dtype=first_key.dtype,
        device=first_key.device,
    )
    for position, layer in enumerate(layer_ids):
        key, value = kvcache.get_kv_buffer(layer)
        flat[position].copy_(key[indices])
        flat[len(layer_ids) + position].copy_(value[indices])
    host = flat.detach().to(device="cpu", copy=True)
    layers = {
        **{f"k.{layer}": host[position] for position, layer in enumerate(layer_ids)},
        **{
            f"v.{layer}": host[len(layer_ids) + position]
            for position, layer in enumerate(layer_ids)
        },
    }
    return length, layers


def capture(cache, session):
    """Copy this session's committed KV rows to host memory, or ``None``."""
    return _capture(cache, session, 0)


def capture_tail(cache, session, start):
    """Copy only rows from ``start`` on; the prefix stays in the host copy."""
    return _capture(cache, session, start)


def _write(path, length, layers, *, identity):
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"format": KV_FORMAT, "identity": identity, "tokens": str(length)}
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".memt-kv-")
    os.close(descriptor)
    try:
        save_file(
            {name: tensor.contiguous() for name, tensor in layers.items()},
            temporary,
            metadata=metadata,
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        # An eviction always owns the id it writes, so this copy replaces the
        # previous generation of the same session instead of colliding with it.
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _read(path, *, identity):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            names = set(handle.keys())
            if (
                metadata.get("format") != KV_FORMAT
                or metadata.get("identity") != identity
            ):
                raise ValueError("Session KV identity mismatch")
            layers = {name: handle.get_tensor(name) for name in names}
        length = int(metadata.get("tokens", "0"))
    except SafetensorError as error:
        raise ValueError("Invalid session KV") from error
    return length, layers


def _prune(directory, rank, keep=None):
    """Bound stored KV copies, oldest first; 0 keeps every copy."""
    if keep is None:
        keep = snapshot_retention()
    if keep <= 0:
        return
    try:
        stored = sorted(
            _kv_root(directory, rank).glob("*.kv"),
            key=lambda path: path.stat().st_mtime,
        )
    except OSError:
        return
    for path in stored[: max(0, len(stored) - keep)]:
        path.unlink(missing_ok=True)


def swap_out(
    scheduler,
    session,
    *,
    key,
    directory,
    identity,
    rank,
    retention=None,
    wait=False,
    has_memory=False,
    idle_ms=0.0,
):
    """Store this session's KV for a later restore, or drop a stale copy.

    ``key`` is the memory snapshot key, so the KV write shares one writer queue
    slot with it and ``wait_snapshot(key)`` gates both before a restore.

    The device-to-host capture always runs on the caller (scheduler) thread,
    which owns the session's rows and the forward stream. Capturing on the
    writer thread raced with the scheduler under session churn and corrupted
    the KV allocator's free list; keeping the capture inline is what makes the
    deferred path safe. Only the safetensors write and its fsync move to the
    writer. ``wait=True`` additionally writes inline, for a caller that needs
    the file durable before it returns.

    ``has_memory``/``idle_ms`` feed the online cost policy: a published session
    restores from its memory snapshot, and a session that has been idle past the
    reuse horizon is unlikely to return before this copy would be replaced.
    """

    path = kv_path(directory, session, rank)
    if path is None:
        return None
    cache = _cache(scheduler)
    committed = _committed_length(cache, session)
    limit = kv_retain_max_tokens()
    if limit > 0 and committed > limit:
        # Above the cap the copy is not worth its host cost, so the session is
        # persisted as memory only. Drop both the previous file and the staged
        # copy: either would pair an old KV prefix with the new memory snapshot.
        metrics.inc("kv.retain_skip")
        _remember_dropped(session, directory, rank)
        unstage(key, "kv")
        path.unlink(missing_ok=True)
        return None
    if committed > 0:
        retain, reason = retention_policy.decide(
            committed, has_memory=has_memory, idle_ms=idle_ms
        )
        if not retain:
            # The online model says the swap costs more than it saves. Persist
            # memory only and mark the skip exactly like a cap drop, so the
            # restore degrades to a memory session instead of expecting a prefix
            # whose KV no longer exists.
            metrics.inc("kv.retain_skip_cost")
            metrics.gauge("kv.skip_committed_tokens", float(committed))
            _remember_dropped(session, directory, rank)
            unstage(key, "kv")
            path.unlink(missing_ok=True)
            return None
    capture_started = time.monotonic()
    captured = None
    previous = (staged(key) or {}).get("kv")
    if previous is not None and cache is not None:
        previous_length, previous_layers = previous
        if 0 < previous_length <= committed:
            if previous_length == committed:
                # No new tokens since the copy was taken; reuse it entirely.
                captured = previous
                metrics.inc("kv.capture_reused")
            else:
                tail = capture_tail(cache, session, previous_length)
                if tail is not None and tail[0] == committed:
                    merged = {}
                    compatible = True
                    for name, rows in tail[1].items():
                        base = previous_layers.get(name)
                        if (
                            base is None
                            or base.shape[1:] != rows.shape[1:]
                            or base.dtype != rows.dtype
                        ):
                            compatible = False
                            break
                        merged[name] = torch.cat((base, rows), dim=0)
                    if compatible:
                        captured = (committed, merged)
                        metrics.inc("kv.capture_incremental")
                        metrics.observe(
                            "kv.capture_tail_tokens", float(committed - previous_length)
                        )
    if captured is None:
        captured = capture(cache, session) if cache is not None else None
    metrics.observe("kv.capture_ms", (time.monotonic() - capture_started) * 1000.0)
    # Any non-cap eviction supersedes an older cap skip: the next restore either
    # has a copy or must start a fresh native session, not fall back to memory.
    forget_dropped(session, directory, rank)
    if captured is None:
        # Evicting without a copy must also drop the previous one: the
        # memory snapshot is about to be replaced, so a surviving KV copy
        # would pair with the wrong memory on a restore. A session that did
        # have rows but could not be captured (unsupported pool, allocation
        # failure) is marked like a policy skip, so its restore degrades to
        # memory instead of expecting a prefix that was never written.
        metrics.inc("kv.capture_miss")
        if committed > 0:
            _remember_dropped(session, directory, rank)
        unstage(key, "kv")
        path.unlink(missing_ok=True)
        return None
    metrics.inc("kv.capture_hit")
    length, layers = captured
    metrics.gauge("kv.tokens", float(length))
    metrics.observe("kv.capture_tokens", float(length))
    # Host staging is the only prefetch that cannot fight capacity: a
    # StatePool slot is a hard bound, so a resident restored session would
    # be the next eviction victim.
    stage(key, "kv", (length, layers))

    def write():
        write_started = time.monotonic()
        _write(path, length, layers, identity=identity)
        metrics.observe("kv.write_ms", (time.monotonic() - write_started) * 1000.0)
        try:
            metrics.gauge("kv.file_bytes", float(path.stat().st_size))
        except OSError:
            pass
        metrics.inc("kv.written")
        prune_started = time.monotonic()
        _prune(directory, rank, keep=retention)
        metrics.observe("kv.prune_ms", (time.monotonic() - prune_started) * 1000.0)

    if wait:
        write()
        return None
    # A separate writer from the memory snapshot. Sharing the FIFO made every
    # create wait behind unrelated O(context) KV fsyncs, which serialized
    # capacity pressure; the host stage serves the restore without waiting.
    return defer_kv_write(key, write)


def _install_slot(cache, session, req_pool_idx, length):
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.session.streaming_session import SessionSlot, _VirtualNode

    cache.slots[session] = SessionSlot(
        req_pool_idx=req_pool_idx,
        kv_committed_len=length,
        kv=ReqKvInfo(kv_allocated_len=length, swa_evicted_seqlen=0),
        # ``_VirtualNode`` makes inc/dec_lock_ref no-ops, so a slot that never
        # entered the radix tree leaves no lock behind and ``release_session``
        # frees exactly the rows allocated here.
        last_node=_VirtualNode(),
        cache_protected_len=0,
    )


def _rows(kvcache, length, layers):
    """Validate one stored copy against this deployment's KV geometry."""
    for layer in _layers(kvcache):
        key, value = kvcache.get_kv_buffer(layer)
        for name, buffer in (("k", key), ("v", value)):
            tensor = layers.get(f"{name}.{layer}")
            if tensor is None or tensor.dtype != buffer.dtype:
                return False
            if tuple(tensor.shape) != (length, *buffer.shape[1:]):
                return False
    return True


def restore(scheduler, session, *, key, directory, identity, rank):
    """Rebuild ``session``'s KV slot from storage; ``True`` when it ran.

    A refused restore is not an error: the session simply starts with an empty
    KV, exactly like a session that was never evicted and never ran.
    """
    path = kv_path(directory, session, rank)
    if path is None:
        return False
    cache = _cache(scheduler)
    if cache is None:
        return False
    # A live slot is always newer than the stored copy; never overwrite it.
    if session in cache.slots:
        metrics.inc("restore.kv_live_slot")
        return False
    kvcache = cache.token_to_kv_pool_allocator.get_kvcache()
    if not _supported(cache, kvcache):
        metrics.inc("restore.kv_unsupported")
        return False
    entry = staged(key) or {}
    payload = entry.get("kv")
    if payload is None:
        # Only a disk miss needs to wait for the deferred KV write; the memory
        # snapshot wait happened before this call and no longer covers it.
        wait_kv_write(key)
        if not path.is_file():
            metrics.inc("restore.kv_absent")
            return False
        read_started = time.monotonic()
        try:
            payload = _read(path, identity=identity)
        except (OSError, ValueError):
            metrics.inc("restore.kv_read_failed")
            return False
        metrics.observe(
            "restore.kv_read_ms", (time.monotonic() - read_started) * 1000.0
        )
        metrics.inc("restore.kv_from_disk")
    else:
        metrics.inc("restore.kv_from_stage")
    length, layers = payload
    if length <= 0 or length > cache.req_to_token_pool.max_context_len:
        metrics.inc("restore.kv_too_long")
        metrics.gauge("restore.kv_length", float(length))
        return False
    if not _rows(kvcache, length, layers):
        metrics.inc("restore.kv_geometry")
        return False

    allocator = cache.token_to_kv_pool_allocator
    indices = allocator.alloc(length)
    if indices is None:
        metrics.inc("restore.kv_no_alloc")
        return False
    pool = cache.req_to_token_pool
    if not pool.free_slots:
        metrics.inc("restore.kv_no_req_slot")
        allocator.free(indices)
        return False
    req_pool_idx = pool.free_slots.pop(0)
    try:
        pool.req_generation[req_pool_idx] += 1
        pool.req_to_token[req_pool_idx, :length] = indices
        transfer_started = time.monotonic()
        layer_ids = list(_layers(kvcache))
        # One host-to-device copy for the whole session, then a device-side
        # scatter per layer. Copying each layer with ``.to(device)`` blocks the
        # stream once per tensor, which dominates a restore at long contexts.
        host = torch.stack(
            [layers[f"k.{layer}"] for layer in layer_ids]
            + [layers[f"v.{layer}"] for layer in layer_ids]
        )
        device = kvcache.get_kv_buffer(layer_ids[0])[0].device
        device_rows = host.to(device=device)
        for position, layer in enumerate(layer_ids):
            key_buffer, value_buffer = kvcache.get_kv_buffer(layer)
            key_buffer[indices] = device_rows[position]
            value_buffer[indices] = device_rows[len(layer_ids) + position]
        metrics.observe(
            "restore.kv_h2d_ms", (time.monotonic() - transfer_started) * 1000.0
        )
        _install_slot(cache, session, req_pool_idx, length)
    except BaseException:
        allocator.free(indices)
        pool.free_slots.append(req_pool_idx)
        raise
    metrics.gauge("kv.restored_tokens", float(length))
    metrics.observe("restore.kv_tokens", float(length))
    metrics.inc("restore.kv_installed")
    return True
