"""Memory-only safetensors v1; atomic file replacement in a configured directory."""

import json
import logging
import os
import queue
import re
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import torch

from memt_sglang.protocol import SNAPSHOT_FORMAT
from memt_sglang.runtime import metrics
from memt_sglang.runtime.config import (
    EVICTION_QUEUE_DEPTH,
    MAX_SNAPSHOT_NAME_LENGTH,
    host_kv_bytes,
    host_kv_sessions,
    prefetch_sessions,
    snapshot_retention,
)

logger = logging.getLogger(__name__)

# Optional GMMR backend: when enabled the per-rank GMMR store is the primary
# copy and the shared .safetensors file becomes an interchange artifact, written
# only when explicitly requested. Imported lazily so a file-only deployment does
# not need gmmr_store installed.
_GMMR_DIRECTORY = "gmmr"
_SUPPORTED_BACKENDS = ("file", "gmmr")
_STORES = {}
_STORES_LOCK = threading.RLock()
_LEDGER_LOCK = threading.RLock()


def _import_gmmr():
    from gmmr_store import SnapshotConflict, SnapshotNotFound, StoreError
    from gmmr_store.adapters.memt import MemtSnapshotStore

    return MemtSnapshotStore, SnapshotNotFound, SnapshotConflict, StoreError


def _layer_shapes(pool):
    return {layer: tuple(data.shape[1:]) for layer, data in pool.storage.items()}


def _host_copy(pool, slot):
    """Copy one slot to host memory; the slot is reusable once this returns.

    ``clone`` matters on a CPU pool, where ``cpu()`` is a no-op that would hand
    back a view of a slot another session is about to overwrite.
    """
    return {
        layer: data[slot].detach().cpu().clone() for layer, data in pool.storage.items()
    }


def _numpy(layers):
    return {layer: tensor.numpy() for layer, tensor in layers.items()}


def snapshot_key(session, backend="file"):
    """Storage key holding one session's auto-evicted snapshot.

    The file backend names each snapshot after its file, so a session snapshot
    carries the ``.safetensors`` suffix; GMMR addresses bare ids, and
    ``list_snapshots`` strips the suffix again for both. Eviction, restore and
    the reclamation ledger all go through this one rule.
    """
    return f"{session}.safetensors" if backend == "file" else session


def _apply_layers(pool, slot, layers):
    """Apply a stored copy expressed as numpy, which is what GMMR hands back."""
    for layer, storage in pool.storage.items():
        if layers:
            storage[slot].copy_(torch.from_numpy(layers[layer]))
        else:
            storage[slot].zero_()


def _apply_host_layers(pool, slot, layers):
    """Apply a copy captured by ``defer_snapshot``, which is already a tensor."""
    for layer, storage in pool.storage.items():
        if layers:
            storage[slot].copy_(layers[layer])
        else:
            storage[slot].zero_()


def _gmmr_root(directory, rank):
    return Path(directory).resolve() / _GMMR_DIRECTORY / f"rank-{rank}"


def _get_store(pool, directory, identity, rank):
    key = (str(Path(directory).resolve()), rank)
    store = _STORES.get(key)
    if store is not None:
        return store
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            MemtSnapshotStore, _, _, StoreError = _import_gmmr()
            try:
                store = MemtSnapshotStore(
                    _gmmr_root(directory, rank),
                    identity,
                    _layer_shapes(pool),
                    device="cpu",
                )
            except StoreError:
                # A directory pinned to another identity/model/encoding must fail
                # closed, matching the file backend's identity check.
                raise ValueError(
                    "Snapshot model/encoding/format identity mismatch"
                )
            _STORES[key] = store
    return store


def close_stores():
    """Close every cached GMMR store and drop the cache."""
    with _STORES_LOCK:
        for store in _STORES.values():
            store.close()
        _STORES.clear()


def _ledger_path(directory, rank):
    """Per-rank file listing auto-evicted snapshot ids oldest first.

    Only snapshots written by a capacity eviction are recorded here, so
    reclamation can never remove a snapshot a client created explicitly.
    """
    return Path(directory).resolve() / f".memt-evicted-rank-{rank}.json"


def _read_ledger(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    order = payload.get("order") if isinstance(payload, dict) else None
    if not isinstance(order, list) or any(
        not isinstance(item, str) for item in order
    ):
        return []
    return order


def _write_ledger(path, order):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps({"order": order}, indent=2), encoding="utf-8")
    with open(temporary, "rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def record_evicted(directory, rank, snapshot_id):
    """Append ``snapshot_id`` to the per-rank reclamation ledger."""
    path = _ledger_path(directory, rank)
    with _LEDGER_LOCK:
        order = [item for item in _read_ledger(path) if item != snapshot_id]
        order.append(snapshot_id)
        _write_ledger(path, order)


def delete_snapshot(
    pool, directory, snapshot_id, *, identity=None, backend="file", rank=0
):
    """Remove one snapshot; a missing entry is not an error."""
    if backend == "gmmr":
        if identity is None:
            raise ValueError("GMMR deletion requires the snapshot identity")
        store = _get_store(pool, directory, identity, rank)
        _, SnapshotNotFound, _, _ = _import_gmmr()
        try:
            store.delete(snapshot_id)
        except SnapshotNotFound:
            pass
        return
    path = snapshot_path(directory, snapshot_id)
    path.unlink(missing_ok=True)


def has_snapshot(pool, directory, snapshot_id, *, identity=None, backend="file", rank=0):
    """True when this rank can restore ``snapshot_id``."""
    entry = staged(snapshot_id)
    if entry is not None and "memory" in entry:
        # A staged copy is the authoritative one: it is newer than the file the
        # writer is still producing, and it survives a failed write.
        return True
    if backend == "gmmr":
        if identity is None:
            raise ValueError("GMMR lookup requires the snapshot identity")
        return _get_store(pool, directory, identity, rank).contains(snapshot_id)
    return snapshot_path(directory, snapshot_id).is_file()


def _existing_keys(pool, directory, *, identity, backend, rank):
    """Every stored key in the backend's own key namespace.

    A file-backend key is the file name including the suffix, because that is
    what ``save_snapshot`` receives; a GMMR key is the bare snapshot id.
    """
    if backend == "gmmr":
        if identity is None:
            raise ValueError("GMMR listing requires the snapshot identity")
        return set(_get_store(pool, directory, identity, rank).names())
    root = Path(directory).resolve()
    if not root.is_dir():
        return set()
    return {name for name in os.listdir(root) if name.endswith(".safetensors")}


def prune_snapshots(
    pool,
    directory,
    *,
    identity=None,
    backend="file",
    rank=0,
    keep,
    protect=(),
):
    """Reclaim the oldest auto-evicted snapshots until ``keep`` remain per rank.

    Only ids present in the reclamation ledger are candidates, so an explicit
    export stays untouched no matter how many evictions follow. ``keep == 0``
    disables reclamation. ``protect`` names ids that must survive this pass;
    the ledger keeps them, so a later eviction can still reclaim them.

    Returns the ids removed, oldest first.
    """
    if keep <= 0:
        return []
    path = _ledger_path(directory, rank)
    with _LEDGER_LOCK:
        order = _read_ledger(path)
        if not order:
            return []
        alive = _existing_keys(
            pool, directory, identity=identity, backend=backend, rank=rank
        )
        present = [item for item in order if item in alive]
        blocked = set(protect)
        candidates = [item for item in present if item not in blocked]
        excess = len(present) - keep
        victims = candidates[: max(0, excess)]
        if not victims and len(present) == len(order):
            return []
        removed = []
        for snapshot_id in victims:
            try:
                delete_snapshot(
                    pool,
                    directory,
                    snapshot_id,
                    identity=identity,
                    backend=backend,
                    rank=rank,
                )
            except Exception:
                # A failed reclaim must not fail the eviction that triggered it.
                # The id stays in the ledger so the next eviction retries it.
                continue
            removed.append(snapshot_id)
        dropped = set(removed)
        surviving = [item for item in present if item not in dropped]
        # Forgetting ids already gone from disk keeps the ledger from growing
        # without bound after an out-of-band delete.
        _write_ledger(path, surviving)
    return removed


def reclaim_snapshots(
    pool, directory, snapshot_id, *, identity=None, backend="file", rank=0, keep=None
):
    """Record a freshly evicted snapshot and drop the oldest overflow.

    Reclamation is a cache policy: ``snapshot_id`` is protected so an eviction
    never deletes what it just wrote, and a failure here must not turn a
    successful eviction into a failed create. Returns the ids removed.
    """
    if keep is None:
        keep = snapshot_retention()
    record_evicted(directory, rank, snapshot_id)
    try:
        return prune_snapshots(
            pool,
            directory,
            identity=identity,
            backend=backend,
            rank=rank,
            keep=keep,
            protect=(snapshot_id,),
        )
    except (ValueError, OSError):
        # A misconfigured retention policy must not break eviction; the ledger
        # still holds every id, so a later eviction can reclaim them.
        return []


def list_snapshots(pool, directory, *, identity=None, backend="file", rank=0):
    """Return every snapshot_id currently present on disk for this rank.

    With ``backend="gmmr"`` the authoritative list comes from the GMMR store;
    with ``backend="file"`` we scan the shared directory for ``.safetensors``
    files. Identity is required for the GMMR path (needed to construct the
    store); the file path only needs the directory.
    """
    if backend == "gmmr":
        if identity is None:
            raise ValueError("GMMR listing requires the snapshot identity")
        store = _get_store(pool, directory, identity, rank)
        return list(store.names())
    # file backend: every .safetensors file in the configured directory is a
    # snapshot key. The snapshot helper enforces the safe filename pattern, so
    # there is no need to re-validate here.
    root = Path(directory).resolve()
    if not root.is_dir():
        return []
    return sorted(
        name[: -len(".safetensors")]
        for name in os.listdir(root)
        if name.endswith(".safetensors")
    )


def _backfill(store, snapshot_id, pool, slot, has_memory):
    _, _, _, StoreError = _import_gmmr()
    layers = _numpy(_host_copy(pool, slot)) if has_memory else {}
    try:
        store.save(snapshot_id, layers, has_memory=has_memory)
    except StoreError:
        # Importing an external snapshot must still succeed if the local store
        # cannot take a copy; the read itself already happened.
        pass


def snapshot_path(directory, name, *, suffix_required=True):
    """Resolve a snapshot name to an absolute ``Path`` inside ``directory``.

    ``suffix_required=True`` (default, file backend) enforces the safe
    ``.safetensors`` suffix to match MemT's convention. When
    ``suffix_required=False`` (GMMR backend), any safe filename is accepted;
    the call site will handle its own persistence.
    """
    if not directory or not isinstance(name, str):
        raise ValueError("Snapshot requires a configured directory and a name")
    pattern = (
        rf"[A-Za-z0-9_.-]{{1,{MAX_SNAPSHOT_NAME_LENGTH}}}\.safetensors"
        if suffix_required
        else rf"[A-Za-z0-9_.-]{{1,{MAX_SNAPSHOT_NAME_LENGTH}}}"
    )
    if not re.fullmatch(pattern, name) or name.startswith("."):
        raise ValueError(
            "Snapshot requires a configured directory and a simple filename"
        )
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root / name


def save_tensors(tensors, path, *, identity, overwrite=False, has_memory=True):
    from safetensors.torch import save_file

    metadata = {"format": SNAPSHOT_FORMAT, "identity": identity}
    prepared = (
        {f"memory.{layer}": tensor.contiguous() for layer, tensor in tensors.items()}
        if has_memory
        else {}
    )
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".memt-state-")
    os.close(descriptor)
    try:
        save_file(prepared, temporary, metadata=metadata)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # An automatically allocated key must never replace an existing file.
            os.link(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"file": path.name, "format": metadata["format"], "has_memory": has_memory}


def load_memory(pool, slot, path, *, identity):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            expected = {
                "format": SNAPSHOT_FORMAT,
                "identity": identity,
            }
            if handle.metadata() != expected:
                raise ValueError("Snapshot model/encoding/format identity mismatch")
            names = {f"memory.{layer}": layer for layer in pool.storage}
            keys = set(handle.keys())
            if keys and keys != names.keys():
                raise ValueError("Snapshot memory layer set mismatch")
            tensors = (
                {layer: handle.get_tensor(name) for name, layer in names.items()}
                if keys
                else {}
            )
    except SafetensorError as error:
        raise ValueError("Invalid memory snapshot") from error
    for layer, tensor in tensors.items():
        if (
            tensor.dtype != torch.float32
            or tensor.shape != pool.storage[layer].shape[1:]
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(
                "Snapshot requires finite FP32 tensors with exact layer shapes"
            )
    for layer, storage in pool.storage.items():
        if tensors:
            storage[slot].copy_(tensors[layer])
        else:
            storage[slot].zero_()
    return bool(tensors)


def _write_snapshot(
    pool,
    layers,
    snapshot_id,
    *,
    directory,
    identity,
    backend="file",
    overwrite=False,
    has_memory=True,
    rank=0,
    export_file=False,
):
    """Persist already-captured memory with one shared snapshot ID.

    ``backend="file"`` (the default) writes only the shared ``.safetensors``
    file. ``backend="gmmr"`` makes the per-rank GMMR store at
    ``<directory>/gmmr/rank-<rank>/`` the primary copy and writes no file unless
    ``export_file`` is set, in which case the file is an interchange artifact
    for other systems and versions rather than runtime storage.

    ``pool`` is only used for layer geometry, never for slot contents, so this
    is safe to call after the source slot has been released.
    """
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(f"Unknown snapshot backend {backend!r}")
    path = snapshot_path(
        directory, snapshot_id, suffix_required=(backend == "file" or export_file)
    )
    if backend == "file" or export_file:
        save_tensors(
            layers,
            path,
            identity=identity,
            overwrite=overwrite,
            has_memory=has_memory,
        )
    if backend == "gmmr":
        store = _get_store(pool, directory, identity, rank)
        _, _, SnapshotConflict, _ = _import_gmmr()
        try:
            store.save(
                snapshot_id,
                _numpy(layers),
                has_memory=has_memory,
                overwrite=overwrite,
            )
        except SnapshotConflict as error:
            # One conflict type across backends, so the control channel reports an
            # existing snapshot the same way as an existing file.
            raise FileExistsError(str(error)) from error
    return {
        "snapshot_id": snapshot_id,
        "file": path.name,
        "format": SNAPSHOT_FORMAT,
        "has_memory": has_memory,
    }


def save_snapshot(
    pool,
    slot,
    snapshot_id,
    *,
    directory,
    identity,
    backend="file",
    overwrite=False,
    has_memory=True,
    rank=0,
    export_file=False,
):
    """Persist published memory synchronously and return its description."""
    # A queued eviction write of the same id would otherwise land after this
    # one and replace the newer state with an older copy.
    wait_snapshot(snapshot_id)
    # This call establishes the authoritative copy, so a staged eviction copy
    # must not shadow it on the next restore.
    unstage(snapshot_id, "memory")
    return _write_snapshot(
        pool,
        _host_copy(pool, slot) if has_memory else {},
        snapshot_id,
        directory=directory,
        identity=identity,
        backend=backend,
        overwrite=overwrite,
        has_memory=has_memory,
        rank=rank,
        export_file=export_file,
    )


def defer_snapshot(
    pool,
    slot,
    snapshot_id,
    *,
    directory,
    identity,
    backend="file",
    overwrite=False,
    has_memory=True,
    rank=0,
    keep=None,
):
    """Capture ``slot`` now and persist it on the writer thread.

    Capacity eviction has to free its slot on the create path, but nothing on
    that path needs the file to exist yet. The device-to-host copy below is the
    part that cannot be deferred -- after the slot is released it holds another
    session's memory -- while the write, the reclamation ledger and pruning all
    run on the writer. A later create of this id waits in ``wait_snapshot``
    before restoring, so the ordering is invisible to it.

    Returns the completion event of the queued write.
    """
    copy_started = time.monotonic()
    layers = _host_copy(pool, slot) if has_memory else {}
    if has_memory:
        metrics.observe(
            "snapshot.host_copy_ms", (time.monotonic() - copy_started) * 1000.0
        )
    # Stage before queueing: a create of this id may land while the write is
    # still pending, and the host copy is complete either way.
    stage(snapshot_id, "memory", layers)

    def write():
        _write_snapshot(
            pool,
            layers,
            snapshot_id,
            directory=directory,
            identity=identity,
            backend=backend,
            overwrite=overwrite,
            has_memory=has_memory,
            rank=rank,
        )
        reclaim_snapshots(
            pool,
            directory,
            snapshot_id,
            identity=identity,
            backend=backend,
            rank=rank,
            keep=keep,
        )

    return _WRITER.submit(snapshot_id, write)


class _SnapshotWriter:
    """One background thread that serializes deferred snapshot writes."""

    def __init__(self, depth=EVICTION_QUEUE_DEPTH):
        self._queue = queue.Queue(maxsize=depth)
        self._thread = None
        self._lock = threading.RLock()
        self._pending = {}

    def submit(self, snapshot_id, write):
        done = threading.Event()
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="memt-snapshot-writer", daemon=True
                )
                self._thread.start()
            self._pending.setdefault(snapshot_id, []).append(done)
        try:
            # Blocks only when the queue is full, i.e. when the disk is far
            # behind eviction; the bound is what keeps host copies finite.
            self._queue.put((snapshot_id, write, done))
        except BaseException:
            with self._lock:
                self._forget(snapshot_id, done)
            raise
        metrics.gauge("writer.queue_depth", float(self._queue.qsize()))
        metrics.inc("writer.submitted")
        return done

    def wait(self, snapshot_id):
        with self._lock:
            pending = list(self._pending.get(snapshot_id, ()))
        for done in pending:
            done.wait()

    def _run(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            snapshot_id, write, done = job
            metrics.gauge("writer.queue_depth", float(self._queue.qsize()))
            started = time.monotonic()
            try:
                write()
                metrics.inc("writer.completed")
            except Exception:
                # A lost snapshot costs a restore, never a request: the session
                # was already released and its client holds the only other copy.
                metrics.inc("writer.failed")
                logger.warning(
                    "Deferred snapshot %r failed", snapshot_id, exc_info=True
                )
            finally:
                metrics.observe(
                    "writer.job_ms", (time.monotonic() - started) * 1000.0
                )
                with self._lock:
                    self._forget(snapshot_id, done)
                done.set()

    def _forget(self, snapshot_id, done):
        pending = self._pending.get(snapshot_id)
        if pending is None:
            return
        if done in pending:
            pending.remove(done)
        if not pending:
            self._pending.pop(snapshot_id, None)


_WRITER = _SnapshotWriter()
# KV copies are O(context) and can take seconds to fsync. Sharing the memory
# writer made every create wait behind unrelated KV writes in the FIFO queue,
# which is what serialized capacity pressure. A second thread keeps the small
# memory snapshots ahead while KV drains independently.
_KV_WRITER = _SnapshotWriter()

# Evicted state kept in host memory, bounded by ``prefetch_sessions``.
_STAGE = OrderedDict()
_STAGE_LOCK = threading.RLock()


def _payload_nbytes(payload):
    """Bytes held by one staged payload (a tensor dict or ``(length, dict)``)."""
    if isinstance(payload, dict):
        tensors = payload.values()
    elif isinstance(payload, tuple) and len(payload) == 2:
        tensors = payload[1].values() if isinstance(payload[1], dict) else ()
    else:
        tensors = ()
    total = 0
    for tensor in tensors:
        if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
            total += tensor.numel() * tensor.element_size()
    return total


def _stage_usage():
    return len(_STAGE), sum(
        _payload_nbytes(payload)
        for entry in _STAGE.values()
        for payload in entry.values()
    )


def stage(snapshot_id, kind, payload):
    """Keep an evicted payload in host memory for the next restore.

    This is the prefetch: a session this process just evicted restores from
    host memory instead of the state directory, so neither the fsync nor the
    read is charged to the client. ``kind`` is ``"memory"`` or ``"kv"``.

    A prefetcher that keeps whole sessions resident is impossible here -- a
    StatePool slot is a hard capacity bound, so the restored session would be
    the next eviction victim -- but the bytes have no such bound.
    """
    if kind == "kv" and host_kv_sessions() <= 0:
        return
    # One LRU for both payload kinds: a memory-only limit would evict the KV
    # entries the restore tier depends on. Memory payloads are small.
    limit = max(prefetch_sessions(), host_kv_sessions())
    if limit <= 0:
        return
    budget = host_kv_bytes() if kind == "kv" else 0
    with _STAGE_LOCK:
        entry = _STAGE.setdefault(snapshot_id, {})
        entry[kind] = payload
        _STAGE.move_to_end(snapshot_id)
        while len(_STAGE) > limit:
            _STAGE.popitem(last=False)
        if budget > 0:
            while len(_STAGE) > 1:
                _, nbytes = _stage_usage()
                if nbytes <= budget:
                    break
                _STAGE.popitem(last=False)
        entries, nbytes = _stage_usage()
        metrics.gauge("stage.entries", float(entries))
        metrics.gauge("stage.bytes", float(nbytes))


def staged(snapshot_id):
    """The staged payloads for ``snapshot_id``, or ``None``; touches the LRU."""
    with _STAGE_LOCK:
        entry = _STAGE.get(snapshot_id)
        if entry is None:
            metrics.inc("stage.miss")
            return None
        metrics.inc("stage.hit")
        _STAGE.move_to_end(snapshot_id)
        return dict(entry)


def unstage(snapshot_id, kind=None):
    """Forget staged state, because an authoritative copy is replacing it."""
    with _STAGE_LOCK:
        entry = _STAGE.get(snapshot_id)
        if entry is None:
            return
        if kind is not None:
            entry.pop(kind, None)
            if entry:
                entries, nbytes = _stage_usage()
                metrics.gauge("stage.entries", float(entries))
                metrics.gauge("stage.bytes", float(nbytes))
                return
        _STAGE.pop(snapshot_id, None)
        entries, nbytes = _stage_usage()
        metrics.gauge("stage.entries", float(entries))
        metrics.gauge("stage.bytes", float(nbytes))


def defer_write(snapshot_id, write):
    """Queue ``write`` behind every other write for ``snapshot_id``."""
    return _WRITER.submit(snapshot_id, write)


def defer_kv_write(snapshot_id, write):
    """Queue an O(context) KV write on the separate KV writer."""
    return _KV_WRITER.submit(snapshot_id, write)


def wait_kv_write(snapshot_id):
    """Block until the KV writer finished ``snapshot_id``."""
    _KV_WRITER.wait(snapshot_id)


def wait_snapshot(snapshot_id):
    """Block until every write queued for ``snapshot_id`` has finished."""
    _WRITER.wait(snapshot_id)


def load_snapshot(
    pool, slot, snapshot_id, *, directory, identity, backend="file", rank=0
):
    """Resolve a storage key and validate before changing the candidate state.

    With ``backend="gmmr"`` the local rank's GMMR store is the primary copy. If
    it has no entry for the key, the shared ``.safetensors`` file is read as an
    import path (snapshots produced by another system or before this backend)
    and the result is copied into this rank's store.
    """
    entry = staged(snapshot_id)
    if entry is not None and "memory" in entry:
        # Prefetch hit: skip the storage backend entirely. The staged copy is
        # the one the eviction captured, so it is never older than the file.
        layers = entry["memory"]
        _apply_host_layers(pool, slot, layers)
        return {
            "snapshot_id": snapshot_id,
            "file": snapshot_id,
            "format": SNAPSHOT_FORMAT,
            "has_memory": bool(layers),
        }
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(f"Unknown snapshot backend {backend!r}")
    if backend == "gmmr":
        store = _get_store(pool, directory, identity, rank)
        _, _, _, StoreError = _import_gmmr()
        try:
            layers = store.load(snapshot_id)
        except StoreError:
            # A missing or corrupt per-rank copy is a cache miss: fall back to
            # the shared file instead of failing the read.
            layers = None
        if layers is not None:
            _apply_layers(pool, slot, layers)
            has_memory = bool(layers)
        else:
            path = snapshot_path(directory, snapshot_id)
            has_memory = load_memory(pool, slot, path, identity=identity)
            _backfill(store, snapshot_id, pool, slot, has_memory)
    else:
        path = snapshot_path(directory, snapshot_id)
        has_memory = load_memory(pool, slot, path, identity=identity)
    return {
        "snapshot_id": snapshot_id,
        "file": snapshot_id,
        "format": SNAPSHOT_FORMAT,
        "has_memory": has_memory,
    }
