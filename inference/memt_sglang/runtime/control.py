"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import os
from uuid import uuid4

from memt_sglang.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    SessionError,
    UnknownSessionError,
    validate_boolean,
)
from memt_sglang.runtime.config import control_timeout_seconds, snapshot_retention
from memt_sglang.runtime.kv import close_kv, kv_status, open_kv, reset_kv
from memt_sglang.runtime.snapshots import (
    has_snapshot,
    list_snapshots,
    load_snapshot,
    prune_snapshots,
    record_evicted,
    save_snapshot,
)

PREFIX = "memt-control-v1:"


class ControlChannel:
    def __init__(self, manager, *, timeout=None):
        self.manager = manager
        self.timeout = control_timeout_seconds() if timeout is None else timeout
        self.pending = {}

    async def call(self, rank, action, **payload):
        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = PREFIX + json.dumps(
            {"id": uuid4().hex, "rank": rank, "action": action, **payload},
            separators=(",", ":"),
        )
        future = asyncio.get_running_loop().create_future()
        self.pending[rid] = (rank, future)
        try:
            self.manager.auto_create_handle_loop()
            self.manager._dispatch_to_scheduler(GetInternalStateReq(rid=rid))
            async with asyncio.timeout(self.timeout):
                result = await future
            if not result["ok"]:
                # The worker reports type(error).__name__ (hooks.py). Anything
                # not named here collapses to SessionError, which silently
                # erases the one distinction recovery depends on: whether the
                # session is absent or merely busy. UnknownSessionError must be
                # mapped explicitly or _recover can never see it over the wire.
                error_type = {
                    "ValueError": ValueError,
                    "CapacityError": CapacityError,
                    "UnknownSessionError": UnknownSessionError,
                }.get(result.get("error_type"), SessionError)
                raise error_type(result["error"])
            return result["result"]
        finally:
            self.pending.pop(rid, None)

    def receive(self, message):
        pending = self.pending.get(message.rid)
        value = message.internal_state
        if pending and value["rank"] == pending[0] and not pending[1].done():
            pending[1].set_result(value)


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.sessions = self.runtime.worker_sessions

    def dispatch(self, envelope):
        # Every control action counts as one touch; refresh LRU before dispatch.
        session = envelope.get("session")
        if session is not None:
            self.sessions.access(session)
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
            "evict": "_evict",
            "list_snapshots": "_list_snapshots",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        result = getattr(self, handlers[action])(envelope)
        if result is not None:
            return result
        if action == "close":
            return {"status": "closed"}
        session = envelope.get("session")
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }

    def _create(self, envelope):
        session = envelope["session"]
        source = envelope.get("source")
        memory_read = envelope.get("memory_read", True)
        # The service owns the lease table, so it names the sessions a client is
        # still using; the worker's own idle check cannot see a lease handed out
        # but not yet used.
        protected = tuple(envelope.get("protect") or ())
        # Retry loop: Worker handles its own capacity limits by evicting the
        # LRU idle session to free a slot. ``session`` must never collide with
        # ``victim``, which ``least_recently_used`` enforces implicitly by only
        # returning sessions that are already present in ``pool.sessions``.
        evicted = []
        for attempt in range(3):
            try:
                self.sessions.create(session, source, memory_read=memory_read)
                break
            except CapacityError:
                victim = self.sessions.least_recently_used(exclude=protected)
                if victim is None:
                    raise
                self._evict_idle(victim)
                evicted.append(victim)
        if envelope.get("retain_kv"):
            try:
                open_kv(self.scheduler, session)
            except BaseException:
                self.sessions.reset(session, close=True)
                raise
            self.runtime.kv_sessions.add(session)
        # Restore inside create: doing it from the service as a second call left
        # a window where a concurrent create could evict this session before its
        # snapshot was loaded. A source copy already carries memory, so it is
        # never overwritten by whatever this id left on disk.
        restored = source is None and self._restore_snapshot(session)
        # The service mirrors the worker's session table, so it needs the names
        # that no longer exist here; otherwise re-creating an evicted id would
        # collide with a stale entry on the service side.
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
            "evicted": evicted,
            "restored": restored,
        }

    def _restore_snapshot(self, session):
        """Load this rank's snapshot for ``session`` if one exists."""
        options = self._snapshot_options()
        if not has_snapshot(
            self.sessions.pool,
            options["directory"],
            session,
            identity=options["identity"],
            backend=options["backend"],
            rank=options["rank"],
        ):
            return False
        try:
            result = load_snapshot(
                self.sessions.pool,
                self.sessions.pool.sessions[session],
                session,
                **options,
            )
        except (OSError, ValueError):
            # The snapshot vanished or does not match this server; the session
            # itself was created successfully, so serve it without memory.
            return False
        self.sessions.has_memory[session] = result["has_memory"]
        return True

    def _evict_idle(self, victim):
        """Persist one idle session and release its slot.

        Caller guarantees ``victim`` is idle (no active request, no open
        transaction), so we can safely export its memory without a request
        fence. Only rank 0 writes the snapshot; other ranks just close.
        """
        has_memory = self.sessions.has_memory.get(victim, False)
        options = self._snapshot_options()
        if self.scheduler.ps.attn_tp_rank == 0:
            slot = self.sessions.pool.sessions[victim]
            save_snapshot(
                self.sessions.pool,
                slot,
                victim,
                overwrite=True,
                has_memory=has_memory,
                **options,
            )
            self._reclaim_snapshots(victim, options)
        if victim in self.runtime.kv_sessions:
            close_kv(self.scheduler, victim)
            self.runtime.kv_sessions.remove(victim)
        self.sessions.reset(victim, close=True)
        self.sessions.last_accessed.pop(victim, None)

    def _reclaim_snapshots(self, victim, options):
        """Record a freshly evicted snapshot and reclaim the oldest overflow.

        Reclamation is a cache policy: the snapshot of ``victim`` is protected so
        an eviction never deletes what it just wrote, and a failure here must not
        turn a successful eviction into a failed create.
        """
        record_evicted(options["directory"], options["rank"], victim)
        try:
            prune_snapshots(
                self.sessions.pool,
                options["directory"],
                identity=options["identity"],
                backend=options["backend"],
                rank=options["rank"],
                keep=snapshot_retention(),
                protect=(victim,),
            )
        except (ValueError, OSError):
            # A misconfigured retention policy must not break eviction; the
            # ledger still holds every id, so a later eviction can reclaim them.
            pass

    def _begin(self, envelope):
        session = envelope["session"]
        self.sessions.begin(session, envelope["transaction"])

    def _prepare(self, envelope):
        self.sessions.prepare(
            envelope["request_id"],
            envelope.get("transaction"),
            receipt=envelope.get("receipt"),
        )

    def _fence(self, envelope):
        session = envelope["session"]
        from sglang.srt.managers.io_struct import AbortReq

        rid = envelope.get("request_id")
        ids = [
            key
            for key, record in self.sessions.requests.items()
            if record.request.session == session and (rid is None or key == rid)
        ]
        self.sessions.fence(session, rid)
        for key in ids:
            self.scheduler.abort_request(AbortReq(rid=key))

    def _publish(self, envelope):
        session = envelope["session"]
        memory_read = envelope.get("memory_read")
        if session in self.runtime.kv_sessions:
            self.sessions.transaction(session, envelope["transaction"])
            reset_kv(self.scheduler, session)
        self.sessions.publish(session, envelope["transaction"])
        if memory_read is not None:
            self.sessions.set_memory_read(session, memory_read)

    def _abort(self, envelope):
        session = envelope["session"]
        self.sessions.abort(session, envelope["transaction"])

    def _status(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        result = {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }
        actual = getattr(self.scheduler, "max_total_num_tokens", None)
        if actual is not None:
            allocator = self.scheduler.token_to_kv_pool_allocator
            result["native_kv_capacity"] = {
                "full_tokens": actual,
                "swa_tokens": getattr(allocator, "_size_swa", None),
                "requested_full_tokens": self.scheduler.server_args.max_total_tokens,
            }
        if session in self.runtime.kv_sessions:
            result = {**result, "kv": kv_status(self.scheduler, session)}
        return result

    def _memory_read(self, envelope):
        session = envelope["session"]
        self.sessions.require(session)
        enabled = envelope["enabled"]
        if session in self.sessions.transactions or self.sessions.has_active_request(
            session
        ):
            raise SessionError("Reading policy requires an idle session")
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)
        self.sessions.set_memory_read(session, enabled)
        return {"memory_read": enabled}

    def _kv_reset(self, envelope):
        session = envelope["session"]
        if session not in self.runtime.kv_sessions:
            raise SessionError("Session does not retain native KV")
        reset_kv(self.scheduler, session)

    def _reset(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)
        self.sessions.reset(session)

    def _close(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        self.sessions.reset(session, close=True)

    def _snapshot_slot(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            slot = self.sessions.transaction(session, transaction).slot
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            slot = self.sessions.pool.sessions[session]
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return slot

    def _snapshot_options(self, envelope=None):
        """Shared snapshot options; envelope may be omitted for handlers that
        don't need the client-supplied fields (e.g. ``list_snapshots``)."""
        options = {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ.get("MEMT_HF_SNAPSHOT_IDENTITY"),
            "backend": os.environ.get("MEMT_STATE_BACKEND", "file"),
            "rank": int(self.scheduler.ps.attn_tp_rank),
        }
        if envelope is not None:
            encoding = envelope.get("encoding")
            server_encoding = os.environ.get("MEMT_MEMORY_ENCODING")
            if encoding is not None and server_encoding is not None:
                if encoding != server_encoding:
                    raise ValueError(
                        "Snapshot codec does not match the server's HF identity"
                    )
        return options

    def _import(self, envelope):
        # require_transaction=False: auto-restore after create passes through
        # without an explicit user transaction; _export uses the same pattern.
        slot = self._snapshot_slot(envelope, require_transaction=False)
        result = load_snapshot(
            self.sessions.pool,
            slot,
            envelope["file"],
            **self._snapshot_options(envelope),
        )
        transaction = envelope.get("transaction")
        if transaction is not None:
            self.sessions.transaction(
                envelope["session"], transaction
            ).has_memory = result["has_memory"]
        else:
            self.sessions.has_memory[envelope["session"]] = result["has_memory"]
        return result

    def _export(self, envelope):
        slot = self._snapshot_slot(envelope, require_transaction=False)
        transaction = envelope.get("transaction")
        has_memory = (
            self.sessions.transaction(envelope["session"], transaction).has_memory
            if transaction is not None
            else self.sessions.has_memory[envelope["session"]]
        )
        if self.scheduler.ps.attn_tp_rank == 0:
            return save_snapshot(
                self.sessions.pool,
                slot,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                has_memory=has_memory,
                # With the GMMR backend the file is an interchange artifact, so it
                # is produced only on request.
                export_file=os.environ.get("MEMT_STATE_EXPORT_FILE", "0") == "1",
                **self._snapshot_options(envelope),
            )
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
        }

    def _list_snapshots(self, envelope):
        """Return every snapshot_id present on disk for this rank."""
        options = self._snapshot_options()
        return {
            "snapshot_ids": list_snapshots(
                self.sessions.pool,
                options["directory"],
                identity=options["identity"],
                backend=options["backend"],
                rank=options["rank"],
            )
        }

    def _evict(self, envelope):
        """Persist the least-recently-used idle session and free its slot.

        The session argument is optional: if omitted we pick LRU, if supplied
        we evict exactly that session (which must be idle). Eviction writes a
        snapshot whose key equals the session id, overwriting any prior copy,
        then closes the session so its slot becomes free. Returns the evicted
        session id and whether it had memory to save.
        """
        victim = envelope.get("session")
        if victim is not None:
            self.sessions.require(victim)
            if not self.sessions._is_evictable(victim):
                raise SessionError(
                    f"Cannot evict busy session {victim!r} (active request or open transaction)"
                )
        else:
            victim = self.sessions.least_recently_used()
            if victim is None:
                raise CapacityError(
                    "No idle session available to evict; all sessions are busy"
                )
        slot = self.sessions.pool.sessions[victim]
        has_memory = self.sessions.has_memory.get(victim, False)
        options = self._snapshot_options(envelope)
        if self.scheduler.ps.attn_tp_rank == 0:
            save_snapshot(
                self.sessions.pool,
                slot,
                victim,
                overwrite=True,
                has_memory=has_memory,
                export_file=os.environ.get("MEMT_STATE_EXPORT_FILE", "0") == "1",
                **options,
            )
            self._reclaim_snapshots(victim, options)
        # Export succeeded; now close the session to return its slot.
        if victim in self.runtime.kv_sessions:
            close_kv(self.scheduler, victim)
            self.runtime.kv_sessions.remove(victim)
        self.sessions.reset(victim, close=True)
        # Drop the LRU record too so a future re-create starts fresh.
        self.sessions.last_accessed.pop(victim, None)
        return {
            "evicted": victim,
            "has_memory": has_memory,
            "remaining": len(self.sessions.pool.sessions),
        }


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
