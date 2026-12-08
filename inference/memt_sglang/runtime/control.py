"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import os
import time
from uuid import uuid4

from memt_sglang.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    SessionError,
    UnknownSessionError,
    validate_boolean,
)
from memt_sglang.runtime import metrics
from memt_sglang.runtime.config import (
    control_timeout_seconds,
    eviction_policy,
    kv_sync,
    snapshot_retention,
)
from memt_sglang.runtime.kv import close_kv, kv_status, open_kv, reset_kv
from memt_sglang.runtime.session_kv import dropped as kv_dropped
from memt_sglang.runtime.session_kv import forget_dropped as forget_kv_dropped
from memt_sglang.runtime.session_kv import kv_path as session_kv_path
from memt_sglang.runtime.session_kv import restore as restore_session_kv
from memt_sglang.runtime.session_kv import swap_out as swap_out_session_kv
from memt_sglang.runtime.snapshots import (
    defer_snapshot,
    has_snapshot,
    list_snapshots,
    load_snapshot,
    reclaim_snapshots,
    save_snapshot,
    snapshot_key,
    staged,
    unstage,
    wait_snapshot,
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

    def notify(self, rank, action, **payload):
        """Dispatch a control action without waiting for its reply.

        Used for off-path bookkeeping (a finished query no longer blocks
        eviction); the worker's reply is dropped by ``receive``.
        """
        from sglang.srt.managers.io_struct import GetInternalStateReq

        rid = PREFIX + json.dumps(
            {"id": uuid4().hex, "rank": rank, "action": action, **payload},
            separators=(",", ":"),
        )
        self.manager.auto_create_handle_loop()
        self.manager._dispatch_to_scheduler(GetInternalStateReq(rid=rid))


class WorkerControl:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runtime = scheduler.tp_worker.model_runner.model.memt_runtime
        self.sessions = self.runtime.worker_sessions
        from memt_sglang.runtime.kv import native_idle

        self.sessions.attach_native_idle(
            lambda session: native_idle(self.scheduler, session)
        )

    def dispatch(self, envelope):
        # Every control action counts as one touch; refresh LRU before dispatch.
        session = envelope.get("session")
        if session is not None:
            self.sessions.access(session)
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "complete": "_complete",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "release_kv": "_release_kv",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
            "evict": "_evict",
            "list_snapshots": "_list_snapshots",
            "metrics": "_metrics",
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
        started = time.monotonic()
        session = envelope["session"]
        source = envelope.get("source")
        memory_read = envelope.get("memory_read", True)
        # The service owns the lease table, so it names the sessions a client is
        # still using; the worker's own idle check cannot see a lease handed out
        # but not yet used.
        protected = tuple(envelope.get("protect") or ())
        # Retry loop: Worker handles its own capacity limits by evicting the
        # cheapest idle session to free a slot. ``session`` must never collide
        # with ``victim``, which ``eviction_victim`` enforces implicitly by only
        # returning sessions that are already present in ``pool.sessions``.
        evicted = []
        for attempt in range(3):
            try:
                self.sessions.create(session, source, memory_read=memory_read)
                break
            except CapacityError:
                victim = self.sessions.eviction_victim(
                    exclude=protected, cost=self._eviction_cost()
                )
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
        memory_started = time.monotonic()
        restored = source is None and self._restore_snapshot(session)
        metrics.observe(
            "create.restore_memory_ms", (time.monotonic() - memory_started) * 1000.0
        )
        # KV restore runs after ``_restore_snapshot`` so its ``wait_snapshot``
        # has already flushed the eviction write this copy is read from.
        kv_started = time.monotonic()
        restored_kv = (
            source is None
            and session in self.runtime.kv_sessions
            and self._restore_kv(session)
        )
        metrics.observe(
            "create.restore_kv_ms", (time.monotonic() - kv_started) * 1000.0
        )
        # A retained-KV session whose copy was dropped by the retention cap or
        # the cost policy comes back as memory only. Native continuation is
        # impossible without that prefix, so close the native session and report
        # the downgrade: the service then stops requiring a KV prefix and the
        # client replays just the new tokens, exactly like a memory-only session.
        options = self._snapshot_options()
        if not restored_kv:
            # A create that did not install KV must not leave a host copy for
            # this id: the native session starts empty, so the next capture
            # would append to a prefix this session never had.
            unstage(snapshot_key(session, options["backend"]), "kv")
        degraded = (
            restored
            and not restored_kv
            and session in self.runtime.kv_sessions
            and kv_dropped(session, options["directory"], options["rank"])
        )
        if degraded:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
            forget_kv_dropped(session, options["directory"], options["rank"])
            metrics.inc("kv.degraded")
        metrics.inc("create.count")
        metrics.inc("create.evicted_total", len(evicted))
        if evicted:
            metrics.inc("create.with_eviction")
        if restored:
            metrics.inc("create.restored")
        if restored_kv:
            metrics.inc("create.restored_kv")
        metrics.observe("create.total_ms", (time.monotonic() - started) * 1000.0)
        # The service mirrors the worker's session table, so it needs the names
        # that no longer exist here; otherwise re-creating an evicted id would
        # collide with a stale entry on the service side.
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
            "evicted": evicted,
            "restored": restored,
            "restored_kv": restored_kv,
            "retain_kv": session in self.runtime.kv_sessions,
            "degraded": degraded,
        }

    def _restore_kv(self, session):
        """Rebuild this rank's KV for ``session`` from an evicted copy."""
        options = self._snapshot_options()
        started = time.monotonic()
        try:
            restored = restore_session_kv(
                self.scheduler,
                session,
                key=snapshot_key(session, options["backend"]),
                directory=options["directory"],
                identity=options["identity"],
                rank=options["rank"],
            )
        except (OSError, ValueError):
            # A corrupt or vanished copy is a cache miss: the session was
            # created successfully and simply starts without KV.
            metrics.inc("restore.kv_failed")
            metrics.observe("restore.kv_ms", (time.monotonic() - started) * 1000.0)
            return False
        metrics.observe("restore.kv_ms", (time.monotonic() - started) * 1000.0)
        metrics.inc("restore.kv_hit" if restored else "restore.kv_miss")
        return restored

    def _restore_snapshot(self, session):
        """Load this rank's snapshot for ``session`` if one exists."""
        options = self._snapshot_options()
        key = snapshot_key(session, options["backend"])
        # An eviction that released this id wrote its snapshot on the writer
        # thread. Without this wait the store could still hold the previous
        # copy, or none at all, and the session would start with stale memory.
        # A staged copy is the authoritative one and already captured, so the
        # prefetch window makes the deferred write invisible to this restore.
        entry = staged(key)
        wait_started = time.monotonic()
        if entry is None:
            wait_snapshot(key)
        metrics.observe(
            "restore.memory_wait_ms", (time.monotonic() - wait_started) * 1000.0
        )
        if not has_snapshot(
            self.sessions.pool,
            options["directory"],
            key,
            identity=options["identity"],
            backend=options["backend"],
            rank=options["rank"],
        ):
            metrics.inc("restore.memory_miss")
            return False
        load_started = time.monotonic()
        try:
            result = load_snapshot(
                self.sessions.pool,
                self.sessions.pool.sessions[session],
                key,
                **options,
            )
        except (OSError, ValueError):
            # The snapshot vanished or does not match this server; the session
            # itself was created successfully, so serve it without memory.
            metrics.inc("restore.memory_failed")
            metrics.observe(
                "restore.memory_load_ms",
                (time.monotonic() - load_started) * 1000.0,
            )
            return False
        metrics.observe(
            "restore.memory_load_ms", (time.monotonic() - load_started) * 1000.0
        )
        metrics.inc("restore.memory_hit")
        self.sessions.has_memory[session] = result["has_memory"]
        return True

    def _evict_idle(self, victim):
        """Persist one idle session and release its slot.

        Caller guarantees ``victim`` is idle (no active request, no open
        transaction), so we can safely export its memory without a request
        fence. Only rank 0 writes the snapshot; other ranks just close.

        The memory host copy, the KV device-to-host capture and the native KV
        close all run here on the scheduler thread, because each reads or frees
        rows the allocator reuses immediately afterwards. Only the two disk
        writes (safetensors + fsync) are queued on the writer thread, so the
        create waiting for this slot never pays for them. A later create of
        this id waits for the queued writes before restoring, or reads the
        host-staged copy when prefetch is enabled.
        """
        has_memory = self.sessions.has_memory.get(victim, False)
        options = self._snapshot_options()
        key = snapshot_key(victim, options["backend"])
        started = time.monotonic()
        metrics.inc("evict.idle")
        if self.scheduler.ps.attn_tp_rank == 0:
            snapshot_started = time.monotonic()
            defer_snapshot(
                self.sessions.pool,
                self.sessions.pool.sessions[victim],
                key,
                overwrite=True,
                has_memory=has_memory,
                keep=self._retention(),
                **options,
            )
            metrics.observe(
                "evict.memory_stage_ms",
                (time.monotonic() - snapshot_started) * 1000.0,
            )
        # Every rank owns a KV shard, so every rank swaps its own copy out, and
        # the capture has to happen while the slot still owns its rows.
        kv_started = time.monotonic()
        last = self.sessions.last_accessed.get(victim)
        idle_ms = 0.0 if last is None else max(0.0, (time.monotonic() - last) * 1000.0)
        swap_out_session_kv(
            self.scheduler,
            victim,
            key=key,
            directory=options["directory"],
            identity=options["identity"],
            rank=options["rank"],
            retention=self._retention(),
            wait=kv_sync(),
            has_memory=has_memory,
            idle_ms=idle_ms,
        )
        metrics.observe(
            "evict.kv_submit_ms", (time.monotonic() - kv_started) * 1000.0
        )
        if victim in self.runtime.kv_sessions:
            self.runtime.kv_sessions.remove(victim)
            # The capture already copied the rows on this thread, so the native
            # session is closed here too. Its indices go back to the allocator
            # immediately; the queued disk write only holds the host copy.
            close_kv(self.scheduler, victim)
        self.sessions.reset(victim, close=True)
        self.sessions.last_accessed.pop(victim, None)
        metrics.observe("evict.total_ms", (time.monotonic() - started) * 1000.0)

    def _metrics(self, envelope):
        """Dump this worker's counters and timings for experiments."""
        return metrics.snapshot(reset=bool(envelope.get("reset")))

    def _retention(self):
        """Auto-evicted snapshots to keep; derived from session capacity."""
        return snapshot_retention(self.sessions.pool.max_sessions)

    def _eviction_cost(self):
        """Victim cost function for the configured eviction policy.

        ``None`` means pure recency; ``cost`` ranks sessions by what dropping
        them would cost to restore (see ``WorkerSessions.eviction_cost``), and
        recency still decides between sessions of equal cost.
        """
        if eviction_policy() == "lru":
            return None
        return self.sessions.eviction_cost

    def _complete(self, envelope):
        """Fire-and-forget: a finished query no longer blocks eviction."""
        self.sessions.complete(envelope.get("request_id"))
        return {"complete": True}

    def _begin(self, envelope):
        session = envelope["session"]
        previous = envelope.get("previous")
        if previous:
            self._fence({"session": session, "request_id": previous})
        self.sessions.begin(session, envelope["transaction"])

    def _prepare(self, envelope):
        previous = envelope.get("previous")
        if previous:
            # Retire the previous successful query before registering the next
            # one. This is the deferred half of the fence, so a steady-state
            # turn needs one control round trip instead of two.
            self._fence({"session": envelope["session"], "request_id": previous})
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
        # Retiring a query and observing its KV state are one scheduler turn
        # apart; returning both here saves a second control round trip on every
        # turn, which is visible at short context.
        if session in self.runtime.kv_sessions:
            return {
                **self.sessions.status(session),
                "kv": kv_status(self.scheduler, session),
            }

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

    def _release_kv(self, envelope):
        """Stop retaining native KV but keep the session and its memory.

        A client that has published memory no longer needs a KV copy for
        continuation; releasing it explicitly is how the retained-KV contract is
        downgraded without silently changing what later queries must send.
        """
        session = envelope["session"]
        self.sessions.require(session)
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        return {"retain_kv": session in self.runtime.kv_sessions}

    def _reset(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)
        self.sessions.reset(session)
        self._discard_kv_copy(session)

    def _close(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        self.sessions.reset(session, close=True)
        self._discard_kv_copy(session)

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

    def _discard_kv_copy(self, session):
        """Drop both tiers of a KV copy when the session id may be reused.

        A host-staged copy outlives a close unless it is removed here; the next
        create with the same id could otherwise install KV computed for a
        different conversation.
        """
        options = self._snapshot_options()
        unstage(snapshot_key(session, options["backend"]), "kv")
        path = session_kv_path(options["directory"], session, options["rank"])
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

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
        """Persist the cheapest idle session and free its slot.

        The session argument is optional: if omitted we pick a victim by
        policy, if supplied we evict exactly that session (which must be idle).
        Eviction writes a snapshot keyed by the session id, overwriting any
        prior copy, then closes the session so its slot becomes free. Unlike a
        capacity eviction this one is synchronous: the caller asked for a
        durable copy, and no create is waiting on the slot.
        Returns the evicted session id and whether it had memory to save.
        """
        victim = envelope.get("session")
        metrics.inc("evict.explicit")
        started = time.monotonic()
        if victim is not None:
            self.sessions.require(victim)
            if not self.sessions._is_evictable(victim):
                raise SessionError(
                    f"Cannot evict busy session {victim!r} (active request or open transaction)"
                )
        else:
            victim = self.sessions.eviction_victim(cost=self._eviction_cost())
            if victim is None:
                raise CapacityError(
                    "No idle session available to evict; all sessions are busy"
                )
        slot = self.sessions.pool.sessions[victim]
        has_memory = self.sessions.has_memory.get(victim, False)
        options = self._snapshot_options(envelope)
        key = snapshot_key(victim, options["backend"])
        if self.scheduler.ps.attn_tp_rank == 0:
            save_snapshot(
                self.sessions.pool,
                slot,
                key,
                overwrite=True,
                has_memory=has_memory,
                export_file=os.environ.get("MEMT_STATE_EXPORT_FILE", "0") == "1",
                **options,
            )
            reclaim_snapshots(
                self.sessions.pool,
                options["directory"],
                key,
                identity=options["identity"],
                backend=options["backend"],
                rank=options["rank"],
                keep=self._retention(),
            )
        # Export succeeded; now close the session to return its slot. The
        # memory snapshot above is already durable; the KV copy is a cache and
        # follows the same policy as a capacity eviction, so its disk write is
        # deferred unless MEMT_KV_SYNC asks for an inline copy. A restore waits
        # for the queued write, or reads the host-staged copy.
        last = self.sessions.last_accessed.get(victim)
        idle_ms = 0.0 if last is None else max(0.0, (time.monotonic() - last) * 1000.0)
        swap_out_session_kv(
            self.scheduler,
            victim,
            key=key,
            directory=options["directory"],
            identity=options["identity"],
            rank=options["rank"],
            retention=self._retention(),
            wait=kv_sync(),
            has_memory=has_memory,
            idle_ms=idle_ms,
        )
        if victim in self.runtime.kv_sessions:
            close_kv(self.scheduler, victim)
            self.runtime.kv_sessions.remove(victim)
        self.sessions.reset(victim, close=True)
        # Drop the LRU record too so a future re-create starts fresh.
        self.sessions.last_accessed.pop(victim, None)
        metrics.observe("evict.explicit_ms", (time.monotonic() - started) * 1000.0)
        return {
            "evicted": victim,
            "has_memory": has_memory,
            "remaining": len(self.sessions.pool.sessions),
        }


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
