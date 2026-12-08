# 借用 SGLang 的控制通道传送会话命令。前端关联请求与回执，工作进程执行事务、KV 和快照操作。

"""Correlated control messages on SGLang's existing typed control channel.

GetInternalStateReq.rid carries the versioned JSON envelope. Ordinary messages
retain native handling. There is no new pickle message, socket or global flush.
"""

import asyncio
import json
import os
from copy import deepcopy
from uuid import uuid4

from memt_sglang.protocol import (
    SNAPSHOT_FORMAT,
    CapacityError,
    GroupRecovering,
    MemoryRequest,
    SessionError,
    StaleSessionError,
    UnknownSessionError,
    validate_boolean,
)
from memt_sglang.runtime.config import control_timeout_seconds
from memt_sglang.runtime.rank.publish import publish_transaction
from memt_sglang.runtime.session.kv import close_kv, kv_status, open_kv, reset_kv
from memt_sglang.runtime.state.registry import state_locked
from memt_sglang.runtime.state.snapshot import export_state, import_state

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
                    "GroupRecovering": GroupRecovering,
                    "StaleSessionError": StaleSessionError,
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
        self.runtime.residency.drain()
        self.runtime.worker_sessions.states.reclaimer.poll()
        self.sessions = self.runtime.worker_sessions
        self._state_lock = self.sessions._state_lock

    @state_locked
    def state_signature(self, session):
        """Capture the addressed session's metadata before a control mutation."""
        sessions = self.sessions
        txn = sessions.transactions.get(session)
        handles = {
            sessions.sessions.get(session),
            None if txn is None else txn.candidate,
        }
        records = tuple(
            (handle, vars(sessions.states.records[handle]).copy())
            for handle in sorted(
                (h for h in handles if h is not None), key=lambda h: h.state_id
            )
            if handle in sessions.states.records
        )
        requests = tuple(
            (rid, vars(record).copy())
            for rid, record in sessions.requests.items()
            if record.request.session == session
        )
        return (
            records,
            requests,
            deepcopy(txn),
            deepcopy(sessions.latest.get(session)),
            sessions.sessions.get(session),
            sessions.incarnations.get(session),
            sessions.published_generations.get(session),
            sessions.memory_read.get(session),
            session in sessions.closing,
            session in self.runtime.kv_sessions,
        )

    @state_locked
    def dispatch(self, envelope):
        handlers = {
            "create": "_create",
            "begin": "_begin",
            "prepare": "_prepare",
            "fence": "_fence",
            "publish": "_publish",
            "abort": "_abort",
            "status": "_status",
            "metrics": "_metrics",
            "memory_read": "_memory_read",
            "kv_reset": "_kv_reset",
            "reset": "_reset",
            "close": "_close",
            "export": "_export",
            "import": "_import",
        }
        action = envelope["action"]
        if action not in handlers:
            raise ValueError("Unknown MemT control action")
        if action not in ("create", "metrics") and not (
            action == "close" and envelope["session"] not in self.sessions.sessions
        ):
            self.sessions.validate_incarnation(
                envelope["session"], envelope.get("incarnation")
            )
        if (
            action == "prepare"
            and MemoryRequest.from_rid(envelope["request_id"]).session
            != envelope["session"]
        ):
            raise SessionError("Prepared request refers to a different session")
        result = getattr(self, handlers[action])(envelope)
        if result is not None:
            return result
        if action == "close":
            return {"status": "closed"}
        session = envelope["session"]
        return {
            **self.sessions.status(session),
            "memory_read": self.sessions.memory_read[session],
        }

    def _metrics(self, envelope):
        snapshot = self.runtime.metrics_snapshot()
        pool = getattr(self.scheduler, "req_to_token_pool", None)
        if pool is not None:
            snapshot["gauges"].update(
                memt_native_request_slots_free=pool.available_size(),
                memt_native_request_slots_total=pool.size,
            )
            allocator = getattr(pool, "mamba_allocator", None)
            if allocator is not None:
                snapshot["gauges"].update(
                    memt_native_mamba_slots_free=allocator.available_size(),
                    memt_native_mamba_slots_total=allocator.size,
                )
        from memt_sglang.runtime.features import enabled

        if enabled("NATIVE_HICACHE"):
            cache = self.scheduler.tree_cache
            cache.check_hicache_events()
            mamba_cached = cache.mamba_evictable_size() + cache.mamba_protected_size()
            snapshot["gauges"].update(
                memt_native_mamba_slots_cached=mamba_cached,
                memt_native_prefix_cached_tokens=cache.full_evictable_size()
                + cache.full_protected_size(),
                memt_native_hicache_pending=len(cache.ongoing_write_through)
                + len(cache.ongoing_load_back),
            )
            host = cache.mamba_pool_host
            snapshot["counters"].update(
                memt_native_hicache_gdn_loads_total=host.loads,
                memt_native_hicache_gdn_backups_total=host.backups,
            )
            snapshot["gauges"].update(
                memt_native_hicache_gdn_host_payload_bytes=host.payload_bytes,
                memt_native_hicache_gdn_host_reservation_bytes=host.reservation_bytes,
                memt_native_hicache_gdn_host_budget_bytes=host.budget_bytes,
            )
            snapshot["native_prefix_cache"] = dict(
                kind=type(cache).__name__,
                gdn_host_payload_bytes=host.payload_bytes,
                gdn_host_reservation_bytes=host.reservation_bytes,
                gdn_host_budget_bytes=host.budget_bytes,
                gdn_host_loads=host.loads,
                gdn_host_backups=host.backups,
                gdn_host_slots_free=host.available_size(),
                gdn_host_slots_total=host.size,
            )
        return snapshot

    def _create(self, envelope):
        session = envelope["session"]
        if envelope.get("source") is not None:
            self.sessions.validate_incarnation(
                envelope["source"], envelope.get("source_incarnation")
            )
        self.sessions.create(
            session,
            envelope.get("source"),
            memory_read=envelope.get("memory_read", True),
            incarnation=envelope.get("incarnation"),
        )
        if envelope.get("retain_kv"):
            try:
                open_kv(self.scheduler, session)
            except BaseException:
                self.sessions.reset(session, close=True)
                raise
            self.runtime.kv_sessions.add(session)

    def _begin(self, envelope):
        session = envelope["session"]
        self.sessions.begin(session, envelope["transaction"])

    def _prepare(self, envelope):
        self.sessions.prepare(
            envelope["request_id"],
            envelope.get("transaction"),
            receipt=envelope.get("receipt"),
        )

        from memt_sglang.runtime.features import enabled

        if enabled("NATIVE_HICACHE"):
            from memt_sglang.runtime.session.prefix_cache import cache_identity

            return {
                **self.sessions.status(envelope["session"]),
                "memory_read": self.sessions.memory_read[envelope["session"]],
                "prefix_cache_identity": cache_identity(
                    self.sessions, envelope["request_id"]
                ),
            }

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
        publish_transaction(self.runtime, self.scheduler, envelope)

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
        # Commit the logical reset first: a failure before this point leaves
        # native KV untouched, keeping the tokenizer's acknowledged prefix valid.
        self.sessions.reset(session)
        if session in self.runtime.kv_sessions:
            reset_kv(self.scheduler, session)

    def _close(self, envelope):
        session = envelope["session"]
        if session in self.runtime.kv_sessions:
            close_kv(self.scheduler, session)
            self.runtime.kv_sessions.remove(session)
        self.sessions.reset(session, close=True)

    def _snapshot_handle(self, envelope, *, require_transaction):
        session = envelope["session"]
        self.sessions.require(session)
        transaction = envelope.get("transaction")
        if transaction is not None:
            handle = self.sessions.transaction(session, transaction).candidate
        elif require_transaction or session in self.sessions.transactions:
            raise SessionError("Import or pending writes require a transaction")
        else:
            handle = self.sessions.sessions[session]
        if self.sessions.has_active_request(session):
            raise SessionError("Snapshot requires no active request")
        return handle

    @staticmethod
    def _snapshot_options(envelope):
        if envelope["encoding"] != os.environ["MEMT_MEMORY_ENCODING"]:
            raise ValueError("Snapshot codec does not match the server's HF identity")
        return {
            "directory": os.environ.get("MEMT_STATE_DIRECTORY"),
            "identity": os.environ["MEMT_HF_SNAPSHOT_IDENTITY"],
        }

    def _import(self, envelope):
        def prepare():
            return self._snapshot_handle(
                envelope, require_transaction=True
            ), self._snapshot_options(envelope)

        handle, options = self.runtime.ranks.run("prepare snapshot import", prepare)
        if self.runtime.ranks.size == 1:
            return import_state(
                self.sessions.states, handle, envelope["file"], **options
            )
        from memt_sglang.runtime.rank.recovery import import_replica_snapshot

        return import_replica_snapshot(self.runtime, handle, envelope["file"], options)

    def _export(self, envelope):
        handle = self._snapshot_handle(envelope, require_transaction=False)
        record = self.sessions.states.resolve(handle)
        has_memory = record.has_memory
        if self.scheduler.ps.attn_tp_rank == 0:
            return export_state(
                self.sessions.states,
                handle,
                envelope["file"],
                overwrite=validate_boolean(
                    envelope.get("overwrite", False), "overwrite"
                ),
                **self._snapshot_options(envelope),
            )
        return {
            "snapshot_id": envelope["file"],
            "file": envelope["file"],
            "format": SNAPSHOT_FORMAT,
            "has_memory": has_memory,
        }


def worker_control(scheduler, envelope):
    return WorkerControl(scheduler).dispatch(envelope)
