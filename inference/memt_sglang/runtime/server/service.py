# 在 HTTP 服务侧管理会话、独占租约和请求生命周期，通过控制通道等待工作进程确认事务结果。

"""Tokenizer-owned leases and worker-confirmed transactions on one server."""

import asyncio
import os
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from memt_sglang.protocol import (
    DEFAULT_LEASE_SECONDS,
    HTTP_PROTOCOL,
    MAX_LEASE_SECONDS,
    SNAPSHOT_FORMAT,
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
    validate_boolean,
    validate_payload,
    validate_session_id,
)
from memt_sglang.runtime.config import (
    MAX_CONTROL_ARGUMENT_LENGTH,
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
    RuntimeConfig,
)
from memt_sglang.runtime.metrics import RuntimeMetrics
from memt_sglang.runtime.server.fairness import FairAdmission


@dataclass
class Session:
    rank: int
    incarnation: str = field(default_factory=lambda: uuid4().hex)
    token: str | None = None
    expires: float = 0
    busy: bool = False
    uncertain: bool = False
    retain_kv: bool = False
    memory_read: bool = True
    context_ids: list = field(default_factory=list)
    pending_input: list = field(default_factory=list)
    active_query: str | None = None
    active_internal: str | None = None
    last_query: str | None = None
    cancelled_query: str | None = None
    owner: str | None = None
    transaction_reserved: bool = False


class SessionService:
    def __init__(
        self,
        channel,
        identity,
        *,
        dp_size,
        clock=monotonic,
        native_stream_incremental=None,
        multi_user=None,
    ):
        config = RuntimeConfig.from_hf_config(identity)
        self.channel = channel
        self.dp_size = dp_size
        self.max_sessions = config.max_sessions_per_rank
        self.max_prefill_tokens = identity["max_prefill_tokens"]
        self.chunk_tokens = identity["chunk_tokens"]
        self.streaming_admission = identity.get("streaming_admission")
        self.sessions = {}
        self.clock = clock
        self.native_stream_incremental = native_stream_incremental or (lambda: False)
        self.epoch = uuid4().hex
        self.snapshot_identity = identity.get("snapshot_identity")
        self.memory_encoding = identity.get("memory_encoding")
        self.multi_user = multi_user
        self._snapshot_locks = {
            name: asyncio.Lock() for name in multi_user.users
        } if multi_user is not None else {}
        if multi_user is not None:
            multi_user.validate_deployment(config, dp_size=dp_size)
            self.fairness = FairAdmission(
                capacity=multi_user.admission_capacity,
                max_active_per_tenant=multi_user.max_active_per_user,
                max_per_tenant=multi_user.max_queue_per_user,
                max_pending=min(4096, len(multi_user.users) * multi_user.max_queue_per_user),
                timeout=multi_user.queue_timeout_seconds,
            )
        else:
            self.fairness = FairAdmission() if config.tenants else None
        self._tenant_sessions = dict(config.tenant_sessions)
        self._default_tenant = config.tenant_default_id
        self._admission_permits = {}
        self.http_metrics = RuntimeMetrics()
        self.http_cleanup_tasks = set()

    async def metrics(self):
        """Collect one runtime snapshot per data-parallel rank."""
        snapshots = [
            await self.channel().call(rank, "metrics") for rank in range(self.dp_size)
        ]
        if snapshots:
            snapshots[0]["counters"].update(self.http_metrics.counters())
        if self.fairness is not None and snapshots:
            state = self.fairness.snapshot()
            snapshots[0]["fair_admission"] = state
            snapshots[0]["gauges"].update(
                memt_fair_queued=state["queued"], memt_fair_active=state["active"]
            )
            snapshots[0]["counters"]["memt_fair_served_total"] = sum(
                state["served"].values()
            )
            snapshots[0]["counters"]["memt_fair_timeout_total"] = sum(
                state["timeouts"].values()
            )
        return snapshots

    def capabilities(self):
        return {
            "multi_user": self.multi_user is not None,
            "protocol": HTTP_PROTOCOL,
            "epoch": self.epoch,
            "memory_snapshot": SNAPSHOT_FORMAT,
            "chunk_tokens": self.chunk_tokens,
            "max_prefill_tokens": self.max_prefill_tokens,
            "snapshot_identity": self.snapshot_identity,
            "memory_encoding": self.memory_encoding,
            "streaming_admission": self.streaming_admission,
        }

    def _check_epoch(self, epoch):
        if epoch is not None and epoch != self.epoch:
            raise SessionError("Engine epoch changed; create a new session")

    async def _call(self, state, action, session, **payload):
        try:
            result = await self.channel().call(
                state.rank,
                action,
                session=session,
                incarnation=state.incarnation,
                **payload,
            )
            if state.owner is not None and isinstance(result, dict) and "status" in result:
                state.transaction_reserved = result["status"] == TransactionStatus.OPEN
            return result
        except BaseException as error:
            # A correlated negative reply is known. Transport loss/cancellation
            # leaves only this session uncertain until a new fence is acknowledged.
            if not isinstance(error, (ValueError, SessionError)):
                state.uncertain = True
            raise

    def _state(self, session):
        if session not in self.sessions:
            # Same class the worker uses, so a recovery path can tell "the
            # entry is gone" from "the entry is busy" without inspecting text.
            raise UnknownSessionError("Unknown session; create_session first")
        return self.sessions[session]

    def _owned(self, session, token, *, recovery=False):
        state = self._state(session)
        if not token or token != state.token:
            raise SessionError("A valid session lease is required")
        if state.busy:
            raise SessionError("Session has an active operation")
        if not recovery and (state.uncertain or self.clock() >= state.expires):
            raise SessionError(
                "Lease expired or result uncertain; recover before reuse"
            )
        return state

    async def _recover(self, state, session):
        try:
            result = await self._call(state, "fence", session)
        except UnknownSessionError:
            # Only this error proves the worker holds no such session, so the
            # lost reply belonged to a create that never took effect or to a
            # close that did. Either way there is nothing left to fence, and
            # keeping the tokenizer entry would reserve a session slot that no
            # worker holds.
            del self.sessions[session]
            raise
        except SessionError:
            # Any other session error describes a session that still exists
            # (an active operation, a lease conflict, a worker that rejected
            # the fence for its own reason). The control channel maps unknown
            # worker errors onto SessionError too, so dropping the entry here
            # would destroy a live session -- and its memory slot -- on a
            # transient condition. Keep it and let the caller retry.
            raise
        if result["status"] == TransactionStatus.OPEN:
            result = await self._call(
                state, "abort", session, transaction=result["transaction"]
            )
        state.uncertain = False
        if type(result.get("memory_read")) is bool:
            state.memory_read = result["memory_read"]
        return result

    def _authorize(self, session, principal):
        if self.multi_user is not None:
            self.multi_user.require_user(principal)
            state = self.sessions.get(session)
            if state is None or state.owner != principal.user_id:
                raise PermissionError("Session access denied")

    async def control(self, payload, *, principal=None):
        if not isinstance(payload, dict):
            raise ValueError("Expected a control object")
        if self.multi_user is not None:
            self.multi_user.require_user(principal)
            if any(k in payload for k in ("owner", "tenant", "tenant_id", "user_id")):
                raise ValueError("User identity is assigned by authentication")
        self._check_epoch(payload.get("epoch"))
        action = payload.get("action")
        session = payload.get("session")
        validate_session_id(session)
        if action != "create":
            self._authorize(session, principal)
        elif payload.get("source") is not None:
            validate_session_id(payload["source"])
            self._authorize(payload["source"], principal)
        match action:
            case "create":
                return await self._create(payload, session, principal=principal)
            case "inspect":
                return await self._inspect(session, self._state(session))
            case "cancel":
                return await self._cancel(payload, session, self._state(session))
            case (
                "acquire"
                | "renew"
                | "release"
                | "begin"
                | "publish"
                | "abort"
                | "status"
                | "reset"
                | "close"
                | "kv_reset"
                | "export"
                | "import"
                | "memory_read"
                | "recover"
            ):
                state = self._state(session)
            case _:
                raise ValueError("Unknown control action")
        ttl = payload.get("ttl", DEFAULT_LEASE_SECONDS)
        if type(ttl) not in (int, float) or not 1 <= ttl <= MAX_LEASE_SECONDS:
            raise ValueError(
                f"Lease ttl must be between 1 and {MAX_LEASE_SECONDS} seconds"
            )
        if action == "acquire":
            return await self._acquire(session, state, ttl)
        state = self._owned(
            session,
            payload.get("lease"),
            recovery=action in {"recover", "status", "release", "close"},
        )
        state.busy = True
        try:
            match action:
                case "renew":
                    return await self._renew(state, ttl)
                case "release":
                    return await self._release(session, state)
                case "recover":
                    return await self._recover_control(session, state, ttl)
                case "begin":
                    return await self._begin(payload, session, state)
                case "publish":
                    return await self._publish(payload, session, state)
                case "abort":
                    return await self._abort(payload, session, state)
                case "status":
                    return await self._status(session, state)
                case "reset":
                    return await self._reset(session, state)
                case "close":
                    return await self._close(session, state)
                case "kv_reset":
                    return await self._kv_reset(session, state)
                case "export":
                    return await self._export(payload, session, state)
                case "import":
                    return await self._import(payload, session, state)
                case "memory_read":
                    return await self._memory_read(payload, session, state)
        finally:
            state.busy = False

    async def _create(self, payload, session, *, principal=None):
        if session in self.sessions:
            raise SessionError("Session already exists")
        if self.multi_user is not None and sum(
            state.owner == principal.user_id for state in self.sessions.values()
        ) >= principal.max_sessions:
            raise CapacityError("User session reservation exhausted")
        source = payload.get("source")
        if source is not None:
            validate_session_id(source)
        source_state = (
            self._owned(source, payload.get("source_lease")) if source else None
        )
        counts = [
            sum(session_state.rank == rank for session_state in self.sessions.values())
            for rank in range(self.dp_size)
        ]
        candidates = [
            rank for rank, count in enumerate(counts) if count < self.max_sessions
        ]
        if source_state:
            candidates = (
                [source_state.rank]
                if counts[source_state.rank] < self.max_sessions
                else []
            )
        if not candidates:
            raise CapacityError("Session capacity exhausted")
        retain_kv = payload.get("retain_kv", False)
        validate_boolean(retain_kv, "retain_kv")
        from memt_sglang.runtime.features import enabled

        if enabled("NATIVE_HICACHE") and retain_kv:
            raise ValueError(
                "Native HiCache cannot yet be combined with streaming KV sessions"
            )
        memory_read = payload.get("memory_read", True)
        validate_boolean(memory_read, "memory_read")
        state = Session(
            min(candidates, key=lambda rank: (counts[rank], rank)),
            busy=True,
            retain_kv=retain_kv,
            memory_read=memory_read,
            owner=principal.user_id if self.multi_user is not None else None,
        )
        self.sessions[session] = state
        if source_state:
            source_state.busy = True
        try:
            result = await self._call(
                state,
                "create",
                session,
                source=source,
                source_incarnation=source_state.incarnation if source_state else None,
                retain_kv=retain_kv,
                memory_read=memory_read,
            )
            return {"session": session, "epoch": self.epoch, **result}
        except (SessionError, ValueError):
            del self.sessions[session]
            raise
        finally:
            state.busy = False
            if source_state:
                source_state.busy = False

    async def _inspect(self, session, state):
        return {
            "session": session,
            "epoch": self.epoch,
            "busy": state.busy,
            "uncertain": state.uncertain,
            "memory_read": state.memory_read,
            "retain_kv": state.retain_kv,
            "lease_held": state.token is not None,
        }

    async def _cancel(self, payload, session, state):
        if not payload.get("lease") or payload["lease"] != state.token:
            raise SessionError("A valid session lease is required")
        rid = payload.get("request_id")
        if not isinstance(rid, str):
            raise ValueError("cancel requires request_id")
        if state.busy:
            if rid != state.active_query or state.active_internal is None:
                raise SessionError("Cancel ID does not match the active query")
            state.cancelled_query = rid
            await self._call(state, "fence", session, request_id=state.active_internal)
            deadline = monotonic() + RETIRE_TIMEOUT_SECONDS
            while state.busy:
                if monotonic() >= deadline:
                    state.uncertain = True
                    raise TimeoutError("Cancelled request has not retired")
                await asyncio.sleep(RETIRE_POLL_SECONDS)
        elif rid not in {state.last_query, state.cancelled_query}:
            raise SessionError("Cancel ID does not match the latest query")
        # Also handle stop arriving just after natural completion. The
        # caller keeps authoritative pre-turn context and replays it next.
        if state.uncertain:
            raise SessionError("Recover the uncertain cancellation before reuse")
        state.busy = True
        try:
            if state.retain_kv:
                await self._call(state, "kv_reset", session)
                state.context_ids.clear()
            state.cancelled_query = rid
            return {"status": "cancelled", "request_id": rid}
        finally:
            state.busy = False

    async def _acquire(self, session, state, ttl):
        if state.busy or (state.token and self.clock() < state.expires):
            raise SessionError("Session lease is held by another operation")
        state.busy = True
        try:
            # Expiration is reclaimed lazily, always after a worker fence.
            if state.token or state.uncertain:
                await self._recover(state, session)
            state.token = uuid4().hex
            state.expires = self.clock() + ttl
            return {"lease": state.token, "ttl": ttl}
        finally:
            state.busy = False

    async def _renew(self, state, ttl):
        state.expires = self.clock() + ttl
        return {"ttl": ttl}

    async def _release(self, session, state):
        result = await self._recover(state, session)
        state.token = None
        return result

    async def _recover_control(self, session, state, ttl):
        result = await self._recover(state, session)
        state.expires = self.clock() + ttl
        return result

    @staticmethod
    def _string_arguments(**arguments):
        if any(
            not isinstance(value, str)
            or not value
            or len(value) > MAX_CONTROL_ARGUMENT_LENGTH
            for value in arguments.values()
        ):
            raise ValueError("Control arguments must be nonempty bounded strings")
        return arguments

    @staticmethod
    def _clear_context(state):
        # Even a lost acknowledgement may follow native KV invalidation.
        state.context_ids.clear()
        state.last_query = None
        state.cancelled_query = None

    async def _reset_native_context(self, state, operation):
        """Clear acknowledged context only after the worker confirms the reset.

        A correlated SessionError/ValueError means the worker rejected the
        action before touching native KV, so the acknowledged prefix stays
        valid. A transport failure may follow a real KV reset, so it is treated
        as uncertain and the next turn must replay from an empty context.
        """
        try:
            result = await operation()
        except (ValueError, SessionError):
            raise
        except BaseException:
            self._clear_context(state)
            raise
        self._clear_context(state)
        return result

    async def _begin(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        newly_reserved = self.multi_user is not None and not state.transaction_reserved
        if newly_reserved:
            if sum(s.transaction_reserved and s.owner == state.owner for s in self.sessions.values()) >= self.multi_user.max_open_transactions_per_user:
                raise CapacityError("User open transaction limit exhausted")
            # Hold before yielding to worker RPC; an unknown outcome stays charged.
            state.transaction_reserved = True
        try:
            return await self._call(state, "begin", session, **arguments)
        except (SessionError, ValueError):
            if newly_reserved:
                state.transaction_reserved = False
            raise

    async def _publish(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if "memory_read" in payload:
            arguments["memory_read"] = validate_boolean(
                payload["memory_read"], "memory_read"
            )
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "publish", session, **arguments),
        )
        if "memory_read" in arguments:
            state.memory_read = arguments["memory_read"]
        return result

    async def _abort(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        return await self._call(state, "abort", session, **arguments)

    async def _status(self, session, state):
        return await self._call(state, "status", session)

    async def _reset(self, session, state):
        return await self._reset_native_context(
            state, lambda: self._call(state, "reset", session)
        )

    async def _close(self, session, state):
        result = await self._call(state, "close", session)
        del self.sessions[session]
        return result

    async def _kv_reset(self, session, state):
        return await self._reset_native_context(
            state, lambda: self._call(state, "kv_reset", session)
        )

    async def _export(self, payload, session, state):
        if state.owner is not None:
            async with self._snapshot_locks[state.owner]:
                return await self._export_confirmed(payload, session, state)
        return await self._export_confirmed(payload, session, state)

    async def _export_confirmed(self, payload, session, state):
        arguments = {
            "file": uuid4().hex + ".safetensors"
            if payload.get("file") is None
            else payload["file"],
            "encoding": payload.get("encoding"),
        }
        if payload.get("transaction") is not None:
            arguments["transaction"] = payload["transaction"]
        arguments = self._string_arguments(**arguments)
        logical_file = arguments["file"]
        if state.owner is not None:
            self.multi_user.check_snapshot_capacity(
                state.owner, logical_file, os.environ.get("MEMT_STATE_DIRECTORY")
            )
            arguments["file"] = self.multi_user.snapshot_name(state.owner, logical_file)
        overwrite = validate_boolean(payload.get("overwrite", False), "overwrite")
        result = await self._call(
            state,
            "export",
            session,
            **arguments,
            overwrite=overwrite,
        )
        if state.owner is not None:
            result = {**result, "file": logical_file}
            if "snapshot_id" in result:
                result["snapshot_id"] = logical_file
        return result

    async def _import(self, payload, session, state):
        arguments = self._string_arguments(
            **{key: payload.get(key) for key in ("transaction", "file", "encoding")}
        )
        logical_file = arguments["file"]
        if state.owner is not None:
            arguments["file"] = self.multi_user.snapshot_name(state.owner, logical_file)
        result = await self._call(state, "import", session, **arguments)
        if state.owner is not None:
            result = {**result, "file": logical_file}
            if "snapshot_id" in result:
                result["snapshot_id"] = logical_file
        return result

    async def _memory_read(self, payload, session, state):
        enabled = validate_boolean(payload.get("enabled"), "enabled")
        result = await self._reset_native_context(
            state,
            lambda: self._call(state, "memory_read", session, enabled=enabled),
        )
        state.memory_read = enabled
        return result

    async def prepare(self, payload, *, principal=None):
        self._check_epoch(payload.get("memt_epoch"))
        request = validate_payload(payload)
        self._authorize(request.session, principal)
        if self.multi_user is not None and any(k in payload for k in ("owner", "tenant", "tenant_id", "user_id")):
            raise ValueError("User identity is assigned by authentication")
        from memt_sglang.runtime.features import enabled

        if enabled("NATIVE_HICACHE") and any(
            payload.get(name) is not None
            for name in (
                "positional_embed_overrides",
                "token_type_ids",
                "lora_path",
                "lora_id",
            )
        ):
            raise ValueError(
                "Native HiCache requires fixed native positions and model weights"
            )
        if enabled("NATIVE_HICACHE") and payload.get("extra_key") is not None:
            raise ValueError(
                "MemT prefix namespaces are assigned by the server; "
                "extra_key is not supported"
            )
        state = self._owned(request.session, payload.get("memt_lease"))
        if payload.get("session_params") and not state.retain_kv:
            raise SessionError("Session was not created with retain_kv")
        ids = payload["input_ids"]
        if request.operation == "query" and state.retain_kv:
            prefix = state.context_ids
            if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
                raise SessionError(
                    "KV continuation requires the exact acknowledged token prefix"
                )
        prefill_tokens = len(ids) - (
            len(state.context_ids)
            if request.operation == "query" and state.retain_kv
            else 0
        )
        limit = self.max_prefill_tokens
        if self.streaming_admission:
            limit = min(limit, self.streaming_admission["max_input_tokens_per_request"])
        if prefill_tokens > limit:
            raise ValueError(
                f"MemT prefill has {prefill_tokens} tokens, exceeding its admitted "
                f"{limit}-token input/workspace limit; raise --matrix-hbm-bytes and "
                "--matrix-max-tokens (and native --max-prefill-tokens if needed), "
                "or lower --prefill-max-requests"
            )
        permit = None
        if self.fairness is not None:
            permit = await self.fairness.acquire(
                state.owner if self.multi_user is not None
                else self._tenant_sessions.get(request.session, self._default_tenant)
            )
            try:
                state = self._owned(request.session, payload.get("memt_lease"))
            except BaseException:
                self.fairness.release(permit)
                raise
        state.busy = True
        # Never let reused public RIDs authorize an old, still-retiring request.
        internal = MemoryRequest(
            request.session, request.operation, uuid4().hex, length=request.length
        )
        if permit is not None:
            self._admission_permits[internal.rid] = permit
        if request.operation == "query":
            state.active_query = request.rid
            state.active_internal = internal.rid
            state.cancelled_query = None
        cache_key = None
        try:
            prepared = await self._call(
                state,
                "prepare",
                request.session,
                request_id=internal.rid,
                transaction=payload.get("memt_transaction"),
                receipt=request.nonce,
            )
            from memt_sglang.runtime.features import enabled

            if enabled("NATIVE_HICACHE"):
                from memt_sglang.runtime.session.prefix_cache import cache_namespace

                try:
                    cache_key = cache_namespace(
                        self.epoch,
                        state.rank,
                        prepared.get("prefix_cache_identity"),
                        owner=state.owner,
                        write_nonce=internal.nonce
                        if request.operation == "commit"
                        else None,
                    )
                except (ValueError, AttributeError):
                    await self._call(
                        state, "fence", request.session, request_id=internal.rid
                    )
                    raise SessionError(
                        "Worker did not confirm a valid prefix-cache identity"
                    )
        except BaseException:
            state.busy = False
            state.active_query = state.active_internal = None
            if permit is not None:
                self.fairness.release(self._admission_permits.pop(internal.rid))
            raise
        forwarded = dict(payload)
        forwarded.pop("memt_lease", None)
        forwarded.pop("memt_transaction", None)
        forwarded.pop("memt_epoch", None)
        forwarded.update(rid=internal.rid, routed_dp_rank=state.rank)
        if cache_key is not None:
            forwarded["extra_key"] = cache_key
        if request.operation == "query" and state.retain_kv:
            state.pending_input = list(ids)
            forwarded["input_ids"] = ids[len(state.context_ids) :]
            forwarded["session_params"] = {"id": request.session}
        return request, internal, state, forwarded

    async def finish(self, request, internal, state, *, success, result=None):
        try:
            status = await self._call(
                state, "fence", request.session, request_id=internal.rid
            )
            if (
                success
                and request.operation == "commit"
                and status.get("receipts", {}).get(request.nonce)
                != ReceiptStatus.APPLIED
            ):
                raise SessionError("Commit did not finish; abort this transaction")
            if request.operation == "query" and state.retain_kv:
                # A memory fence retires authorization; native abort cleanup may
                # need another scheduler iteration before releasing KV/Mamba.
                deadline = self.clock() + RETIRE_TIMEOUT_SECONDS
                while True:
                    observation = await self._call(state, "status", request.session)
                    if not observation["kv"]["inflight"]:
                        break
                    if self.clock() >= deadline:
                        state.uncertain = True
                        raise TimeoutError("Native KV retirement timed out")
                    await asyncio.sleep(RETIRE_POLL_SECONDS)
                if success and state.cancelled_query != request.rid:
                    output = (
                        result.get("output_ids") if isinstance(result, dict) else None
                    )
                    if not isinstance(output, list) or any(
                        type(output_token) is not int for output_token in output
                    ):
                        state.uncertain = True
                        raise SessionError("Missing authoritative output token IDs")
                    state.context_ids = state.pending_input + output
                    result["memt_kv"] = observation["kv"]
                else:
                    # Native abort drops KV and retains old token arrays. Reset
                    # that internal cache context explicitly before full replay.
                    await self._call(state, "kv_reset", request.session)
                    state.context_ids.clear()
                state.pending_input.clear()
            if request.operation == "query":
                state.last_query = request.rid
                if state.cancelled_query == request.rid:
                    raise SessionError("Query cancelled by its lease owner")
            return status
        finally:
            state.active_query = state.active_internal = None
            state.busy = False
            permit = self._admission_permits.pop(internal.rid, None)
            if permit is not None:
                self.fairness.release(permit)
