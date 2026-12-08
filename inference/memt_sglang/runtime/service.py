"""Tokenizer-owned leases and worker-confirmed transactions on one server."""

import asyncio
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from memt_sglang.protocol import (
    DEFAULT_LEASE_SECONDS,
    HTTP_PROTOCOL,
    MAX_LEASE_SECONDS,
    SNAPSHOT_FORMAT,
    MemoryRequest,
    PrefixDigest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
    validate_boolean,
    validate_payload,
    validate_session_id,
)
from memt_sglang.runtime import continuation
from memt_sglang.runtime.config import (
    MAX_CONTROL_ARGUMENT_LENGTH,
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
    RuntimeConfig,
    lazy_prepare,
    state_directory,
)


@dataclass
class Session:
    rank: int
    token: str | None = None
    expires: float = 0
    busy: bool = False
    uncertain: bool = False
    retain_kv: bool = False
    memory_read: bool = True
    context_ids: list = field(default_factory=list)
    # Rolling digest of ``context_ids``, so a delta request is validated in
    # O(new tokens) rather than by re-hashing the prefix.
    context_digest: PrefixDigest | None = None
    # Whether the native session already holds ``context_ids``. A restored or
    # just-created native session starts empty even when the prefix is known.
    kv_primed: bool = False
    # The last completed operation was fenced, so release needs no worker call.
    reconciled: bool = False
    # A successful query retired lazily: the next prepare/begin fences it. This
    # keeps the steady-state turn at one control round trip.
    pending_fence: str | None = None
    pending_input: list = field(default_factory=list)
    active_query: str | None = None
    active_internal: str | None = None
    last_query: str | None = None
    cancelled_query: str | None = None
    last_accessed: float = 0.0


class SessionService:
    def __init__(
        self,
        channel,
        identity,
        *,
        dp_size,
        clock=monotonic,
        native_stream_incremental=None,
    ):
        config = RuntimeConfig.from_hf_config(identity)
        self.channel = channel
        self.dp_size = dp_size
        self.max_sessions = config.max_sessions_per_rank
        self.max_prefill_tokens = identity["max_prefill_tokens"]
        self.chunk_tokens = identity["chunk_tokens"]
        self.sessions = {}
        self.clock = clock
        self.native_stream_incremental = native_stream_incremental or (lambda: False)
        self.epoch = uuid4().hex
        self.snapshot_identity = identity.get("snapshot_identity")
        self.memory_encoding = identity.get("memory_encoding")

    def capabilities(self):
        return {
            "protocol": HTTP_PROTOCOL,
            "epoch": self.epoch,
            "memory_snapshot": SNAPSHOT_FORMAT,
            "continuation": "digest-v1",
            "chunk_tokens": self.chunk_tokens,
            "max_prefill_tokens": self.max_prefill_tokens,
            "snapshot_identity": self.snapshot_identity,
            "memory_encoding": self.memory_encoding,
        }

    @staticmethod
    def _digest_of(state):
        if state.context_digest is None:
            state.context_digest = PrefixDigest(state.context_ids)
        return state.context_digest.hexdigest()

    def _set_context(self, state, tokens, *, primed):
        """Replace the acknowledged prefix and its running digest."""
        state.context_ids = list(tokens)
        state.context_digest = PrefixDigest(tokens) if tokens else None
        state.kv_primed = bool(primed) and state.retain_kv

    def _unprime(self, state):
        """Keep the token prefix but require the native session to re-adopt it."""
        state.kv_primed = False

    def _reset_context(self, state):
        """Forget the conversation entirely, e.g. after an explicit reset."""
        state.context_ids.clear()
        state.context_digest = None
        state.kv_primed = False
        state.pending_fence = None
        state.pending_input.clear()
        state.last_query = None
        state.cancelled_query = None

    def _persist_context(self, session):
        """Write a victim's acknowledged prefix before its mirror is dropped."""
        state = self.sessions.get(session)
        directory = state_directory()
        if state is None or not directory or not state.context_ids:
            return
        continuation.save(directory, session, state.context_ids)

    def _restore_context(self, session, state):
        """Re-adopt a persisted prefix after a create restored this id."""
        directory = state_directory()
        if not directory:
            return False
        tokens = continuation.load(directory, session)
        if not tokens:
            return False
        # The native session was reopened, so KV (if any) starts unprimed: the
        # next query must carry or reconstruct the full prefix.
        self._set_context(state, tokens, primed=False)
        return True

    async def rank_metrics(self, reset=False):
        """Counters and timings from every worker rank, plus an aggregate."""
        from memt_sglang.runtime.metrics import merge as merge_metrics

        reports = {}
        for rank in range(self.dp_size):
            try:
                reports[rank] = await self.channel().call(
                    rank, "metrics", reset=bool(reset)
                )
            except Exception as error:  # one rank must not hide the others
                reports[rank] = {"error": type(error).__name__}
        return {
            "ranks": {str(rank): report for rank, report in reports.items()},
            "aggregate": merge_metrics(reports.values()),
        }

    def _check_epoch(self, epoch):
        if epoch is not None and epoch != self.epoch:
            raise SessionError("Engine epoch changed; create a new session")

    async def _call(self, state, action, session, **payload):
        try:
            return await self.channel().call(
                state.rank, action, session=session, **payload
            )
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
            # worker holds. The mirror may already be gone: a capacity eviction
            # reported by another create removes it first.
            self.sessions.pop(session, None)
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
        state.reconciled = True
        state.pending_fence = None
        if type(result.get("memory_read")) is bool:
            state.memory_read = result["memory_read"]
        return result

    async def control(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a control object")
        self._check_epoch(payload.get("epoch"))
        action = payload.get("action")
        session = payload.get("session")
        if action == "metrics":
            # Rank health is not session scoped: expose the worker registries
            # without requiring a lease or a registered session.
            return await self.rank_metrics(reset=bool(payload.get("reset")))
        validate_session_id(session)
        match action:
            case "create":
                return await self._create(payload, session)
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
                | "release_kv"
                | "export"
                | "import"
                | "memory_read"
                | "recover"
            ):
                state = self._state(session)
                state.last_accessed = self.clock()
            case "evict":
                # Evict may target an unknown session (race with a concurrent
                # close); let the worker decide whether the session is idle and
                # still in its pool. No lease is required: the action is
                # administrative and the worker still refuses busy sessions.
                state = self.sessions.get(session) or Session(rank=0)
                state.last_accessed = self.clock()
                result = await self._call(state, "evict", session=session)
                # The worker closed the session; drop the mirror so a later
                # create of the same id restores it instead of colliding. The
                # acknowledged prefix is durable first, so the re-create can
                # continue without a full client replay.
                self._persist_context(session)
                self.sessions.pop(session, None)
                return result
            case "list_snapshots":
                # Probes the rank for on-disk snapshots without requiring the
                # caller session to be registered yet; use rank 0 (single-rank
                # deployments) or rank 1 if the create flow routed there.
                target_rank = payload.get("rank", 0)
                state = Session(rank=target_rank)
                state.last_accessed = self.clock()
                return await self.channel().call(target_rank, "list_snapshots", session=session)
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
                case "release_kv":
                    return await self._release_kv(session, state)
                case "export":
                    return await self._export(payload, session, state)
                case "import":
                    return await self._import(payload, session, state)
                case "memory_read":
                    return await self._memory_read(payload, session, state)
        finally:
            state.busy = False

    async def _create(self, payload, session):
        if session in self.sessions:
            raise SessionError("Session already exists")
        source = payload.get("source")
        if source is not None:
            validate_session_id(source)
        source_state = (
            self._owned(source, payload.get("source_lease")) if source else None
        )
        retain_kv = payload.get("retain_kv", False)
        validate_boolean(retain_kv, "retain_kv")
        memory_read = payload.get("memory_read", True)
        validate_boolean(memory_read, "memory_read")

        # Worker-side create auto-evicts idle sessions when the rank is full, so
        # the service does not pre-count capacity. A source copy stays on its
        # rank; otherwise the least-loaded rank takes the new session so a
        # hot rank does not accumulate pressure while another sits empty.
        if source_state is not None:
            rank = source_state.rank
        else:
            counts = [0] * self.dp_size
            for state_for_rank in self.sessions.values():
                counts[state_for_rank.rank] += 1
            rank = min(range(self.dp_size), key=lambda index: (counts[index], index))

        state = Session(
            rank,
            busy=True,
            retain_kv=retain_kv,
            memory_read=memory_read,
            last_accessed=self.clock(),
        )
        self.sessions[session] = state
        if source_state:
            source_state.busy = True
        # Sessions a client is still using must survive another create's
        # eviction pass: the worker sees no request for a lease that was handed
        # out but not yet exercised, so this table has to supply the names.
        protected = [
            name
            for name, other in self.sessions.items()
            if name != session
            and (other.busy or (other.token and self.clock() < other.expires))
        ]
        try:
            result = await self._call(
                state,
                "create",
                session,
                source=source,
                retain_kv=retain_kv,
                memory_read=memory_read,
                protect=protected,
            )
            # Eviction and snapshot restore both happen inside the worker; the
            # reply carries the evicted ids so this mirror can drop them, which
            # keeps a later create of the same id from being a duplicate.
            for victim in result.pop("evicted", ()):
                self._persist_context(victim)
                self.sessions.pop(victim, None)
            # The worker closes native KV when an eviction dropped it under the
            # retention cap or the cost policy. Mirror that here so a memory-only
            # session is not asked for a KV prefix it no longer has.
            state.retain_kv = result.get("retain_kv", retain_kv)
            if source_state is not None:
                # A copy carries memory, not native KV, so the new native
                # session starts empty; the prefix is still known and can be
                # reconstructed for the first query.
                self._set_context(state, source_state.context_ids, primed=False)
            elif result.get("restored") or result.get("restored_kv"):
                self._restore_context(session, state)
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
                # The cancelled turn is not acknowledged; the pre-turn prefix
                # stays authoritative and the native session must re-adopt it.
                self._unprime(state)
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
            else:
                # Another create may have evicted this session after create
                # returned; a lease is only meaningful over a session the worker
                # still holds, so confirm before handing one out.
                await self._call(state, "fence", session)
                state.reconciled = True
                state.pending_fence = None
            state.token = uuid4().hex
            state.expires = self.clock() + ttl
            return {"lease": state.token, "ttl": ttl}
        finally:
            state.busy = False

    async def _renew(self, state, ttl):
        state.expires = self.clock() + ttl
        return {"ttl": ttl}

    async def _release(self, session, state):
        if state.reconciled and not state.uncertain and state.pending_fence is None:
            # The completed turn was already fenced by ``finish``; there is no
            # outstanding work to reconcile, so releasing is local. This removes
            # a scheduler round trip from the end of every turn.
            state.token = None
            return {"status": "released"}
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

    async def _begin(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        previous = state.pending_fence
        if previous is not None:
            arguments["previous"] = previous
        result = await self._call(state, "begin", session, **arguments)
        if previous is not None:
            state.pending_fence = None
            state.reconciled = True
        return result

    async def _publish(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if "memory_read" in payload:
            arguments["memory_read"] = validate_boolean(
                payload["memory_read"], "memory_read"
            )
        # Publishing rotates the memory state and resets native KV, but the
        # conversation prefix is still valid; only the native session must
        # re-adopt it, so a delta turn reconstructs rather than starting over.
        self._unprime(state)
        result = await self._call(state, "publish", session, **arguments)
        if "memory_read" in arguments:
            state.memory_read = arguments["memory_read"]
        return result

    async def _abort(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        return await self._call(state, "abort", session, **arguments)

    async def _status(self, session, state):
        return await self._call(state, "status", session)

    async def _reset(self, session, state):
        self._reset_context(state)
        continuation.remove(state_directory(), session)
        return await self._call(state, "reset", session)

    async def _close(self, session, state):
        result = await self._call(state, "close", session)
        continuation.remove(state_directory(), session)
        del self.sessions[session]
        return result

    async def _kv_reset(self, session, state):
        # KV is invalidated but the acknowledged conversation is not.
        self._unprime(state)
        return await self._call(state, "kv_reset", session)

    async def _release_kv(self, session, state):
        """Drop native KV while keeping the session and its memory."""
        result = await self._call(state, "release_kv", session)
        state.retain_kv = False
        self._unprime(state)
        return result

    async def _export(self, payload, session, state):
        arguments = {
            "file": uuid4().hex + ".safetensors"
            if payload.get("file") is None
            else payload["file"],
            "encoding": payload.get("encoding"),
        }
        if payload.get("transaction") is not None:
            arguments["transaction"] = payload["transaction"]
        arguments = self._string_arguments(**arguments)
        overwrite = validate_boolean(payload.get("overwrite", False), "overwrite")
        return await self._call(
            state,
            "export",
            session,
            **arguments,
            overwrite=overwrite,
        )

    async def _import(self, payload, session, state):
        arguments = self._string_arguments(
            **{key: payload.get(key) for key in ("transaction", "file", "encoding")}
        )
        return await self._call(state, "import", session, **arguments)

    async def _memory_read(self, payload, session, state):
        enabled = validate_boolean(payload.get("enabled"), "enabled")
        # The worker resets native KV when switching the reading policy, so the
        # prefix is retained but the native session is no longer primed.
        self._unprime(state)
        result = await self._call(state, "memory_read", session, enabled=enabled)
        state.memory_read = enabled
        return result

    def _check_append(self, state, append):
        """Validate a delta proof against the service's acknowledged prefix."""
        expected = self._digest_of(state)
        if (
            append["context_len"] != len(state.context_ids)
            or append["prefix_hash"] != expected
        ):
            raise SessionError(
                "Continuation prefix mismatch; resend the full acknowledged history"
            )

    async def prepare(self, payload):
        self._check_epoch(payload.get("memt_epoch"))
        request = validate_payload(payload, max_prefill_tokens=self.max_prefill_tokens)
        state = self._owned(request.session, payload.get("memt_lease"))
        if payload.get("session_params") and not state.retain_kv:
            raise SessionError("Session was not created with retain_kv")
        ids = payload["input_ids"]
        state.pending_input.clear()
        state.reconciled = False
        forwarded_ids = None
        if request.operation == "query" and payload.get("memt_append") is not None:
            if not state.retain_kv:
                raise SessionError(
                    "Delta continuation requires a retained-KV session"
                )
            self._check_append(state, payload["memt_append"])
            full = state.context_ids + ids
            if len(full) > self.max_prefill_tokens:
                raise ValueError(
                    "Continuation exceeds max_prefill_tokens when reconstructing "
                    "the acknowledged prefix"
                )
            state.pending_input = full
            # A primed native session holds the prefix, so only the tail is
            # native work. A restored/reopened one must receive the whole
            # prefix or its positions and restored KV would not line up.
            forwarded_ids = ids if (state.retain_kv and state.kv_primed) else full
        elif request.operation == "query" and state.retain_kv:
            # Legacy full-history form: the client resends the acknowledged
            # prefix and the service slices off only the new tail.
            prefix = state.context_ids
            if ids[: len(prefix)] != prefix:
                raise SessionError(
                    "Continuation prefix mismatch; resend the full acknowledged history"
                )
            if len(ids) <= len(prefix):
                raise SessionError(
                    "KV continuation requires the exact acknowledged token prefix"
                )
            state.pending_input = list(ids)
            # After a restore the native session was reopened, so it must adopt
            # the whole prefix even though the service already knows it. Slicing
            # here would leave restored KV rows without matching token arrays.
            forwarded_ids = ids[len(prefix) :] if state.kv_primed else list(ids)
        state.busy = True
        # Never let reused public RIDs authorize an old, still-retiring request.
        internal = MemoryRequest(
            request.session, request.operation, uuid4().hex, length=request.length
        )
        if request.operation == "query":
            state.active_query = request.rid
            state.active_internal = internal.rid
            state.cancelled_query = None
        try:
            if request.operation == "query" and lazy_prepare():
                # Registered lazily by the scheduler from the rid on its first
                # forward; the rid already names the session and operation.
                state.pending_fence = None
            else:
                previous = state.pending_fence
                arguments = dict(
                    request_id=internal.rid,
                    transaction=payload.get("memt_transaction"),
                    receipt=request.nonce,
                )
                if previous is not None:
                    arguments["previous"] = previous
                await self._call(state, "prepare", request.session, **arguments)
                if previous is not None:
                    state.pending_fence = None
                    state.reconciled = True
        except BaseException:
            state.busy = False
            state.active_query = state.active_internal = None
            state.pending_input.clear()
            raise
        forwarded = dict(payload)
        forwarded.pop("memt_lease", None)
        forwarded.pop("memt_transaction", None)
        forwarded.pop("memt_epoch", None)
        forwarded.pop("memt_append", None)
        forwarded.update(rid=internal.rid, routed_dp_rank=state.rank)
        if forwarded_ids is not None:
            forwarded["input_ids"] = forwarded_ids
        if request.operation == "query" and state.retain_kv:
            forwarded["session_params"] = {"id": request.session}
        return request, internal, state, forwarded

    async def finish(self, request, internal, state, *, success, result=None):
        try:
            acknowledged = (
                request.operation == "query"
                and success
                and state.cancelled_query != request.rid
            )
            # A successful query is retired off the reply path: the worker infers
            # completion from the native request lifecycle (a KV session) or gets
            # the explicit mark below (memory-only), so steady turns have no
            # prepare and no fence control round trip. With MEMT_LAZY_PREPARE=0
            # the explicit fence restores the pre-lazy behaviour.
            deferred = acknowledged and lazy_prepare()
            if deferred:
                status = {"deferred": True}
                state.pending_fence = None
                state.reconciled = False
                observation = None
                if not state.retain_kv:
                    # Memory-only sessions have no native request the worker can
                    # observe, so they still need the explicit completion mark.
                    try:
                        self.channel().notify(
                            state.rank,
                            "complete",
                            session=request.session,
                            request_id=internal.rid,
                        )
                    except Exception:
                        # Bookkeeping only; the record is removed by the next
                        # prepare or release even if the notification is lost.
                        pass
            else:
                status = await self._call(
                    state, "fence", request.session, request_id=internal.rid
                )
                state.reconciled = True
                state.pending_fence = None
                if (
                    success
                    and request.operation == "commit"
                    and status.get("receipts", {}).get(request.nonce)
                    != ReceiptStatus.APPLIED
                ):
                    raise SessionError("Commit did not finish; abort this transaction")
                observation = status.get("kv") if isinstance(status, dict) else None
                if request.operation == "query" and state.retain_kv:
                    # A failed or cancelled query may leave native cleanup in
                    # flight; wait for KV/Mamba release before the next turn.
                    deadline = self.clock() + RETIRE_TIMEOUT_SECONDS
                    while observation is None or observation["inflight"]:
                        observation = await self._call(state, "status", request.session)
                        observation = observation["kv"]
                        if not observation["inflight"]:
                            break
                        if self.clock() >= deadline:
                            state.uncertain = True
                            raise TimeoutError("Native KV retirement timed out")
                        await asyncio.sleep(RETIRE_POLL_SECONDS)
            if request.operation == "query":
                acknowledged = success and state.cancelled_query != request.rid
                if acknowledged and state.pending_input:
                    output = (
                        result.get("output_ids") if isinstance(result, dict) else None
                    )
                    if not isinstance(output, list) or any(
                        type(output_token) is not int for output_token in output
                    ):
                        state.uncertain = True
                        raise SessionError("Missing authoritative output token IDs")
                    self._set_context(
                        state,
                        state.pending_input + output,
                        primed=state.retain_kv,
                    )
                    if observation is not None:
                        result["memt_kv"] = observation
                elif state.retain_kv:
                    # Native abort drops KV and retains old token arrays. Reset
                    # that internal cache context before the next full replay,
                    # and keep the pre-turn prefix authoritative.
                    await self._call(state, "kv_reset", request.session)
                    self._unprime(state)
                # A failed delta leaves the previous prefix in place; no
                # acknowledgement means the client retries it.
                state.pending_input.clear()
                state.last_query = request.rid
                if state.cancelled_query == request.rid:
                    raise SessionError("Query cancelled by its lease owner")
            return status
        finally:
            state.active_query = state.active_internal = None
            state.busy = False
