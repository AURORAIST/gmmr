"""Worker control operations run between forwards, after the forward stream fence.

Tokenizer admission validates external input. Forward consumes prepared records;
unknown/retired request IDs are inert, including requests still being aborted by
the native scheduler. Published state is never a writer's destination: a commit
writes its final state back into its transaction's private candidate slot.
"""

import time
from dataclasses import dataclass, field
from math import prod

from memt_sglang.protocol import (
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
)
from memt_sglang.runtime.config import MAX_TRANSACTION_RECEIPTS


@dataclass
class Transaction:
    id: str
    slot: int
    receipts: dict = field(default_factory=dict)
    has_memory: bool = False


@dataclass
class PreparedRequest:
    request: MemoryRequest
    slot: int  # Query: the published slot. Commit: the transaction slot.
    complete: bool = False
    started: bool = False
    receipt: str | None = None


class WorkerSessions:
    def __init__(self, pool):
        self.pool = pool
        self.transactions = {}
        self.requests = {}
        self.latest = {}
        self.memory_read = {}
        self.has_memory = {}
        self.last_accessed = {}
        # ``probe(session)`` returns True when the native request retired, False
        # while it is in flight, and None when this worker cannot tell (no native
        # session). Bound by the scheduler-side hooks.
        self.native_idle = None

    def attach_native_idle(self, probe):
        self.native_idle = probe

    def create(self, session, source=None, *, memory_read=True):
        if session in self.pool.sessions:
            raise SessionError("Session already exists")
        self.pool.ensure(session, source=source)
        self.memory_read[session] = memory_read
        self.has_memory[session] = (
            self.has_memory[source] if source is not None else False
        )
        self.last_accessed[session] = time.monotonic()

    def require(self, session):
        if session not in self.pool.sessions:
            # Distinct class: the service drops its tokenizer entry only for
            # this error, so it must not be reported for a session that exists.
            raise UnknownSessionError("Unknown session; create_session first")

    def _blocking(self, record):
        """Whether a prepared record still owns its session."""
        if record.complete:
            return False
        if record.request.operation != "query":
            # Commits own the transaction slot until their advance runs.
            return True
        if not record.started:
            # Registered at admission but not yet scheduled; the native session
            # may still be idle, so only an explicit mark can retire this one.
            return True
        probe = self.native_idle
        if probe is None:
            return True
        try:
            idle = probe(record.request.session)
        except Exception:
            idle = None
        if idle is None:
            # No native session (memory-only) or the probe failed: this worker
            # cannot infer retirement, so keep the record owning the session.
            return True
        return not idle

    def has_active_request(self, session):
        # A finished query no longer owns the session, so it must not block
        # eviction of an otherwise idle session. A KV query is retired from its
        # native request's lifecycle (started, then idle); memory-only queries
        # still need the explicit ``complete`` mark.
        return any(
            record.request.session == session and self._blocking(record)
            for record in self.requests.values()
        )

    def _is_evictable(self, session):
        """True iff a session is idle (no active request, no open transaction)."""
        return (
            session not in self.transactions
            and not self.has_active_request(session)
        )

    def eviction_victim(self, *, exclude=None, cost=None):
        """Return the idle session to evict, or ``None`` if none is idle.

        ``cost`` maps a session to what losing it would cost to restore; the
        victim is the cheapest, oldest first. Recency is always the tie-break,
        so ``cost=None`` is pure LRU and any cost function only reorders the
        sessions it actually distinguishes. ``exclude`` names sessions that
        must not be picked even if they are idle.
        """
        blocked = set(exclude or ())
        candidates = [
            (
                cost(session) if cost is not None else 0.0,
                self.last_accessed.get(session, 0.0),
                session,
            )
            for session in self.pool.sessions
            if session not in blocked and self._is_evictable(session)
        ]
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][2]

    def eviction_cost(self, session):
        """Bytes a restore of ``session`` would have to write back.

        A session that never published has nothing to lose, so it costs nothing
        to drop; every published session on a rank costs one full slot, since
        all sessions share the model's layer geometry.
        """
        if not self.has_memory.get(session, False):
            return 0.0
        return float(
            sum(
                prod(tensor.shape[1:]) * tensor.element_size()
                for tensor in self.pool.storage.values()
            )
        )

    def access(self, session):
        """Mark ``session`` as touched right now; used by control handlers."""
        # A late notification can name an id already evicted; do not let that
        # re-create an LRU entry for a session this worker no longer holds.
        if session in self.pool.sessions:
            self.last_accessed[session] = time.monotonic()

    def set_memory_read(self, session, enabled):
        self.require(session)
        if session in self.transactions or self.has_active_request(session):
            raise SessionError("Reading policy requires an idle session")
        self.memory_read[session] = enabled

    def _copy(self, source, destination):
        for storage in self.pool.storage.values():
            storage[destination].copy_(storage[source])

    def begin(self, session, transaction):
        self.require(session)
        if session in self.transactions:
            if self.transactions[session].id == transaction:
                return
            raise SessionError("Session already has a transaction")
        if len(self.transactions) >= self.pool.max_commits:
            raise CapacityError("Transaction capacity exhausted")
        slot = self.pool.take_slot()
        self._copy(self.pool.sessions[session], slot)
        self.transactions[session] = Transaction(
            transaction, slot, has_memory=self.has_memory[session]
        )

    def transaction(self, session, transaction):
        self.require(session)
        value = self.transactions.get(session)
        if value is None or value.id != transaction:
            raise SessionError("Unknown transaction")
        return value

    def prepare(self, rid, transaction=None, *, receipt=None):
        request = MemoryRequest.from_rid(rid)
        receipt = receipt or request.nonce
        self.require(request.session)
        if self.has_active_request(request.session):
            raise SessionError("Session has an active request")
        slot = self.pool.sessions[request.session]
        if request.operation == "commit":
            transaction_state = self.transaction(request.session, transaction)
            if len(transaction_state.receipts) >= MAX_TRANSACTION_RECEIPTS:
                raise CapacityError(
                    f"Publish or abort after {MAX_TRANSACTION_RECEIPTS} requests"
                )
            if receipt in transaction_state.receipts:
                raise SessionError(
                    "Commit nonce already used; inspect transaction status"
                )
            slot = transaction_state.slot
            transaction_state.receipts[receipt] = ReceiptStatus.PENDING
        self.requests[rid] = PreparedRequest(request, slot, receipt=receipt)

    def prepare_query(self, rid):
        """Register a query at its first forward, retiring the prior turn.

        The service no longer sends a prepare control message for queries: the
        rid already names the session and operation. A session can only have one
        query in flight, so the previous record is retired first.
        """
        request = MemoryRequest.from_rid(rid)
        if request.operation != "query":
            raise ValueError("Lazy registration is only for queries")
        # No completion message reaches this handler for a KV session, so this
        # is the per-turn recency touch the eviction policy depends on.
        self.access(request.session)
        self.fence(request.session)
        self.prepare(rid)

    def started(self, rid):
        """Note that ``rid`` entered a forward, so its native request is live."""
        record = self.requests.get(rid)
        if record is not None:
            record.started = True

    def complete(self, rid):
        """Mark a finished query as no longer owning its session."""
        record = self.requests.get(rid)
        if record is not None and record.request.operation == "query":
            record.complete = True

    def advance(self, rid, count):
        """Record a commit whose forward already wrote the transaction slot."""
        record = self.requests[rid]
        if record.complete or count != record.request.length:
            raise RuntimeError("Commit must finish in exactly one forward")
        record.complete = True
        transaction_state = self.transactions[record.request.session]
        transaction_state.receipts[record.receipt] = ReceiptStatus.APPLIED
        transaction_state.has_memory = True

    def fence(self, session, rid=None):
        """Retire exact IDs; late native steps become no-ops.

        A commit retired before its forward never wrote the transaction slot. Its
        receipt becomes aborted, so the transaction can no longer be published.
        """
        for key, record in list(self.requests.items()):
            if record.request.session != session or (rid is not None and key != rid):
                continue
            del self.requests[key]
            if record.request.operation == "commit" and not record.complete:
                self.transactions[session].receipts[record.receipt] = (
                    ReceiptStatus.ABORTED
                )

    def publish(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        if self.has_active_request(session):
            raise SessionError("Fence completed requests before publishing")
        if any(
            value != ReceiptStatus.APPLIED
            for value in transaction_state.receipts.values()
        ):
            raise SessionError("Transaction has incomplete/aborted requests")
        old = self.pool.sessions[session]
        self.pool.sessions[session] = transaction_state.slot
        self.has_memory[session] = transaction_state.has_memory
        self.pool.return_slot(old)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.PUBLISHED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]

    def abort(self, session, transaction):
        transaction_state = self.transaction(session, transaction)
        self.fence(session)
        self.pool.return_slot(transaction_state.slot)
        self.latest[session] = {
            "transaction": transaction_state.id,
            "status": TransactionStatus.ABORTED,
            "receipts": dict(transaction_state.receipts),
        }
        del self.transactions[session]

    def status(self, session):
        self.require(session)
        transaction_state = self.transactions.get(session)
        if transaction_state is not None:
            return {
                "transaction": transaction_state.id,
                "status": TransactionStatus.OPEN,
                "receipts": dict(transaction_state.receipts),
                "has_memory": self.has_memory[session],
            }
        return {
            **self.latest.get(session, {"status": TransactionStatus.IDLE}),
            "has_memory": self.has_memory[session],
        }

    def reset(self, session, *, close=False):
        if close and session not in self.pool.sessions:
            # A close whose acknowledgement was lost is retried against a worker
            # that already applied it. Repeating the request must reach the same
            # state, not raise: the tokenizer cannot distinguish "never applied"
            # from "applied, reply dropped", and refusing here left the session
            # unrecoverable and its slot reserved for the process lifetime.
            return
        self.require(session)
        self.fence(session)
        if session in self.transactions:
            self.abort(session, self.transactions[session].id)
        for storage in self.pool.storage.values():
            storage[self.pool.sessions[session]].zero_()
        self.latest.pop(session, None)
        self.has_memory[session] = False
        if close:
            self.pool.release(session)
            self.memory_read.pop(session, None)
            self.has_memory.pop(session, None)
