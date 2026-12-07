"""Bounded, generation-checked Host/HBM page windows and batched DMA.

Host pages remain the authoritative replica. Input windows and pinned staging
are allocated once and reused across objects and layers. A lane is reusable
only after both its GPU consumer and its D2H writes have completed.
"""

from collections import deque
from dataclasses import dataclass, field
from threading import RLock

import torch


class _Ready:
    def query(self):
        return True

    def synchronize(self):
        pass


@dataclass
class ReplicaTicket:
    sequence: int
    lane: int
    refs: tuple
    revisions: tuple
    views: dict
    ready: object
    attribution: tuple
    owner: object
    pinned: list
    pending_writes: list = field(default_factory=list)
    completion: object = None
    released: bool = False
    failed: bool = False
    h2d_begin: object = None
    submitted: bool = False
    discard: bool = False
    consumed: object = None
    transfer_begin: object = None
    pins_released: bool = False
    timings_recorded: bool = False


class PageReplicaManager:
    def __init__(self, pages, window_bytes, *, buffers=1, device="cuda"):
        if type(window_bytes) is not int or window_bytes < 4 or window_bytes % 4:
            raise ValueError("DMA window bytes must be a positive multiple of four")
        if type(buffers) is not int or buffers not in (1, 2):
            raise ValueError("Streaming uses one or two physical windows")
        self.pages, self.window_bytes = pages, window_bytes
        self.device = torch.device(device)
        self.buffers = buffers
        self._lock = RLock()
        self._sequence = 0
        self._live = {}
        self._inflight = []
        self._cached = {}
        self.quarantine = {}
        pin = self.device.type == "cuda"
        self.inputs = [
            torch.empty(window_bytes // 4, dtype=torch.float32, device=self.device)
            for _ in range(buffers)
        ]
        self.host_inputs = [
            torch.empty(window_bytes // 4, dtype=torch.float32, pin_memory=pin)
            for _ in range(buffers)
        ]
        self.host_outputs = [
            torch.empty(window_bytes // 4, dtype=torch.float32, pin_memory=pin)
            for _ in range(buffers)
        ]
        self.stream = torch.cuda.Stream(device=self.device) if pin else None
        self.counters = dict(
            h2d_bytes=0,
            d2h_bytes=0,
            h2d_ms=0.0,
            d2h_ms=0.0,
            cache_hits=0,
            operations=0,
            failed_operations=0,
        )
        self.trace = deque(maxlen=4096)

    @property
    def nbytes(self):
        return self.buffers * self.window_bytes

    @property
    def staging_bytes(self):
        return 2 * self.buffers * self.window_bytes

    def _version(self, ref):
        record = self.pages._record(ref)
        self.pages.pools[record.shape].validate(record.lease)
        return record.lease, record.revision

    def prefetch(self, refs, *, lane=0, attribution=(None, None)):
        refs = tuple(dict.fromkeys(refs))
        with self._lock:
            if not 0 <= lane < self.buffers:
                raise ValueError("Unknown DMA window")
            self._release_lane(lane)
            if lane in self._live or lane in self.quarantine:
                raise RuntimeError("DMA window still owns unconfirmed work")
            sizes = [self.pages.nbytes_of(ref) for ref in refs]
            if sum(sizes) > self.window_bytes:
                raise MemoryError("Page batch exceeds the bounded DMA window")
            versions = tuple(self._version(ref) for ref in refs)
            owner, pinned = object(), []
            # All capacity and revision checks precede the first pin or copy.
            try:
                self.pages._pin(refs, owner, pinned, None, attribution)
                views, offset = {}, 0
                hot = self._cached.get(lane) == (refs, versions)
                for ref, count in zip(refs, sizes, strict=True):
                    shape = self.pages._record(ref).shape
                    width = count // 4
                    target = self.inputs[lane][offset : offset + width].view(shape)
                    views[ref] = target
                    if not hot:
                        source = self.pages._view(ref, owner=owner)
                        self.host_inputs[lane][offset : offset + width].view(
                            shape
                        ).copy_(source)
                    offset += width
                begin = end = None
                if self.stream is not None:
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    with torch.cuda.stream(self.stream):
                        begin.record()
                        if not hot:
                            self.inputs[lane][:offset].copy_(
                                self.host_inputs[lane][:offset], non_blocking=True
                            )
                        end.record()
                    ready = end
                else:
                    if not hot:
                        self.inputs[lane][:offset].copy_(
                            self.host_inputs[lane][:offset]
                        )
                    ready = _Ready()
                ticket = ReplicaTicket(
                    self._sequence,
                    lane,
                    refs,
                    versions,
                    views,
                    ready,
                    attribution,
                    owner,
                    pinned,
                )
                ticket.h2d_begin = begin
                self._sequence += 1
                self._live[lane] = ticket
                if self.pages._ledger is not None:
                    self.pages._ledger.record_reservation(
                        *attribution, (id(self), lane), "hbm", self.window_bytes
                    )
                self.counters["operations"] += 1
                if hot:
                    self.counters["cache_hits"] += 1
                else:
                    self.counters["h2d_bytes"] += sum(sizes)
                    self._transfer(attribution, "h2d", sum(sizes))
                self.trace.append(("h2d", ticket.sequence, begin, end))
                return ticket
            except BaseException:
                # A submission may have enqueued DMA before raising. Drain before
                # giving pinned storage back; retain ownership if the drain fails.
                try:
                    if self.stream is not None:
                        self.stream.synchronize()
                except BaseException:
                    self.quarantine[lane] = (owner, pinned, attribution)
                    raise
                self.pages._finish(pinned, owner, None, attribution)
                raise

    def wait(self, ticket):
        with self._lock:
            if self._live.get(ticket.lane) is not ticket or ticket.released:
                raise RuntimeError("Stale DMA operation identity")
            if tuple(self._version(ref) for ref in ticket.refs) != ticket.revisions:
                ticket.failed = True
                raise RuntimeError("Page revision changed during DMA")
            if self.stream is None:
                ticket.ready.synchronize()
            else:
                torch.cuda.current_stream(self.device).wait_event(ticket.ready)
            return ticket.views

    def stage_write(self, ticket, transaction, region, value):
        if ticket.released or self._live.get(ticket.lane) is not ticket:
            raise RuntimeError("Stale writer window")
        used = sum(item[3].numel() for item in ticket.pending_writes)
        if (used + value.numel()) * 4 > self.window_bytes:
            raise MemoryError("Candidate batch exceeds pinned output window")
        host = self.host_outputs[ticket.lane][used : used + value.numel()].view_as(
            value
        )
        ticket.pending_writes.append((transaction, region, value, host))

    def finish(self, ticket, *, discard=False):
        with self._lock:
            if ticket.released:
                return
            if ticket.submitted:
                ticket.discard = ticket.discard or discard
                return
            if self._live.get(ticket.lane) is not ticket:
                raise RuntimeError("Late completion cannot release another operation")
            try:
                if self.stream is None:
                    ticket.ready.synchronize()
                    for _tx, _region, value, host in ticket.pending_writes:
                        host.copy_(value)
                    self._count_output_transfer(ticket)
                    self._settle(ticket, discard)
                    return
                consumed = torch.cuda.Event(enable_timing=True)
                consumed.record(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(self.stream):
                    self.stream.wait_event(consumed)
                    transfer_begin = torch.cuda.Event(enable_timing=True)
                    transfer_begin.record()
                    for _tx, _region, value, host in ticket.pending_writes:
                        host.copy_(value, non_blocking=True)
                    done = torch.cuda.Event(enable_timing=True)
                    done.record()
                # Submission publishes the writes; the lane stays admitted until
                # a later poll observes both the GPU consumer and this D2H drain.
                # Blocking here would serialize every stage with the device and
                # make a second lane unusable.
                ticket.completion = done
                ticket.consumed = consumed
                ticket.transfer_begin = transfer_begin
                ticket.discard = discard
                ticket.submitted = True
                self._inflight.append(ticket)
                self._count_output_transfer(ticket)
            except BaseException:
                ticket.failed = True
                self.quarantine[ticket.lane] = ticket
                self.counters["failed_operations"] += 1
                raise

    def _settle(self, ticket, discard=None):
        """Return one lane once its writes are visible to the authoritative pages."""
        if ticket.released:
            raise RuntimeError("A window ticket was settled twice")
        discard = ticket.discard if discard is None else discard
        try:
            if self.stream is not None and not ticket.timings_recorded:
                self.trace.append(
                    ("consumer", ticket.sequence, ticket.ready, ticket.consumed)
                )
                h2d_ms, d2h_ms = (
                    ticket.h2d_begin.elapsed_time(ticket.ready),
                    ticket.transfer_begin.elapsed_time(ticket.completion),
                )
                self.counters["h2d_ms"] += h2d_ms
                self.counters["d2h_ms"] += d2h_ms
                if self.pages._ledger is not None:
                    self.pages._ledger.record_transfer(
                        *ticket.attribution, "h2d", 0, h2d_ms
                    )
                    self.pages._ledger.record_transfer(
                        *ticket.attribution, "d2h", 0, d2h_ms
                    )
                ticket.timings_recorded = True
            if not discard and not ticket.failed:
                for transaction, region, _value, host in ticket.pending_writes:
                    # The lane stays admitted past ``finish``, so a deferred write
                    # must land while its transaction is still open. Callers drain
                    # the replicas before committing; this names the violated
                    # invariant instead of surfacing it inside the transaction.
                    if (
                        transaction.closed
                        or transaction.committed
                        or transaction.failed
                    ):
                        raise RuntimeError(
                            "Windowed write arrived after its transaction closed: "
                            "drain the window lanes before committing"
                        )
                    transaction.write(region, host)
            if not ticket.pins_released:
                self.pages._finish(
                    ticket.pinned, ticket.owner, ticket.completion, ticket.attribution
                )
                ticket.pins_released = True
            if self.pages._ledger is not None:
                self.pages._ledger.release_reservation(
                    *ticket.attribution, (id(self), ticket.lane)
                )
            self._cached[ticket.lane] = (ticket.refs, ticket.revisions)
            ticket.released = True
            if ticket in self._inflight:
                self._inflight.remove(ticket)
            del self._live[ticket.lane]
            self.quarantine.pop(ticket.lane, None)
        except BaseException:
            ticket.failed = True
            self.quarantine[ticket.lane] = ticket
            self.counters["failed_operations"] += 1
            raise

    def _reclaim(self):
        """Settle every lane whose consumer and D2H writes have both finished."""
        for ticket in tuple(self._inflight):
            completion = ticket.completion
            if completion is not None and not completion.query():
                continue
            self._settle(ticket)

    def _release_lane(self, lane):
        """Admit a lane now; wait only when no other lane can carry the stage."""
        self._reclaim()
        ticket = self._live.get(lane)
        if ticket is None or ticket.completion is None:
            return
        # One physical lane forces each stage to drain before the next load, so
        # the host waits for its own last write. Two lanes let the next stage
        # use the idle one instead.
        ticket.completion.synchronize()
        self._settle(ticket)

    def _transfer(self, attribution, direction, count):
        self.pages.counters[direction + "_bytes"] += count
        ledger = self.pages._ledger
        if ledger is not None:
            ledger.record_transfer(*attribution, direction, count)

    def _count_output_transfer(self, ticket):
        # PCIe work is a cost even when the candidate is subsequently aborted.
        count = sum(host.numel() * 4 for _, _, _, host in ticket.pending_writes)
        self.counters["d2h_bytes"] += count
        self._transfer(ticket.attribution, "d2h", count)

    def drain(self):
        for ticket in tuple(self._live.values()):
            self.finish(ticket, discard=ticket.failed)
        for ticket in tuple(self._live.values()):
            if ticket.submitted:
                try:
                    if ticket.completion is not None:
                        ticket.completion.synchronize()
                    self._settle(ticket)
                except BaseException:
                    ticket.failed = True
                    self.quarantine[ticket.lane] = ticket
                    raise
        if self.quarantine:
            # A failed submit retains pins even if no public ticket was returned.
            if self.stream is not None:
                self.stream.synchronize()
            for lane, entry in tuple(self.quarantine.items()):
                if isinstance(entry, tuple):
                    owner, pinned, attribution = entry
                    self.pages._finish(pinned, owner, None, attribution)
                    del self.quarantine[lane]

    def metrics(self):
        with self._lock:
            self._reclaim()
        overlap = 0.0
        if self.stream is not None and not self._live:
            inputs = {
                seq: (begin, end)
                for kind, seq, begin, end in self.trace
                if kind == "h2d"
            }
            for kind, seq, ready, consumed in self.trace:
                if kind == "consumer" and seq + 1 in inputs:
                    begin, end = inputs[seq + 1]
                    overlap += max(
                        0.0,
                        min(ready.elapsed_time(end), ready.elapsed_time(consumed))
                        - max(0.0, ready.elapsed_time(begin)),
                    )
        return dict(
            self.counters,
            gpu_window_bytes=self.nbytes,
            pinned_staging_bytes=self.staging_bytes,
            next_h2d_consumer_interval_overlap_ms=overlap,
            active_operations=len(self._live),
            quarantined_windows=len(self.quarantine),
        )

    def quarantine_bytes(self):
        result = {}
        for entry in self.quarantine.values():
            attribution = (
                entry.attribution if isinstance(entry, ReplicaTicket) else entry[2]
            )
            object_id = attribution[0]
            held = 3 * self.window_bytes
            if isinstance(entry, ReplicaTicket):
                held += sum(
                    value.numel() * value.element_size()
                    for _, _, value, _ in entry.pending_writes
                )
            result[object_id] = result.get(object_id, 0) + held
        return result
