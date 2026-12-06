"""Cost attribution ledger for generic matrix memory management.

The ledger records resource costs and invalidation reasons attributed to a
logical *object* and, optionally, a *request*. Two views are kept:

* **Logical** (per object / per request): every holder of a page is attributed
  the byte-seconds it held the page. This is what request accounting observes.
* **Physical** (totals): a page's residency is counted *once* even when several
  objects share it, so aggregate HBM byte-seconds is not inflated by sharing.

The ledger is optional: callers pass ``None`` and the managers no-op.
"""

import threading
import time

_RESERVATION_KINDS = ("hbm", "host")

# Sentinel key for the global dimension (never collides with a real object or
# request id). Each entry is ``(scope, key_fn)``; ``key_fn`` returning None
# means the record does not contribute to that dimension (e.g. request_id None).
_GLOBAL_KEY = object()


class Ledger:
    def __init__(self, clock=None):
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        # (object_id, request_id) -> mutable cost record
        self._costs = {}
        # (object_id, request_id, ref) -> start timestamp (logical, dedup per holder)
        self._logical = {}
        # (object_id, request_id) -> currently held bytes (for historical peak)
        self._live = {}
        # Concurrent residency (sum of live bytes) and its historical max,
        # tracked per dimension (global/object/request) via a single table-
        # driven mechanism so aggregate peak_bytes is a true concurrent peak
        # rather than the sum of per-holder peaks. Keys are (scope, dim_key).
        self._live_by = {}
        self._peak_by = {}
        # ref -> {"start", "nbytes", "kind", "holders": set((object, request))}
        self._physical = {}
        self._physical_hbm_seconds = 0.0
        self._physical_host_seconds = 0.0
        # Tenant attribution: an object belongs to at most one tenant. Records
        # made before the binding are replayed so the view never loses history.
        self._tenant_of = {}
        self._tenant_costs = {}

    # -- tenant attribution ----------------------------------------------
    def bind_tenant(self, object_id, tenant_id):
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("Tenant attribution requires a nonempty identity")
        with self._lock:
            previous = self._tenant_of.get(object_id)
            if previous is not None:
                if previous != tenant_id:
                    raise ValueError(
                        f"Object {object_id!r} already belongs to tenant {previous!r}"
                    )
                return
            self._tenant_of[object_id] = tenant_id
            tenant = self._tenant_cost(tenant_id)
            for (holder, _request_id), rec in self._costs.items():
                if holder != object_id:
                    continue
                for field, value in rec.items():
                    if field in ("invalidations", "decisions"):
                        tenant.setdefault(field, []).extend(value)
                    elif field in ("peak_bytes", "scratch_peak_bytes"):
                        tenant[field] = max(tenant.get(field, 0), value)
                    else:
                        tenant[field] = tenant.get(field, 0) + value
            peak = self._peak_by.get(("object", object_id), 0)
            if peak:
                key = ("tenant", tenant_id)
                self._peak_by[key] = max(self._peak_by.get(key, 0), peak)

    # -- reservations -----------------------------------------------------
    def record_reservation(self, object_id, request_id, ref, kind, nbytes):
        if kind not in _RESERVATION_KINDS:
            raise ValueError(f"Unknown reservation kind {kind!r}")
        with self._lock:
            key = (object_id, request_id, ref)
            if key not in self._logical:
                self._logical[key] = (self._clock(), nbytes, kind)
                holder = (object_id, request_id)
                live = self._live.get(holder, 0) + nbytes
                self._live[holder] = live
                self._bump(object_id, request_id, "peak_bytes", live, op="max")
                self._bump_concurrent(object_id, request_id, nbytes)
            phys = self._physical.get(ref)
            if phys is None:
                self._physical[ref] = {
                    "start": self._clock(),
                    "nbytes": nbytes,
                    "kind": kind,
                    "holders": {(object_id, request_id)},
                }
            else:
                phys["holders"].add((object_id, request_id))

    def release_reservation(self, object_id, request_id, ref):
        with self._lock:
            key = (object_id, request_id, ref)
            entry = self._logical.pop(key, None)
            if entry is not None:
                start, nbytes, kind = entry
                seconds = max(0.0, self._clock() - start)
                field = f"logical_{kind}_byte_seconds"
                self._bump(object_id, request_id, field, nbytes * seconds)
                holder = (object_id, request_id)
                self._live[holder] = max(0, self._live.get(holder, 0) - nbytes)
                self._release_concurrent(object_id, request_id, nbytes)
            phys = self._physical.get(ref)
            if phys is not None:
                phys["holders"].discard((object_id, request_id))
                if not phys["holders"]:
                    seconds = max(0.0, self._clock() - phys["start"])
                    if phys["kind"] == "hbm":
                        self._physical_hbm_seconds += phys["nbytes"] * seconds
                    else:
                        self._physical_host_seconds += phys["nbytes"] * seconds
                    del self._physical[ref]

    # -- flat events ------------------------------------------------------
    def record_transfer(self, object_id, request_id, direction, nbytes, duration_ms=0.0):
        if direction not in ("h2d", "d2h"):
            raise ValueError(f"Unknown transfer direction {direction!r}")
        with self._lock:
            self._bump(object_id, request_id, f"{direction}_bytes", nbytes)
            self._bump(object_id, request_id, f"{direction}_ms", duration_ms)

    def record_copy(self, object_id, request_id, nbytes):
        with self._lock:
            self._bump(object_id, request_id, "copied_bytes", nbytes)

    def record_generate(self, object_id, request_id, nbytes):
        with self._lock:
            self._bump(object_id, request_id, "generated_bytes", nbytes)

    def record_scratch_peak(self, object_id, request_id, nbytes):
        with self._lock:
            self._bump(object_id, request_id, "scratch_peak_bytes", nbytes, op="max")

    def record_manifest_nodes(self, object_id, request_id, count):
        with self._lock:
            self._bump(object_id, request_id, "manifest_nodes", count)

    def record_invalidation(self, object_id, reason):
        with self._lock:
            entry = (self._clock(), reason)
            self._cost(object_id, None).setdefault("invalidations", []).append(entry)
            tenant_id = self._tenant_of.get(object_id)
            if tenant_id is not None:
                self._tenant_cost(tenant_id).setdefault("invalidations", []).append(
                    entry
                )

    def record_decision(self, object_id, status, reason, fingerprint=""):
        """Record one compatibility judgement with its status, reason and input
        fingerprint digest, so reuse is auditable after the fact."""
        with self._lock:
            entry = (self._clock(), str(status), reason, fingerprint)
            self._cost(object_id, None).setdefault("decisions", []).append(entry)
            tenant_id = self._tenant_of.get(object_id)
            if tenant_id is not None:
                self._tenant_cost(tenant_id).setdefault("decisions", []).append(entry)

    # -- snapshot ---------------------------------------------------------
    def snapshot(self):
        with self._lock:
            by_object = {}
            by_request = {}
            totals = _empty_record()
            for (object_id, request_id), rec in self._costs.items():
                merged = dict(rec)
                merged.pop("invalidations", None)
                _merge(by_object.setdefault(object_id, _empty_record()), merged)
                if request_id is not None:
                    _merge(by_request.setdefault(request_id, _empty_record()), merged)
                _merge(totals, merged)
            # peak_bytes is a concurrent-residency max, not a sum of per-holder
            # peaks. _merge skips peak_bytes, so overwrite the zero seed with
            # each dimension's historical concurrent peak from _peak_by.
            for group, scope in ((by_object, "object"), (by_request, "request")):
                for key, rec in group.items():
                    rec["peak_bytes"] = self._peak_by.get((scope, key), 0)
            totals["peak_bytes"] = self._peak_by.get(("global", _GLOBAL_KEY), 0)
            for (object_id, _request_id), rec in self._costs.items():
                inv = rec.get("invalidations", [])
                if inv:
                    by_object.setdefault(object_id, _empty_record()).setdefault(
                        "invalidations", []
                    ).extend(inv)
                    totals.setdefault("invalidations", []).extend(inv)
                decisions = rec.get("decisions", [])
                if decisions:
                    by_object.setdefault(object_id, _empty_record()).setdefault(
                        "decisions", []
                    ).extend(decisions)
                    totals.setdefault("decisions", []).extend(decisions)
            totals["physical_hbm_byte_seconds"] = self._physical_hbm_seconds
            totals["physical_host_byte_seconds"] = self._physical_host_seconds
            by_tenant = {}
            for tenant_id, rec in self._tenant_costs.items():
                merged = dict(rec)
                merged.pop("invalidations", None)
                merged.pop("decisions", None)
                _merge(by_tenant.setdefault(tenant_id, _empty_record()), merged)
                by_tenant[tenant_id]["peak_bytes"] = self._peak_by.get(
                    ("tenant", tenant_id), 0
                )
                for field in ("invalidations", "decisions"):
                    if rec.get(field):
                        by_tenant[tenant_id][field].extend(rec[field])
            return {
                "by_object": by_object,
                "by_request": by_request,
                "by_tenant": by_tenant,
                "totals": totals,
            }

    # -- internals --------------------------------------------------------
    def _cost(self, object_id, request_id):
        return self._costs.setdefault((object_id, request_id), _empty_record())

    def _tenant_cost(self, tenant_id):
        return self._tenant_costs.setdefault(tenant_id, _empty_record())

    def _bump(self, object_id, request_id, field, value, op="add"):
        rec = self._cost(object_id, request_id)
        if op == "max":
            rec[field] = max(rec.get(field, 0), value)
        elif op == "sub":
            rec[field] = max(0, rec.get(field, 0) + value)
        else:
            rec[field] = rec.get(field, 0) + value
        tenant_id = self._tenant_of.get(object_id)
        if tenant_id is not None:
            self._tenant_bump(tenant_id, field, value, op)

    def _tenant_bump(self, tenant_id, field, value, op="add"):
        rec = self._tenant_cost(tenant_id)
        if op == "max":
            rec[field] = max(rec.get(field, 0), value)
        elif op == "sub":
            rec[field] = max(0, rec.get(field, 0) + value)
        else:
            rec[field] = rec.get(field, 0) + value

    def _dimensions(self, object_id, request_id):
        return (
            ("global", _GLOBAL_KEY),
            ("object", object_id),
            ("request", request_id),
            ("tenant", self._tenant_of.get(object_id)),
        )

    def _bump_concurrent(self, object_id, request_id, nbytes):
        """Add ``nbytes`` to every dimension's concurrent live count and bump
        the historical max. Called only when a (object, request, ref) is first
        reserved, so repeated records of the same ref never double-count."""
        for scope, key in self._dimensions(object_id, request_id):
            if key is None:
                continue
            dim_key = (scope, key)
            live = self._live_by.get(dim_key, 0) + nbytes
            self._live_by[dim_key] = live
            if live > self._peak_by.get(dim_key, 0):
                self._peak_by[dim_key] = live

    def _release_concurrent(self, object_id, request_id, nbytes):
        """Subtract ``nbytes`` from every dimension's concurrent live count.
        The historical peak is never lowered. Called only when a reservation
        was actually popped from ``_logical``, so duplicate releases cannot
        drive a count negative."""
        for scope, key in self._dimensions(object_id, request_id):
            if key is None:
                continue
            dim_key = (scope, key)
            self._live_by[dim_key] = max(0, self._live_by.get(dim_key, 0) - nbytes)


def _empty_record():
    return {
        "logical_hbm_byte_seconds": 0.0,
        "logical_host_byte_seconds": 0.0,
        "peak_bytes": 0,
        "h2d_bytes": 0,
        "h2d_ms": 0.0,
        "d2h_bytes": 0,
        "d2h_ms": 0.0,
        "copied_bytes": 0,
        "generated_bytes": 0,
        "scratch_peak_bytes": 0,
        "manifest_nodes": 0,
        "invalidations": [],
        "decisions": [],
    }


def _merge(target, source):
    for key, value in source.items():
        # peak_bytes is aggregated as a concurrent max in Ledger.snapshot
        # (not summed across holders); invalidations and decisions are merged
        # separately so their chronology stays ordered.
        if key in ("invalidations", "decisions", "peak_bytes"):
            continue
        target[key] = target.get(key, 0) + value
