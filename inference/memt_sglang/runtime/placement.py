"""A placement template for retained session state.

Every state a session holds (native KV, MemT's latent memory, and in future
mamba/GDN state) faces the same four-way choice when the rank is under pressure:

* ``RESIDENT``     -- keep it on the device;
* ``EXACT_RESTORE``-- an O(1) exact copy exists (MemT memory snapshot);
* ``OFFLOAD``      -- copy it to host now and restore it exactly later;
* ``RECOMPUTE``    -- drop it and rebuild it from the acknowledged tokens.

This module is the shared decision surface, not a storage implementation: a
component reports measured per-token costs and a reuse probability, and the
template compares the expected cost of offloading against recomputing. The veto
factor accounts for a cost the per-token sample cannot see: replay queues behind
other sessions, while a restore is a per-session copy.
"""

from dataclasses import dataclass
from enum import StrEnum


class Placement(StrEnum):
    RESIDENT = "resident"
    EXACT_RESTORE = "exact_restore"
    OFFLOAD = "offload"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class Cost:
    """Measured millisecond costs for one component at one context length."""

    capture_ms_per_token: float = 0.0
    restore_ms_per_token: float = 0.0
    recompute_ms_per_token: float = 0.0
    exact_restore_ms: float = 0.0


def choose(
    probability,
    cost: Cost,
    *,
    exact_restore_available=False,
    veto=2.0,
    margin=1.0,
):
    """Return ``(placement, expected_cost_ms)`` for this retention decision.

    ``probability`` is the expected chance the session returns before the copy
    would be replaced. Capture is paid unconditionally, restore and recompute
    only if it returns. ``exact_restore_available`` wins immediately: an O(1)
    exact snapshot is both cheaper and semantically stronger than a token
    replay.
    """
    if exact_restore_available:
        return Placement.EXACT_RESTORE, cost.exact_restore_ms
    offload = cost.capture_ms_per_token * margin + probability * cost.restore_ms_per_token
    recompute = probability * cost.recompute_ms_per_token
    if offload <= recompute * veto:
        return Placement.OFFLOAD, offload
    return Placement.RECOMPUTE, recompute
