"""Small-tenant guarantee under competition: long transactions, continuous
arrivals and one large tenant borrowing from the shared remainder.

Run directly for the JSON evidence report::

    python -m tests.integration.tenant_competition
"""

import json

from memt_sglang.runtime.tenancy import (
    Resource,
    TenantPool,
    TenantQuota,
    TenantQuotaError,
)

ROUNDS = 40
SMALL_PER_ROUND = 10
SMALL_BYTES = 20
BIG_BYTES = 20
BIG_LONG_HOLD = 780
BORROW_LIMIT = 100


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def run(rounds=ROUNDS):
    clock = _Clock()
    pool = TenantPool(
        {Resource.HBM: 1000},
        quotas=[
            TenantQuota(
                "small", ((Resource.HBM, 200),), borrow_limit_bytes=0
            ),
            TenantQuota(
                "big",
                ((Resource.HBM, 700),),
                borrow_limit_bytes=BORROW_LIMIT,
                borrow_timeout_seconds=5.0,
            ),
        ],
        clock=clock,
    )
    pool.bind_session("small-session", "small")
    pool.bind_session("big-session", "big")
    pool.bind_request("small-request", "small")
    pool.bind_request("big-request", "big")

    served = {"small": 0, "big": 0}
    rejected = {"small": 0, "big": 0}
    reasons = {}
    byte_seconds = {"small": 0.0, "big": 0.0}
    max_borrowed = 0
    timeout_refusals = 0

    def admit(tenant_id, request_id, nbytes):
        nonlocal timeout_refusals
        try:
            return pool.admit(
                tenant_id, {Resource.HBM: nbytes}, request_id=request_id
            )
        except TenantQuotaError as error:
            rejected[tenant_id] += 1
            reasons[error.reason] = reasons.get(error.reason, 0) + 1
            if "timeout" in error.reason:
                timeout_refusals += 1
            return None

    # One long-running transaction keeps the big tenant at its borrow ceiling.
    long_hold = admit("big", "big-request", BIG_LONG_HOLD)
    for _ in range(rounds):
        clock.advance(0.2)
        held = []
        # The small tenant keeps arriving inside its reservation.
        for _ in range(SMALL_PER_ROUND):
            ticket = admit("small", "small-request", SMALL_BYTES)
            if ticket is not None:
                served["small"] += 1
                held.append((ticket, "small"))
        # The big tenant also streams short requests into the shared remainder.
        for _ in range(SMALL_PER_ROUND):
            ticket = admit("big", "big-request", BIG_BYTES)
            if ticket is not None:
                served["big"] += 1
                held.append((ticket, "big"))
        max_borrowed = max(max_borrowed, pool.borrowed("big"))
        clock.advance(0.3)
        for ticket, tenant_id in held:
            byte_seconds[tenant_id] += ticket.nbytes * (clock() - ticket.acquired_at)
            ticket.release()

    # A borrow held beyond its timeout no longer authorizes new borrowing.
    clock.advance(10.0)
    admit("big", "big-request", BIG_BYTES)
    long_hold.release()
    clock.advance(1.0)

    final_usage = pool.snapshot()["totals"]
    expected_small = rounds * SMALL_PER_ROUND
    return {
        "rounds": rounds,
        "expected_small_requests": expected_small,
        "small": {
            "served": served["small"],
            "rejected": rejected["small"],
            "guarantee_rate": served["small"] / expected_small,
        },
        "big": {
            "served": served["big"],
            "rejected": rejected["big"],
            "max_borrowed": max_borrowed,
            "borrow_limit": BORROW_LIMIT,
        },
        "reasons": dict(sorted(reasons.items())),
        "timeout_refusals": timeout_refusals,
        "byte_seconds": byte_seconds,
        "borrow_returned": pool.borrowed("big"),
        "final_usage": final_usage,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
