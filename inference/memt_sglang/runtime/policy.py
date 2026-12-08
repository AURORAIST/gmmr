"""Online decision for whether an eviction should copy native KV to host.

A fixed token cap cannot be right across deployments: the same 24k prefix is a
cheap recompute on one rank and dominates the turn on another. This module
compares *measured* per-token costs instead:

* ``capture``  -- device-to-host copy on eviction;
* ``restore``  -- host-to-device copy and slot install on the next create;
* ``prefill``  -- recomputing the prefix from scratch when no KV is kept.

A session that has already published memory does not need KV at all: the memory
snapshot restores its latent state, so capturing KV only adds swap cost. For an
uncommitted session the expected saving is ``p * (prefill - restore)`` per token
against a ``capture`` cost, where ``p`` is the probability the session returns
within the reuse horizon. Every term is linear in context length, so the
decision is length-independent without a magic token count.

The model starts conservative: until a forward and a restore have both been
observed, it captures. That keeps behaviour identical to the fixed policy on a
cold server instead of guessing from defaults.
"""

import math

from memt_sglang.runtime import metrics
from memt_sglang.runtime.config import (
    kv_cost_margin,
    kv_policy,
    kv_restore_veto,
    kv_reuse_horizon_ms,
)
from memt_sglang.runtime.placement import Cost, Placement, choose


def _per_token(total_name, tokens_name):
    total = metrics.mean(total_name)
    tokens = metrics.mean(tokens_name)
    if total is None or tokens is None or tokens <= 0:
        return None
    return total / tokens


def costs():
    """Measured per-token costs in milliseconds; ``None`` when not yet known."""
    return {
        "capture": _per_token("kv.capture_ms", "kv.capture_tokens"),
        "restore": _per_token("restore.kv_ms", "restore.kv_tokens"),
        "prefill": _per_token("forward.prefill_ms", "forward.prefill_tokens"),
    }


def reuse_probability(idle_ms):
    """Expected probability that an idle session comes back before eviction."""
    horizon = kv_reuse_horizon_ms()
    return math.exp(-max(0.0, idle_ms) / horizon)


def decide(committed_len, *, has_memory, idle_ms):
    """Return ``(capture, reason)`` for this eviction.

    ``has_memory`` means the memory snapshot already carries the conversation's
    latent state, so a KV copy would only add swap cost.
    """
    if committed_len <= 0:
        return False, "no_kv"
    if kv_policy() == "fixed":
        return True, "fixed"
    if has_memory:
        metrics.inc("kv.policy_skip")
        metrics.inc("kv.policy_skip_memory")
        metrics.inc("placement.exact_restore")
        return False, "memory_snapshot"
    measured = costs()
    if measured["capture"] is None or measured["restore"] is None:
        # Cold registry: keep the pre-policy behaviour instead of guessing.
        metrics.inc("kv.policy_capture")
        metrics.inc("kv.policy_cold")
        return True, "cold_start"
    prefill = measured["prefill"]
    if prefill is None:
        # No forward timing yet; a restore can only be judged against prefill.
        metrics.inc("kv.policy_capture")
        metrics.inc("kv.policy_cold")
        return True, "cold_start"
    probability = reuse_probability(idle_ms)
    placement, _ = choose(
        probability,
        Cost(
            capture_ms_per_token=measured["capture"],
            restore_ms_per_token=measured["restore"],
            recompute_ms_per_token=prefill,
        ),
        veto=kv_restore_veto(),
        margin=kv_cost_margin(),
    )
    # Positive margin means offloading is expected to win; keep it signed so a
    # scrape can see how close the decision was.
    offload = measured["capture"] * kv_cost_margin() + probability * measured["restore"]
    margin = probability * prefill * kv_restore_veto() - offload
    metrics.gauge("kv.policy_margin_ms_per_token", margin)
    metrics.gauge("kv.policy_reuse_probability", probability)
    metrics.inc(f"placement.{placement.value}")
    if placement is Placement.OFFLOAD:
        metrics.inc("kv.policy_capture")
        return True, "cost_positive"
    metrics.inc("kv.policy_skip")
    metrics.inc("kv.policy_skip_cost")
    return False, "cost_negative"
