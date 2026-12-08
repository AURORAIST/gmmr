"""Deployment capacity, control policy, and server protocol limits.

Wire-format values shared with the client are in memt_sglang.protocol.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

# Tokenizer -> worker control round trip.
CONTROL_TIMEOUT_SECONDS = 180
# Wait for a cancelled or finished request to leave the worker (and its KV).
RETIRE_TIMEOUT_SECONDS = 30
RETIRE_POLL_SECONDS = 0.01
# String arguments of /memt/control (lease, transaction, request ID, file).
MAX_CONTROL_ARGUMENT_LENGTH = 512
# Commit requests per transaction before it must be published or aborted.
MAX_TRANSACTION_RECEIPTS = 1024
# Snapshot file names: [A-Za-z0-9_.-]{1,MAX_SNAPSHOT_NAME_LENGTH}.safetensors.
MAX_SNAPSHOT_NAME_LENGTH = 120
# Auto-evicted snapshots kept per rank when MEMT_SNAPSHOT_RETENTION is unset;
# older ones are reclaimed on the next eviction. The default is derived rather
# than fixed: a snapshot is only useful for a session that fits on this rank, so
# keeping a few generations per hostable session bounds the directory by
# capacity instead of by how long the process has been up.
SNAPSHOT_RETENTION_PER_SESSION = 4
SNAPSHOT_RETENTION_FLOOR = 4
# Eviction victim ranking. "cost" prefers the session whose loss is cheapest to
# undo and breaks ties by recency; "lru" is pure recency.
EVICTION_POLICY = "cost"
# Deferred snapshot writes queued behind the single writer thread. The bound is
# backpressure: it keeps host copies from piling up if the disk falls behind.
EVICTION_QUEUE_DEPTH = 64
# Evicted sessions whose memory and KV stay in host memory so a restore skips
# the disk round trip. 0 disables prefetch. The window is a count rather than a
# byte budget because one session's state is fixed by the model geometry.
PREFETCH_SESSIONS = 2
# Host-resident KV is the restore tier under capacity pressure: a resident
# session bound is a hard device limit, but the host bytes are not. Keep enough
# sessions to cover the working set, bounded by both a count and a byte budget.
HOST_KV_SESSIONS = 64
HOST_KV_BYTES = 8 << 30
# Longest committed KV prefix an eviction keeps. A longer session is persisted
# as memory only: its host copy scales with context, so capturing it costs more
# than re-reading the prefix from memory on the next restore. 0 keeps KV for
# every retained session under the ``fixed`` policy and enables the online cost
# model under ``cost``.
KV_RETAIN_MAX_TOKENS = 0
# KV retention decision. ``fixed`` always captures (subject to the token cap);
# ``cost`` captures only when the expected saved recompute exceeds the capture
# and restore cost of the swap. ``cost`` is the default because the same token
# count can be cheap in one deployment and pathological in another.
KV_POLICY = "cost"
# Expected reuse horizon for a just-evicted session. A session touched within
# this window is assumed likely to return, so its probability decays as
# exp(-idle / horizon). Deployments with longer think gaps raise it.
KV_REUSE_HORIZON_MS = 1000.0
# Safety margin on the cost comparison; >1 keeps a session only when the
# predicted saving is clearly larger, which damps metric noise.
KV_COST_MARGIN = 1.0
# Restore-cost tolerance. A restore measured faster than this multiple of the
# recompute it replaces is treated as cheaper even if the per-token sample is
# noisy; a swap only loses when restoring is clearly worse than replaying.
KV_RESTORE_VETO = 2.0
# Largest single SSE event accepted from the native stream.
MAX_SSE_EVENT_BYTES = 16 * 1024 * 1024


def control_timeout_seconds():
    """Deployment timeout; independent of model structure and memory capacity."""
    value = float(
        os.environ.get("MEMT_CONTROL_TIMEOUT_SECONDS", CONTROL_TIMEOUT_SECONDS)
    )
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MEMT_CONTROL_TIMEOUT_SECONDS must be finite and positive")
    return value


def snapshot_retention(sessions=None):
    """How many auto-evicted snapshots this rank keeps; 0 means unlimited.

    An unset ``MEMT_SNAPSHOT_RETENTION`` derives the bound from ``sessions``,
    how many sessions this rank can host: more than that many generations is
    dead weight, because the sessions the older ones belong to can only come
    back by evicting a newer one first. Callers that do not know the capacity
    still get the floor, which covers a single-session deployment.
    """
    raw = os.environ.get("MEMT_SNAPSHOT_RETENTION")
    if raw is None:
        return max(
            SNAPSHOT_RETENTION_FLOOR,
            SNAPSHOT_RETENTION_PER_SESSION * (sessions or 0),
        )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("MEMT_SNAPSHOT_RETENTION must be an integer") from None
    if value < 0:
        raise ValueError("MEMT_SNAPSHOT_RETENTION must not be negative")
    return value


def prefetch_sessions():
    """How many evicted sessions this process keeps in host memory; 0 disables."""
    raw = os.environ.get("MEMT_PREFETCH_SESSIONS", PREFETCH_SESSIONS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("MEMT_PREFETCH_SESSIONS must be an integer") from None
    if value < 0:
        raise ValueError("MEMT_PREFETCH_SESSIONS must not be negative")
    return value


def host_kv_sessions():
    """How many evicted KV copies stay in host memory (the fast restore tier)."""
    raw = os.environ.get("MEMT_HOST_KV_SESSIONS", HOST_KV_SESSIONS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("MEMT_HOST_KV_SESSIONS must be an integer") from None
    if value < 0:
        raise ValueError("MEMT_HOST_KV_SESSIONS must not be negative")
    return value


def host_kv_bytes():
    """Byte budget for host-resident KV copies; 0 disables the byte bound."""
    raw = os.environ.get("MEMT_HOST_KV_BYTES", HOST_KV_BYTES)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("MEMT_HOST_KV_BYTES must be an integer") from None
    if value < 0:
        raise ValueError("MEMT_HOST_KV_BYTES must not be negative")
    return value


def kv_retain_max_tokens():
    """Committed KV length above which an eviction keeps memory only.

    ``0`` disables the cap, so every retained-KV session is captured. A
    positive value bounds the host copy and the restore cost by context: long
    sessions come back from their memory snapshot alone, which is what the
    capacity-eviction path should prefer once the device rows are gone anyway.
    """
    raw = os.environ.get("MEMT_KV_RETAIN_MAX_TOKENS", KV_RETAIN_MAX_TOKENS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("MEMT_KV_RETAIN_MAX_TOKENS must be an integer") from None
    if value < 0:
        raise ValueError("MEMT_KV_RETAIN_MAX_TOKENS must not be negative")
    return value


def kv_sync():
    """Run the session KV disk write inline instead of on the writer thread.

    Only the safetensors write and its fsync can leave the scheduler thread.
    The device-to-host capture and the native KV close always stay inline:
    the capture reads rows the allocator is about to reuse, and the close must
    free them on the thread that owns the allocator. Deferring the disk write
    is therefore the default, and ``MEMT_KV_SYNC=1`` forces it inline for
    measurement or when the caller needs the file durable before returning.
    """
    raw = os.environ.get("MEMT_KV_SYNC", "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def kv_policy():
    """KV retention decision: ``"cost"`` (online model) or ``"fixed"`` (cap)."""
    value = os.environ.get("MEMT_KV_POLICY", KV_POLICY).strip().lower()
    if value not in ("cost", "fixed"):
        raise ValueError("MEMT_KV_POLICY must be cost or fixed")
    return value


def lazy_prepare():
    """Register a query at its first forward instead of a prepare control call.

    The rid already names the session and operation, so the per-turn prepare
    round trip is redundant and stays off the steady-state path by default.
    ``MEMT_LAZY_PREPARE=0`` restores the explicit prepare/fence path for an A/B
    comparison or as a fallback if a deployment needs it.
    """
    raw = os.environ.get("MEMT_LAZY_PREPARE", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def kv_reuse_horizon_ms():
    """Time constant of the expected-return probability, in milliseconds."""
    raw = os.environ.get("MEMT_KV_REUSE_HORIZON_MS", KV_REUSE_HORIZON_MS)
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MEMT_KV_REUSE_HORIZON_MS must be finite and positive")
    return value


def kv_cost_margin():
    """Multiplier on the capture cost; >1 requires a clearly larger saving."""
    raw = os.environ.get("MEMT_KV_COST_MARGIN", KV_COST_MARGIN)
    value = float(raw)
    if not math.isfinite(value) or value < 1:
        raise ValueError("MEMT_KV_COST_MARGIN must be finite and at least 1")
    return value


def kv_restore_veto():
    """Restore is still cheaper than replay up to this multiple of its cost."""
    raw = os.environ.get("MEMT_KV_RESTORE_VETO", KV_RESTORE_VETO)
    value = float(raw)
    if not math.isfinite(value) or value < 1:
        raise ValueError("MEMT_KV_RESTORE_VETO must be finite and at least 1")
    return value


def state_directory():
    """Shared snapshot directory, or ``None`` when the server has no storage."""
    return os.environ.get("MEMT_STATE_DIRECTORY")


def eviction_policy():
    """Victim ranking for capacity eviction: ``"cost"`` or pure ``"lru"``."""
    value = os.environ.get("MEMT_EVICTION_POLICY", EVICTION_POLICY).strip().lower()
    if value not in ("cost", "lru"):
        raise ValueError("MEMT_EVICTION_POLICY must be cost or lru")
    return value


@dataclass(frozen=True)
class RuntimeConfig:
    max_sessions_per_rank: int = 1
    max_inflight_commits_per_rank: int = 1
    min_kv_tokens: int = 1

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            # ``max_sessions_per_rank=0`` is the auto-sizing sentinel: the rank
            # resolves it from the KV budget at pool allocation.
            floor = 0 if field.name == "max_sessions_per_rank" else 1
            if type(value) is not int or value < floor:
                raise ValueError(
                    f"memt_runtime.{field.name} must be a "
                    f"{'non-negative' if floor == 0 else 'positive'} integer"
                )

    @classmethod
    def from_hf_config(cls, hf_config) -> "RuntimeConfig":
        # SGLang v0.5.16 (fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1):
        # configs/model_config.py:274-291 keeps the outer HF config;
        # utils/hf_transformers/config.py:256-257 applies a shallow update.
        # Never read runtime fields from memt or from a nested text_config.
        value = (
            hf_config.get("memt_runtime")
            if isinstance(hf_config, Mapping)
            else getattr(hf_config, "memt_runtime", None)
        )
        if not isinstance(value, Mapping):
            raise ValueError("HF config requires a top-level memt_runtime object")
        expected = {field.name for field in fields(cls)}
        missing, unknown = expected - value.keys(), value.keys() - expected
        if missing or unknown:
            raise ValueError(
                "Invalid memt_runtime fields: "
                f"missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
            )
        return cls(**value)
