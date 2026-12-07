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
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"memt_runtime.{field.name} must be a positive integer"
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
