"""In-process counters, gauges and timings for experiment instrumentation.

The registry is deliberately dependency free and lives in the worker process:
a control action snapshots it and the HTTP layer aggregates per-rank reports.
Samples are capped so a long-running server cannot grow without bound; the
summary keeps count/sum/min/max and nearest-rank p50/p95/p99.
"""

import threading
import time

MAX_SAMPLES = 8192

_LOCK = threading.Lock()
_STARTED = time.monotonic()
_COUNTERS = {}
_GAUGES = {}
_SAMPLES = {}


def inc(name, value=1.0):
    with _LOCK:
        _COUNTERS[name] = _COUNTERS.get(name, 0.0) + float(value)


def gauge(name, value):
    with _LOCK:
        _GAUGES[name] = float(value)


def observe(name, value):
    with _LOCK:
        samples = _SAMPLES.setdefault(name, [])
        if len(samples) < MAX_SAMPLES:
            samples.append(float(value))


def mean(name):
    """Mean of the retained samples for ``name``, or ``None`` when unseen.

    The online KV policy reads this to compare measured per-token costs without
    waiting for a metrics scrape, so it must never raise on a cold registry.
    """
    with _LOCK:
        samples = _SAMPLES.get(name)
        if not samples:
            return None
        return sum(samples) / len(samples)


class timer:
    """Context manager that records one sample in milliseconds."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.started = time.monotonic()
        return self

    def __exit__(self, *exc):
        observe(self.name, (time.monotonic() - self.started) * 1000.0)
        return False


def _quantile(sorted_values, fraction):
    if not sorted_values:
        return 0.0
    rank = max(1, int(round(fraction * len(sorted_values))))
    return sorted_values[min(rank, len(sorted_values)) - 1]


def _summary(samples):
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "sum_ms": sum(ordered),
        "mean_ms": sum(ordered) / len(ordered) if ordered else 0.0,
        "min_ms": ordered[0] if ordered else 0.0,
        "max_ms": ordered[-1] if ordered else 0.0,
        "p50_ms": _quantile(ordered, 0.50),
        "p95_ms": _quantile(ordered, 0.95),
        "p99_ms": _quantile(ordered, 0.99),
    }


def snapshot(reset=False):
    """A JSON-safe report of every metric; ``reset`` clears the registry."""
    with _LOCK:
        report = {
            "uptime_s": time.monotonic() - _STARTED,
            "counters": dict(_COUNTERS),
            "gauges": dict(_GAUGES),
            "timings": {
                name: _summary(samples) for name, samples in _SAMPLES.items()
            },
        }
        if reset:
            _COUNTERS.clear()
            _GAUGES.clear()
            _SAMPLES.clear()
    return report


def merge(reports):
    """Combine per-rank reports; timings use a count-weighted mean for mean,
    and the worst rank for percentiles (conservative for tail latency)."""
    counters = {}
    gauges = {}
    timings = {}
    uptime = 0.0
    for report in reports:
        if not isinstance(report, dict) or "error" in report:
            continue
        uptime = max(uptime, float(report.get("uptime_s", 0.0)))
        for name, value in (report.get("counters") or {}).items():
            counters[name] = counters.get(name, 0.0) + float(value)
        for name, value in (report.get("gauges") or {}).items():
            gauges[name] = gauges.get(name, 0.0) + float(value)
        for name, summary in (report.get("timings") or {}).items():
            bucket = timings.setdefault(
                name,
                {
                    "count": 0,
                    "sum_ms": 0.0,
                    "min_ms": float("inf"),
                    "max_ms": 0.0,
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "p99_ms": 0.0,
                },
            )
            count = int(summary.get("count", 0))
            if count <= 0:
                continue
            bucket["count"] += count
            bucket["sum_ms"] += float(summary.get("sum_ms", 0.0))
            bucket["min_ms"] = min(bucket["min_ms"], float(summary.get("min_ms", 0.0)))
            bucket["max_ms"] = max(bucket["max_ms"], float(summary.get("max_ms", 0.0)))
            for key in ("p50_ms", "p95_ms", "p99_ms"):
                bucket[key] = max(bucket[key], float(summary.get(key, 0.0)))
    for name, bucket in timings.items():
        if bucket["min_ms"] == float("inf"):
            bucket["min_ms"] = 0.0
        bucket["mean_ms"] = bucket["sum_ms"] / bucket["count"] if bucket["count"] else 0.0
    return {"uptime_s": uptime, "counters": counters, "gauges": gauges, "timings": timings}
