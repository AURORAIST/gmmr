"""Fail-closed measurement provenance; no CUDA or model imports."""

import hashlib
from pathlib import Path


def capture_sources(repo, native_python):
    """Snapshot runtime, all integration helpers, and native dependency sources.

    Read failures deliberately propagate: an unreadable dependency is not a
    reproducible baseline. Keep relative keys so different checkouts compare.
    """
    repo, native_python = Path(repo), Path(native_python)
    if not (native_python / "sglang").is_dir():
        raise ValueError("Native Python path must contain sglang")
    groups = {
        "runtime": (repo, list((repo / "memt_sglang").rglob("*.py"))),
        "drivers": (repo, list((repo / "tests/integration").glob("*.py"))),
        "native": (native_python, list((native_python / "sglang").rglob("*.py"))),
        "configuration": (
            repo,
            [repo / "pyproject.toml", *sorted((repo / "patches").glob("*.json")),
             *sorted((repo / "patches").glob("*.patch"))],
        ),
    }
    return {
        name: {
            str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)
        }
        for name, (base, paths) in groups.items()
    }


def changed_sources(before, after):
    changes = []
    for group in sorted(before.keys() | after.keys()):
        left, right = before.get(group, {}), after.get(group, {})
        changes.extend(
            f"{group}/{key}"
            for key in sorted(left.keys() | right.keys())
            if left.get(key) != right.get(key)
        )
    return changes


def assess_measurement(*, preflight, exit_code, samples, conflicts, errors,
                       before, after):
    changes = changed_sources(before, after)
    shared_preflight = bool(preflight["foreign_compute_processes"])
    reasons = []
    if exit_code != 0:
        reasons.append("driver_did_not_complete")
    if not samples:
        reasons.append("no_monitor_samples")
    if errors:
        reasons.append("monitor_error")
    if changes:
        reasons.append("source_changed")
    if any(not before.get(group) or not after.get(group)
           for group in ["runtime", "drivers", "native", "configuration"]):
        reasons.append("source_snapshot_incomplete")
    completed = not reasons
    if shared_preflight:
        reasons.append("foreign_gpu_preflight")
    if conflicts:
        reasons.append("foreign_gpu_runtime")
    shared = shared_preflight or bool(conflicts)
    return dict(
        measurement_completed=completed,
        performance_valid=completed and not shared,
        comparison_scope=(
            "shared_gpu_exploratory" if completed and shared
            else "isolated" if completed else "invalid"
        ),
        invalid_performance_reasons=reasons,
        changed_source_files=changes,
        inference_source_unchanged=before.get("runtime") == after.get("runtime"),
        all_sources_unchanged=not changes,
    )
