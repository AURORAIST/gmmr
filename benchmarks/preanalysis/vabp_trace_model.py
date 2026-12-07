"""Deterministic pre-analysis model for VABP ready-window locality.

This is a trace model, NOT a GMMR runtime benchmark. It models one input
PageVersion per Tile, equal-sized Pages, an LRU resident set, and output
allocations reserved for each in-flight pipeline slot. It deliberately omits
allocator fragmentation, real PageResidencyManager transitions, CUDA Events,
DMA timing, and Scratch/workspace footprints.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import OrderedDict, deque


def effective_input_pages(
    *, pool_pages: int, residency_pages: int, pipeline_depth: int,
    output_pages_per_slot: int = 1,
) -> int:
    """Input Page capacity after reserving the maximum in-flight outputs."""
    pool_remainder = pool_pages - pipeline_depth * output_pages_per_slot
    return min(residency_pages, pool_remainder)


def fifo_uploads(trace: list[tuple[int, ...]], capacity: int) -> int:
    """Count cold PageVersion materializations for declaration-order LRU."""
    if capacity <= 0:
        raise ValueError("effective input capacity must be positive")
    cache: OrderedDict[int, None] = OrderedDict()
    uploads = 0
    for references in trace:
        for version in dict.fromkeys(references):
            if version in cache:
                cache.move_to_end(version)
                continue
            uploads += 1
            if len(cache) >= capacity:
                cache.popitem(last=False)
            cache[version] = None
    return uploads


def vabp_uploads(
    trace: list[tuple[int, ...]], *, capacity: int, ready_window: int,
    pipeline_depth: int, page_bytes: int = 1 << 20,
) -> dict:
    """Model the current min-missing-bytes selector and bounded pipeline.

    Resident PageVersions include both VALID and UPLOADING replicas. Ties are
    resolved by the current ready-window order. Active inputs cannot be evicted.
    When every current candidate is blocked, the oldest in-flight Tile retires
    and the same window is reconsidered, matching the pipeline's drain/replan
    behavior. This model assumes uniform Tile footprints, so it does not model
    the separate all-blocked-window/future-feasible-Tile limitation.
    """
    if capacity <= 0:
        raise ValueError("effective input capacity must be positive")
    if type(ready_window) is not int or ready_window <= 0:
        raise ValueError("ready_window must be a positive integer")
    if pipeline_depth not in (1, 2):
        raise ValueError("pipeline_depth must be 1 or 2")

    # PageVersion -> active in-flight lease count; insertion order is LRU order.
    cache: OrderedDict[int, int] = OrderedDict()
    pending: deque[tuple[int, ...]] = deque()
    ready: deque[tuple[int, tuple[int, ...]]] = deque()
    source = iter(enumerate(trace))
    for _ in range(min(ready_window, len(trace))):
        ready.append(next(source))

    uploads = 0
    selected_indices = []
    blocked_replans = 0

    def retire_oldest() -> None:
        versions = pending.popleft()
        for version in versions:
            cache[version] -= 1
            cache.move_to_end(version)

    def can_fit(references: tuple[int, ...]) -> bool:
        required = set(references)
        missing = sum(version not in cache for version in required)
        projected = len(cache) + missing
        evictable = sum(
            active == 0 and version not in required
            for version, active in cache.items()
        )
        excess = max(0, projected - capacity)
        return excess <= evictable

    while ready:
        eligible = [
            item for item in ready
            if can_fit(tuple(dict.fromkeys(item[1])))
        ]
        if not eligible:
            if pending:
                retire_oldest()
                blocked_replans += 1
                continue
            raise RuntimeError("all candidates in the current ready window are blocked")

        # All Pages have equal byte length: existing VALID/UPLOADING versions
        # have zero cost; missing versions cost page_bytes each.
        chosen = next(
            (
                item for item in eligible
                if all(version in cache for version in dict.fromkeys(item[1]))
            ),
            eligible[0],
        )
        index, references = chosen
        versions = tuple(dict.fromkeys(references))
        missing = [version for version in versions if version not in cache]

        while len(cache) + len(missing) > capacity:
            victim = next(
                (
                    version for version, active in cache.items()
                    if active == 0 and version not in versions
                ),
                None,
            )
            if victim is None:
                if pending:
                    retire_oldest()
                    blocked_replans += 1
                    break
                raise RuntimeError("no evictable PageVersion")
            del cache[victim]
        else:
            for version in versions:
                if version not in cache:
                    cache[version] = 0
                    uploads += 1
                cache[version] += 1
                cache.move_to_end(version)

            pending.append(versions)
            selected_indices.append(index)
            ready.remove(chosen)
            try:
                ready.append(next(source))
            except StopIteration:
                pass

            # The real pipeline retires the oldest flight immediately after
            # the depth-th launch, so at most depth-1 flights remain at selection.
            if len(pending) >= pipeline_depth:
                retire_oldest()

    while pending:
        retire_oldest()

    return {
        "uploads": uploads,
        "selected_indices": selected_indices,
        "blocked_replans": blocked_replans,
        "selection_changed_order": selected_indices != list(range(len(trace))),
    }


def build_traces(tile_count: int, seed: int) -> dict[str, list[tuple[int, ...]]]:
    if tile_count % 4:
        raise ValueError("tile_count must be divisible by four")
    grouped = [
        (version,)
        for version in range(4)
        for _ in range(tile_count // 4)
    ]
    rng = random.Random(seed)
    return {
        "cyclic": [(index % 4,) for index in range(tile_count)],
        "grouped": grouped,
        "random4": [(rng.randrange(4),) for _ in range(tile_count)],
        "unique": [(index,) for index in range(tile_count)],
    }


def run_model(
    *, tile_count: int = 64, seed: int = 20261207,
    pool_pages: int = 4, residency_pages: int = 3,
    windows: tuple[int, ...] = (2, 4, 8, 16),
) -> dict:
    traces = build_traces(tile_count, seed)
    rows = []
    capacities = {}

    for depth in (1, 2):
        capacity = effective_input_pages(
            pool_pages=pool_pages,
            residency_pages=residency_pages,
            pipeline_depth=depth,
        )
        capacities[str(depth)] = capacity
        for window in windows:
            for name, trace in traces.items():
                fifo = fifo_uploads(trace, capacity)
                live = vabp_uploads(
                    trace, capacity=capacity, ready_window=window,
                    pipeline_depth=depth,
                )
                rows.append({
                    "pipeline_depth": depth,
                    "effective_input_pages": capacity,
                    "ready_window": window,
                    "pattern": name,
                    "fifo_uploads": fifo,
                    "vabp_uploads": live["uploads"],
                    "upload_reduction_percent": round(
                        100 * (fifo - live["uploads"]) / fifo, 1
                    ) if fifo else 0.0,
                    "blocked_replans": live["blocked_replans"],
                    "selection_changed_order": live["selection_changed_order"],
                })

    # Separate capacity-fit negative control: four hot Pages fit in either
    # pipeline mode after reserving one output Page per in-flight slot.
    fit_pool_pages, fit_residency_pages = 6, 4
    fit_capacity = {
        str(depth): effective_input_pages(
            pool_pages=fit_pool_pages,
            residency_pages=fit_residency_pages,
            pipeline_depth=depth,
        )
        for depth in (1, 2)
    }
    fit_rows = []
    for depth in (1, 2):
        capacity = fit_capacity[str(depth)]
        trace = traces["cyclic"]
        live = vabp_uploads(
            trace, capacity=capacity, ready_window=8, pipeline_depth=depth
        )
        fit_rows.append({
            "pipeline_depth": depth,
            "effective_input_pages": capacity,
            "ready_window": 8,
            "pattern": "cyclic_hotset_fits",
            "fifo_uploads": fifo_uploads(trace, capacity),
            "vabp_uploads": live["uploads"],
        })

    # Guard the pre-analysis controls against accidental model drift.
    lookup = {
        (r["pipeline_depth"], r["ready_window"], r["pattern"]): r
        for r in rows
    }
    assert lookup[(1, 8, "cyclic")]["vabp_uploads"] == 6
    assert lookup[(2, 8, "cyclic")]["vabp_uploads"] == 10
    assert lookup[(2, 2, "cyclic")]["vabp_uploads"] == 64
    assert all(
        r["fifo_uploads"] == r["vabp_uploads"] == 4
        for r in rows if r["pattern"] == "grouped"
    )
    assert all(
        r["fifo_uploads"] == r["vabp_uploads"] == tile_count
        for r in rows if r["pattern"] == "unique"
    )
    assert all(
        r["fifo_uploads"] == r["vabp_uploads"] == 4
        for r in fit_rows
    )

    return {
        "schema": 1,
        "kind": "preanalysis_trace_model",
        "not_gmmr_runtime_validation": True,
        "assumptions": {
            "tile_count": tile_count,
            "page_bytes": 1 << 20,
            "input_pages_per_tile": 1,
            "output_pages_per_inflight_slot": 1,
            "pool_pages": pool_pages,
            "residency_pages": residency_pages,
            "effective_input_pages_by_pipeline_depth": capacities,
            "pipeline_depths": [1, 2],
            "ready_windows": list(windows),
            "random_seed": seed,
            "selection": "minimum missing PageVersion bytes; ready-order tie break",
            "residency": "LRU; VALID and UPLOADING versions both count as available",
        },
        "traces": {
            name: [refs[0] for refs in trace]
            for name, trace in traces.items()
        },
        "rows": rows,
        "capacity_fit_control": {
            "pool_pages": fit_pool_pages,
            "residency_pages": fit_residency_pages,
            "effective_input_pages_by_pipeline_depth": fit_capacity,
            "rows": fit_rows,
        },
        "limitations": [
            "Does not execute GMMR or CUDA.",
            "Does not model actual DevicePool allocation offsets or fragmentation.",
            "Does not model multiple input Pages, variable Tile footprints, Scratch, or workspace.",
            "Does not model physical DMA, Events, kernel duration, or wall-clock time.",
            "Assumes uniform Page sizes and one output Page per in-flight slot.",
            "Does not model the current all-blocked-window/future-feasible-Tile limitation.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--pool-pages", type=int, default=4)
    parser.add_argument("--residency-pages", type=int, default=3)
    parser.add_argument("--windows", default="2,4,8,16")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    report = run_model(
        tile_count=args.tiles,
        seed=args.seed,
        pool_pages=args.pool_pages,
        residency_pages=args.residency_pages,
        windows=tuple(int(item) for item in args.windows.split(",") if item),
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        from pathlib import Path
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {path}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
