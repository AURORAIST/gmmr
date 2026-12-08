"""Paired GDN state-window transport microbenchmark (shared-GPU exploratory).

Measures the same forward with ``synchronous`` and ``stream_ordered`` transfers
on one pool each. Each block runs both arms back to back and the summary uses
per-block paired ratios, so slow blocks from a co-scheduled GPU inflate the
confidence interval instead of flipping the sign of the median.

This driver never claims controlled performance. A regression is only reported
when the paired ratio's bootstrap interval excludes 1.0.
"""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def find_gdn_report(value):
    """Return the first dict carrying GDN geometry (tensors + layer_ids)."""
    if isinstance(value, dict):
        if isinstance(value.get("layer_ids"), list) and isinstance(
            value.get("tensors"), list
        ):
            return value
        for item in value.values():
            found = find_gdn_report(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_gdn_report(item)
            if found is not None:
                return found
    return None


def cache_params(report, torch):
    tensors = report["tensors"]
    conv = [tuple(t["shape"][2:]) for t in tensors if t["name"].startswith("conv.")]
    temporal = next(
        (tuple(t["shape"][2:]) for t in tensors if t["name"] == "temporal"),
        tuple(tensors[-1]["shape"][2:]),
    )
    if not conv or not temporal:
        raise ValueError("State report does not contain GDN conv/temporal planes")
    return SimpleNamespace(
        shape=SimpleNamespace(conv=conv, temporal=temporal),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )


def bootstrap_interval(values, *, draws=2000, seed=0):
    if len(values) < 2:
        return [values[0], values[0]]
    generator = random.Random(seed)
    medians = sorted(
        statistics.median(generator.choices(values, k=len(values)))
        for _ in range(draws)
    )
    return [medians[int(0.025 * draws)], medians[int(0.975 * draws)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-python", required=True, type=Path)
    parser.add_argument("--state-report", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("/tmp/memt-transfer-benchmark.json"))
    parser.add_argument("--slots", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--size", type=int, default=25)
    parser.add_argument("--hbm-mib", type=int, default=32)
    parser.add_argument("--host-mib", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="Skip the identical-arm A/A pool used to estimate the shared-GPU noise floor",
    )
    args = parser.parse_args()
    if args.blocks < 2 or args.repeats < 1 or any(n <= 0 for n in args.slots):
        parser.error("--blocks >= 2, --repeats >= 1 and positive --slots are required")
    native = args.native_python.resolve()
    if not (native / "sglang").is_dir():
        parser.error("--native-python must contain the patched sglang tree")
    sys.path.insert(0, str(native))
    import torch
    from sglang.srt.model_executor.gdn_offload import GDNOffloadPool

    if not torch.cuda.is_available():
        parser.error("CUDA is required for the transfer microbenchmark")
    torch.set_num_threads(1)
    report = find_gdn_report(json.loads(args.state_report.read_text()))
    if report is None:
        parser.error("--state-report has no GDN geometry")
    params = cache_params(report, torch)
    layers = len(report["layer_ids"])

    modes = ["synchronous", "stream_ordered"]
    if not args.no_control:
        # Two identical synchronous pools estimate the shared-GPU noise floor.
        modes.append("synchronous_control")
    pools = {
        mode: GDNOffloadPool(
            size=args.size,
            cache_params=params,
            mamba_layer_ids=report["layer_ids"],
            device="cuda",
            hbm_bytes=args.hbm_mib << 20,
            host_bytes=args.host_mib << 20,
            transfer_mode="synchronous" if mode.endswith("_control") else mode,
        )
        for mode in modes
    }

    rows = []
    for count in args.slots:
        metadata = SimpleNamespace(
            mamba_cache_indices=torch.arange(1, count + 1, dtype=torch.int64),
            has_mamba_track_mask=False,
        )

        def forward(pool):
            pool.begin_forward()
            pool.prepare_slots(metadata)
            for local in range(pool.plan.layers):
                with pool.layer_context(local) as state:
                    for tensor in [*state.conv, state.temporal]:
                        tensor[1 : count + 1].add_(1)
            pool.end_forward(True)

        for pool in pools.values():
            for _ in range(2):
                forward(pool)
        blocks = []
        for block in range(args.blocks):
            order = modes[:]
            random.Random(args.seed + block).shuffle(order)
            result = {}
            for mode in order:
                pool = pools[mode]
                initial = pool.diagnostics()
                wall_ms, gpu_ms = [], []
                for _ in range(args.repeats):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    begun = time.perf_counter_ns()
                    forward(pool)
                    wall_ms.append((time.perf_counter_ns() - begun) / 1e6)
                    end.record()
                    end.synchronize()
                    gpu_ms.append(start.elapsed_time(end))
                final = pool.diagnostics()
                result[mode] = {
                    "median_ms": statistics.median(wall_ms),
                    "median_gpu_ms": statistics.median(gpu_ms),
                    "wall_ms": wall_ms,
                    "gpu_ms": gpu_ms,
                    "cpu_completion_fences": (
                        final["synchronous_layer_fences"]
                        + final["stream_ordered_fences"]
                    )
                    - (
                        initial["synchronous_layer_fences"]
                        + initial["stream_ordered_fences"]
                    ),
                    "h2d_bytes": final["h2d_bytes"] - initial["h2d_bytes"],
                    "d2h_bytes": final["d2h_bytes"] - initial["d2h_bytes"],
                }
            sync = result["synchronous"]
            for mode in modes:
                arm = result[mode]
                if arm["h2d_bytes"] != sync["h2d_bytes"] or arm["d2h_bytes"] != sync["d2h_bytes"]:
                    raise AssertionError("Transfer arms moved different byte counts")
                if mode == "stream_ordered":
                    if arm["cpu_completion_fences"] != args.repeats:
                        raise AssertionError("Ordered arm did not fence once per forward")
                elif arm["cpu_completion_fences"] != layers * args.repeats:
                    raise AssertionError("Synchronous arm did not fence once per layer")
            blocks.append({"block": block, "order": order, **result})

        canonical = [
            *pools["synchronous"].mamba_cache.conv,
            pools["synchronous"].mamba_cache.temporal,
        ]
        for mode in modes[1:]:
            other = [*pools[mode].mamba_cache.conv, pools[mode].mamba_cache.temporal]
            for left, right in zip(canonical, other, strict=True):
                if not torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
                    raise AssertionError("Transfer arms disagree on canonical state bytes")

        ratios = [
            block["stream_ordered"]["median_ms"] / block["synchronous"]["median_ms"]
            for block in blocks
        ]
        interval = bootstrap_interval(ratios, seed=args.seed)
        control_interval = None
        if "synchronous_control" in modes:
            control_ratios = [
                block["synchronous_control"]["median_ms"]
                / block["synchronous"]["median_ms"]
                for block in blocks
            ]
            control_interval = bootstrap_interval(control_ratios, seed=args.seed)
        if control_interval is None:
            verdict = (
                "regression"
                if interval[0] > 1.0
                else "improvement"
                if interval[1] < 1.0
                else "no_significant_difference"
            )
        elif interval[0] > max(control_interval[1], 1.0):
            verdict = "regression_beyond_aa_noise"
        elif interval[1] < min(control_interval[0], 1.0):
            verdict = "improvement_beyond_aa_noise"
        else:
            verdict = "inconclusive_noise_dominated"
        rows.append(
            {
                "active_slots": count,
                "layers": layers,
                "synchronous_median_ms": statistics.median(
                    block["synchronous"]["median_ms"] for block in blocks
                ),
                "ordered_median_ms": statistics.median(
                    block["stream_ordered"]["median_ms"] for block in blocks
                ),
                "paired_ratio_median": statistics.median(ratios),
                "paired_ratio_interval": interval,
                "ordered_faster_blocks": sum(1 for ratio in ratios if ratio < 1.0),
                "blocks": len(ratios),
                "aa_noise_ratio_interval": control_interval,
                "verdict": verdict,
            }
        )
        print(
            f"{count:>2} slots: {rows[-1]['synchronous_median_ms']:.3f} -> "
            f"{rows[-1]['ordered_median_ms']:.3f} ms, ratio "
            f"{rows[-1]['paired_ratio_median']:.3f} "
            f"[{interval[0]:.3f}, {interval[1]:.3f}], "
            f"A/A {control_interval}, {verdict}",
            flush=True,
        )

    document = {
        "kind": "gdn_state_window_transfer_microbenchmark",
        "formal_performance_claim": False,
        "comparison_scope": "shared_gpu_exploratory",
        "statistic": "median of per-block ordered/synchronous ratios",
        "aa_control": "synchronous_control" in modes,
        "verdict_rule": (
            "A transfer difference is only reported beyond the identical-arm "
            "A/A bootstrap interval; otherwise it is noise-dominated."
        ),
        "geometry": {
            "layers": layers,
            "size": args.size,
            "hbm_bytes": args.hbm_mib << 20,
            "host_bytes": args.host_mib << 20,
        },
        "blocks": args.blocks,
        "repeats": args.repeats,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
