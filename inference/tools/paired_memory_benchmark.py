"""Plan/run alternating A/B native-memory trials with fixed-seed repetitions.

Unrecognized arguments are forwarded to native_benchmark.py for both arms.
Source identity and correctness are checked independently of timing benefits.
This tool reports a performance subset, never overall upstream readiness.
"""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


def paired_effect(before, after, *, lower_is_better, confidence=.95):
    """Exact distribution-free one-sided median bound on paired effects.

    Replicate medians are the samples, not individual requests in one run.
    The sign-test bound uses the largest admissible order statistic; no normal
    approximation, fitted noise model or additional experiment seeds are used.
    """
    if len(before) != len(after) or not before or not .5 < confidence < 1:
        raise ValueError("Aligned nonempty pairs and a valid confidence are required")
    if any(not math.isfinite(v) or v <= 0 for v in before + after):
        raise ValueError("Timing/throughput values must be finite and positive")
    effects = [1 - b / a if lower_is_better else b / a - 1
               for a, b in zip(before, after, strict=True)]
    n = len(effects)
    order = 0
    coverage = None
    for k in range(1, n + 1):
        probability = sum(math.comb(n, j) for j in range(k)) / 2**n
        if probability <= 1 - confidence:
            order, coverage = k, 1 - probability
        else:
            break
    lower_bound = sorted(effects)[order - 1] if order else None
    positives = sum(e > 0 for e in effects)
    return dict(
        pairs=n, effects=effects, median_effect=statistics.median(effects),
        one_sided_median_lower_bound=lower_bound, confidence_at_least=coverage,
        sign_test_p=sum(math.comb(n, j) for j in range(positives, n + 1)) / 2**n,
        significantly_positive=lower_bound is not None and lower_bound > 0,
    )


def read(path):
    return json.loads(path.read_text())


def checkpoint_manifest(directory):
    """Stream model/tokenizer digests without materializing weights in RAM."""
    suffixes = {".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken"}
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in suffixes and ".cache" not in path.parts:
            with path.open("rb") as stream:
                result[str(path.relative_to(directory))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not result or "config.json" not in result:
        raise ValueError("Local checkpoint/config artifacts must be available")
    return result


def fingerprint(output, arm):
    """Reject different work/seed/KV/capacity even if output text happens to agree."""
    import re

    d = read(output / "http/results.json")
    command = d["commands"][arm]

    def option(name):
        positions = [i for i, value in enumerate(command) if value == name]
        return command[positions[-1] + 1] if positions else None

    limits = re.findall(
        r"max_total_num_tokens=(\d+),[^\n]*max_running_requests=(\d+),",
        (output / f"http/{arm}.log").read_text(),
    )
    if not limits:
        raise ValueError("Actual native KV and running limits were not recorded")
    if any(option(key) is None for key in ["--random-seed", "--dtype", "--attention-backend", "--mamba-ssm-dtype"]):
        raise ValueError("Seed, precision or backend metadata is missing")
    return dict(
        identity={k: d["identities"][arm][k] for k in
                  ["config_sha256", "memt_checkpoint_id", "sglang_version"]},
        workload={k: d[k] for k in ["workload", "cache_phase", "numerics_tier",
                                   "whole_document_commit", "max_new_tokens"]},
        native_limits=limits[-1],
        native_pools=d["native_state_reports"][arm][0]["state_providers"]["native_pools"],
        options={key: option(key) for key in ["--random-seed", "--dtype",
                 "--attention-backend", "--linear-attn-backend", "--mamba-ssm-dtype", "--context-length",
                 "--max-prefill-tokens", "--prefill-max-requests", "--mem-fraction-static",
                 "--max-mamba-cache-size", "--matrix-hbm-bytes", "--matrix-host-bytes",
                 "--matrix-window-bytes", "--gdn-offload-hbm-bytes", "--gdn-offload-host-bytes"]},
        levels=[{k: level[k] for k in ["concurrency", "document_tokens", "prompt_tokens"]}
                for level in d["arms"][arm]],
    )



def transfer_mode(result, arm):
    pool = result["native_state_reports"][arm][0].get("gdn_offload", {})
    return pool.get("transfer_mode", "synchronous")


def declared_transfer_modes(plan):
    result = {}
    for command in plan:
        if "--output" in command:
            path = str(Path(command[command.index("--output") + 1]).resolve())
            result[path] = command[command.index("--gdn-transfer-mode") + 1] if "--gdn-transfer-mode" in command else "synchronous"
    return result


def analyze(output, plan, *, min_pairs, threshold):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests/integration"))
    from e5_http import compare

    declared = declared_transfer_modes(plan)
    pairs = []
    isolated = True
    sources = {}
    for index in range(min_pairs):
        paths = {side: output / f"pair-{index:02}-{side}" for side in ["A", "B"]}
        results = {side: read(path / "http/results.json") for side, path in paths.items()}
        for side, path in paths.items():
            monitor = read(path / "gpu-monitor.json")
            if not monitor["measurement_completed"] or not monitor["all_sources_unchanged"]:
                raise ValueError("Incomplete or changed source in paired trial")
            isolated &= monitor["performance_valid"]
            current = read(path / "sources-before.json")
            if side in sources and current != sources[side]:
                raise ValueError("An arm's sources changed between paired repetitions")
            sources[side] = current
        if set(results["A"]["arms"]) != set(results["B"]["arms"]):
            raise ValueError("Baseline and candidate cover different arms")
        for group in ["runtime", "drivers", "configuration"]:
            if sources["A"][group] != sources["B"][group]:
                raise ValueError("Native-only comparison requires identical runtime and drivers")
        for arm in results["A"]["arms"]:
            for side in ["A", "B"]:
                expected_mode = declared.get(str(paths[side].resolve()), "synchronous")
                if transfer_mode(results[side], arm) != expected_mode:
                    raise ValueError("Requested transfer mode differs from actual native pool")
            if fingerprint(paths["A"], arm) != fingerprint(paths["B"], arm):
                raise ValueError("Different model, workload or effective capacities")
            check = compare({"resident": results["A"]["arms"][arm],
                             "candidate": results["B"]["arms"][arm]})["candidate"]
            if not all(check.values()):
                raise ValueError("Output or published-state mismatch")
        pairs.append(results)
    metrics = []
    for arm, levels in pairs[0]["A"]["arms"].items():
        for position, level in enumerate(levels):
            applicable = [pairs[0]["A"]["primary_throughput_metric"], "cycle_ms_p95"]
            workload = pairs[0]["A"]["workload"]
            if workload != "commit_only":
                applicable += ["query_ttft_ms_p95", "query_ms_p95", "itl_ms_p95"]
            if workload != "query_only":
                applicable.append("commit_ms_p95")
            for metric in applicable:
                if any(r.get(metric) is None for pair in pairs for side in ["A", "B"]
                       for r in pair[side]["arms"][arm][position]["records"]):
                    raise ValueError("Applicable timing metric is unavailable: " + metric)
                values = {side: [statistics.median(r[metric] for r in pair[side]["arms"][arm][position]["records"])
                                 for pair in pairs] for side in ["A", "B"]}
                effect = paired_effect(values["A"], values["B"], lower_is_better="per_s" not in metric)
                metrics.append(dict(arm=arm, concurrency=level["concurrency"], metric=metric,
                                    **effect, target_met=effect["median_effect"] >= threshold
                                    and effect["significantly_positive"]))
    return dict(completed=True, isolated=isolated, exact=True, metrics=metrics,
                paired_timing_subset_passed=isolated and all(m["target_met"] for m in metrics),
                overall_goal_achieved=False,
                limits=["Timing subset only; quality, resources, p99 sample size, soak and upstream gates remain separate.",
                        "SSE events must advance one token for ITL; absent/zero applicable values fail rather than silently dropping a metric."],
                run_plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-sglang-python", required=True, type=Path)
    parser.add_argument("--candidate-sglang-python", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--baseline-mode", default="hicache")
    parser.add_argument("--candidate-mode", default="hicache")
    parser.add_argument("--baseline-window-graphs", action="store_true")
    parser.add_argument("--candidate-window-graphs", action="store_true")
    parser.add_argument("--baseline-transfer-mode", choices=["synchronous", "stream_ordered"], default="synchronous")
    parser.add_argument("--candidate-transfer-mode", choices=["synchronous", "stream_ordered"], default="synchronous")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args, rest = parser.parse_known_args()
    if args.pairs < 5:
        parser.error("At least five fixed-seed paired repetitions required")
    if any(flag in rest for flag in ["--sglang-python-path", "--native-mode", "--gdn-transfer-mode"]):
        parser.error("Set arm-specific paths/modes using the paired driver options")
    repo = Path(__file__).resolve().parents[1]
    contract_path = repo / "benchmarks/memory_optimization.json"
    contract_bytes = contract_path.read_bytes()
    contract = json.loads(contract_bytes)
    if args.pairs < contract["measurement"]["min_paired_blocks"]:
        parser.error("Pair count is below the preregistered template minimum")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint.expanduser().resolve()
    initial_checkpoint = checkpoint_manifest(checkpoint)
    plan = []
    for index in range(args.pairs):
        for side in (["A", "B"] if index % 2 == 0 else ["B", "A"]):
            source = args.baseline_sglang_python if side == "A" else args.candidate_sglang_python
            mode = args.baseline_mode if side == "A" else args.candidate_mode
            transfer = args.baseline_transfer_mode if side == "A" else args.candidate_transfer_mode
            window_graphs = args.baseline_window_graphs if side == "A" else args.candidate_window_graphs
            plan.append([sys.executable, str(repo / "tests/integration/native_benchmark.py"),
                         "--output", str((args.output / f"pair-{index:02}-{side}").resolve()),
                         "--checkpoint", str(checkpoint),
                         "--sglang-python-path", str(source.resolve()), "--native-mode", mode,
                         "--gdn-transfer-mode", transfer,
                         *(["--window-graphs"] if window_graphs else []), *rest])
    own_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output / "plan.json").write_text(json.dumps(dict(
        commands=plan, driver_sha256=own_hash,
        contract_sha256=hashlib.sha256(contract_bytes).hexdigest(),
        preregistered_contract=contract,
        checkpoint_sha256=initial_checkpoint,
    ), indent=2) + "\n")
    if args.dry_run:
        print("Saved alternating A/B plan; no servers or experiments started.")
        return
    for command in plan:
        subprocess.run(command, cwd=repo, check=True)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != own_hash:
        raise RuntimeError("Paired orchestration source changed during measurement")
    if contract_path.read_bytes() != contract_bytes:
        raise RuntimeError("Preregistered acceptance template changed during measurement")
    if checkpoint_manifest(checkpoint) != initial_checkpoint:
        raise RuntimeError("Checkpoint or tokenizer changed during measurement")
    result = analyze(args.output, plan, min_pairs=args.pairs,
                     threshold=contract["targets"]["strict_performance_metric_min_improvement"])
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Timing subset passed:", result["paired_timing_subset_passed"])


if __name__ == "__main__":
    main()
