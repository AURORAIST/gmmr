"""Run native HTTP measurements with explicit isolation and source provenance.

Reuse native_modes/e5_http for serving, warmup, window sweeps and correctness.
Shared GPU work requires explicit opt-in and is labelled exploratory.
This tool never stops unrelated work.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from benchmark_provenance import assess_measurement, capture_sources


def query(kind, fields, *, gpu="0"):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + gpu,
            f"--query-{kind}=" + ",".join(fields),
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        dict(zip(fields, [v.strip() for v in row.split(",")], strict=True))
        for row in result.splitlines()
        if row.strip()
    ]


def owned(pid, parent):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == parent:
            return True
        seen.add(pid)
        try:
            pid = int(
                Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
            )
        except (FileNotFoundError, ProcessLookupError):
            return False
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sglang-python-path", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--native-mode",
        default="eager",
        choices=[
            "eager",
            "query_chunks",
            "decode_overlap",
            "overlap",
            "prefill_graph",
            "decode_graph",
            "graphs",
            "hicache",
            "hicache_prefill_graph",
            "hicache_decode_graph",
            "hicache_graphs",
        ],
    )
    parser.add_argument("--length", choices=["short", "long"], default="short")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--document-tokens", type=int)
    parser.add_argument("--prompt-tokens", type=int)
    parser.add_argument("--window-graphs", action="store_true")
    parser.add_argument("--prefill-graph-tokens", type=int, nargs="+")
    parser.add_argument("--gdn-resident", action="store_true")
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-cycles", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--max-running-requests", type=int, default=16)
    parser.add_argument("--mamba-cache-slots", type=int)
    parser.add_argument("--auto-gdn-capacity", action="store_true")
    parser.add_argument("--gdn-transfer-mode", choices=["synchronous", "stream_ordered"], default="synchronous")
    parser.add_argument("--workload", choices=["mixed", "query_only", "commit_only"], default="mixed")
    parser.add_argument("--cache-phase", choices=["natural", "hot", "prewarmed"], default="natural")
    parser.add_argument("--slo-query-ms", type=float)
    parser.add_argument("--slo-commit-ms", type=float)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["resident", "512K", "1M", "2M", "4M"],
        choices=["resident", "512K", "1M", "2M", "4M"],
    )
    parser.add_argument("--port", type=int, default=30163)
    args = parser.parse_args()
    if args.mem_fraction_static is not None and not 0 < args.mem_fraction_static <= 1:
        parser.error("--mem-fraction-static must be finite and in (0, 1]")
    if "," in args.gpu or not args.gpu:
        parser.error("This benchmark requires exactly one GPU")
    if (
        not args.concurrency
        or any(c <= 0 or args.requests % c for c in args.concurrency)
        or len(set(args.concurrency)) != len(args.concurrency)
        or min(args.requests, args.repeats, args.warmup_cycles,
               args.max_tokens, args.max_running_requests) <= 0
    ):
        parser.error("Positive counts required; requests must be divisible by every concurrency")
    if args.gdn_transfer_mode != "synchronous" and args.gdn_resident:
        parser.error("Stream-ordered transfers require GDN offload")
    if args.auto_gdn_capacity and args.gdn_resident:
        parser.error("GDN auto capacity requires GDN offload")
    if args.native_mode.startswith("hicache") and args.gdn_resident:
        parser.error("Native HiCache requires GDN offload")
    if args.mamba_cache_slots is not None and args.mamba_cache_slots <= 0:
        parser.error("--mamba-cache-slots must be positive")
    if (
        args.native_mode
        in [
            "prefill_graph",
            "decode_graph",
            "graphs",
            "hicache_prefill_graph",
            "hicache_decode_graph",
            "hicache_graphs",
        ]
        and args.arms != ["resident"]
        and not args.window_graphs
    ):
        parser.error("Window Graph measurements require --window-graphs")
    if args.window_graphs and args.native_mode not in {
        "prefill_graph", "decode_graph", "graphs", "hicache_prefill_graph", "hicache_decode_graph", "hicache_graphs"
    }:
        parser.error("--window-graphs requires a Graph execution mode")
    args.output.mkdir(parents=True, exist_ok=False)
    preflight = dict(
        started_unix=time.time(),
        passed=False,
        foreign_compute_processes=query(
            "compute-apps", ["pid", "process_name", "used_gpu_memory"], gpu=args.gpu
        ),
        gpu=args.gpu,
    )
    preflight["isolated"] = not preflight["foreign_compute_processes"]
    preflight["passed"] = preflight["isolated"] or args.allow_shared_gpu
    preflight["allow_shared_gpu"] = args.allow_shared_gpu
    (args.output / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    if not preflight["passed"]:
        raise SystemExit(
            "GPU is occupied; benchmark was not started. See preflight.json."
        )
    repo = Path(__file__).resolve().parents[2]
    source = args.sglang_python_path.resolve()

    initial_sources = capture_sources(repo, source)
    (args.output / "sources-before.json").write_text(
        json.dumps(initial_sources, indent=2) + "\n"
    )
    command = [
        sys.executable,
        str(repo / "tests/integration/native_modes.py"),
        "--native-mode",
        args.native_mode,
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--sglang-python-path",
        str(source),
        "--output",
        str(args.output.resolve() / "http"),
        "--port",
        str(args.port),
        "--gpu",
        args.gpu,
        "--state-provider-mode",
        "native",
        "--enable-gdn-state-provider",
        "--arms",
        *args.arms,
        "--concurrency",
        *map(str, args.concurrency),
        "--requests",
        str(args.requests),
        "--repeats",
        str(args.repeats),
        "--warmup-cycles",
        str(args.warmup_cycles),
        "--max-tokens",
        str(args.max_tokens),
        "--max-running-requests",
        str(args.max_running_requests),
        "--workload",
        args.workload,
        "--cache-phase",
        args.cache_phase,
        "--native-round-stats",
    ]
    if not args.gdn_resident:
        command.append("--gdn-state-offload")
    for flag, value in [("--slo-query-ms", args.slo_query_ms), ("--slo-commit-ms", args.slo_commit_ms)]:
        if value is not None:
            command += [flag, str(value)]
    command += ["--gdn-transfer-mode", args.gdn_transfer_mode]
    if args.auto_gdn_capacity:
        command.append("--auto-gdn-capacity")
    if args.mamba_cache_slots is not None:
        command += ["--mamba-cache-slots", str(args.mamba_cache_slots)]
    if args.mem_fraction_static is not None:
        command += ["--mem-fraction-static", str(args.mem_fraction_static)]
    if args.prefill_graph_tokens is not None:
        command += ["--prefill-graph-tokens", *map(str, args.prefill_graph_tokens)]
    if args.window_graphs:
        command.append("--window-graphs")
    if args.length == "long":
        command += [
            "--document-tokens",
            str(args.document_tokens or 2048),
            "--prompt-tokens",
            str(args.prompt_tokens or 4096),
            "--whole-document-commit",
            "--hbm-bytes",
            "1342177280",
            "--matrix-max-tokens",
            "8192",
            "--max-prefill-tokens",
            "8192",
            "--prefill-max-requests",
            "16",
            "--context-length",
            "16384",
        ]
    else:
        command += [
            "--document-tokens",
            str(args.document_tokens or 64),
            "--prompt-tokens",
            str(args.prompt_tokens or 64),
        ]
    samples, conflicts, errors = [], [], []
    finished = threading.Event()
    process = subprocess.Popen(
        command, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}
    )

    def monitor():
        while not finished.is_set():
            try:
                apps = query(
                    "compute-apps", ["pid", "process_name", "used_gpu_memory"],
                    gpu=args.gpu,
                )
                for app in apps:
                    if (
                        not owned(int(app["pid"]), process.pid)
                        and Path(f"/proc/{app['pid']}").exists()
                    ):
                        conflicts.append(dict(time=time.time(), process=app))
                samples.append(
                    dict(
                        time=time.time(),
                        processes=apps,
                        gpu=query(
                            "gpu",
                            [
                                "uuid",
                                "name",
                                "memory.used",
                                "utilization.gpu",
                                "temperature.gpu",
                                "clocks.sm",
                                "power.draw",
                            ],
                            gpu=args.gpu,
                        ),
                    )
                )
            except Exception as error:
                errors.append(repr(error))
            finished.wait(1)

    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        code = process.wait()
    finally:
        finished.set()
        thread.join()

        try:
            final_sources = capture_sources(repo, source)
        except Exception as error:
            errors.append("Final source snapshot failed: " + repr(error))
            final_sources = {}
        (args.output / "sources-after.json").write_text(
            json.dumps(final_sources, indent=2) + "\n"
        )
        assessment = assess_measurement(
            preflight=preflight, exit_code=process.returncode, samples=samples,
            conflicts=conflicts, errors=errors, before=initial_sources,
            after=final_sources,
        )
        paths = [
            "model_executor/state_provider.py",
            "model_executor/gdn_offload.py",
            "mem_cache/state_pool.py",
            "mem_cache/state_pool_bridge.py",
        ]
        provenance = dict(
            command=command,
            exit_code=process.returncode,
            samples=samples,
            foreign_compute_processes=conflicts,
            monitor_errors=errors,
            **assessment,
            source_sha256={n: initial_sources["native"]["sglang/srt/" + n] for n in paths},
            inference_source_sha256=initial_sources["runtime"],
            e5_driver_sha256=initial_sources["drivers"]["tests/integration/e5_http.py"],
            sources_before="sources-before.json",
            sources_after="sources-after.json",
            gpu=args.gpu,
            peak_notes="Torch peaks include startup/warmup; NVML samples are not exact transient peaks.",
        )
        (args.output / "gpu-monitor.json").write_text(
            json.dumps(provenance, indent=2) + "\n"
        )
    if (
        code
        or (not assessment["performance_valid"] and not args.allow_shared_gpu)
        or errors
        or not samples
        or not assessment["measurement_completed"]
    ):
        raise SystemExit("Benchmark is invalid; see gpu-monitor.json.")


if __name__ == "__main__":
    main()
