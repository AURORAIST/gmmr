"""Benchmark real MemT commit/publish + streaming queries over isolated HTTP.

Example (from inference, with the server environment activated)::

    PYTHONPATH=. python tests/integration/e5_http.py --checkpoint /path/to/checkpoint \
        --output /path/to/evidence/e5

Resident and 512KiB/1MiB/2MiB/4MiB windows use identical serving settings.
Strict numerics are the default for the exactness gate. --numerics fast measures
the normal arithmetic profile; any observed mismatch still fails that gate.
Each client owns a session and repeatedly commits a document, publishes it,
then queries that memory. Two commit permits model the declared candidate
capacity; their queue time is included in end-to-end throughput and cycle TTFT.
Only processes and sessions created by this program are stopped or closed.
"""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from memt_sglang.client import NativeClient, load_chat_format
from memt_sglang.protocol import MemoryRequest
from memt_sglang.runtime.server.sse import SSEDecoder

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = {
    "resident": 0,
    "512K": 512 << 10,
    "1M": 1 << 20,
    "2M": 2 << 20,
    "4M": 4 << 20,
}
HBM = 16 << 20
HOST = 512 << 20


def percentile(values, fraction):
    """Nearest-rank percentile, including the maximum for small p95 samples."""
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def get_metrics(url):
    with urlopen(url + "/memt/metrics", timeout=60) as response:
        raw = response.read().decode()
    values = {}
    for line in raw.splitlines():
        if line and not line.startswith("#"):
            key, value = line.rsplit(" ", 1)
            values[key] = float(value)
    return raw, values


def native_round_snapshot(args):
    if not args.native_round_stats:
        return None
    info = NativeClient(args.url)._http("/server_info", None)
    return [
        {
            key: state[key]
            for key in ("state_providers", "gdn_offload", "memory_usage")
            if key in state
        }
        for state in info["internal_states"]
    ]


def metric(values, name):
    return sum(value for key, value in values.items() if key.split("{")[0] == name)


def stop(process):
    # The launcher may exit before its scheduler, so always fence the group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def launch(args, arm, state_directory, log):
    command = [
        sys.executable,
        "-m",
        "memt_sglang.launch",
        "--model-path",
        str(args.checkpoint),
        "--state-layout",
        "paged",
        "--state-provider-mode",
        args.state_provider_mode,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--state-directory",
        str(state_directory),
        "--tp-size",
        "1",
        "--ep",
        "1",
        "--dp-size",
        "1",
        "--max-sessions-per-rank",
        "16",
        "--max-inflight-commits-per-rank",
        "2",
        "--min-kv-tokens",
        "2048",
        "--max-total-tokens",
        "65536",
        "--max-running-requests",
        str(args.max_running_requests),
        "--max-prefill-tokens",
        str(args.max_prefill_tokens),
        # Bound native prefill batching equally in all arms.
        "--prefill-max-requests",
        str(args.prefill_max_requests),
        "--context-length",
        str(args.context_length),
        "--mem-fraction-static",
        "0.35",
        "--random-seed",
        "42",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "triton",
        "--sampling-backend",
        "pytorch",
        "--linear-attn-backend",
        "triton",
        "--mamba-ssm-dtype",
        "float32",
        "--moe-runner-backend",
        "triton",
        "--disable-custom-all-reduce",
        "--stream-interval",
        "1",
    ]
    if WINDOWS[arm]:
        command += [
            "--matrix-hbm-bytes",
            str(args.hbm_bytes),
            "--matrix-host-bytes",
            str(args.host_bytes),
            "--matrix-window-bytes",
            str(WINDOWS[arm]),
            "--matrix-buffers",
            "1",
        ]
        if args.matrix_max_tokens is not None:
            command += ["--matrix-max-tokens", str(args.matrix_max_tokens)]
    if args.enable_gdn_state_provider:
        command.append("--enable-gdn-state-provider")
    if args.gdn_state_provider_audit:
        command.append("--gdn-state-provider-audit")
    if args.gdn_state_offload:
        command.extend(
            [
                "--gdn-state-offload",
                "--gdn-offload-hbm-bytes",
                str(args.gdn_offload_hbm_bytes),
                "--gdn-offload-host-bytes",
                str(args.gdn_offload_host_bytes),
            ]
        )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [str(ROOT)]
            + (
                [str(args.sglang_python_path.resolve())]
                if args.sglang_python_path
                else []
            )
        ),
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES=args.gpu,
        HF_HUB_OFFLINE="1",
        MEMT_NUMERICS=args.numerics,
    )
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get(
        "LD_LIBRARY_PATH", ""
    )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"{arm} exited during startup; see server log")
            try:
                with urlopen(args.url + "/health", timeout=2) as response:
                    if response.status == 200:
                        return process, command
            except (URLError, TimeoutError):
                pass
            time.sleep(0.5)
        raise TimeoutError(f"{arm} did not start; see server log")
    except BaseException:
        stop(process)
        raise


def stream_query(url, session, lease, ids, max_tokens):
    memory = MemoryRequest(session, "query", uuid4().hex)
    payload = {
        "rid": memory.rid,
        "memt_lease": lease,
        "input_ids": list(ids),
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_tokens,
            "ignore_eos": False,
            "skip_special_tokens": False,
        },
        "stream": True,
    }
    request = Request(
        url + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    arrivals, counts, result, done = [], [], None, False
    decoder = SSEDecoder()
    with urlopen(request, timeout=600) as response:
        for line in response:
            for data in decoder.feed(line):
                if data == "[DONE]":
                    done = True
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"Streaming query failed: {event}")
                meta = event.get("meta_info", {})
                if meta.get("id") != memory.rid:
                    raise RuntimeError("Query RID mismatch")
                count = meta.get("completion_tokens")
                if type(count) is not int or count < (counts[-1] if counts else 0):
                    raise RuntimeError("Missing/nonmonotonic server token count")
                if count > (counts[-1] if counts else 0):
                    arrivals.append(time.perf_counter())
                    counts.append(count)
                result = event
    decoder.finish()
    finished = time.perf_counter()
    if (
        not done
        or result is None
        or not arrivals
        or result["meta_info"].get("finish_reason", {}).get("type")
        not in {"stop", "length"}
    ):
        raise RuntimeError("Query stream lacked successful terminal acknowledgement")
    # A count jump is observable only as a group; never invent per-token arrivals.
    single_token = counts == list(range(1, counts[-1] + 1))
    intervals = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
    return {
        "ttft_ms": (arrivals[0] - started) * 1000,
        "query_ms": (finished - started) * 1000,
        "tokens": counts[-1],
        "single_token_events": single_token,
        "itl_ms": intervals if single_token else [],
        "text": result["text"],
        "output_ids": result.get("output_ids", []),
        "finish_reason": result["meta_info"]["finish_reason"],
    }


def check_rejections(args, identity):
    """Oversized query/commit must fail before execution and leave a usable session."""
    admission = identity.get("streaming_admission")
    if not admission:
        return None
    limit = admission["max_input_tokens_per_request"]
    client = NativeClient(args.url, timeout=600)
    session = client.create_session(f"reject-{uuid4().hex}")
    results = {}
    try:
        with client.lease(session) as lease:
            for operation in ("query", "commit"):
                transaction = uuid4().hex if operation == "commit" else None
                if transaction:
                    client.control(
                        session, "begin", lease=lease, transaction=transaction
                    )
                memory = MemoryRequest(
                    session,
                    operation,
                    uuid4().hex,
                    length=limit + 1 if transaction else None,
                )
                payload = dict(
                    rid=memory.rid,
                    memt_lease=lease,
                    memt_transaction=transaction,
                    input_ids=[1] * (limit + 1),
                    stream=False,
                    sampling_params=dict(
                        temperature=0, max_new_tokens=0 if transaction else 1
                    ),
                )
                request = Request(
                    args.url + "/generate",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urlopen(request, timeout=60) as response:
                        raise RuntimeError(
                            f"Oversized {operation} accepted: {response.status}"
                        )
                except HTTPError as error:
                    body = error.read().decode()
                    if error.code != 400 or "input/workspace limit" not in body:
                        raise RuntimeError(
                            f"Unexpected rejection: {error.code}: {body}"
                        ) from error
                    results[operation] = dict(status=error.code, message=body)
                finally:
                    if transaction:
                        client.control(
                            session, "abort", lease=lease, transaction=transaction
                        )
            # A rejected prepare must neither kill the worker nor leave busy/uncertain state.
            stream_query(args.url, session, lease, (1,), 1)
            results["same_session_query_after_rejection"] = True
    finally:
        client.close(session)
    return results


def exercise(args, client, session, document_ids, prompt_ids, permits, cycles, index):
    records = []
    with client.lease(session) as lease:
        for cycle in range(cycles):
            started = time.perf_counter()
            with permits:
                admitted = time.perf_counter()
                # Includes begin, write acknowledgement and publication over HTTP.
                client.commit(session, document_ids, lease=lease)
            published = time.perf_counter()
            record = stream_query(args.url, session, lease, prompt_ids, args.max_tokens)
            record.update(
                client=index,
                cycle=cycle,
                commit_queue_ms=(admitted - started) * 1000,
                commit_ms=(published - admitted) * 1000,
                cycle_ttft_ms=(published - started) * 1000 + record["ttft_ms"],
                cycle_ms=(time.perf_counter() - started) * 1000,
            )
            records.append(record)
    return records


def check_cancellation(args, formatting, directory):
    """Disconnect an active stream, then verify state and same-session reuse."""
    client = NativeClient(args.url, timeout=600)
    session = client.create_session(f"cancel-{uuid4().hex}")
    try:
        with client.lease(session) as lease:
            client.commit(
                session,
                formatting.document("Alice's favorite color is blue."),
                lease=lease,
            )
        before = state_hash(client, session, directory, formatting.encoding)
        with client.lease(session) as lease:
            memory = MemoryRequest(session, "query", uuid4().hex)
            payload = dict(
                rid=memory.rid,
                memt_lease=lease,
                stream=True,
                input_ids=list(
                    formatting.prompt(
                        [{"role": "user", "content": "Count from 1 to 1000."}]
                    )
                ),
                sampling_params=dict(
                    temperature=0, min_new_tokens=64, max_new_tokens=256
                ),
            )
            request = Request(
                args.url + "/generate",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            observed = None
            with urlopen(request, timeout=60) as response:
                decoder = SSEDecoder()
                for line in response:
                    for event in decoder.feed(line):
                        if event == "[DONE]":
                            raise RuntimeError(
                                "Cancellation stream ended before disconnect"
                            )
                        sample = json.loads(event)
                        meta = sample.get("meta_info", {})
                        if (
                            meta.get("completion_tokens", 0) > 0
                            and meta.get("finish_reason") is None
                        ):
                            observed = meta["completion_tokens"]
                            break
                    if observed is not None:
                        break
            if observed is None:
                raise RuntimeError(
                    "No active generated token before stream cancellation"
                )
            deadline = time.monotonic() + 30
            while True:
                status = client.control(session, "inspect")
                if not status["busy"]:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Cancelled session did not retire: {status}")
                time.sleep(0.1)
            if status.get("uncertain"):
                raise RuntimeError(
                    f"Cancelled session requires unexpected recovery: {status}"
                )
            stream_query(args.url, session, lease, payload["input_ids"], 1)
        after = state_hash(client, session, directory, formatting.encoding)
        if before != after:
            raise RuntimeError("Cancelled read-only query changed published state")
        return dict(
            disconnected_after_completion_tokens=observed,
            same_session_reused=True,
            published_state_unchanged=True,
        )
    finally:
        client.close(session)


def summarize(records, wall):
    intervals = [value for r in records for value in r["itl_ms"]]
    return {
        "requests": len(records),
        "tokens": sum(r["tokens"] for r in records),
        "wall_s": wall,
        "tokens_per_s": sum(r["tokens"] for r in records) / wall,
        "all_single_token_events": all(r["single_token_events"] for r in records),
        "query_ttft_ms_p50": statistics.median(r["ttft_ms"] for r in records),
        "query_ttft_ms_p95": percentile([r["ttft_ms"] for r in records], 0.95),
        "cycle_ttft_ms_p95": percentile([r["cycle_ttft_ms"] for r in records], 0.95),
        "commit_ms_p95": percentile([r["commit_ms"] for r in records], 0.95),
        "itl_ms_p95": percentile(intervals, 0.95) if intervals else None,
    }


def state_hash(client, session, directory, encoding):
    from safetensors.torch import load_file

    with client.lease(session) as lease:
        result = client.control(
            session,
            "export",
            lease=lease,
            file=session + ".safetensors",
            encoding=encoding,
        )
    path = directory / result["file"]
    tensors = load_file(str(path))
    digest = {
        key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
        for key, value in tensors.items()
    }
    path.unlink()
    if not digest:
        raise RuntimeError("No materialized memory after measured commits")
    return digest


def run_level(args, arm, level, directory, formatting):
    permits = threading.Semaphore(2)
    # Each worker has its own client and persistent session; no concurrent reuse.
    clients, sessions, records, hashes = [], [], [], []
    colors = (
        "turquoise",
        "orange",
        "blue",
        "green",
        "red",
        "purple",
        "yellow",
        "pink",
        "brown",
        "white",
        "black",
        "gray",
        "gold",
        "silver",
        "violet",
        "indigo",
    )
    documents = [
        formatting.document(
            f"Alice lives in Shanghai. Her favorite color is {colors[index]}."
        )
        for index in range(level)
    ]
    prompt = formatting.prompt(
        [
            {
                "role": "user",
                "content": "What is Alice's favorite color? Answer in one sentence.",
            }
        ]
    )
    if args.document_tokens:
        documents = [
            pad_input(document, args.document_tokens) for document in documents
        ]
    if args.prompt_tokens:
        prompt = pad_input(prompt, args.prompt_tokens)
    try:
        for index in range(level):
            client = NativeClient(args.url, timeout=600)
            clients.append(client)
            sessions.append(client.create_session(f"e5-{uuid4().hex}"))
        with ThreadPoolExecutor(max_workers=level) as pool:
            # Warm the actual concurrency and memory path, not just two chats.
            futures = [
                pool.submit(
                    exercise,
                    args,
                    client,
                    session,
                    documents[index],
                    prompt,
                    permits,
                    args.warmup_cycles,
                    index,
                )
                for index, (client, session) in enumerate(zip(clients, sessions))
            ]
            for future in futures:
                future.result()
            for repeat in range(args.repeats):
                if not args.continuous or repeat == 0:
                    for client, session in zip(clients, sessions):
                        client.reset(session)
                before_raw, before = get_metrics(args.url)
                native_before = native_round_snapshot(args)
                started = time.perf_counter()
                futures = [
                    pool.submit(
                        exercise,
                        args,
                        client,
                        session,
                        documents[index],
                        prompt,
                        permits,
                        args.requests // level,
                        index,
                    )
                    for index, (client, session) in enumerate(zip(clients, sessions))
                ]
                samples = [sample for future in futures for sample in future.result()]
                wall = time.perf_counter() - started
                native_after = native_round_snapshot(args)
                after_raw, after = get_metrics(args.url)
                delta = {
                    key: after.get(key, 0) - before.get(key, 0)
                    for key in before.keys() | after.keys()
                }
                commits = sum(
                    value
                    for key, value in delta.items()
                    if key.startswith("memt_forward_total{")
                    and re.search(r'commits="[1-9][0-9]*"', key)
                )
                if metric(delta, "memt_forward_tokens_total") <= 0 or commits <= 0:
                    raise RuntimeError("Measured load did not execute MemT commits")
                if WINDOWS[arm] and (
                    metric(delta, "memt_ledger_h2d_bytes") <= 0
                    or metric(delta, "memt_ledger_d2h_bytes") <= 0
                    or metric(after, "memt_matrix_gpu_window_bytes") != WINDOWS[arm]
                ):
                    raise RuntimeError("Window path was not exercised as configured")
                if WINDOWS[arm] and (
                    metric(after, "memt_matrix_gpu_window_bytes")
                    + metric(after, "memt_matrix_workspace_peak_bytes")
                    > args.hbm_bytes
                ):
                    raise RuntimeError("Measured workspace exceeds HBM ticket")
                record = dict(
                    arm=arm,
                    concurrency=level,
                    repeat=repeat,
                    **summarize(samples, wall),
                    metrics_delta=delta,
                    metrics_after=after,
                    samples=samples,
                )
                records.append(record)
                if native_before is not None:
                    record["native_before"] = native_before
                    record["native_after"] = native_after
                stem = args.output / f"{arm}-c{level}-r{repeat}"
                stem.with_suffix(".before.prom").write_text(before_raw)
                stem.with_suffix(".after.prom").write_text(after_raw)
                stem.with_suffix(".json").write_text(
                    json.dumps(record, indent=2) + "\n"
                )
                print(
                    f"{arm} c={level} r={repeat}: {record['tokens_per_s']:.1f} tok/s, "
                    f"TTFT p95={record['query_ttft_ms_p95']:.1f} ms, "
                    f"ITL p95={record['itl_ms_p95']}",
                    flush=True,
                )
        hashes = [
            state_hash(client, session, directory, formatting.encoding)
            for client, session in zip(clients, sessions)
        ]
        level_result = dict(
            concurrency=level,
            document_tokens=[len(document) for document in documents],
            prompt_tokens=len(prompt),
            records=records,
            state_hashes=hashes,
        )
        (args.output / f"{arm}-c{level}-level.json").write_text(
            json.dumps(level_result, indent=2) + "\n"
        )
        return level_result
    finally:
        original_error = sys.exception()
        cleanup_errors = []
        for client, session in zip(clients, sessions):
            try:
                client.close(session)
            except Exception as error:
                cleanup_errors.append(error)
        if cleanup_errors:
            if original_error is not None:
                for error in cleanup_errors:
                    original_error.add_note(f"Session cleanup also failed: {error}")
            else:
                raise ExceptionGroup("Session cleanup failed", cleanup_errors)


def compare(arms):
    baseline = arms.get("resident")
    comparisons = {}
    if baseline is None:
        return comparisons
    for arm, levels in arms.items():
        if arm == "resident":
            continue
        result = {
            "identical_text": True,
            "identical_output_ids": True,
            "identical_state_hashes": True,
        }
        for reference, level in zip(baseline, levels, strict=True):
            result["identical_state_hashes"] &= (
                reference["state_hashes"] == level["state_hashes"]
            )
            for a, b in zip(reference["records"], level["records"], strict=True):
                for x, y in zip(a["samples"], b["samples"], strict=True):
                    result["identical_text"] &= x["text"] == y["text"]
                    result["identical_output_ids"] &= x["output_ids"] == y["output_ids"]
        comparisons[arm] = result
    return comparisons


def pad_input(ids, target):
    """Add valid repeated content tokens without dropping the template suffix.

    These are controlled token-count stress inputs, not a language-quality test.
    """
    ids = tuple(ids)
    if target < len(ids):
        raise ValueError(
            f"Requested {target} tokens is shorter than the encoded {len(ids)}-token template"
        )
    return ids[:3] + (ids[3],) * (target - len(ids)) + ids[3:]


def repeat_consistency(arms):
    """The same session/cycle must produce the same tokens in every round."""
    return {
        arm: all(
            all(
                sample["output_ids"] == reference["output_ids"]
                and sample["text"] == reference["text"]
                for sample, reference in zip(
                    record["samples"], level["records"][0]["samples"], strict=True
                )
            )
            for level in levels
            for record in level["records"][1:]
        )
        for arm, levels in arms.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=30101)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--sglang-python-path", type=Path)
    parser.add_argument("--enable-gdn-state-provider", action="store_true")
    parser.add_argument("--gdn-state-provider-audit", action="store_true")
    parser.add_argument("--gdn-state-offload", action="store_true")
    parser.add_argument("--gdn-offload-hbm-bytes", type=int, default=32 << 20)
    parser.add_argument("--gdn-offload-host-bytes", type=int, default=512 << 20)
    parser.add_argument(
        "--state-provider-mode", choices=("auto", "native", "legacy"), default="auto"
    )
    parser.add_argument("--arms", nargs="+", choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-cycles", type=int, default=1)
    parser.add_argument("--native-round-stats", action="store_true")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--document-tokens", type=int, default=0)
    parser.add_argument("--prompt-tokens", type=int, default=0)
    parser.add_argument("--hbm-bytes", type=int, default=HBM)
    parser.add_argument("--host-bytes", type=int, default=HOST)
    parser.add_argument("--matrix-max-tokens", type=int)
    parser.add_argument("--max-prefill-tokens", type=int, default=2048)
    parser.add_argument("--prefill-max-requests", type=int, default=1)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--check-rejections", action="store_true")
    parser.add_argument("--check-cancellation", action="store_true")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Keep cumulative session state between rounds; no repeat-invariance claim",
    )
    parser.add_argument(
        "--numerics",
        choices=("auto", "strict", "fast"),
        default="strict",
        help="Strict keeps concurrent batch shapes reproducible; fast is a performance-only profile",
    )
    parser.add_argument(
        "--max-running-requests",
        type=int,
        choices=range(1, 17),
        default=16,
        help="Use 1 for a separate batch-one numerical control",
    )
    parser.add_argument("--startup-timeout", type=float, default=300)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    args.url = f"http://127.0.0.1:{args.port}"
    if min(args.requests, args.repeats, args.max_tokens, args.warmup_cycles) < 1 or any(
        c not in {1, 4, 16} or args.requests % c for c in args.concurrency
    ):
        parser.error(
            "Positive counts and requests divisible by concurrency 1/4/16 required"
        )
    # Refuse to accidentally benchmark or interrupt a service already on this port.
    import socket

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    args.output.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    formatting, _ = load_chat_format(
        args.checkpoint,
        tokenizer=tokenizer,
        chat_template_kwargs={"enable_thinking": False},
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "hbm_budget_bytes": args.hbm_bytes,
        "host_budget_bytes": args.host_bytes,
        "window_bytes": WINDOWS,
        "requests_per_round": args.requests,
        "repeats": args.repeats,
        "warmup_cycles": args.warmup_cycles,
        "native_round_stats": args.native_round_stats,
        "max_new_tokens": args.max_tokens,
        "numerics_tier": "strict" if args.numerics == "auto" else args.numerics,
        "requested_numerics": args.numerics,
        "state_provider_mode": args.state_provider_mode,
        "sglang_python_path": str(args.sglang_python_path.resolve())
        if args.sglang_python_path
        else None,
        "continuous": args.continuous,
        "max_running_requests": args.max_running_requests,
        "commit_permits": 2,
        "metric_definitions": {
            "tokens_per_s": "server completion tokens / full commit+publish+query wall time",
            "query_ttft": "query HTTP send to first token event",
            "cycle_ttft": "commit queue + commit+publish + query TTFT",
            "itl": "arrival gaps only when every event advances exactly one token",
            "state_hashes": "exact FP32 tensor hashes after last measured round",
        },
        "arms": {},
        "commands": {},
        "identities": {},
        "rejection_checks": {},
        "cancellation_checks": {},
        "native_state_reports": {},
    }
    for arm in args.arms:
        print(f"Starting {arm}", flush=True)
        with tempfile.TemporaryDirectory(prefix="memt-e5-") as temp:
            directory = Path(temp)
            with (args.output / f"{arm}.log").open("w") as log:
                process, command = launch(args, arm, directory, log)
                result["commands"][arm] = command
                try:
                    identity = NativeClient(args.url)._http("/memt/identity", None)
                    if identity.get("numerics_tier") != result["numerics_tier"]:
                        raise RuntimeError(
                            "Server numerics tier differs from requested profile"
                        )
                    result["identities"][arm] = identity
                    if (
                        args.state_provider_mode != "auto"
                        and identity["state_provider"]["mode"]
                        != args.state_provider_mode
                    ):
                        raise RuntimeError(
                            "State provider integration differs from requested mode"
                        )
                    if args.check_rejections:
                        result["rejection_checks"][arm] = check_rejections(
                            args, identity
                        )
                    if args.check_cancellation:
                        result["cancellation_checks"][arm] = check_cancellation(
                            args, formatting, directory
                        )
                    result["arms"][arm] = [
                        run_level(args, arm, level, directory, formatting)
                        for level in args.concurrency
                    ]
                    if (
                        args.enable_gdn_state_provider
                        or args.gdn_state_provider_audit
                        or args.gdn_state_offload
                    ):
                        info = NativeClient(args.url)._http("/server_info", None)
                        result["native_state_reports"][arm] = [
                            {
                                key: state[key]
                                for key in (
                                    "state_providers",
                                    "gdn_state_audit",
                                    "gdn_offload",
                                    "memory_usage",
                                )
                                if key in state
                            }
                            for state in info["internal_states"]
                        ]
                        if args.enable_gdn_state_provider and not all(
                            "gdn"
                            in state.get("state_providers", {}).get("native_pools", {})
                            for state in result["native_state_reports"][arm]
                        ):
                            raise RuntimeError(
                                "Native GDN provider did not bind its pool"
                            )
                    raw, metrics = get_metrics(args.url)
                    (args.output / f"{arm}-closed.prom").write_text(raw)
                    for name in (
                        "memt_sessions",
                        "memt_states",
                        "memt_active_requests",
                        "memt_open_transactions",
                        "memt_pending_transfers",
                    ):
                        if metric(metrics, name):
                            raise RuntimeError(f"Resources remain after close: {name}")
                finally:
                    stop(process)
        result["comparisons"] = compare(result["arms"])
        result["repeat_consistency"] = (
            None if args.continuous else repeat_consistency(result["arms"])
        )
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["comparisons"], indent=2), flush=True)
    if (
        args.numerics != "fast"
        and not args.continuous
        and not all(result["repeat_consistency"].values())
    ):
        raise RuntimeError(
            "Strict profile changed output between rounds; inspect evidence"
        )
    if any(
        not r["identical_text"] or not r["identical_output_ids"]
        for r in result["comparisons"].values()
    ):
        raise RuntimeError("Output mismatch; inspect saved evidence")
    for arm, comparison in result["comparisons"].items():
        if not comparison["identical_state_hashes"]:
            raise RuntimeError(f"State mismatch at window {arm}")


if __name__ == "__main__":
    main()
