"""Long-running mixed HiCache stability soak over the HTTP control plane.

Wraps the existing native_modes/e5_http server lifecycle. Each iteration mixes
read-only hot queries, commits, aborted transactions, clones, eviction/restore
and periodic cancellations, while sampling server RSS, native slot ownership and
counter deltas. It stops at --cycles or --minutes, whichever comes first, then
runs the full prefix-cache semantic gate once on the same server.

This is a functional stability driver. On a shared GPU its timings are
exploratory; the resource and ownership checks are still authoritative.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from uuid import uuid4

import e5_http
import native_modes
import prefix_cache_http

STEADY_COUNTERS = (
    "memt_active_requests",
    "memt_open_transactions",
    "memt_pending_transfers",
)


def server_rss_bytes(port):
    """RSS of the worker process for this port; None when it is not found."""
    marker = str(port).encode()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parts = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"memt_sglang.launch" not in parts or marker not in parts:
            continue
        try:
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            continue
    return None


def sample(args):
    _, metrics = e5_http.get_metrics(args.url)
    return {
        "unix": time.time(),
        "server_rss_bytes": server_rss_bytes(args.port),
        "request_free": e5_http.metric(metrics, "memt_native_request_slots_free"),
        "request_total": e5_http.metric(metrics, "memt_native_request_slots_total"),
        "mamba_free": e5_http.metric(metrics, "memt_native_mamba_slots_free"),
        "mamba_cached": e5_http.metric(metrics, "memt_native_mamba_slots_cached"),
        "mamba_total": e5_http.metric(metrics, "memt_native_mamba_slots_total"),
        "gdn_loads": e5_http.metric(metrics, "memt_native_hicache_gdn_loads_total"),
        "gdn_backups": e5_http.metric(metrics, "memt_native_hicache_gdn_backups_total"),
        "sessions": e5_http.metric(metrics, "memt_sessions"),
        "states": e5_http.metric(metrics, "memt_states"),
        "steady": {
            name: e5_http.metric(metrics, name) for name in STEADY_COUNTERS
        },
    }


def check_sample(entry):
    """Ownership invariants that must hold at every idle boundary."""
    for name, value in entry["steady"].items():
        if value:
            raise RuntimeError(f"Soak left {name}={value} idle")
    if entry["request_total"] and entry["request_free"] != entry["request_total"]:
        raise RuntimeError(
            "Native request slots leaked: "
            f"free={entry['request_free']} total={entry['request_total']}"
        )
    if entry["mamba_total"] and (
        entry["mamba_free"] + entry["mamba_cached"] != entry["mamba_total"]
    ):
        raise RuntimeError(
            "Native mamba ownership mismatch: "
            f"free={entry['mamba_free']} cached={entry['mamba_cached']} "
            f"total={entry['mamba_total']}"
        )


def gdn_capacity(client, args):
    """Provider slot count and L2 checkpoint capacity, as the accepted oracle."""
    info = client._http("/server_info", None)
    descriptor = info["internal_states"][0]["state_providers"]["native_pools"][
        "gdn"
    ]
    slots = int(descriptor["slot_capacity"])
    checkpoint_bytes = (
        sum(math.prod(t["shape"]) * t["itemsize"] for t in descriptor["tensors"])
        // slots
    )
    _, metrics = e5_http.get_metrics(args.url)
    host_bytes = e5_http.metric(
        metrics, "memt_native_hicache_gdn_host_payload_bytes"
    )
    host = int(host_bytes // checkpoint_bytes) if checkpoint_bytes else 0
    return slots, host


def query(client, session, ids, max_new_tokens=1):
    return client.query(
        session, ids, max_new_tokens=max_new_tokens, sampling={"temperature": 0}
    )


def state_hash(client, session, directory, encoding):
    return e5_http.state_hash(client, session, directory, encoding)


def pressure(client, session, formatting, tag, count):
    for index in range(count):
        ids = formatting.prompt(
            [
                {
                    "role": "user",
                    "content": f"Cold {tag}-{index}: " + "delta epsilon " * 10,
                }
            ]
        )
        query(client, session, ids)


def soak(args, directory, formatting, options):
    rng = random.Random(options.seed)
    client = e5_http.NativeClient(args.url, timeout=600)
    encoding = formatting.encoding
    source = client.create_session("soak-src-" + uuid4().hex)
    writer = client.create_session("soak-wri-" + uuid4().hex)
    samples, counts = [], dict(read=0, write=0, abort=0, clone=0, reset=0,
                               cancel=0, evict=0, sample=0, restore_hits=0,
                               restore_recomputes=0)
    seed_document = formatting.document(
        "The stored code is cobalt and the number is 73."
    )
    base = list(
        formatting.prompt(
            [
                {
                    "role": "user",
                    "content": "Remember the stored code and explain: "
                    + "alpha beta gamma " * 12,
                }
            ]
        )
    )
    writer_prompt = list(
        formatting.prompt(
            [{"role": "user", "content": "What is the latest stored code?"}]
        )
    )
    # no_buffer checkpoints strictly before the last token, so the hot request
    # must extend the seeded prefix rather than repeat it exactly.
    hot_ids = base + list(base[-3:])
    hot = None
    deadline = (
        time.monotonic() + options.minutes * 60 if options.minutes else None
    )
    started = time.monotonic()
    try:
        with client.lease(source) as lease:
            client.commit(source, seed_document, lease=lease)
        reference = None
        query(client, source, base)
        for _ in range(8):
            result = query(client, source, hot_ids)
            if result["meta_info"].get("cached_tokens", 0) > 0:
                reference = result
                break
        if reference is None:
            raise RuntimeError("HiCache never served the warm source prefix")
        hot = (reference.get("text"), reference.get("output_ids"))
        first = sample(args)
        gdn_slots, host_capacity = gdn_capacity(client, args)
        # Fill L1 but retain at least one L2 checkpoint, matching the accepted
        # prefix-cache protocol. Only when that pressure already exceeds the L2
        # checkpoint capacity may a miss legitimately recompute.
        pressure_count = max(1, gdn_slots - 2)
        allow_recompute = not host_capacity or pressure_count >= host_capacity
        effective_running = int(
            max(first["request_total"], first["mamba_total"]) or 1
        )
        if options.sample_every:
            samples.append(first)
        cycle = 0
        while True:
            if options.cycles is not None and cycle >= options.cycles:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            op = rng.choices(
                ["read", "write", "abort", "clone", "reset"],
                weights=[45, 30, 12, 8, 5],
            )[0]
            if op == "read":
                result = query(client, source, hot_ids)
                if result["meta_info"].get("cached_tokens", 0) <= 0:
                    raise RuntimeError("Hot read missed HiCache")
                if (result.get("text"), result.get("output_ids")) != hot:
                    raise RuntimeError("Hot read changed its answer")
                counts["read"] += 1
            elif op == "write":
                document = formatting.document(
                    f"Writer cycle {cycle} stores the code "
                    f"{rng.choice(['amber', 'violet', 'silver', 'orange'])}."
                )
                with client.lease(writer) as lease:
                    client.commit(writer, document, lease=lease)
                query(client, writer, writer_prompt)
                counts["write"] += 1
            elif op == "abort":
                published = formatting.document("The writer code is cobalt.")
                with client.lease(writer) as lease:
                    client.commit(writer, published, lease=lease)
                baseline = query(client, writer, writer_prompt, max_new_tokens=4)
                before = state_hash(client, writer, directory, encoding)
                with client.lease(writer) as lease:
                    client.control(writer, "begin", lease=lease, transaction="soak")
                    client.commit(
                        writer,
                        formatting.document("The writer code is vermilion."),
                        lease=lease,
                        transaction="soak",
                    )
                during = query(client, writer, writer_prompt, max_new_tokens=4)
                if during.get("text") != baseline.get("text"):
                    raise RuntimeError("Private candidate became visible early")
                with client.lease(writer) as lease:
                    client.control(writer, "abort", lease=lease, transaction="soak")
                if state_hash(client, writer, directory, encoding) != before:
                    raise RuntimeError("Abort changed published state")
                if query(client, writer, writer_prompt, max_new_tokens=4).get(
                    "text"
                ) != baseline.get("text"):
                    raise RuntimeError("Abort changed the visible answer")
                counts["abort"] += 1
            elif op == "clone":
                with client.lease(source) as lease:
                    clone = client.create_session(
                        "soak-clone-" + uuid4().hex,
                        source=source,
                        source_lease=lease,
                    )
                try:
                    result = query(client, clone, hot_ids)
                    if result["meta_info"].get("cached_tokens", 0) <= 0:
                        raise RuntimeError("Clone missed the shared prefix")
                    if (result.get("text"), result.get("output_ids")) != hot:
                        raise RuntimeError("Clone changed the shared answer")
                finally:
                    client.close(clone)
                counts["clone"] += 1
            else:
                client.reset(writer)
                with client.lease(writer) as lease:
                    client.commit(writer, seed_document, lease=lease)
                query(client, writer, writer_prompt)
                counts["reset"] += 1
            if options.evict_every and (cycle + 1) % options.evict_every == 0:
                before = state_hash(client, source, directory, encoding)
                pressure_session = client.create_session(
                    "soak-pressure-" + uuid4().hex
                )
                try:
                    pressure(
                        client,
                        pressure_session,
                        formatting,
                        str(cycle),
                        pressure_count,
                    )
                finally:
                    client.close(pressure_session)
                restored = query(client, source, hot_ids)
                if (restored.get("text"), restored.get("output_ids")) != hot:
                    raise RuntimeError("Eviction/restore changed the hot answer")
                if restored["meta_info"].get("cached_tokens", 0) > 0:
                    counts["restore_hits"] += 1
                elif allow_recompute:
                    counts["restore_recomputes"] += 1
                else:
                    raise RuntimeError(
                        "Hot prefix not restored although L2 stayed within capacity"
                    )
                if state_hash(client, source, directory, encoding) != before:
                    raise RuntimeError("Eviction/restore changed published state")
                counts["evict"] += 1
            if options.cancel_every and (cycle + 1) % options.cancel_every == 0:
                e5_http.check_cancellation(args, formatting, directory)
                counts["cancel"] += 1
            if options.sample_every and (cycle + 1) % options.sample_every == 0:
                entry = sample(args)
                check_sample(entry)
                samples.append(entry)
                counts["sample"] += 1
            cycle += 1
        for session in (source, writer):
            status = client.control(session, "inspect")
            if status.get("busy") or status.get("lease_held") or status.get(
                "uncertain"
            ):
                raise RuntimeError(f"Session {session} left residual state: {status}")
        deep = None
        if options.deep_gate:
            deep = prefix_cache_http.verify(
                args, directory, formatting, expect_cache=True
            )
        elapsed = time.monotonic() - started
        rss = [s["server_rss_bytes"] for s in samples if s["server_rss_bytes"]]
        growth = (rss[-1] - rss[0]) if len(rss) >= 2 else None
        result = dict(
            cycles=cycle,
            elapsed_s=elapsed,
            cycles_per_s=cycle / elapsed if elapsed else None,
            operations=counts,
            effective_running=effective_running,
            gdn_slot_capacity=gdn_slots,
            host_checkpoint_capacity=host_capacity,
            hot_answer_stable=True,
            abort_state_unchanged=counts["abort"] > 0,
            clone_shared_prefix_exact=counts["clone"] > 0,
            eviction_restore_exact=counts["evict"] > 0,
            cancel_recovery_checked=counts["cancel"],
            deep_gate_passed=deep is not None,
            server_rss_growth_bytes=growth,
            samples=samples,
            deep_gate=deep,
        )
        if (
            growth is not None
            and options.rss_growth_limit_mib
            and growth > options.rss_growth_limit_mib << 20
        ):
            raise RuntimeError(
                f"Server RSS grew {growth} bytes, above "
                f"{options.rss_growth_limit_mib} MiB"
            )
        return result
    finally:
        for session in (source, writer):
            try:
                client.close(session)
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--native-mode",
        default="hicache_graphs",
        choices=[
            "hicache",
            "hicache_prefill_graph",
            "hicache_decode_graph",
            "hicache_graphs",
        ],
    )
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-every", type=int, default=25)
    parser.add_argument("--evict-every", type=int, default=100)
    parser.add_argument("--cancel-every", type=int, default=250)
    parser.add_argument("--rss-growth-limit-mib", type=int, default=512)
    parser.add_argument("--no-deep-gate", dest="deep_gate", action="store_false")
    parser.add_argument("--window-graphs", action="store_true")
    options, rest = parser.parse_known_args()
    if options.cycles is not None and options.cycles < 1:
        parser.error("--cycles must be positive")
    if options.minutes is not None and options.minutes <= 0:
        parser.error("--minutes must be positive")
    summaries = {}

    def run(args, arm, level, directory, formatting):
        if level != 1:
            return dict(
                concurrency=level,
                document_tokens=[],
                prompt_tokens=0,
                records=[],
                state_hashes=[],
            )
        summaries[arm] = soak(
            args,
            directory,
            formatting,
            options,
        )
        return dict(
            concurrency=level,
            document_tokens=[],
            prompt_tokens=0,
            records=[],
            state_hashes=[],
        )

    e5_http.run_level = run
    sys.argv = [
        str(Path(native_modes.__file__)),
        "--native-mode",
        options.native_mode,
        *rest,
        "--check-http-lifecycle",
        "--concurrency",
        "1",
    ]
    if options.window_graphs and options.native_mode != "hicache":
        sys.argv.append("--window-graphs")
    try:
        native_modes.main()
    finally:
        output = Path(rest[rest.index("--output") + 1])
        (output / "soak.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
