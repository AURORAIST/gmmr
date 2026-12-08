"""Exercise native prefix reuse, L2 restore and transaction invalidation over HTTP."""

import argparse
import json
import math
import sys
from pathlib import Path
from uuid import uuid4

import e5_http
import native_modes

from memt_sglang.client import NativeClient


def verify(args, directory, formatting, *, expect_cache):
    client = NativeClient(args.url, timeout=600)
    source = client.create_session("prefix-" + uuid4().hex)
    clone = None
    snapshot_file = None
    answers = {}
    hits = {}

    def query(session, name, ids, *, minimum_cached=0):
        result = client.query(
            session, ids, max_new_tokens=1, sampling={"temperature": 0}
        )
        answers[name] = dict(
            text=result.get("text"), output_ids=result.get("output_ids")
        )
        count = result["meta_info"].get("cached_tokens", 0)
        hits[name] = count
        if expect_cache:
            assert count >= minimum_cached, (name, count, minimum_cached)
        else:
            assert count == 0, (name, count)
        return result

    try:
        client.commit(
            source,
            formatting.document("The stored code is cobalt and the number is 73."),
        )
        # Keep a token prefix open, rather than appending after chat EOS.
        base = list(
            formatting.prompt(
                [
                    {
                        "role": "user",
                        "content": "Remember the stored code and explain this sequence: "
                        + "alpha beta gamma " * 12,
                    }
                ]
            )
        )
        tail = [base[-3], base[-2], base[-1]]
        before = e5_http.state_hash(client, source, directory, formatting.encoding)
        query(source, "seed", base)
        extended = base + tail
        query(source, "prefix_hit", extended, minimum_cached=len(base))
        with client.lease(source) as lease:
            clone = client.create_session(
                "clone-" + uuid4().hex, source=source, source_lease=lease
            )
        query(clone, "clone_hit", extended + tail, minimum_cached=len(extended))
        # Fill canonical cache while retaining its most recent checkpoint in L2.
        info = client._http("/server_info", None)
        slot_capacity = info["internal_states"][0]["state_providers"]["native_pools"][
            "gdn"
        ]["slot_capacity"]
        pressure_queries = max(1, slot_capacity - 2)
        descriptor = info["internal_states"][0]["state_providers"]["native_pools"][
            "gdn"
        ]
        checkpoint_bytes = (
            sum(math.prod(t["shape"]) * t["itemsize"] for t in descriptor["tensors"])
            // slot_capacity
        )
        _, initial_metrics = e5_http.get_metrics(args.url)
        host_capacity = (
            int(
                e5_http.metric(
                    initial_metrics, "memt_native_hicache_gdn_host_payload_bytes"
                )
                // checkpoint_bytes
            )
            if expect_cache
            else 0
        )
        for index in range(pressure_queries):
            cold = list(
                formatting.prompt(
                    [
                        {
                            "role": "user",
                            "content": f"Cold unique request {index}: "
                            + "delta epsilon " * 10,
                        }
                    ]
                )
            )
            query(source, f"pressure-{index}", cold)
        _, restore_before = e5_http.get_metrics(args.url)
        restored = query(
            source,
            "host_restore",
            extended + tail + tail,
            minimum_cached=len(extended) + len(tail),
        )

        _, restore_after = e5_http.get_metrics(args.url)
        restore_loads = e5_http.metric(
            restore_after, "memt_native_hicache_gdn_loads_total"
        ) - e5_http.metric(restore_before, "memt_native_hicache_gdn_loads_total")
        if expect_cache:
            assert restore_loads > 0, (
                "target never restored from L2",
                pressure_queries,
                host_capacity,
            )
        # Separately exceed BOTH tiers: a miss must recompute exactly.
        overflow_queries = max(slot_capacity, host_capacity) + 3
        for index in range(overflow_queries):
            ids = list(
                formatting.prompt(
                    [
                        {
                            "role": "user",
                            "content": f"Overflow prefix {index}: "
                            + "zeta eta theta " * 10,
                        }
                    ]
                )
            )
            query(source, f"overflow-{index}", ids)
        recomputed = query(source, "after_full_eviction", extended + tail + tail)
        if expect_cache:
            assert hits["after_full_eviction"] == 0
        assert recomputed.get("text") == restored.get("text")
        assert recomputed.get("output_ids") == restored.get("output_ids")
        after_pressure = e5_http.state_hash(
            client, source, directory, formatting.encoding
        )
        assert before == after_pressure
        # Rewarm the shorter prefix after deliberately evicting its checkpoint.
        # Transaction isolation is a separate gate from cache residency.
        query(source, "reseed_after_full_eviction", extended)
        # Unpublished candidate work must leave the old prefix namespace usable.
        with client.lease(source) as lease:
            client.control(source, "begin", lease=lease, transaction="private")
            client.commit(
                source,
                formatting.document("Private candidate code is amber."),
                lease=lease,
                transaction="private",
            )
        query(
            source,
            "during_transaction",
            extended + tail + tail + tail,
            minimum_cached=len(extended),
        )
        with client.lease(source) as lease:
            client.control(source, "abort", lease=lease, transaction="private")
        query(source, "after_abort", extended + tail, minimum_cached=len(extended))
        assert (
            e5_http.state_hash(client, source, directory, formatting.encoding) == before
        )
        # Publish changes only the source; the clone keeps its prior content identity.
        client.commit(source, formatting.document("The new stored code is vermilion."))
        query(source, "after_publish", extended)
        if expect_cache:
            assert hits["after_publish"] == 0
        query(
            clone,
            "clone_after_source_publish",
            extended + tail,
            minimum_cached=len(extended),
        )
        # Import is private until publication; Graph must bind the new memory
        # generation afterward, while the clone retains its original state.
        snapshot_file = "import-" + uuid4().hex + ".safetensors"
        with client.lease(clone) as lease:
            client.control(clone, "export", lease=lease, file=snapshot_file, encoding=formatting.encoding)
        imported_before = e5_http.state_hash(client, source, directory, formatting.encoding)
        query(source, "before_import", extended + tail)
        with client.lease(source) as lease:
            client.control(source, "begin", lease=lease, transaction="import-private")
            client.control(source, "import", lease=lease, transaction="import-private", file=snapshot_file, encoding=formatting.encoding)
        query(source, "during_import", extended + tail + tail, minimum_cached=len(extended))
        assert e5_http.state_hash(client, source, directory, formatting.encoding) == imported_before
        with client.lease(source) as lease:
            client.control(source, "abort", lease=lease, transaction="import-private")
        query(source, "after_import_abort", extended + tail, minimum_cached=len(extended))
        assert e5_http.state_hash(client, source, directory, formatting.encoding) == imported_before
        with client.lease(source) as lease:
            with client.transaction(source, lease=lease) as transaction:
                client.control(source, "import", lease=lease, transaction=transaction, file=snapshot_file, encoding=formatting.encoding)
        query(source, "after_import_publish", extended + tail)
        if expect_cache:
            assert hits["after_import_publish"] == 0
        assert answers["after_import_publish"] == answers["clone_after_source_publish"]
        assert e5_http.state_hash(client, source, directory, formatting.encoding) == before
        client.control(clone, "inspect")
        with client.lease(clone) as lease:
            client.control(clone, "memory_read", lease=lease, enabled=False)
        query(clone, "read_mask_off", extended)
        if expect_cache:
            assert hits["read_mask_off"] == 0
        client.reset(source)
        query(source, "after_reset", extended)
        if expect_cache:
            assert hits["after_reset"] == 0
        _, metrics = e5_http.get_metrics(args.url)
        loads = e5_http.metric(metrics, "memt_native_hicache_gdn_loads_total")
        backups = e5_http.metric(metrics, "memt_native_hicache_gdn_backups_total")
        if expect_cache:
            assert loads > 0 and backups > 0, (loads, backups)
        return dict(
            passed=True,
            native_slot_capacity=slot_capacity,
            pressure_queries=pressure_queries,
            host_checkpoint_capacity=host_capacity,
            host_restore_loads=restore_loads,
            overflow_queries=overflow_queries,
            full_eviction_recomputed_exactly=True,
            answers=answers,
            cached_tokens=hits,
            published_unchanged_by_queries=True,
            import_candidate_private_until_publish=True,
            import_abort_preserved_published=True,
            imported_state_and_query_exact=True,
            gdn_host_loads=loads,
            gdn_host_backups=backups,
        )
    finally:
        if snapshot_file is not None:
            (directory / snapshot_file).unlink(missing_ok=True)
        if clone is not None:
            client.close(clone)
        client.close(source)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--cache-control", choices=["eager", "hicache", "hicache_prefill_graph", "hicache_decode_graph", "hicache_graphs"], required=True)
    options, rest = parser.parse_known_args()
    original = e5_http.run_level
    checks = {}

    def run(args, arm, level, directory, formatting):
        if level == 1:
            checks[arm] = verify(
                args,
                directory,
                formatting,
                expect_cache=options.cache_control.startswith("hicache"),
            )
        return original(args, arm, level, directory, formatting)

    e5_http.run_level = run
    sys.argv = [
        str(Path(native_modes.__file__)),
        "--native-mode",
        options.cache_control,
        *rest,
    ]
    native_modes.main()
    output = Path(rest[rest.index("--output") + 1])
    (output / "prefix-cache-checks.json").write_text(
        json.dumps(checks, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
