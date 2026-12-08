"""Run the existing HTTP acceptance driver with explicit native execution modes."""

import argparse
import json
import sys
from pathlib import Path

import e5_http


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--native-mode",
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
        required=True,
    )
    parser.add_argument("--query-chunk-size", type=int, default=4096)
    parser.add_argument("--whole-document-commit", action="store_true")
    parser.add_argument("--window-graphs", action="store_true")
    parser.add_argument("--prefill-graph-tokens", type=int, nargs="+", default=None)
    parser.add_argument("--mamba-cache-slots", type=int)
    parser.add_argument("--auto-gdn-capacity", action="store_true")
    parser.add_argument("--gdn-transfer-mode", choices=["synchronous", "stream_ordered"], default="synchronous")
    mode, rest = parser.parse_known_args()
    if mode.mamba_cache_slots is not None and mode.mamba_cache_slots <= 0:
        parser.error("--mamba-cache-slots must be positive")
    hicache = mode.native_mode == "hicache" or mode.native_mode.startswith("hicache_")
    graph_mode = mode.native_mode.removeprefix("hicache_") if mode.native_mode.startswith("hicache_") else mode.native_mode
    prefill_gears = mode.prefill_graph_tokens or ([1, 2, 4, 8, 16, 32, 64] if hicache else [64])
    original = e5_http.subprocess.Popen
    if mode.whole_document_commit:

        def whole_commit(client, session, ids, *, lease=None, transaction=None):
            return client.commit_turns(
                session, [ids], lease=lease, transaction=transaction
            )

        e5_http.NativeClient.commit = whole_commit

    def launch(command, *args, **kwargs):
        if command[1:3] == ["-m", "memt_sglang.launch"]:
            env = dict(kwargs["env"])
            if mode.window_graphs:
                env["MEMT_EXPERIMENT_NATIVE_STREAM_GRAPH"] = "1"
            if mode.native_mode == "query_chunks":
                env["MEMT_EXPERIMENT_QUERY_CHUNKS"] = "1"
                command = [
                    *command,
                    "--chunked-prefill-size",
                    str(mode.query_chunk_size),
                ]
            elif mode.native_mode in ["decode_overlap", "overlap"]:
                env["MEMT_EXPERIMENT_OVERLAP"] = "1"
                env["MEMT_EXPERIMENT_NATIVE_STREAM_OVERLAP"] = "1"
                if mode.native_mode == "decode_overlap":
                    env["MEMT_EXPERIMENT_DECODE_ONLY_OVERLAP"] = "1"
            if graph_mode in ["prefill_graph", "decode_graph", "graphs"]:
                prefill = graph_mode in ["prefill_graph", "graphs"]
                decode = graph_mode in ["decode_graph", "graphs"]
                graph = {
                    "prefill": {
                        "backend": "breakable" if prefill else "disabled",
                        "bs": prefill_gears,
                    },
                    "decode": {
                        "backend": "breakable" if decode else "disabled",
                        "bs": [1, 4, 8] if hicache else [1, 4, 16],
                    },
                }
                command = [*command, "--cuda-graph-config", json.dumps(graph)]
                env["MEMT_EXPERIMENT_PREFILL_GRAPH"] = "1" if prefill else "0"
                env["MEMT_EXPERIMENT_DECODE_GRAPH"] = "1" if decode else "0"
            if hicache:
                env["MEMT_EXPERIMENT_NATIVE_HICACHE"] = "1"
                command = [
                    *command,
                    "--enable-hierarchical-cache",
                    "--enable-gdn-state-hicache",
                    "--mamba-radix-cache-strategy",
                    "no_buffer",
                    "--page-size",
                    "1",
                    "--hicache-size",
                    "1",
                    "--hicache-mem-layout",
                    "page_first",
                    "--hicache-io-backend",
                    "kernel",
                    "--gdn-hicache-host-bytes",
                    "536870912",
                ]
                if not mode.auto_gdn_capacity and mode.mamba_cache_slots is None:
                    command += ["--max-mamba-cache-size", "16"]
            if hicache and graph_mode in ["prefill_graph", "decode_graph", "graphs"]:
                command.append("--enable-gdn-hicache-graph")
            if mode.mamba_cache_slots is not None:
                command = [
                    *command, "--max-mamba-cache-size", str(mode.mamba_cache_slots)
                ]
            if mode.gdn_transfer_mode != "synchronous":
                command += ["--gdn-offload-transfer-mode", mode.gdn_transfer_mode]
            if mode.auto_gdn_capacity:
                command.append("--gdn-state-auto-capacity")
            kwargs["env"] = env
        return original(command, *args, **kwargs)

    e5_http.subprocess.Popen = launch
    sys.argv = [str(Path(e5_http.__file__)), *rest, "--check-http-lifecycle"]
    e5_http.main()
    output = Path(rest[rest.index("--output") + 1]) / "results.json"
    result = json.loads(output.read_text())
    for arm, identity in result["identities"].items():
        actual = identity["execution"]
        for state in result["native_state_reports"].get(arm, []):
            offload = state.get("gdn_offload")
            if offload is not None:
                assert offload.get("transfer_mode", "synchronous") == mode.gdn_transfer_mode
            else:
                assert mode.gdn_transfer_mode == "synchronous"
        if mode.auto_gdn_capacity:
            for state in result["native_state_reports"][arm]:
                pool = state["gdn_offload"]
                plan = pool["capacity_plan"]
                assert plan is not None and plan["state_running_limit"] > 0
                assert plan["real_slots"] + 1 == state["state_providers"]["native_pools"]["gdn"]["slot_capacity"]
                assert pool["gpu_reservation_bytes"] <= pool["hbm_budget_bytes"]
                assert pool["host_payload_bytes"] + pool["host_scratch_bound_bytes"] <= pool["host_budget_bytes"]
                if mode.mamba_cache_slots is not None:
                    assert plan["real_slots"] <= mode.mamba_cache_slots
        if hicache:
            assert actual["native_hicache"]
            if result["workload"] == "query_only" and result["cache_phase"] in {"hot", "prewarmed"}:
                hits = 0
                for level in result["arms"][arm]:
                    for record in level["records"]:
                        assert record["prefix_cache_metadata_queries"] == record["requests"]
                        hits += record["prefix_hit_queries"]
                        if result["cache_phase"] == "hot":
                            assert record["prefix_hit_queries"] == record["requests"]
                assert hits > 0
        if mode.native_mode == "query_chunks":
            assert actual["query_chunk_per_rank"] == mode.query_chunk_size
            manager = result["native_state_reports"][arm][0]["state_providers"]
            assert manager["chunked_prefill_support"] == {"memt": True, "gdn": True}
        elif mode.native_mode in ["decode_overlap", "overlap"]:
            assert actual["decode_overlap"] and not actual["disable_overlap_schedule"]
            assert actual["prefill_overlap"] == (mode.native_mode == "overlap")
        elif graph_mode in ["prefill_graph", "decode_graph", "graphs"]:
            manager = result["native_state_reports"][arm][0]["state_providers"]
            assert manager["breakable_graph_support"] == {"memt": True, "gdn": True}
            assert manager["graph_capture_forwards"] > 0
            if hicache:
                completed = manager["graph_replays_completed"]
                if result["workload"] == "commit_only":
                    assert completed == {"prefill": 0, "decode": 0}
                else:
                    for phase in ["prefill", "decode"]:
                        enabled_phase = graph_mode == "graphs" or graph_mode == phase + "_graph"
                        assert (completed[phase] > 0) == enabled_phase
            assert manager["graph_buffer_reservations"]["memt"] > 0
            if result["workload"] != "commit_only":
                assert "cuda graph: True" in (output.parent / f"{arm}.log").read_text()
    result["auto_gdn_capacity"] = mode.auto_gdn_capacity
    result["native_execution_mode"] = mode.native_mode
    result["whole_document_commit"] = mode.whole_document_commit
    result["window_graphs"] = mode.window_graphs
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
