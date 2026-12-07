"""Measure real memory-operator allocations at bounded long-token budgets.

The input and immutable checkpoint parameters are common baselines. The peak
includes physical window lanes, output, prepared operands and normalization;
it must fit both the admission estimate and the declared HBM ticket after
library warmup. First-use library/autotune allocations are recorded separately
under an explicit additional bound, like the common backbone/KV baseline.
"""

import argparse
import json
from pathlib import Path

import torch
from checkpoint_fixture import load_memory_blocks

from memt_sglang.models.common.workspace import memt_workspace_requirements
from memt_sglang.runtime.execution.executor import MemoryRuntime
from memt_sglang.runtime.matrix.workspace import plan_streaming_workspace
from memt_sglang.runtime.state.paged import PagedStatePool
from tests.fixtures.state_fixtures import batch

# Pinned Triton 3.6 NVIDIA do_bench uses a 256MiB L2-flush allocation. Allow
# another 64MiB for first-use BLAS/operator setup; never hide this cold peak in
# the steady-state ticket. This bound is checked, not subtracted from a peak.
COLD_LIBRARY_BUDGET = 320 << 20


@torch.inference_mode()
def run(checkpoint, output):
    config, blocks = load_memory_blocks(checkpoint, layer_count=None)
    shapes = {layer: config.state_shapes[layer] for layer in blocks}
    requirements = memt_workspace_requirements(shapes, 4 << 20)
    results = []
    for tokens, budget in [
        (16, 16 << 20),
        (128, 32 << 20),
        (2048, 320 << 20),
        (4096, 576 << 20),
        (8192, 1280 << 20),
    ]:
        for buffers in [1, 2] if tokens == 16 else [1]:
            plan = plan_streaming_workspace(
                requirements, budget, 4 << 20, buffers, tokens
            )
            assert plan.max_tokens == tokens
            pool = PagedStatePool(
                shapes,
                max_sessions_per_rank=1,
                max_inflight_commits_per_rank=1,
                device="cuda",
                matrix_hbm_bytes=budget,
                matrix_host_bytes=128 << 20,
                matrix_window_bytes=4 << 20,
                matrix_buffers=buffers,
            )
            pool.matrix_max_tokens = tokens
            runtime = MemoryRuntime(pool)
            sessions = runtime.worker_sessions
            sessions.create("a")
            hidden = torch.randn(
                tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16
            )

            def forward(tag):
                sessions.begin("a", tag)
                rid = f"memt|a|commit:{tokens}|{tag}"
                sessions.prepare(rid, tag)
                runtime.begin(batch([rid], [tokens]))
                for layer, memory in blocks.items():
                    target = torch.empty(
                        tokens, memory.value_dim, device="cuda", dtype=torch.bfloat16
                    )
                    runtime.run_layer(layer, hidden, target, memory)
                    del target
                runtime.finish(True)
                sessions.fence("a")
                sessions.abort("a", tag)

            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                cold_baseline = torch.cuda.memory_allocated() - pool.nbytes
                torch.cuda.reset_peak_memory_stats()
                forward("warm")
                torch.cuda.synchronize()
                cold_peak = torch.cuda.max_memory_allocated() - cold_baseline
                torch.cuda.empty_cache()
                baseline = torch.cuda.memory_allocated() - pool.nbytes
                torch.cuda.reset_peak_memory_stats()
                forward("measure")
                torch.cuda.synchronize()
                actual = torch.cuda.max_memory_allocated() - baseline
                admitted = pool.nbytes + requirements.scratch_bytes(tokens)
                assert actual <= admitted <= budget, (
                    tokens,
                    buffers,
                    actual,
                    cold_peak,
                    admitted,
                    budget,
                )
                assert cold_peak <= budget + COLD_LIBRARY_BUDGET, (
                    "cold library overhead exceeds its separate bound",
                    cold_peak,
                    budget + COLD_LIBRARY_BUDGET,
                )
                row = dict(
                    tokens=tokens,
                    buffers=buffers,
                    physical_peak_bytes=actual,
                    cold_physical_peak_bytes=cold_peak,
                    cold_library_extra_budget_bytes=COLD_LIBRARY_BUDGET,
                    cold_total_bound_bytes=budget + COLD_LIBRARY_BUDGET,
                    admitted_peak_bytes=admitted,
                    hbm_budget_bytes=budget,
                )
                results.append(row)
                print(json.dumps(row), flush=True)
            finally:
                runtime.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(
                passed=True,
                checkpoint=str(checkpoint),
                memory_layers=list(blocks),
                cases=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run(options.checkpoint, options.output)
