"""Exact window algebra against the production paged writer and reader.

The oracle uses fixed resident pages; only the candidate is head-windowed.
No tolerance or oracle arithmetic is changed to accommodate a window size.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from memt_sglang.models.common.matrix_adapter import MemTMatrixAdapter, NativeRequest
from memt_sglang.models.qwen.config import QwenMemoryConfig
from memt_sglang.models.qwen.layer import QwenMemoryBlock
from memt_sglang.runtime.state.geometry import StateGeometry
from tests.fixtures.state_host_fixtures import PinnedHardwareTestCase


class StateBindings:
    def __init__(self, state, final):
        self.state, self.final = state, final
        self.written = set()

    def read(self, region):
        return self.state[0, int(region.matrix_id.rsplit(".", 1)[1])]

    def write(self, region, value):
        head = int(region.matrix_id.rsplit(".", 1)[1])
        self.final[0, head].copy_(value)
        self.written.add(head)

    def mark_written(self):
        pass


def addresses(state):
    return torch.tensor(
        [[head.data_ptr() for head in sample] for sample in state],
        device=state.device,
        dtype=torch.int64,
    )


class WindowNumericsTests(PinnedHardwareTestCase):
    def test_accumulated_state_and_reads_match_paged_at_every_window(self):
        with patch.dict("os.environ", {"MEMT_EXPERIMENT_FUSED_WY_U": "0"}):
            self._check_accumulated()

    def test_fused_state_and_reads_match_paged_at_every_window(self):
        with patch.dict("os.environ", {"MEMT_EXPERIMENT_FUSED_WY_U": "1"}):
            self._check_accumulated()

    def test_prepared_writer_slices_independent_packed_sessions(self):
        with patch.dict("os.environ", {"MEMT_EXPERIMENT_FUSED_WY_U": "0"}):
            self._check_packed_sessions()

    def test_fused_writer_slices_independent_packed_sessions(self):
        with patch.dict("os.environ", {"MEMT_EXPERIMENT_FUSED_WY_U": "1"}):
            self._check_packed_sessions()

    @torch.inference_mode()
    def _check_packed_sessions(self):
        torch.manual_seed(994)
        cfg = QwenMemoryConfig(
            hidden_size=128,
            num_heads=8,
            head_dim=256,
            layers=(0,),
            rms_norm_eps=1e-6,
            chunk_tokens=64,
            output_gate_softcap=20.0,
        )
        block = QwenMemoryBlock(cfg, device="cuda")
        block.decay_scale_log.fill_(-5)
        pool = SimpleNamespace(geometry=StateGeometry(cfg.state_shapes))
        lengths = (24, 65)
        hidden = torch.randn(
            sum(lengths), cfg.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        source = (
            torch.randn(2, cfg.num_heads, cfg.head_dim, cfg.head_dim, device="cuda")
            * 0.1
        )
        final = torch.empty_like(source)
        expected, _ = block.packed_commit_pages(
            hidden, addresses(source), addresses(final), lengths=lengths
        )
        for heads in (1, 2, 4, 8):
            with self.subTest(heads=heads):
                adapter = MemTMatrixAdapter(
                    pool, 0, block, tiled_window_bytes=2 * heads * cfg.head_dim**2 * 4
                )
                context = adapter.project_context(hidden, True, lengths)
                candidate = torch.empty_like(source)
                offset = 0
                for index, length in enumerate(lengths):
                    request = NativeRequest(
                        hidden[offset : offset + length],
                        (length,),
                        True,
                        adapter.slice_context(context, offset, offset + length),
                    )
                    binding = StateBindings(
                        source[index : index + 1], candidate[index : index + 1]
                    )
                    plan = adapter.plan(adapter.contract.descriptors, request)
                    for stage in plan.access.stages:
                        adapter.execute_stage(binding, request, stage)
                    observed, _ = adapter.take_tiled_output()
                    torch.testing.assert_close(
                        observed, expected[offset : offset + length], atol=0, rtol=0
                    )
                    offset += length
                torch.testing.assert_close(candidate, final, atol=0, rtol=0)

    @torch.inference_mode()
    def _check_accumulated(self):
        torch.manual_seed(744)
        cfg = QwenMemoryConfig(
            hidden_size=128,
            num_heads=8,
            head_dim=256,
            layers=(0,),
            rms_norm_eps=1e-6,
            chunk_tokens=64,
            output_gate_softcap=20.0,
        )
        block = QwenMemoryBlock(cfg, device="cuda")
        block.decay_scale_log.fill_(-5)
        pool = SimpleNamespace(geometry=StateGeometry(cfg.state_shapes))
        per_head = cfg.head_dim * cfg.head_dim * 4
        adapters = {
            heads: MemTMatrixAdapter(
                pool, 0, block, tiled_window_bytes=2 * heads * per_head
            )
            for heads in (1, 2, 4, 8)
        }
        states = {
            heads: torch.randn(cfg.state_shapes[0], device="cuda") * 0.1
            for heads in adapters
        }
        initial = states[1].clone()
        for state in states.values():
            state.copy_(initial)
        oracle = initial
        # Crossing 16/32/64 boundaries exposes different prefix-sum reduction
        # layouts. Repeating updates makes one-ULP state drift observable early.
        for step in range(32):
            length = (16, 24, 33, 65)[step % 4]
            hidden = torch.randn(
                length, cfg.hidden_size, dtype=torch.bfloat16, device="cuda"
            )
            final = torch.empty_like(oracle)
            expected, _ = block.packed_commit_pages(
                hidden, addresses(oracle), addresses(final), lengths=(length,)
            )
            for heads, adapter in adapters.items():
                with self.subTest(step=step, heads=heads):
                    candidate = torch.empty_like(states[heads])
                    bindings = StateBindings(states[heads], candidate)
                    request = NativeRequest(hidden, (length,), True)
                    plan = adapter.plan(adapter.contract.descriptors, request)
                    for stage in plan.access.stages:
                        adapter.execute_stage(bindings, request, stage)
                    observed, _ = adapter.take_tiled_output()
                    self.assertEqual(bindings.written, set(range(cfg.num_heads)))
                    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
                    torch.testing.assert_close(candidate, final, atol=0, rtol=0)
                    states[heads] = candidate
                    # Reading the evolved state must also be independent of W.
                    query = NativeRequest(hidden[:1], (1,), False)
                    plan = adapter.plan(adapter.contract.descriptors, query)
                    for stage in plan.access.stages:
                        adapter.execute_stage(
                            StateBindings(candidate, None), query, stage
                        )
                    observed, _ = adapter.take_tiled_output()
                    reference, _ = block.packed_query_pages(
                        hidden[:1], addresses(final), lengths=(1,)
                    )
                    torch.testing.assert_close(observed, reference, atol=0, rtol=0)
            oracle = final
