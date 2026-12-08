"""Auto session sizing from the KV budget."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from memt_sglang.runtime.hooks import _kv_bytes_per_token, auto_sessions


def dense_config(**overrides):
    values = {
        "num_hidden_layers": 24,
        "num_key_value_heads": 2,
        "num_attention_heads": 14,
        "head_dim": 64,
        "hidden_size": 896,
        "max_position_embeddings": 32768,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class AutoSessionsTest(unittest.TestCase):
    def test_dense_kv_bytes(self):
        # K and V, 24 layers, 2 KV heads, 64 dims, 2 bytes.
        self.assertEqual(_kv_bytes_per_token(dense_config()), 2 * 24 * 2 * 64 * 2)

    def test_hybrid_counts_only_full_attention_layers(self):
        layers = ["full_attention", "linear_attention"] * 12
        self.assertEqual(
            _kv_bytes_per_token(dense_config(layer_types=layers)),
            2 * 12 * 2 * 64 * 2,
        )

    def test_sizing_keeps_a_full_context_per_session(self):
        hf = dense_config()
        kv_budget = 8_800_000_000
        sessions = auto_sessions(
            hf, available_bytes=kv_budget, session_bytes=1_000_000
        )
        self.assertGreaterEqual(sessions, 16)
        self.assertLessEqual(sessions, 32)

    def test_more_context_means_fewer_sessions(self):
        hf = dense_config()
        with mock.patch.dict(os.environ, {"MEMT_SESSION_CONTEXT_TOKENS": "8192"}):
            short = auto_sessions(
                hf, available_bytes=8_800_000_000, session_bytes=1_000_000
            )
        with mock.patch.dict(os.environ, {"MEMT_SESSION_CONTEXT_TOKENS": "32768"}):
            long = auto_sessions(
                hf, available_bytes=8_800_000_000, session_bytes=1_000_000
            )
        self.assertGreater(short, long)

    def test_unknown_shape_stays_safe(self):
        self.assertGreaterEqual(
            auto_sessions(
                SimpleNamespace(), available_bytes=1 << 40, session_bytes=1
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
