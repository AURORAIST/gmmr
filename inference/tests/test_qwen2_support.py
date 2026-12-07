"""Adapted Qwen2 checkpoint support: config validation, registry, client codec.

Locks the three pieces whose absence broke a real launch: the family entry in
``MODEL_TYPES``, the class mapping in ``MEMT_ARCHITECTURES`` (without it SGLang
resolves the native class and the MemT state pool never gets its shapes), and
the client-side chat format used for HF snapshot interoperability.
"""

import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

from memt_sglang.client.chat_format import (
    Qwen2AdaptedChatFormat,
    load_chat_format,
)
from memt_sglang.client.parsers import QwenResponseParser
from memt_sglang.launch import prepare
from memt_sglang.models.common.hf_config import MODEL_TYPES
from memt_sglang.models.common.loader import MEMT_ARCHITECTURES
from memt_sglang.validation import validate_model_config


def fixture():
    """The published adaptation config, trimmed to the fields these paths read."""
    return {
        "model_type": "memt_qwen2",
        "architectures": ["MemTQwen2ForCausalLM"],
        "backbone_configs": {
            "architectures": ["Qwen2ForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "eos_token_id": 151645,
            "hidden_act": "silu",
            "hidden_size": 896,
            "initializer_range": 0.02,
            "intermediate_size": 4864,
            "max_position_embeddings": 32768,
            "max_window_layers": 21,
            "model_type": "qwen2",
            "num_attention_heads": 14,
            "num_hidden_layers": 24,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0,
            "sliding_window": 32768,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
            "use_cache": True,
            "use_sliding_window": False,
            "vocab_size": 151936,
        },
        "memt": {
            "memory_update_mode": "token",
            "gdn_version": "stable_gdn2",
            "memory_use_short_conv": False,
            "memory_head_mode": "mha",
            "memory_read_scale": "k_inv_sqrt",
            "linear_attention_state_policy": "reset_per_chunk",
            "tail_policy": "commit",
            "output_gate_type": "silu",
            "output_gate_bias": False,
            "output_gate_softcap_enabled": True,
            "stable_gdn2_sqrt_erase_gate": True,
            "backbone_gdn_override": False,
            "memory_layers": [15, 23],
            "num_memory_heads": 14,
            "num_kv_heads": 14,
            "chunk_tokens": 64,
            "output_gate_softcap_limit": 2.0,
        },
    }


class StubTokenizer:
    """Only the attributes chat_format/parsers touch during construction."""

    eos_token_id = 0
    chat_template = ""

    def __init__(self, name_or_path):
        self.name_or_path = name_or_path

    def apply_chat_template(self, messages, **kwargs):
        return "".join(message["content"] for message in messages)

    def encode(self, value, add_special_tokens=False):
        return [1, 2, 3]

    def decode(self, ids, skip_special_tokens=False):
        return "stub"


class AdaptedQwen2ConfigTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        (self.directory / "config.json").write_text(
            json.dumps(fixture()), encoding="utf-8"
        )

    def tearDown(self):
        self._temporary.cleanup()

    def test_registry_maps_the_family_to_its_memt_class(self):
        # Without the architecture entry SGLang resolves native Qwen2ForCausalLM
        # and the MemT state pool aborts for missing memt_state_shapes.
        self.assertEqual(MODEL_TYPES["memt_qwen2"], "memt-qwen2-adapted")
        self.assertEqual(MEMT_ARCHITECTURES["memt_qwen2"], "MemTQwen2ForCausalLM")

    def test_validation_reports_family_and_memory_geometry(self):
        config = fixture()
        before = deepcopy(config)
        family, memory = validate_model_config(config)
        self.assertEqual(family, "memt-qwen2-adapted")
        self.assertEqual(
            memory.state_shapes, {15: (1, 14, 64, 64), 23: (1, 14, 64, 64)}
        )
        self.assertEqual(config, before)

    def test_client_chat_format_marks_its_own_codec(self):
        # The server advertises qwen2-text-raw-v1; a client that reported the
        # plain qwen codec would be rejected by the snapshot identity check.
        chat_format, parser = load_chat_format(
            self.directory, tokenizer=StubTokenizer(str(self.directory))
        )
        self.assertIs(type(chat_format), Qwen2AdaptedChatFormat)
        self.assertEqual(chat_format.encoding, "qwen2-text-raw-v1")
        self.assertIsInstance(parser, QwenResponseParser)

    def test_client_rejects_deepseek_encoding_for_the_adapted_checkpoint(self):
        with self.assertRaises(ValueError):
            load_chat_format(
                self.directory,
                tokenizer=StubTokenizer(str(self.directory)),
                chat_encoding_spec="dsv4",
            )

    def test_launch_override_names_the_registered_memt_class(self):
        # SGLang resolves the class from hf_config.architectures, which the MemT
        # config class rewrites to the native backbone name. The override must
        # still carry the MemT class so no resolver patch is needed.
        _, engine, _ = prepare(["--model-path", str(self.directory), "--dry-run"])
        index = engine.index("--json-model-override-args")
        override = json.loads(engine[index + 1])
        self.assertEqual(override["architectures"], ["MemTQwen2ForCausalLM"])
        self.assertIn("memt_runtime", override)

    @unittest.skipUnless(find_spec("sglang") is not None, "requires sglang")
    def test_sglang_override_resolves_the_memt_class(self):
        # Upgrade canary: SGLang must resolve the MemT class from the override
        # alone, without the resolver patch this project used to install.
        from sglang.srt.model_loader.utils import _model_impl_from_architecture
        from sglang.srt.models.registry import ModelRegistry
        from sglang.srt.utils.hf_transformers.config import get_config

        from memt_sglang.models.qwen2.hf_config import register_qwen2_config

        register_qwen2_config()
        config = get_config(
            str(self.directory),
            trust_remote_code=False,
            model_override_args={"architectures": ["MemTQwen2ForCausalLM"]},
        )
        self.assertEqual(config.architectures, ["MemTQwen2ForCausalLM"])

        ModelRegistry.register("memt_sglang.models", overwrite=True)
        model_class, resolved = ModelRegistry.resolve_model_cls(
            list(config.architectures)
        )
        self.assertEqual(model_class.__name__, "MemTQwen2ForCausalLM")
        self.assertEqual(_model_impl_from_architecture(resolved).name, "SGLANG")


if __name__ == "__main__":
    unittest.main()
