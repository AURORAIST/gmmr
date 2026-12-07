"""Adapted dense Qwen3.5 checkpoint support: config validation and registry.

Mirrors ``test_qwen2_support.py``: without the family entry in ``MODEL_TYPES``
launch rejects the checkpoint, and without the class mapping in
``MEMT_ARCHITECTURES`` SGLang resolves the native backbone and the MemT state
pool never receives its shapes.
"""

import json
import tempfile
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

from memt_sglang.client.chat_format import QwenChatFormat, load_chat_format
from memt_sglang.client.parsers import QwenResponseParser
from memt_sglang.launch import prepare
from memt_sglang.models.common.hf_config import MODEL_TYPES
from memt_sglang.models.common.loader import MEMT_ARCHITECTURES
from memt_sglang.models.common.snapshot_identity import snapshot_identity
from memt_sglang.validation import validate_model_config


def fixture():
    """The dense adaptation config, trimmed to the fields these paths read."""
    return {
        "model_type": "memt_qwen3_5_dense",
        "architectures": ["MemTQwen35DenseForCausalLM"],
        "backbone_configs": {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": True,
            "text_config": {
                "attn_output_gate": True,
                "dtype": "bfloat16",
                "full_attention_interval": 4,
                "head_dim": 256,
                "hidden_size": 1024,
                "intermediate_size": 3584,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_value_head_dim": 128,
                "model_type": "qwen3_5_text",
                "mtp_num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_hidden_layers": 24,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-06,
                "tie_word_embeddings": True,
                "vocab_size": 248320,
                "mamba_ssm_dtype": "float32",
            },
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
            "num_memory_heads": 8,
            "num_kv_heads": 8,
            "chunk_tokens": 2048,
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

    def get_vocab(self):
        return {}


class AdaptedQwen35ConfigTest(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self._temporary.name)
        (self.directory / "config.json").write_text(
            json.dumps(fixture()), encoding="utf-8"
        )

    def tearDown(self):
        self._temporary.cleanup()

    def test_registry_maps_the_family_to_its_memt_class(self):
        self.assertEqual(MODEL_TYPES["memt_qwen3_5_dense"], "memt-qwen35-adapted")
        self.assertEqual(
            MEMT_ARCHITECTURES["memt_qwen3_5_dense"], "MemTQwen35DenseForCausalLM"
        )

    def test_validation_reports_family_and_memory_geometry(self):
        config = fixture()
        before = deepcopy(config)
        family, memory = validate_model_config(config)
        self.assertEqual(family, "memt-qwen35-adapted")
        self.assertEqual(
            memory.state_shapes,
            {
                layer: (1, 8, 256, 256)
                for layer in (3, 7, 11, 15, 19, 23)
            },
        )
        self.assertEqual(memory.chunk_tokens, 2048)
        self.assertEqual(config, before)

    def test_snapshot_identity_supports_the_dense_family(self):
        identity = snapshot_identity(
            fixture(), StubTokenizer(str(self.directory))
        )
        self.assertIsInstance(identity, str)
        self.assertEqual(len(identity), 64)

    def test_client_chat_format_uses_the_qwen_codec(self):
        chat_format, parser = load_chat_format(
            self.directory, tokenizer=StubTokenizer(str(self.directory))
        )
        self.assertIs(type(chat_format), QwenChatFormat)
        self.assertEqual(chat_format.encoding, "qwen-text-raw-v1")
        self.assertIsInstance(parser, QwenResponseParser)

    def test_launch_override_names_the_registered_memt_class(self):
        _, engine, _ = prepare(["--model-path", str(self.directory), "--dry-run"])
        index = engine.index("--json-model-override-args")
        override = json.loads(engine[index + 1])
        self.assertEqual(override["architectures"], ["MemTQwen35DenseForCausalLM"])
        self.assertIn("memt_runtime", override)

    @unittest.skipUnless(find_spec("sglang") is not None, "requires sglang")
    def test_sglang_override_resolves_the_memt_class(self):
        from sglang.srt.model_loader.utils import _model_impl_from_architecture
        from sglang.srt.models.registry import ModelRegistry
        from sglang.srt.utils.hf_transformers.config import get_config

        from memt_sglang.models.qwen35.hf_config import register_qwen35_config

        register_qwen35_config()
        config = get_config(
            str(self.directory),
            trust_remote_code=False,
            model_override_args={"architectures": ["MemTQwen35DenseForCausalLM"]},
        )
        self.assertEqual(config.architectures, ["MemTQwen35DenseForCausalLM"])

        ModelRegistry.register("memt_sglang.models", overwrite=True)
        model_class, resolved = ModelRegistry.resolve_model_cls(
            list(config.architectures)
        )
        self.assertEqual(model_class.__name__, "MemTQwen35DenseForCausalLM")
        self.assertEqual(_model_impl_from_architecture(resolved).name, "SGLANG")


if __name__ == "__main__":
    unittest.main()
