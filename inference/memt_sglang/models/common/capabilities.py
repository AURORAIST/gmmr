# 以声明式能力档案描述各 MemT 家族，替代中心模块里的模型名硬编码分支。

"""Declarative per-family serving capabilities.

Validation, numerics, snapshot identity, chat formatting and worker
registration read one profile instead of branching on model names. Adding a
family means adding one declaration here; the released families keep the exact
values and error messages they previously hard-coded.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


def _frozen(mapping):
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class ModelCapabilities:
    """Serving facts that distinguish one MemT family from another."""

    # Import path of the family's parse_memory_config().
    memory_config_module: str
    # Accepted SGLang server-argument values.
    server_values: Mapping[str, tuple] = field(
        default_factory=lambda: MappingProxyType({})
    )
    # Worker-side HF config registration.
    hf_config_module: str = ""
    register_function: str = ""
    # Native batch-invariant Qwen operators vs the optional DSV4 profile.
    qwen_numerics: bool = True
    requires_c4_stable_topk: bool = False
    # HF memory identity and chat encoding.
    snapshot_codec: str = ""
    snapshot_uses_transformers_defaults: bool = False
    chat_format: str = "QwenChatFormat"
    chat_parser: str = "qwen"
    supports_deepseek_encoding: bool = False
    tokenizer_type: str | None = None
    # Parallel layout and native cache capabilities.
    coalescing_layout: str = "dp"
    require_tp_eq_dp: bool = False
    supports_native_hicache: bool = False
    # Released launch defaults that used to be model-name branches.
    strict_numerics_by_default: bool = False
    flash_prefill: bool = False
    launch_mamba_ssm_dtype: str | None = None
    # Environment values the release pins for this family.
    required_environment: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def enable_dp_attention(self):
        return self.server_values.get("enable_dp_attention") == (True,)


# Shared by the dense Qwen adaptations. Nano deliberately omits tp_size so a
# larger attention TP stays selectable.
_QWEN_SERVER = {
    "enable_dp_attention": (False,),
    "dp_size": (1,),
    "tp_size": (1,),
    "kv_cache_dtype": ("auto", "bfloat16"),
}

MODEL_CAPABILITIES = MappingProxyType(
    {
        "memt-qwen35-adapted": ModelCapabilities(
            memory_config_module="memt_sglang.models.qwen35.config",
            server_values=_frozen(
                {**_QWEN_SERVER, "mamba_ssm_dtype": ("float32",)}
            ),
            hf_config_module="memt_sglang.models.qwen35.hf_config",
            register_function="register_qwen35_config",
            snapshot_codec="qwen-text-raw-v1",
            chat_format="QwenChatFormat",
            supports_native_hicache=True,
            strict_numerics_by_default=True,
        ),
        "memt-qwen2-adapted": ModelCapabilities(
            memory_config_module="memt_sglang.models.qwen2.config",
            server_values=_frozen(_QWEN_SERVER),
            hf_config_module="memt_sglang.models.qwen2.hf_config",
            register_function="register_qwen2_config",
            snapshot_codec="qwen2-text-raw-v1",
            chat_format="Qwen2AdaptedChatFormat",
            strict_numerics_by_default=True,
        ),
        "memt-nano": ModelCapabilities(
            memory_config_module="memt_sglang.models.qwen.config",
            server_values=_frozen(
                {
                    "enable_dp_attention": (False,),
                    "kv_cache_dtype": ("auto", "bfloat16"),
                }
            ),
            hf_config_module="memt_sglang.models.qwen.hf_config",
            register_function="register_qwen_config",
            snapshot_codec="qwen-text-raw-v1",
            chat_format="QwenChatFormat",
            # The attention-TP leader can broadcast without DP attention.
            coalescing_layout="broadcast",
        ),
        "memt-flash": ModelCapabilities(
            memory_config_module="memt_sglang.models.deepseek.config",
            server_values=_frozen(
                {
                    "enable_dp_attention": (True,),
                    "kv_cache_dtype": ("auto", "fp8_e4m3"),
                }
            ),
            hf_config_module="memt_sglang.models.deepseek.hf_config",
            register_function="register_deepseek_config",
            qwen_numerics=False,
            requires_c4_stable_topk=True,
            snapshot_codec="deepseek-v4-native-raw-v1",
            snapshot_uses_transformers_defaults=True,
            chat_format="DeepSeekChatFormat",
            chat_parser="deepseek",
            supports_deepseek_encoding=True,
            tokenizer_type="deepseek_v4",
            # DP attention needs attention TP1, so tp_size must equal dp_size.
            require_tp_eq_dp=True,
            flash_prefill=True,
        ),
        # Pro requires DP1 and FP32 Mamba SSM state; its memory integration has
        # no DP-attention path. Like the Nano/Flash entries, this is enforced
        # before model load.
        "memt-pro": ModelCapabilities(
            memory_config_module="memt_sglang.models.nemotron.config",
            server_values=_frozen(
                {
                    "enable_dp_attention": (False,),
                    "dp_size": (1,),
                    "kv_cache_dtype": ("auto", "bfloat16"),
                    "mamba_ssm_dtype": ("float32",),
                }
            ),
            hf_config_module="memt_sglang.models.nemotron.hf_config",
            register_function="register_nemotron_config",
            qwen_numerics=False,
            snapshot_codec="nemotron-text-raw-v1",
            chat_format="NemotronChatFormat",
            launch_mamba_ssm_dtype="float32",
            required_environment=_frozen(
                {
                    "SGLANG_MAMBA_SSM_DTYPE": "float32",
                    "SGLANG_MAMBA_CONV_DTYPE": "bfloat16",
                }
            ),
        ),
    }
)

# Used while a family is still unresolved (model is None). It never grants a
# capability that a real family lacks.
GENERIC_CAPABILITIES = ModelCapabilities(
    memory_config_module="",
    qwen_numerics=False,
)


def declared_capabilities(model):
    """Profile for a released family, or None so callers keep their own error."""
    if model is None:
        return None
    return MODEL_CAPABILITIES.get(model)


def capabilities_for(model):
    """Profile for a family; unknown models raise with the model name."""
    if model is None:
        return GENERIC_CAPABILITIES
    profile = MODEL_CAPABILITIES.get(model)
    if profile is None:
        raise ValueError(f"Unsupported MemT model family: {model!r}")
    return profile
