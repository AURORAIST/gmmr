"""SGLang registry entry for the dense Qwen3.5 adaptation."""

from memt_sglang.runtime.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_sglang.models.qwen35.model import MemTQwen35DenseForCausalLM

EntryClass = MemTQwen35DenseForCausalLM
