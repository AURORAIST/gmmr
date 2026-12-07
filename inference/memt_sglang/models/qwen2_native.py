"""SGLang registry entry for the Qwen2 memory adaptation."""

from memt_sglang.runtime.hooks import install_sglang_hooks

install_sglang_hooks()

from memt_sglang.models.qwen2.model import MemTQwen2ForCausalLM

EntryClass = MemTQwen2ForCausalLM
