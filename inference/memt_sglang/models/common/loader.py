"""MemT family -> model class registered through SGLang's external package.

SGLang resolves the model class from ``hf_config.architectures`` alone, while a
MemT config class rewrites that field to the native backbone name so native
shape derivation and backend selection stay unchanged. ``launch.py`` therefore
names the MemT class in ``--json-model-override-args``; that override is applied
after the config class loads, so SGLang's own registry finds the entry without
patching its resolver.
"""

MEMT_ARCHITECTURES = {
    "memt_qwen3_5_dense": "MemTQwen35DenseForCausalLM",
    "memt_qwen2": "MemTQwen2ForCausalLM",
    "memt_qwen3_5_moe": "MemTQwen3_5MoeForCausalLM",
    "memt_deepseek_v4": "MemTDeepseekV4ForCausalLM",
    "memt_nemotron_h": "MemTNemotronHForCausalLM",
}
