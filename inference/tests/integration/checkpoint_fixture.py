"""Local checkpoint blocks for kernel regression; training/recall require separate evidence."""

import json

from safetensors.torch import load_file

from memt_sglang.models.qwen.layer import QwenMemoryBlock
from memt_sglang.models.qwen2.config import parse_memory_config as parse_qwen2
from memt_sglang.models.qwen35.config import parse_memory_config as parse_qwen35

PARSERS = {
    "memt_qwen2": parse_qwen2,
    "memt_qwen3_5_dense": parse_qwen35,
}
# The bounded native backbone nests its decoder under `language_model`; the
# Qwen2 adaptation keeps the released layer path.
PREFIXES = {
    "memt_qwen2": "model.layers.{layer}.self_attn.memt.",
    "memt_qwen3_5_dense": "model.language_model.layers.{layer}.self_attn.memt.",
}


def load_memory_blocks(checkpoint, *, layer_count=2):
    fields = json.loads((checkpoint / "config.json").read_text())
    model_type = fields.get("model_type")
    if model_type not in PARSERS:
        raise ValueError(f"Unsupported memory checkpoint type {model_type!r}")
    config = PARSERS[model_type](fields)
    prefix = PREFIXES[model_type]
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    files = {filename for key, filename in index.items() if ".memt." in key}
    weights = {}
    for filename in sorted(files):
        weights.update(load_file(str(checkpoint / filename)))
    layers = config.layers if layer_count is None else config.layers[:layer_count]
    blocks = {}
    for layer in layers:
        head = prefix.format(layer=layer)
        block = QwenMemoryBlock(config, device="cuda")
        block.load_state_dict(
            {
                key.removeprefix(head): value
                for key, value in weights.items()
                if key.startswith(head)
            },
            strict=True,
        )
        blocks[layer] = block
    return config, blocks
