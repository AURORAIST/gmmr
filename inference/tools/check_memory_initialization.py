"""Read-only comparison with a disclosed initialization; difference is not training proof."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def compare_tensors(actual, reference):
    if not actual or actual.keys() != reference.keys():
        raise ValueError("Initialization audit requires identical nonempty tensor names")
    rows = []
    for name, value in actual.items():
        other = reference[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError("Initialization audit tensor shape/dtype mismatch")
        if not torch.isfinite(value).all() or not torch.isfinite(other).all():
            raise ValueError("Initialization audit requires finite weights")
        rows.append(dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
            bitwise_equal=torch.equal(value, other),
            max_abs_diff=(value.float() - other.float()).abs().max().item()))
    matches = sum(row["bitwise_equal"] for row in rows)
    return dict(tensors=len(rows), bitwise_matches=matches,
        classification="matches_reference_initialization" if matches == len(rows)
        else "differs_from_reference_initialization_training_unverified", rows=rows)


def audit(checkpoint, reference_root, *, seed=42):
    """Current dense adaptation's exporter initializes these exact six blocks."""
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("model_type") != "memt_qwen3_5_dense":
        raise ValueError("This initializer audit only supports the disclosed dense Qwen3.5 adaptation")
    sys.path.insert(0, str(reference_root / "training"))
    from vendor.memt_nano_hf.modeling_memt import MemTMemory

    source = reference_root / "training/vendor/memt_nano_hf/modeling_memt.py"
    text = config["backbone_configs"]["text_config"]
    actual = load_file(checkpoint / "memory.safetensors")
    reference = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for index in range(text["num_hidden_layers"]):
            if (index + 1) % text["full_attention_interval"]:
                continue
            block = MemTMemory(config["memt"], text["hidden_size"], text["num_attention_heads"],
                text["head_dim"], text["rms_norm_eps"])
            reference.update({f"model.language_model.layers.{index}.self_attn.memt.{k}":
                v.to(torch.bfloat16) for k, v in block.state_dict().items()})
    return dict(seed=seed, checkpoint=str(checkpoint), weights_sha256=hashlib.sha256(
        (checkpoint / "memory.safetensors").read_bytes()).hexdigest(),
        reference_source=str(source), reference_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope="Exact match establishes unchanged initialized tensors; non-match alone never establishes training or quality",
        **compare_tensors(actual, reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = audit(args.checkpoint, args.reference_root, seed=args.seed)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["classification"], f"{result['bitwise_matches']}/{result['tensors']}")


if __name__ == "__main__":
    main()
