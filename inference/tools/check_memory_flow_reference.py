"""Compare captured serving tensors with the separate HF memory equations on CPU."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def compare(checkpoint, probe, reference_root):
    sys.path.insert(0, str(reference_root / "training"))
    from vendor.memt_nano_hf.modeling_memt import MemTMemory

    config = json.loads((checkpoint / "config.json").read_text())
    text = config["backbone_configs"]["text_config"]
    result = json.loads((probe / "results.json").read_text())
    weights = load_file(checkpoint / "memory.safetensors")
    states = load_file(probe / "published-u0.safetensors")
    writer = next(r for r in result["snapshots"] if r["user"] == 0 and r["label"] == "published")
    reader = next(r for r in result["cases"] if r["user"] == 0 and r["arm"] == "stored_on")
    rows = []
    with torch.inference_mode():
        for layer in range(text["num_hidden_layers"]):
            if (layer + 1) % text["full_attention_interval"]:
                continue
            block = MemTMemory(config["memt"], text["hidden_size"], text["num_attention_heads"],
                text["head_dim"], text["rms_norm_eps"]).to(torch.bfloat16).eval()
            prefix = f"model.language_model.layers.{layer}.self_attn.memt."
            block.load_state_dict({k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}, strict=True)
            commit = next(r for r in writer["writer_flow"] if r["layer"] == layer)
            hidden = load_file(probe / "tensors" / commit["capture"])["hidden"]
            _, expected = block(hidden[None], None, commit=True)
            actual = states[f"memory.{layer}"]
            writer_error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
            captured = next(r for r in reader["flow"] if r["layer"] == layer and r["capture"])
            payload = load_file(probe / "tensors" / captured["capture"])
            expected, _ = block(payload["hidden"][None], actual, commit=False)
            reader_error = float((payload["residual"] - expected[0]).float().norm() / expected.float().norm().clamp_min(1e-12))
            rows.append(dict(layer=layer, writer_relative_l2=writer_error, reader_relative_l2=reader_error,
                writer_capture=commit["capture"], reader_capture=captured["capture"]))
    source = reference_root / "training/vendor/memt_nano_hf/modeling_memt.py"
    return dict(passed=bool(rows) and all(max(r["writer_relative_l2"], r["reader_relative_l2"]) < .05 for r in rows),
        relative_l2_limit=.05, limit_source="Existing training/memt_training/evaluation/validate_native.py alignment tolerance",
        source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), rows=rows,
        scope="Same captured native hidden inputs, actual fixed weights, independent CPU HF equations; BF16 consistency, not bitwise equality or recall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = compare(args.checkpoint, args.probe, args.reference_root)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Independent HF writer/reader alignment:", result["passed"])
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
