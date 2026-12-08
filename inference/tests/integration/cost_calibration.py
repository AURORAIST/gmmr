"""Recalibrate stage cost on the unchanged checkpoint using the existing harness.

Five rotated repeats separate stage-count correctness from noisy timing fits.
The resident arm is an unconstrained reference; streaming keeps its 16MiB ticket.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

import numpy as np
import streaming_acceptance as acceptance
import torch
from checkpoint_fixture import load_memory_blocks


def stages(shapes, window):
    queries = writes = 0
    for shape in shapes.values():
        heads = shape[1]
        head_bytes = shape[2] * shape[3] * 4
        queries += -(-heads // max(1, window // head_bytes))
        writes += -(-heads // max(1, window // (2 * head_bytes)))
    return (9 * queries + 6 * writes) / 15


def fit(points, resident_ms, *, subtract_dma):
    x = np.array([p["stages_per_forward"] for p in points])
    y = np.array(
        [
            p["mean_ms"]
            - resident_ms
            - (p["dma_ms_per_forward"] if subtract_dma else 0)
            for p in points
        ]
    )
    design = np.stack([x, np.ones_like(x)], axis=1)
    alpha, offset = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = design @ [alpha, offset]
    errors = []
    for held in range(len(x)):
        selected = [i for i in range(len(x)) if i != held]
        parameters = np.linalg.lstsq(design[selected], y[selected], rcond=None)[0]
        prediction = resident_ms + float(design[held] @ parameters)
        observed = resident_ms + y[held]
        errors.append(
            dict(
                window_bytes=points[held]["window_bytes"],
                absolute_error_ms=abs(prediction - observed),
                relative_error=abs(prediction - observed) / max(abs(observed), 1e-12),
            )
        )
    return dict(
        alpha_ms_per_stage=float(alpha),
        offset_ms=float(offset),
        residual_rmse_ms=float(np.sqrt(np.mean((predicted - y) ** 2))),
        leave_one_window_out=errors,
        subtract_measured_dma=subtract_dma,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    foreign = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if foreign and not args.allow_shared_gpu:
        raise SystemExit(
            "GPU is shared; use explicit exploratory opt-in or an idle window."
        )
    torch.set_num_threads(4)
    windows = [0, 512 << 10, 1 << 20, 2 << 20, 4 << 20]
    records = []
    reference = None
    acceptance.HBM, acceptance.HOST = 16 << 20, 512 << 20
    with torch.inference_mode():
        config, blocks = load_memory_blocks(args.checkpoint, layer_count=None)
        shapes = {layer: config.state_shapes[layer] for layer in blocks}
        torch.manual_seed(51)
        hidden = torch.randn(
            16, config.hidden_size, device="cuda", dtype=torch.bfloat16
        )
        for window in windows:
            acceptance.WINDOW = window or 4 << 20
            acceptance.run_arm(
                "window1" if window else "resident", blocks, shapes, hidden,
                warmup=True, defer_output_fingerprints=True,
            )
        for repeat in range(5):
            order = windows[repeat:] + windows[:repeat]
            for window in order:
                acceptance.WINDOW = window or 4 << 20
                observations, report = acceptance.run_arm(
                    "window1" if window else "resident", blocks, shapes, hidden,
                    defer_output_fingerprints=True,
                )
                if reference is None:
                    assert window == 0
                    reference = observations
                assert observations == reference, (repeat, window)
                replicas = report["page_metrics"]["replicas"]
                if window:
                    assert replicas is not None
                else:
                    assert replicas is None
                    replicas = {"operations": 0, "h2d_ms": 0.0, "d2h_ms": 0.0}
                actual = replicas["operations"] / 15
                predicted = stages(shapes, window) if window else 0
                if window:
                    assert actual == predicted, (actual, predicted)
                record = dict(
                    repeat=repeat,
                    window_bytes=window,
                    exact=True,
                    mean_ms=statistics.mean(report["latencies_seconds"]) * 1000,
                    stages_per_forward=actual,
                    predicted_stages=predicted,
                    dma_ms_per_forward=(replicas["h2d_ms"] + replicas["d2h_ms"]) / 15,
                    report=report,
                )
                records.append(record)
                print(
                    json.dumps({k: v for k, v in record.items() if k != "report"}),
                    flush=True,
                )
    medians = []
    for window in windows:
        selected = [p for p in records if p["window_bytes"] == window]
        medians.append(
            dict(
                window_bytes=window,
                mean_ms=statistics.median(p["mean_ms"] for p in selected),
                min_ms=min(p["mean_ms"] for p in selected),
                max_ms=max(p["mean_ms"] for p in selected),
                stages_per_forward=selected[0]["stages_per_forward"],
                dma_ms_per_forward=statistics.median(
                    p["dma_ms_per_forward"] for p in selected
                ),
            )
        )
    result = dict(
        passed=True,
        timing_scope="shared_gpu_exploratory" if foreign else "isolation_not_monitored",
        controlled_performance_claim=False,
        foreign_gpu_preflight=foreign,
        checkpoint=str(args.checkpoint.resolve()),
        geometry=shapes,
        hidden_tokens=16,
        hbm_budget_bytes=acceptance.HBM,
        host_budget_bytes=acceptance.HOST,
        records=records,
        medians=medians,
        effective_stage_fit=fit(medians[1:], medians[0]["mean_ms"], subtract_dma=False),
        dma_adjusted_fit=fit(medians[1:], medians[0]["mean_ms"], subtract_dma=True),
        limitations=[
            "One model and one geometry; no hardware independence or cross-model extrapolation is measured.",
            "Forward wall time excludes output fingerprints; CUDA stream elapsed time can still include dispatch gaps and waits, not only kernel compute.",
            "Resident allocation is an unconstrained reference, not required to fit the streaming ticket.",
            "DMA adjustment is diagnostic; shared-GPU event and wall times are not independent estimates of a hardware constant.",
        ],
        flags={
            name: value
            for name, value in os.environ.items()
            if name.startswith("MEMT_EXPERIMENT_")
        },
        harness_sha256=hashlib.sha256(
            Path(acceptance.__file__).read_bytes()
        ).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output_fingerprints_outside_timing=True,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
