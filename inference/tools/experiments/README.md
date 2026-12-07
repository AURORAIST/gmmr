# Experiment suite

The E1-E7 scripts measure session-state serving: capacity under eviction,
memory+KV restore versus re-prefill, ablation of the eviction/storage paths,
restore fidelity, crash recovery, per-session storage growth, and sensitivity
to load, think time and append length.

## Fixed publication matrix

The paper uses one main model and one appendix model. Do not compare numbers
produced by different models under the same `latest` name.

| Role | Checkpoint | Families | Experiments |
| --- | --- | --- | --- |
| Main | `MemT-Qwen2-0.5B-Initial` | `memt_qwen2` | E1-E7 |
| Appendix | `MemT-Qwen3.5-0.8B-Initial` | `memt_qwen3_5_dense` | E4, E6 |

E8 is the external baseline and real-trace experiment; run it separately because
it needs a local trace file:

```bash
python -m tools.experiments.run e8 \
  --model /models/MemT-Qwen2-0.5B-Initial \
  --base-model /models/Qwen2.5-0.5B-Instruct \
  --trace /data/syfi_coding_trace.jsonl.gz
```

The trace is the public TraceLab coding-agent trace (CC BY 4.0), available at
`https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz`.
E8 replays its round shape with per-turn eviction for MemT and compares against
a vanilla SGLang server with hierarchical KV cache on the same-size base model.
This is a serving-path comparison, not a model-quality comparison.

Run the matrix from `inference/`:

```bash
python -m tools.experiments.matrix
```

Use `--main-model` / `--appendix-model` for other paths, `--only e4` to rerun
one experiment, and `--dry-run` to print the commands.

Results are written under `tools/experiments/results/` and are ignored by git.
Each run writes both a timestamped file and a model-tagged latest file, for
example `latest-e4-fidelity-MemT-Qwen2-0.5B-Initial.json`. The model tag is
derived from the path in `config.json`; a Qwen3.5 appendix run cannot overwrite
the Qwen2 main result.

## Figures

```bash
python -m tools.experiments.plot
```

The script reads the model-tagged latest files and writes PNG/PDF figures to
`inference/figures/`. E1 is a grouped goodput chart, E2 the restore/re-prefill
crossover, E3 the ablation latency bars, E4 the fidelity matrix, E6 per-session
storage growth, and E7 the sensitivity panels.

## Measurement notes

- Single RTX 5090, SGLang 0.5.16, unquantized BF16 weights, greedy decoding
  where exactness is compared.
- Session KV copies run inline by default (`MEMT_KV_SYNC=1`). The deferred
  copy (`MEMT_KV_SYNC=0`) is opt-in and experimental: under E2 session churn it
  corrupted the KV allocator's free list.
- Workloads are synthetic agent sessions. `workloads.load_trace()` accepts a
  TraceLab-shaped replay file, but the matrix above does not include a trace
  run yet.
- Hybrid GDN checkpoints (Nano and dense Qwen3.5) restore memory only. Their
  session KV copy is intentionally skipped, so E4's memory+KV arm is reported
  only for the Qwen2 main model.
- The scripts use one process per server and fixed seeds; repeat runs to obtain
  confidence intervals before making statistical claims.
