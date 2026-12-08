"""Small-N timing evidence cannot pass through pooling or omitted regressions."""

import json
import sys
from pathlib import Path

import pytest

from tools.paired_memory_benchmark import (
    analyze,
    checkpoint_manifest,
    main,
    paired_effect,
)


def test_five_consistent_paired_gains_have_exact_one_sided_bound():
    result = paired_effect([10.] * 5, [13., 14., 15., 14., 16.], lower_is_better=False)
    assert result["significantly_positive"]
    assert result["one_sided_median_lower_bound"] == pytest.approx(.3)
    assert result["confidence_at_least"] == .96875
    assert result["sign_test_p"] == .03125


def test_four_pairs_do_not_have_a_finite_95_percent_bound():
    result = paired_effect([10.] * 4, [20.] * 4, lower_is_better=False)
    assert result["one_sided_median_lower_bound"] is None
    assert not result["significantly_positive"]


def test_a_regression_in_one_of_five_pairs_prevents_significance():
    result = paired_effect([10.] * 5, [20., 20., 20., 20., 9.], lower_is_better=False)
    assert result["median_effect"] == 1
    assert not result["significantly_positive"]
    assert result["sign_test_p"] == .1875


def test_latency_reduction_uses_opposite_direction_from_throughput():
    result = paired_effect([10.] * 5, [7.] * 5, lower_is_better=True)
    assert result["median_effect"] == pytest.approx(.3)
    assert result["significantly_positive"]


@pytest.mark.parametrize("before,after", [([], []), ([1.], []), ([0.], [1.]),
                                       ([1.], [float("nan")])])
def test_missing_or_invalid_pairs_cannot_be_dropped(before, after):
    with pytest.raises(ValueError):
        paired_effect(before, after, lower_is_better=True)


def test_model_and_tokenizer_changes_are_not_hidden_by_unchanged_checkpoint_id(tmp_path):
    (tmp_path / "config.json").write_text('{"checkpoint_id":"fixed"}')
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_text('"tokenizer"')
    first = checkpoint_manifest(tmp_path)
    (tmp_path / "tokenizer.json").write_text('"changed"')
    second = checkpoint_manifest(tmp_path)
    assert first["config.json"] == second["config.json"]
    assert first != second
    (tmp_path / "model.safetensors").write_bytes(b"new weights")
    assert checkpoint_manifest(tmp_path) != second


def test_missing_checkpoint_is_not_a_reproducible_trial(tmp_path):
    with pytest.raises(ValueError, match="checkpoint/config"):
        checkpoint_manifest(tmp_path)


def test_graph_candidate_plan_keeps_eager_control_free_of_graph_flags(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    output = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", [
        "paired", "--output", str(output), "--checkpoint", str(checkpoint),
        "--baseline-sglang-python", str(tmp_path), "--candidate-sglang-python", str(tmp_path),
        "--baseline-mode", "hicache", "--candidate-mode", "hicache_graphs",
        "--candidate-window-graphs", "--dry-run", "--arms", "4M",
    ])
    main()
    commands = json.loads((output / "plan.json").read_text())["commands"]
    assert len(commands) == 10
    assert [Path(c[c.index("--output") + 1]).name for c in commands[:4]] == [
        "pair-00-A", "pair-00-B", "pair-01-B", "pair-01-A",
    ]
    for command in commands:
        candidate = command[command.index("--native-mode") + 1] == "hicache_graphs"
        assert ("--window-graphs" in command) == candidate


@pytest.fixture
def trials(tmp_path):
    for pair in range(5):
        for side in ["A", "B"]:
            output = tmp_path / f"pair-{pair:02}-{side}"
            (output / "http").mkdir(parents=True)
            record = dict(tokens_per_s=10. if side == "A" else 15.)
            for key in ["cycle_ms_p95", "query_ttft_ms_p95", "query_ms_p95", "itl_ms_p95", "commit_ms_p95"]:
                record[key] = 10. if side == "A" else 5.
            record["samples"] = [dict(text="same", output_ids=[1])]
            result = dict(
                commands={"4M": ["server", "--random-seed", "42", "--dtype", "bf16",
                                  "--attention-backend", "triton", "--mamba-ssm-dtype", "float32"]},
                identities={"4M": dict(config_sha256="config", memt_checkpoint_id="checkpoint", sglang_version="version")},
                workload="mixed", cache_phase="natural", numerics_tier="strict",
                whole_document_commit=False, max_new_tokens=8, primary_throughput_metric="tokens_per_s",
                native_state_reports={"4M": [dict(state_providers=dict(native_pools={"gdn": {"slot_capacity": 17}}))]},
                arms={"4M": [dict(concurrency=1, document_tokens=[64], prompt_tokens=64,
                                  records=[record], state_hashes=[{"layer": "same"}])]},
            )
            (output / "http/results.json").write_text(json.dumps(result))
            (output / "http/4M.log").write_text("max_total_num_tokens=65536, max_running_requests=5, context_len=4096\n")
            (output / "gpu-monitor.json").write_text(json.dumps(dict(
                measurement_completed=True, all_sources_unchanged=True, performance_valid=True)))
            source = {group: {"file": "same"} for group in ["runtime", "drivers", "configuration"]}
            source["native"] = {"provider": side}
            (output / "sources-before.json").write_text(json.dumps(source))
    return tmp_path


def test_synthetic_timing_success_is_not_overall_release_success(trials):
    result = analyze(trials, [], min_pairs=5, threshold=.2)
    assert result["paired_timing_subset_passed"]
    assert result["exact"]
    assert not result["overall_goal_achieved"]


def test_shared_gpu_never_passes_even_when_all_measured_metrics_improve(trials):
    p = trials / "pair-03-B/gpu-monitor.json"
    data = json.loads(p.read_text())
    data["performance_valid"] = False
    p.write_text(json.dumps(data))
    assert not analyze(trials, [], min_pairs=5, threshold=.2)["paired_timing_subset_passed"]


@pytest.mark.parametrize("change", ["capacity", "state", "source", "metric", "fraction"])
def test_incomparable_or_incomplete_trials_fail_before_speed_claim(trials, change):
    output = trials / "pair-03-B"
    if change == "capacity":
        (output / "http/4M.log").write_text("max_total_num_tokens=32768, max_running_requests=5,\n")
    elif change == "fraction":
        p = output / "http/results.json"
        data = json.loads(p.read_text())
        data["commands"]["4M"] += ["--mem-fraction-static", "0.8"]
        p.write_text(json.dumps(data))
    elif change == "source":
        (output / "sources-before.json").write_text(json.dumps({"runtime": {"file": "different"}}))
    else:
        p = output / "http/results.json"
        d = json.loads(p.read_text())
        if change == "state":
            d["arms"]["4M"][0]["state_hashes"] = [{"layer": "wrong"}]
        else:
            d["arms"]["4M"][0]["records"][0]["itl_ms_p95"] = None
        p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        analyze(trials, [], min_pairs=5, threshold=.2)



def mode_plan(trials):
    return [["driver", "--output", str(trials / f"pair-{index:02}-{side}"),
             "--gdn-transfer-mode", "synchronous" if side == "A" else "stream_ordered"]
            for index in range(5) for side in ["A", "B"]]


def set_ordered_reports(trials):
    for index in range(5):
        p = trials / f"pair-{index:02}-B/http/results.json"
        data = json.loads(p.read_text())
        data["native_state_reports"]["4M"][0]["gdn_offload"] = {"transfer_mode": "stream_ordered"}
        p.write_text(json.dumps(data))


def test_paired_trial_rejects_a_declared_mode_that_was_not_used(trials):
    with pytest.raises(ValueError, match="transfer mode"):
        analyze(trials, mode_plan(trials), min_pairs=5, threshold=.2)


def test_paired_trial_accepts_explicit_mode_ablation_with_same_resources(trials):
    set_ordered_reports(trials)
    result = analyze(trials, mode_plan(trials), min_pairs=5, threshold=.2)
    assert result["exact"] and result["paired_timing_subset_passed"]
    assert not result["overall_goal_achieved"]


def test_paired_trial_rejects_an_undeclared_mode_change(trials):
    set_ordered_reports(trials)
    with pytest.raises(ValueError, match="transfer mode"):
        analyze(trials, [], min_pairs=5, threshold=.2)
