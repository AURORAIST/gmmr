"""Do not infer training from names or substitute replay/missing cases for recall."""

import pytest
import torch

from tools.check_memory_initialization import compare_tensors
from tools.memory_quality_gate import ARMS, assess


def cases():
    return [dict(arm=arm, user=user, correct=arm == "full_history_control",
        other_user_codes=[], finish_reason={"type": "stop"}) for arm in ARMS for user in range(2)]


def test_full_history_success_does_not_pass_latent_memory():
    result = assess(cases(), users=2)
    assert result["context_control_passed"]
    assert not result["latent_recall_passed"] and not result["memory_quality_passed"]


def test_complete_latent_recall_and_restore_can_pass():
    rows = cases()
    for row in rows:
        row["correct"] = True
    assert assess(rows, users=2)["memory_quality_passed"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "truncated", "foreign"])
def test_missing_truncated_or_foreign_answers_cannot_pass(change):
    rows = cases()
    for row in rows:
        row["correct"] = True
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(dict(rows[-1]))
    elif change == "truncated":
        next(r for r in rows if r["arm"] == "stored_on")["finish_reason"] = {"type": "length"}
    else:
        next(r for r in rows if r["arm"] == "stored_on")["other_user_codes"] = ["other"]
    if change in {"missing", "duplicate"}:
        with pytest.raises(ValueError):
            assess(rows, users=2)
    else:
        assert not assess(rows, users=2)["memory_quality_passed"]


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), 0, 1.1, True])
def test_quality_threshold_is_finite_and_preregistered(threshold):
    with pytest.raises(ValueError):
        assess(cases(), users=2, minimum_accuracy=threshold)


def test_exact_initialization_requires_actual_parameters():
    value = {"reader.weight": torch.tensor([1., 2.])}
    assert compare_tensors(value, value)["classification"] == "matches_reference_initialization"
    other = {"reader.weight": torch.tensor([1., 3.])}
    result = compare_tensors(value, other)
    assert result["classification"] == "differs_from_reference_initialization_training_unverified"
    assert result["bitwise_matches"] == 0


@pytest.mark.parametrize("other", [{}, {"other.weight": torch.zeros(2)},
    {"reader.weight": torch.zeros(3)}, {"reader.weight": torch.tensor([float("nan"), 0.])}])
def test_weight_audit_does_not_hide_missing_shapes_or_nonfinite_values(other):
    with pytest.raises(ValueError):
        compare_tensors({"reader.weight": torch.ones(2)}, other)


@pytest.mark.asyncio
async def test_private_probe_route_is_absent_from_normal_server():
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from memt_sglang.runtime.server.http import install_http

    app = FastAPI()
    install_http(SimpleNamespace(app=app, get_global_state=lambda: pytest.fail("unexpected worker access")),
        dict(chunk_tokens=64, max_prefill_tokens=2048, memt_runtime=dict(
            max_sessions_per_rank=1, max_inflight_commits_per_rank=1, min_kv_tokens=1)), dp_size=1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/memt/recall_probe")).status_code == 404
