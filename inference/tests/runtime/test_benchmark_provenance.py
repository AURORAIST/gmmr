"""Contaminated or changed runs must never become controlled speed evidence."""

import copy

import pytest

from tests.integration.benchmark_provenance import (
    assess_measurement,
    capture_sources,
    changed_sources,
)


def assess(**overrides):
    options = dict(
        preflight={"foreign_compute_processes": []}, exit_code=0,
        samples=[{"time": 1}], conflicts=[], errors=[],
        before={k: {"x.py": "old"} for k in ["runtime", "drivers", "native", "configuration"]},
        after={k: {"x.py": "old"} for k in ["runtime", "drivers", "native", "configuration"]},
    )
    options.update(overrides)
    return assess_measurement(**options)


def test_preflight_conflict_remains_disqualifying_after_foreign_job_exits():
    result = assess(preflight={"foreign_compute_processes": [{"pid": "123"}]})
    assert result["measurement_completed"]
    assert not result["performance_valid"]
    assert result["comparison_scope"] == "shared_gpu_exploratory"
    assert result["invalid_performance_reasons"] == ["foreign_gpu_preflight"]


@pytest.mark.parametrize("change", [
    {"exit_code": 1}, {"exit_code": None}, {"samples": []},
    {"errors": ["nvidia-smi failed"]},
    {"after": {"runtime": {"x.py": "changed"}}},
])
def test_incomplete_or_changed_run_is_invalid(change):
    result = assess(**change)
    assert not result["measurement_completed"]
    assert not result["performance_valid"]
    assert result["comparison_scope"] == "invalid"


def test_runtime_contamination_and_clean_run_are_distinct():
    assert assess()["performance_valid"]
    result = assess(conflicts=[{"process": {"pid": "123"}}])
    assert not result["performance_valid"] and result["measurement_completed"]
    assert "foreign_gpu_runtime" in result["invalid_performance_reasons"]


@pytest.mark.parametrize("path", [
    "native/sglang/srt/provider.py", "native/sglang/srt/controller.py",
    "tests/integration/driver.py", "tests/integration/helper.py",
    "memt_sglang/state.py", "patches/manifest.json", "pyproject.toml",
])
def test_native_helpers_runtime_and_patch_changes_invalidate(tmp_path, path):
    for relative in [
        "native/sglang/srt/provider.py", "native/sglang/srt/controller.py",
        "tests/integration/driver.py", "tests/integration/helper.py",
        "memt_sglang/state.py", "patches/manifest.json", "pyproject.toml",
    ]:
        p = tmp_path / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("original")
    before = capture_sources(tmp_path, tmp_path / "native")
    (tmp_path / path).write_text("modified while benchmark was running")
    after = capture_sources(tmp_path, tmp_path / "native")
    result = assess(before=before, after=after)
    assert len(result["changed_source_files"]) == 1
    assert not result["performance_valid"]
    assert not result["all_sources_unchanged"]


def test_added_and_deleted_dependencies_are_not_silently_ignored():
    before = {"native": {"deleted.py": "a", "stable.py": "b"}}
    after = {"native": {"added.py": "a", "stable.py": "b"}}
    original = copy.deepcopy(before)
    assert changed_sources(before, after) == ["native/added.py", "native/deleted.py"]
    assert before == original


def test_invalid_native_checkout_cannot_create_a_complete_snapshot(tmp_path):
    with pytest.raises(ValueError, match="contain sglang"):
        capture_sources(tmp_path, tmp_path / "missing")


def test_empty_source_inventory_never_counts_as_controlled_measurement():
    result = assess(before={}, after={})
    assert not result["performance_valid"] and not result["measurement_completed"]
    assert "source_snapshot_incomplete" in result["invalid_performance_reasons"]
