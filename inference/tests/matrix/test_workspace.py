"""Adapter-declared phase bounds admit work without model or tensor knowledge."""

import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from memt_sglang.runtime.matrix.workspace import (
    WorkspacePhase,
    WorkspaceRequirements,
    plan_streaming_workspace,
)


def test_different_phases_limit_different_token_counts():
    requirements = WorkspaceRequirements(
        (
            WorkspacePhase("scan", bytes_per_token=64, fixed_bytes=4096),
            WorkspacePhase("convert", bytes_per_token=128, fixed_bytes=1024),
        )
    )
    assert requirements.scratch_bytes(32) == 6144
    assert requirements.scratch_bytes(64) == 9216
    plan = plan_streaming_workspace(requirements, 10000, 1000, 2, 100)
    assert plan.max_tokens == 54
    assert plan.peak_bytes <= 10000
    assert plan.lane_bytes + requirements.scratch_bytes(55) > 10000
    assert asdict(plan)["requirements"]["phases"][1]["name"] == "convert"


def test_constant_workspace_does_not_create_an_unbounded_token_limit():
    requirements = WorkspaceRequirements((WorkspacePhase("constant", fixed_bytes=128),))
    plan = plan_streaming_workspace(requirements, 256, 128, 1, 12345)
    assert plan.max_tokens == 12345
    assert plan.peak_bytes == 256
    with pytest.raises(ValueError, match="cannot admit one token"):
        plan_streaming_workspace(requirements, 255, 128, 1, 12345)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "invalid", "bytes_per_token": -1},
        {"name": "invalid", "fixed_bytes": True},
    ],
)
def test_malformed_phase_declarations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        WorkspacePhase(**kwargs)


def test_missing_or_duplicate_phases_are_rejected():
    for phases in [(), (WorkspacePhase("x"), WorkspacePhase("x")), (None,)]:
        with pytest.raises(ValueError):
            WorkspaceRequirements(phases)
    with pytest.raises(ValueError, match="execution adapter"):
        plan_streaming_workspace({0: (1, 8, 256, 256)}, 16 << 20, 4 << 20, 1, 256)


def test_planning_imports_neither_framework_nor_model_modules():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from memt_sglang.runtime.matrix.contract import MemoryContract
from memt_sglang.runtime.matrix.workspace import WorkspacePhase, WorkspaceRequirements, plan_streaming_workspace
req = WorkspaceRequirements((WorkspacePhase('test-algorithm', 3, 17),))
assert plan_streaming_workspace(req, 100, 20, 1, 99).max_tokens == 21
assert 'torch' not in sys.modules and 'sglang' not in sys.modules
assert not any(k.startswith('memt_sglang.models') for k in sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "requirements,capacity,error",
    [
        (None, 100, ValueError),
        (WorkspaceRequirements((WorkspacePhase("non-memt", 20, 20),)), 59, MemoryError),
    ],
)
def test_missing_or_insufficient_workspace_rejects_before_projection(
    requirements, capacity, error
):
    from memt_sglang.runtime.execution.executor import MemoryRuntime

    adapter = SimpleNamespace(
        contract=SimpleNamespace(workspace=requirements), project_context=Mock()
    )
    runtime = object.__new__(MemoryRuntime)
    runtime.pool = SimpleNamespace(host_backed=True)
    runtime._matrix_bridge = SimpleNamespace(
        pages=SimpleNamespace(scratch_capacity=capacity)
    )
    runtime.matrix_adapter = lambda layer, compute: adapter
    # Neither the manager nor the supplied compute object knows about heads or
    # dimensions; a rejected admission must not reach projection/allocation.
    with pytest.raises(error):
        runtime._execute_matrix(0, object(), range(2), [0], [2])
    adapter.project_context.assert_not_called()
