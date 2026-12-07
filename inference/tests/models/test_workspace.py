"""Keep MemT's validated allocation envelope while declaring it at the adapter."""

from types import SimpleNamespace

import pytest

from memt_sglang.models.common.workspace import memt_workspace_requirements
from memt_sglang.runtime.matrix.workspace import plan_streaming_workspace
from memt_sglang.runtime.state.geometry import StateGeometry


@pytest.mark.parametrize("window", [512 << 10, 1 << 20, 2 << 20, 4 << 20])
def test_memt_declared_envelope_preserves_previous_validated_bounds(window):
    requirements = memt_workspace_requirements({3: (1, 8, 256, 256)}, window)
    for tokens in [1, 16, 72, 128, 2048, 8192]:
        previous = max(
            tokens * 8 * 256 * 32 + (3 * window + 1) // 2,
            tokens * 8 * 256 * 64 + (window + 1) // 2,
        ) + (1 << 20)
        assert requirements.scratch_bytes(tokens) == previous
    for buffers in [1, 2]:
        plan = plan_streaming_workspace(requirements, 16 << 20, window, buffers, 256)
        assert plan.peak_bytes <= 16 << 20


def test_startup_and_execution_adapters_declare_the_same_phase_envelope():
    from memt_sglang.models.common.matrix_adapter import MemTMatrixAdapter

    shapes = {3: (1, 8, 256, 256), 5: (1, 2, 32, 64)}
    window = 4 << 20
    pool = SimpleNamespace(geometry=StateGeometry(shapes))
    block = SimpleNamespace(supports_tiled_window=True)
    adapters = [
        MemTMatrixAdapter(pool, layer, block, tiled_window_bytes=window)
        for layer in shapes
    ]
    startup = memt_workspace_requirements(shapes, window)
    for tokens in [1, 72, 4096]:
        assert startup.scratch_bytes(tokens) == max(
            adapter.contract.workspace.scratch_bytes(tokens) for adapter in adapters
        )


def test_geometry_restrictions_are_owned_by_memt_provider():
    with pytest.raises(ValueError, match="MemT workspace expects"):
        memt_workspace_requirements({0: (8, 256, 256)}, 4 << 20)
