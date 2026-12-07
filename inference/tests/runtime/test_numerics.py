"""Numerics profiles follow the selected backbone, not its checkpoint label."""

from types import SimpleNamespace

import pytest
import torch

from memt_sglang.runtime.features import numerics_tier, validate_numerics_tier


@pytest.mark.parametrize(
    "model", ["memt-nano", "memt-qwen2-adapted", "memt-qwen35-adapted"]
)
def test_qwen_strict_uses_native_determinism_without_dsv4_switches(model):
    args = SimpleNamespace(enable_deterministic_inference=True)
    assert (
        validate_numerics_tier(
            args, environment={"MEMT_NUMERICS": "strict"}, model=model
        )
        == "strict"
    )
    assert numerics_tier(args=args, environment={}, model=model) == "strict"


@pytest.mark.parametrize("model", ["memt-qwen2-adapted", "memt-qwen35-adapted"])
def test_qwen_strict_requires_native_determinism(model):
    with pytest.raises(ValueError, match="enable-deterministic-inference"):
        validate_numerics_tier(
            SimpleNamespace(enable_deterministic_inference=False),
            environment={"MEMT_NUMERICS": "strict"},
            model=model,
        )


def test_flash_strict_still_requires_its_arithmetic_profile():
    with pytest.raises(ValueError, match="SGLANG_DSV4"):
        validate_numerics_tier(
            SimpleNamespace(enable_deterministic_inference=True),
            environment={"MEMT_NUMERICS": "strict"},
            model="memt-flash",
        )


def test_context_slicing_keeps_optional_writer_operands():
    from memt_sglang.models.common.matrix_adapter import MemTMatrixAdapter

    value = torch.zeros(1, 3, 2, 4)
    context = ((value,), None, None, (value, None))
    sliced = MemTMatrixAdapter.slice_context(context, 1, 3)
    assert sliced[3][0].shape == (1, 2, 2, 4)
    assert sliced[3][1] is None
