"""MemT packed-writer bounds; shared by startup and execution adapters.

These formulas describe the current FP32 matrix state and packed projections.
Another algorithm must declare its own phases instead of reusing a MemT shape
heuristic. No tensor or serving framework is imported during preflight.
"""

from memt_sglang.runtime.matrix.workspace import WorkspacePhase, WorkspaceRequirements
from memt_sglang.runtime.state.geometry import StateGeometry

METADATA_RESERVE_BYTES = 1 << 20


def memt_workspace_requirements(shapes, window_bytes):
    if type(window_bytes) is not int or window_bytes <= 0:
        raise ValueError("MemT workspace requires a positive window byte limit")
    phases = []
    for layer, shape in StateGeometry(shapes).layer_shapes.items():
        if len(shape) != 4 or shape[0] != 1:
            raise ValueError("MemT workspace expects [1,H,K,V] state geometry")
        token_bytes = shape[1] * max(shape[2:]) * 32
        phases.extend(
            (
                WorkspacePhase(
                    f"layer.{layer}.state_scan",
                    token_bytes,
                    (3 * window_bytes + 1) // 2 + METADATA_RESERVE_BYTES,
                ),
                # Prepared operands remain live during gated RMS output conversion.
                # This phase holds more FP32 token tensors but fewer state copies.
                WorkspacePhase(
                    f"layer.{layer}.normalization",
                    2 * token_bytes,
                    (window_bytes + 1) // 2 + METADATA_RESERVE_BYTES,
                ),
            )
        )
    return WorkspaceRequirements(tuple(phases))
