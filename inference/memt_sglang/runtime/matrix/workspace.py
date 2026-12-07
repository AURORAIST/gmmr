"""Tensor-free workspace contracts supplied by execution adapters.

Each phase is an upper bound on simultaneously live scratch allocations, not
an allocation or a sum of temporaries from unrelated phases. Resident window
lanes are accounted separately. Model formulas belong in adapter modules.
"""

from dataclasses import dataclass


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class WorkspacePhase:
    name: str
    bytes_per_token: int = 0
    fixed_bytes: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Workspace phases require nonempty names")
        _integer(self.bytes_per_token, "bytes_per_token")
        _integer(self.fixed_bytes, "fixed_bytes")

    def scratch_bytes(self, tokens):
        _integer(tokens, "tokens")
        return self.fixed_bytes + self.bytes_per_token * tokens


@dataclass(frozen=True)
class WorkspaceRequirements:
    phases: tuple[WorkspacePhase, ...]

    def __post_init__(self):
        object.__setattr__(self, "phases", tuple(self.phases))
        if not self.phases or any(
            not isinstance(phase, WorkspacePhase) for phase in self.phases
        ):
            raise ValueError("Workspace requirements need declared phases")
        if len({phase.name for phase in self.phases}) != len(self.phases):
            raise ValueError("Workspace phase names must be unique")

    def scratch_bytes(self, tokens):
        _integer(tokens, "tokens")
        return max(phase.scratch_bytes(tokens) for phase in self.phases)


@dataclass(frozen=True)
class StreamingWorkspace:
    max_tokens: int
    lane_bytes: int
    hbm_bytes: int
    requirements: WorkspaceRequirements

    @property
    def peak_bytes(self):
        return self.lane_bytes + self.requirements.scratch_bytes(self.max_tokens)


def plan_streaming_workspace(
    requirements, hbm_bytes, window_bytes, buffers, requested_tokens
):
    """Invert adapter-provided phase bounds without knowing shapes or kernels."""
    if not isinstance(requirements, WorkspaceRequirements):
        raise ValueError("An execution adapter must declare WorkspaceRequirements")
    _integer(hbm_bytes, "hbm_bytes", 1)
    _integer(window_bytes, "window_bytes", 1)
    _integer(requested_tokens, "requested_tokens", 1)
    if type(buffers) is not int or buffers not in (1, 2):
        raise ValueError("Streaming workspace requires one or two lanes")
    lanes = buffers * window_bytes
    scratch = hbm_bytes - lanes
    capacity = requested_tokens
    for phase in requirements.phases:
        available = scratch - phase.fixed_bytes
        if available < 0:
            capacity = 0
            break
        if phase.bytes_per_token:
            capacity = min(capacity, available // phase.bytes_per_token)
    if capacity < 1:
        required = lanes + requirements.scratch_bytes(1)
        raise ValueError(
            f"Streaming HBM {hbm_bytes} bytes cannot admit one token: "
            f"adapter phases plus {lanes}-byte lanes require {required} bytes; "
            "raise --matrix-hbm-bytes or lower --matrix-window-bytes"
        )
    return StreamingWorkspace(capacity, lanes, hbm_bytes, requirements)
