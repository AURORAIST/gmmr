"""Explicit semantic compatibility; missing evidence never implies reuse."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class Compatibility(StrEnum):
    REUSABLE = "reusable"
    TRANSFORMABLE = "transformable"
    INVALID = "invalid"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CompatibilityDescriptor:
    model_id: str
    schema: str
    semantics: str
    dependencies: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if any(
            not isinstance(x, str) or not x
            for x in (self.model_id, self.schema, self.semantics)
        ):
            raise ValueError(
                "Compatibility descriptors require named schema and semantics"
            )
        values = tuple(sorted(tuple(x) for x in self.dependencies))
        if any(
            len(x) != 2 or any(not isinstance(v, str) or not v for v in x)
            for x in values
        ):
            raise ValueError(
                "Dependencies require nonempty component and fingerprint pairs"
            )
        if len({x[0] for x in values}) != len(values):
            raise ValueError("Duplicate dependency component")
        object.__setattr__(self, "dependencies", values)


@dataclass(frozen=True)
class CompatibilityDecision:
    status: Compatibility
    reason: str


class CompatibilityPolicy(Protocol):
    def check(
        self, source: CompatibilityDescriptor, target: CompatibilityDescriptor
    ) -> CompatibilityDecision: ...


class ExactCompatibility:
    def check(self, source, target):
        if source.schema != target.schema or source.semantics != target.semantics:
            return CompatibilityDecision(
                Compatibility.INVALID, "Schema or execution semantics changed"
            )
        if source.dependencies and source == target:
            return CompatibilityDecision(
                Compatibility.REUSABLE, "Exact dependency identity"
            )
        return CompatibilityDecision(
            Compatibility.UNKNOWN, "No proof of equivalent dependencies"
        )


def require_compatible(policy, source, target):
    decision = policy.check(source, target)
    if decision.status != Compatibility.REUSABLE:
        raise ValueError(f"State compatibility is {decision.status}: {decision.reason}")
    return decision
