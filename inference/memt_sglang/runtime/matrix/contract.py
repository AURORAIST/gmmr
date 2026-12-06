"""Minimal typed boundary between matrix algorithms and their storage runtime."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol, TypeVar

from memt_sglang.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_sglang.runtime.matrix.descriptor import MatrixDescriptor
from memt_sglang.runtime.matrix.plans import ExecutionMode, OperationPlan


@dataclass(frozen=True)
class MemoryContract:
    matrices: tuple[MatrixDescriptor, ...]
    compatibility: CompatibilityDescriptor
    modes: tuple[ExecutionMode, ...] = (ExecutionMode.FULL_WORKING_SET,)

    def __post_init__(self):
        object.__setattr__(self, "matrices", tuple(self.matrices))
        object.__setattr__(self, "modes", tuple(self.modes))
        if not self.matrices or len({x.matrix_id for x in self.matrices}) != len(
            self.matrices
        ):
            raise ValueError("Contracts require uniquely named matrices")
        if not self.modes or any(x not in tuple(ExecutionMode) for x in self.modes):
            raise ValueError("Invalid execution capabilities")

    @property
    def descriptors(self):
        return MappingProxyType({x.matrix_id: x for x in self.matrices})


Request = TypeVar("Request", contravariant=True)
Bindings = TypeVar("Bindings", contravariant=True)
Result = TypeVar("Result", covariant=True)


class ExecutionAdapter(Protocol[Request, Bindings, Result]):
    @property
    def contract(self) -> MemoryContract: ...

    def plan(
        self, descriptors: Mapping[str, MatrixDescriptor], request: Request
    ) -> OperationPlan: ...

    def execute(self, bindings: Bindings, request: Request) -> Result: ...

    def execute_stage(self, bindings: Bindings, request: Request, stage) -> None:
        """Optional per-stage entry point for ``ExecutionMode.TILED``.

        Adapters that declare ``TILED`` in their contract must implement this;
        the runtime calls it once per stage in dependency order with a
        window-scoped binding. Adapters that only support full working sets do
        not need it.
        """
        ...
