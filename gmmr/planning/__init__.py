"""Experimental batch planning layer. Not part of the Stable public API."""

from .executor import (
    BatchExecutionError,
    BatchExecutionResult,
    PageTaskResult,
    VABPExecutor,
    execute_batch,
)
from .footprint import (
    BatchBindings,
    ObjectReadFootprint,
    PageVersionFootprint,
    TaskFootprint,
    VersionAwareCostModel,
)
from .task import BatchSpec, PageTaskOperation, TaskSpec
from .vabp import PlanReport, VABPPlanner

__all__ = [
    "BatchBindings",
    "BatchExecutionError",
    "BatchExecutionResult",
    "BatchSpec",
    "ObjectReadFootprint",
    "PageVersionFootprint",
    "PageTaskOperation",
    "PageTaskResult",
    "PlanReport",
    "TaskFootprint",
    "TaskSpec",
    "VABPExecutor",
    "VABPPlanner",
    "VersionAwareCostModel",
    "execute_batch",
]
