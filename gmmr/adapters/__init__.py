"""Adapter SPI (Experimental).

``gmmr.adapters`` only depends on the public core API. Importing ``gmmr`` never
imports this package.
"""

from .contract import (
    DecompositionPolicy, MemoryAdapter, MemoryContract, MemoryDescriptor,
    NumericalPolicy, OperatorDescriptor, ResourceProfile,
)
from .conformance import (
    ConformanceCheck, ConformanceReport, run_conformance,
)
from .reference import ReferenceAdapter
from .update import UpdateOperator, UpdateExecutionOptions, build_update_operator
from .registry import ENTRY_POINT_GROUP, AdapterInfo, load, registry

__all__ = [
    "MemoryDescriptor", "NumericalPolicy", "ResourceProfile",
    "OperatorDescriptor", "DecompositionPolicy", "MemoryContract",
    "MemoryAdapter", "AdapterInfo", "ENTRY_POINT_GROUP", "load", "registry",
    "ConformanceCheck", "ConformanceReport", "run_conformance",
    "ReferenceAdapter", "UpdateOperator", "UpdateExecutionOptions",
    "build_update_operator",
]
