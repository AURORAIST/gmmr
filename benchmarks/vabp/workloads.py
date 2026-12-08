"""Deterministic independent Page workloads; no device allocations here."""
from dataclasses import dataclass

from gmmr import LayoutDescriptor, MatrixDescriptor
from gmmr.core.region import Region
from gmmr.execution.page_output_plan import ReadRegion

PATTERNS = ("cyclic", "grouped", "unique", "capacity-fit")


@dataclass(frozen=True)
class Workload:
    pattern: str = "cyclic"
    page_bytes: int = 1 << 20
    tiles: int = 64
    ready_window: int = 8

    def __post_init__(self):
        if self.pattern not in PATTERNS:
            raise ValueError("unknown workload")
        if (type(self.page_bytes) is not int or self.page_bytes < 256
                or self.page_bytes % 256):
            raise ValueError("page_bytes must be a positive multiple of 256")
        if type(self.tiles) is not int or self.tiles < 4 or self.tiles % 4:
            raise ValueError("tiles must be a positive multiple of four")
        if type(self.ready_window) is not int or self.ready_window < 1:
            raise ValueError("ready_window must be positive")

    @property
    def elements(self):
        return self.page_bytes // 4

    @property
    def source_pages(self):
        return self.tiles if self.pattern == "unique" else 4

    @property
    def trace(self):
        if self.pattern == "unique":
            return tuple(range(self.tiles))
        if self.pattern == "grouped":
            return tuple(i // (self.tiles // 4) for i in range(self.tiles))
        return tuple(i % 4 for i in range(self.tiles))

    @property
    def pool_bytes(self):
        # Conservative two-slot admission includes four alignment paddings
        # of at most 255 bytes. Keep both serial and pipeline budgets equal.
        return (6 if self.pattern == "capacity-fit" else 4) * self.page_bytes + 1024

    @property
    def residency_bytes(self):
        return (4 if self.pattern == "capacity-fit" else 3) * self.page_bytes

    def descriptor(self, pages):
        return MatrixDescriptor(
            "float32", (pages * self.elements,), (self.elements,),
            LayoutDescriptor("vabp-benchmark", (0,), 0),
        )


class TracePolicy:
    """Each output Page is independent and reads exactly one frozen input Page."""

    def __init__(self, workload):
        self.workload = workload
        self.trace = workload.trace

    def validate_output(self, descriptor):
        if descriptor != self.workload.descriptor(self.workload.tiles):
            raise ValueError("unexpected output descriptor")

    def read_regions(self, output):
        n = self.workload.elements
        start = self.trace[output.starts[0] // n] * n
        return (ReadRegion(0, Region((start,), (start + n,))),)

    def workspace_bytes(self, output):
        return 0
