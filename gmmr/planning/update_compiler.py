"""Pure geometry compiler for snapshot-bound dynamic matrix updates.

No allocation, payload access or publication occurs here. Consumers must
validate the base snapshot and execute declared transitions transactionally.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterator, Literal

from ..core.descriptor import MatrixDescriptor
from ..core.region import Region


def _intersection(a: Region, b: Region) -> Region:
    starts = tuple(max(x, y) for x, y in zip(a.starts, b.starts))
    stops = tuple(max(s, min(x, y)) for s, x, y in zip(starts, a.stops, b.stops))
    return Region(starts, stops)


def _subtract(a: Region, b: Region) -> tuple[Region, ...]:
    """Disjoint rectangles covering a minus b, at most twice the rank."""
    overlap = _intersection(a, b)
    if overlap.is_empty:
        return () if a.is_empty else (a,)
    starts, stops = list(a.starts), list(a.stops)
    result = []
    for axis in range(a.rank):
        if starts[axis] < overlap.starts[axis]:
            end = stops.copy()
            end[axis] = overlap.starts[axis]
            result.append(Region(tuple(starts), tuple(end)))
            starts[axis] = overlap.starts[axis]
        if stops[axis] > overlap.stops[axis]:
            begin = starts.copy()
            begin[axis] = overlap.stops[axis]
            result.append(Region(tuple(begin), tuple(stops)))
            stops[axis] = overlap.stops[axis]
    return tuple(result)


def _coordinates(grid):
    return product(*(range(n) for n in grid))


def _inside(coordinate, grid):
    return all(c < n for c, n in zip(coordinate, grid))


@dataclass(frozen=True)
class UpdateSpec:
    """Geometry only: writes are explicit disjoint dense logical regions.

    Sparse and algorithm-specific read dependencies require a later extension.
    fill_new declares initialization of otherwise unwritten newly exposed cells.
    """
    target: MatrixDescriptor
    writes: tuple[Region, ...] = ()
    fill_new: bool = False

    def __post_init__(self):
        if not isinstance(self.target, MatrixDescriptor):
            raise TypeError("target must be MatrixDescriptor")
        if type(self.fill_new) is not bool:
            raise TypeError("fill_new must be bool")
        writes = tuple(Region(tuple(r.starts), tuple(r.stops)) for r in self.writes)
        for i, region in enumerate(writes):
            region.validate_within(self.target.shape)
            if region.is_empty:
                raise ValueError("empty write region")
            if any(not _intersection(region, other).is_empty for other in writes[:i]):
                raise ValueError("overlapping write regions")
        object.__setattr__(self, "writes", writes)


@dataclass(frozen=True)
class PageTransition:
    coordinate: tuple[int, ...]
    kind: Literal["INHERIT", "PRODUCE", "MERGE", "DROP"]
    old_region: Region | None
    new_region: Region | None
    writes: tuple[Region, ...] = ()
    preserve: tuple[Region, ...] = ()
    initialize: tuple[Region, ...] = ()


@dataclass(frozen=True)
class UpdatePlan:
    """Geometry plan labeled by base manifest; not an execution authorization."""
    base_manifest_id: str
    base: MatrixDescriptor
    spec: UpdateSpec

    def transitions(self) -> Iterator[PageTransition]:
        target = self.spec.target
        old_grid, new_grid = self.base.page_grid, target.page_grid
        same_layout = self.base.page_shape == target.page_shape and self.base.layout == target.layout
        old_extent = Region.full(self.base.shape)
        for q in _coordinates(new_grid):
            new = target.page_valid_region(q)
            old = self.base.page_valid_region(q) if same_layout and _inside(q, old_grid) else None
            writes = tuple(r for w in self.spec.writes
                           if not (r := _intersection(new, w)).is_empty)
            remaining = (new,)
            for w in writes:
                remaining = tuple(piece for r in remaining for piece in _subtract(r, w))
            preserve = tuple(p for r in remaining
                             if not (p := _intersection(r, old_extent)).is_empty)
            initialize = tuple(p for r in remaining for p in _subtract(r, old_extent))
            if old == new and not writes:
                kind = "INHERIT"
            elif preserve:
                kind = "MERGE"
            else:
                kind = "PRODUCE"
            yield PageTransition(q, kind, old, new, writes, preserve, initialize)
        for q in _coordinates(old_grid):
            if not same_layout or not _inside(q, new_grid):
                yield PageTransition(q, "DROP", self.base.page_valid_region(q), None)


def compile_update(spec: UpdateSpec, base: MatrixDescriptor, *,
                   base_manifest_id: str) -> UpdatePlan:
    """Validate geometry without allocating a full page-transition table.

    The caller must bind base_manifest_id to a real immutable snapshot.
    Relayout is deliberately rejected until source-fragment resolution exists.
    """
    if not isinstance(spec, UpdateSpec) or not isinstance(base, MatrixDescriptor):
        raise TypeError("expected UpdateSpec and MatrixDescriptor")
    if not isinstance(base_manifest_id, str) or not base_manifest_id:
        raise ValueError("base manifest identity required")
    target = spec.target
    if base.rank != target.rank or base.dtype != target.dtype:
        raise ValueError("rank/dtype change requires a separate operator")
    if base.page_shape != target.page_shape or base.layout != target.layout:
        raise ValueError("relayout requires source-fragment compilation")
    if not spec.fill_new:
        for new_region in _subtract(Region.full(target.shape), Region.full(base.shape)):
            covered = sum(_intersection(new_region, w).size for w in spec.writes)
            if covered != new_region.size:
                raise ValueError("new cells require explicit writes or initialization")
    return UpdatePlan(base_manifest_id, base, spec)
