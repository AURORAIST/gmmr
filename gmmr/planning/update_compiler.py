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

    Sparse coordinates are normalized to singleton writes per target page.
    Algorithm-specific read dependencies require a later extension.
    fill_new declares initialization of otherwise unwritten newly exposed cells.
    """
    target: MatrixDescriptor
    writes: tuple[Region, ...] = ()
    fill_new: bool = False
    sparse: tuple[tuple[int, ...], ...] = ()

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
        sparse = tuple(tuple(q) for q in self.sparse)
        seen = set()
        for q in sparse:
            if len(q) != self.target.rank or any(
                type(c) is not int or c < 0 or c >= n
                for c, n in zip(q, self.target.shape)
            ):
                raise ValueError("sparse coordinate outside target")
            if q in seen:
                raise ValueError("duplicate sparse coordinate")
            if any(all(a <= c < b for a, c, b in zip(w.starts, q, w.stops))
                   for w in writes):
                raise ValueError("sparse coordinate overlaps dense write")
            seen.add(q)
        object.__setattr__(self, "sparse", sparse)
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
    source_fragments: tuple[tuple[tuple[int, ...], Region], ...] = ()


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
        sparse_by_page = {}
        for point in self.spec.sparse:
            page = tuple(c // n for c, n in zip(point, target.page_shape))
            sparse_by_page.setdefault(page, []).append(
                Region(point, tuple(c + 1 for c in point)))
        for q in _coordinates(new_grid):
            new = target.page_valid_region(q)
            old = self.base.page_valid_region(q) if same_layout and _inside(q, old_grid) else None
            writes = tuple(r for w in self.spec.writes
                           if not (r := _intersection(new, w)).is_empty) + tuple(sparse_by_page.get(q, ()))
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
            fragments = []
            if kind == "MERGE":
                from ..core.page_resolver import PageResolver
                for region in preserve:
                    for fragment in PageResolver.iter_resolve(
                        "geometry", "base", region, self.base
                    ):
                        fragments.append((fragment.page_key.coordinate, fragment.global_region))
            yield PageTransition(q, kind, old, new, writes, preserve, initialize, tuple(fragments))
        for q in _coordinates(old_grid):
            if not same_layout or not _inside(q, new_grid):
                yield PageTransition(q, "DROP", self.base.page_valid_region(q), None)


def compile_update(spec: UpdateSpec, base: MatrixDescriptor, *,
                   base_manifest_id: str) -> UpdatePlan:
    """Validate geometry without allocating a full page-transition table.

    The caller must bind base_manifest_id to a real immutable snapshot.
    Layout changes must advance the layout epoch.
    """
    if not isinstance(spec, UpdateSpec) or not isinstance(base, MatrixDescriptor):
        raise TypeError("expected UpdateSpec and MatrixDescriptor")
    if not isinstance(base_manifest_id, str) or not base_manifest_id:
        raise ValueError("base manifest identity required")
    target = spec.target
    if base.rank != target.rank or base.dtype != target.dtype:
        raise ValueError("rank/dtype change requires a separate operator")
    if base.page_shape != target.page_shape or base.layout != target.layout:
        if target.layout.layout_epoch <= base.layout.layout_epoch:
            raise ValueError("relayout requires an increased layout epoch")
    if not spec.fill_new:
        for new_region in _subtract(Region.full(target.shape), Region.full(base.shape)):
            covered = sum(_intersection(new_region, w).size for w in spec.writes)
            covered += sum(all(a <= c < b for a, c, b in
                               zip(new_region.starts, q, new_region.stops))
                           for q in spec.sparse)
            if covered != new_region.size:
                raise ValueError("new cells require explicit writes or initialization")
    return UpdatePlan(base_manifest_id, base, spec)
