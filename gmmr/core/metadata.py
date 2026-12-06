from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from .descriptor import MatrixDescriptor
from .region import Region


@dataclass(frozen=True, order=True)
class PageKey:
    object_id: str
    segment_id: str
    coordinate: Tuple[int, ...]

    def __post_init__(self):
        if not self.object_id or not self.segment_id:
            raise ValueError("object_id and segment_id must be non-empty")
        if not self.coordinate or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0
            for x in self.coordinate
        ):
            raise ValueError("page coordinate must be a non-empty tuple of non-negative integers")


@dataclass(frozen=True)
class PageVersion:
    page_version_id: str
    page_key: PageKey
    content_generation: int
    valid_region: Region
    dtype: str
    content_checksum: Optional[str] = None

    def __post_init__(self):
        if not self.page_version_id:
            raise ValueError("page_version_id must be non-empty")
        if self.content_generation < 0:
            raise ValueError("content_generation must be non-negative")
        if self.valid_region.rank != len(self.page_key.coordinate):
            raise ValueError("valid_region rank must match PageKey rank")


@dataclass(frozen=True)
class PageMap:
    """Small immutable reference PageMap for V0.

    A tuple representation is intentionally used in the reference model.
    It can later be replaced by a persistent tree without changing callers.
    """

    entries: Tuple[Tuple[PageKey, str], ...] = ()

    def __post_init__(self):
        keys = [key for key, _ in self.entries]
        if len(keys) != len(set(keys)):
            raise ValueError("PageMap contains duplicate PageKey entries")
        if any(not version_id for _, version_id in self.entries):
            raise ValueError("PageVersionId must be non-empty")
        normalized = tuple(sorted(self.entries, key=lambda item: item[0]))
        object.__setattr__(self, "entries", normalized)

    def get(self, key: PageKey) -> Optional[str]:
        index = bisect_left(self.entries, (key, ""))
        if index < len(self.entries) and self.entries[index][0] == key:
            return self.entries[index][1]
        return None

    def require(self, key: PageKey) -> str:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def with_updates(self, updates: Dict[PageKey, str]) -> "PageMap":
        merged = dict(self.entries)
        for key, version_id in updates.items():
            if not version_id:
                raise ValueError("PageVersionId must be non-empty")
            merged[key] = version_id
        return PageMap(tuple(merged.items()))

    def without(self, keys: Iterable[PageKey]) -> "PageMap":
        removed = set(keys)
        return PageMap(tuple((key, value) for key, value in self.entries if key not in removed))

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class SegmentVersion:
    segment_version_id: str
    shape: Tuple[int, ...]
    layout_epoch: int
    page_map: PageMap
    segment_id: Optional[str] = None
    descriptor: Optional[MatrixDescriptor] = None

    def __post_init__(self):
        if not self.segment_version_id:
            raise ValueError("segment_version_id must be non-empty")
        if not self.shape or any(dim < 0 for dim in self.shape):
            raise ValueError("SegmentVersion shape must be non-empty and non-negative")
        if self.layout_epoch < 0:
            raise ValueError("layout_epoch must be non-negative")

        # segment_id is the stable logical identity used by PageKey.
        # segment_version_id identifies one immutable version of that segment.
        key_segment_ids = {key.segment_id for key, _ in self.page_map.entries}
        if self.segment_id is None:
            if len(key_segment_ids) != 1:
                raise ValueError(
                    "segment_id must be supplied when PageMap is empty or spans multiple segments"
                )
            object.__setattr__(self, "segment_id", next(iter(key_segment_ids)))
        elif not self.segment_id:
            raise ValueError("segment_id must be non-empty")

        if key_segment_ids and key_segment_ids != {self.segment_id}:
            raise ValueError("all PageMap keys must belong to SegmentVersion.segment_id")

        if self.descriptor is not None:
            if self.descriptor.shape != self.shape:
                raise ValueError("SegmentVersion shape must match its MatrixDescriptor")
            if self.descriptor.layout.layout_epoch != self.layout_epoch:
                raise ValueError("SegmentVersion layout_epoch must match its descriptor")

    def require_descriptor(self) -> MatrixDescriptor:
        if self.descriptor is None:
            raise ValueError(
                "SegmentVersion has no versioned MatrixDescriptor; "
                "this legacy metadata object cannot be used for Runtime reads"
            )
        return self.descriptor


@dataclass(frozen=True)
class Manifest:
    manifest_id: str
    object_id: str
    generation: int
    parent_manifest_id: Optional[str]
    segment_version_id: str

    def __post_init__(self):
        if not self.manifest_id or not self.object_id or not self.segment_version_id:
            raise ValueError("Manifest IDs must be non-empty")
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.generation == 0 and self.parent_manifest_id is not None:
            raise ValueError("generation 0 must not have a parent")
        if self.generation > 0 and self.parent_manifest_id is None:
            raise ValueError("non-zero generation must identify its parent")
