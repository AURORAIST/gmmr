from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from typing import Dict

from .errors import ManifestNotFound, ObjectNotFound, PageVersionNotFound
from .metadata import Manifest, PageVersion, SegmentVersion


@dataclass(frozen=True)
class ObjectRecord:
    object_id: str
    published_manifest_id: str


class PageVersionStore:
    def __init__(self):
        self._items: Dict[str, PageVersion] = {}

    def put(self, page_version: PageVersion) -> None:
        if page_version.page_version_id in self._items:
            raise ValueError(f"duplicate PageVersion id: {page_version.page_version_id}")
        self._items[page_version.page_version_id] = page_version

    def get(self, page_version_id: str) -> PageVersion:
        try:
            return self._items[page_version_id]
        except KeyError as exc:
            raise PageVersionNotFound(page_version_id) from exc

    def delete(self, page_version_id: str) -> None:
        self._items.pop(page_version_id, None)

    def count(self) -> int:
        return len(self._items)

    def all(self):
        return tuple(self._items.values())

    def ids(self):
        return tuple(self._items.keys())


class ManifestStore:
    def __init__(self):
        self._manifests: Dict[str, Manifest] = {}
        self._segments: Dict[str, SegmentVersion] = {}

    def put_segment(self, segment: SegmentVersion) -> None:
        if segment.segment_version_id in self._segments:
            raise ValueError(f"duplicate SegmentVersion id: {segment.segment_version_id}")
        self._segments[segment.segment_version_id] = segment

    def put_manifest(self, manifest: Manifest) -> None:
        if manifest.manifest_id in self._manifests:
            raise ValueError(f"duplicate Manifest id: {manifest.manifest_id}")
        if manifest.segment_version_id not in self._segments:
            raise ValueError("Manifest references an unknown SegmentVersion")
        self._manifests[manifest.manifest_id] = manifest

    def get_manifest(self, manifest_id: str) -> Manifest:
        try:
            return self._manifests[manifest_id]
        except KeyError as exc:
            raise ManifestNotFound(manifest_id) from exc

    def get_segment(self, segment_version_id: str) -> SegmentVersion:
        try:
            return self._segments[segment_version_id]
        except KeyError as exc:
            raise ManifestNotFound(f"SegmentVersion {segment_version_id}") from exc

    def delete_manifest(self, manifest_id: str) -> None:
        self._manifests.pop(manifest_id, None)

    def delete_segment(self, segment_version_id: str) -> None:
        self._segments.pop(segment_version_id, None)

    def segment_count(self) -> int:
        return len(self._segments)

    def manifest_count(self) -> int:
        return len(self._manifests)

    def all_manifests(self):
        return tuple(self._manifests.values())

    def all_segments(self):
        return tuple(self._segments.values())


class ObjectStore:
    def __init__(self):
        self._objects: Dict[str, ObjectRecord] = {}
        self._lock = RLock()

    def create(self, record: ObjectRecord) -> None:
        with self._lock:
            if record.object_id in self._objects:
                raise ValueError(f"duplicate object id: {record.object_id}")
            self._objects[record.object_id] = record

    def get(self, object_id: str) -> ObjectRecord:
        try:
            return self._objects[object_id]
        except KeyError as exc:
            raise ObjectNotFound(object_id) from exc

    def compare_and_swap_root(
        self, object_id: str, expected_manifest_id: str, new_manifest_id: str
    ) -> bool:
        """Internal primitive reserved for the transaction stage."""
        with self._lock:
            current = self.get(object_id)
            if current.published_manifest_id != expected_manifest_id:
                return False
            self._objects[object_id] = replace(
                current, published_manifest_id=new_manifest_id
            )
            return True

    def delete(self, object_id: str) -> None:
        with self._lock:
            if object_id not in self._objects:
                raise ObjectNotFound(object_id)
            del self._objects[object_id]

    def count(self) -> int:
        with self._lock:
            return len(self._objects)

    def all(self):
        with self._lock:
            return tuple(self._objects.values())
