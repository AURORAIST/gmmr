from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterator, Tuple

import numpy as np


class StagingStore:
    """Disk-backed transaction workspace; only one page is materialized per operation."""

    def __init__(self):
        self._temporary_directory = TemporaryDirectory(prefix="gmmr-staging-")
        self.directory = Path(self._temporary_directory.name)
        self._items: Dict[Tuple[int, ...], Tuple[Path, Tuple[int, ...], str, int]] = {}
        self._closed = False
        self.max_materialized_page_bytes = 0

    @staticmethod
    def _key(coordinate: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(int(x) for x in coordinate)

    def contains(self, coordinate) -> bool:
        return self._key(coordinate) in self._items

    def put(self, coordinate, payload) -> None:
        if self._closed:
            raise RuntimeError("StagingStore is closed")
        key = self._key(coordinate)
        array = np.ascontiguousarray(payload)
        self.max_materialized_page_bytes = max(
            self.max_materialized_page_bytes, int(array.nbytes)
        )
        name = "_".join(str(x) for x in key) + ".stage"
        path = self.directory / name
        temporary = path.with_suffix(".tmp")
        array.tofile(temporary)
        temporary.replace(path)
        self._items[key] = (path, tuple(array.shape), array.dtype.name, int(array.nbytes))

    def get(self, coordinate) -> np.ndarray:
        if self._closed:
            raise RuntimeError("StagingStore is closed")
        key = self._key(coordinate)
        try:
            path, shape, dtype_name, byte_length = self._items[key]
        except KeyError as exc:
            raise KeyError(key) from exc
        values = np.fromfile(path, dtype=np.dtype(dtype_name))
        expected = int(np.prod(shape))
        if values.size != expected or values.nbytes != byte_length:
            raise IOError(f"staged page file is incomplete: {path.name}")
        array = values.reshape(shape).copy()
        self.max_materialized_page_bytes = max(
            self.max_materialized_page_bytes, int(array.nbytes)
        )
        return array

    def keys(self):
        return tuple(self._items.keys())

    def discard(self, coordinate):
        key = self._key(coordinate)
        path, _, _, _ = self._items[key]
        path.unlink(missing_ok=True)
        del self._items[key]

    def items(self) -> Iterator[Tuple[Tuple[int, ...], np.ndarray]]:
        for coordinate in tuple(self._items.keys()):
            yield coordinate, self.get(coordinate)

    def clear(self) -> None:
        if self._closed:
            return
        for path, _, _, _ in self._items.values():
            path.unlink(missing_ok=True)
        self._items.clear()

    @property
    def used_bytes(self) -> int:
        return sum(item[3] for item in self._items.values())

    @property
    def disk_bytes(self) -> int:
        return self.used_bytes

    @property
    def page_count(self) -> int:
        return len(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._items.clear()
        self._closed = True
        self._temporary_directory.cleanup()


class PackedStagingStore:
    """Candidates written to the same sealed extents that a commit publishes."""

    def __init__(self, disk_store):
        self._disk = disk_store
        self._pack = None
        self._items = {}
        self.max_materialized_page_bytes = 0
        self.payload_bytes_written = 0
        self.closed = False

    def put(self, coordinate, payload):
        if self.closed:
            raise RuntimeError("StagingStore is closed")
        if self._pack is None:
            self._pack = self._disk.new_pack()
        extent = self._disk.append_to_pack(self._pack, payload)
        self._items[tuple(coordinate)] = extent
        self.payload_bytes_written += extent.length
        self.max_materialized_page_bytes = max(self.max_materialized_page_bytes, extent.length)

    def contains(self, coordinate):
        return tuple(coordinate) in self._items

    def get(self, coordinate):
        return self._disk.read_extent(self.extent(coordinate))

    def extent(self, coordinate):
        return self._items[tuple(coordinate)]

    def keys(self):
        return tuple(self._items)

    def discard(self, coordinate):
        del self._items[tuple(coordinate)]

    def seal(self):
        if self._pack is not None:
            self._disk.seal_pack(self._pack)

    @property
    def used_bytes(self):
        return sum(extent.length for extent in self._items.values())

    @property
    def disk_bytes(self):
        # Live item bytes hide intermediate extents left by repeated rewrites
        # of the same Page. The pack size is the real on-disk footprint.
        return 0 if self._pack is None else int(self._pack.size)

    def __bool__(self):
        return bool(self._items)

    def clear(self):
        self._items.clear()

    def close(self):
        if not self.closed:
            if self._pack is not None:
                self._disk.release_pack(self._pack)
                self._pack = None
            self.clear()
            self.closed = True
