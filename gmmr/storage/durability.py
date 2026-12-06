"""Crash-durable storage: append-only journal, checkpoint and recovery.

Nothing here is enabled unless ``Runtime.open(..., storage=...)`` is used. The
default temporary-directory behaviour is unchanged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..core.descriptor import LayoutDescriptor, MatrixDescriptor
from ..errors import DataCorruption, StorageFailure, StorageInUse
from ..core.metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from .metadata_store import GroupRecord, ObjectRecord
from ..core.region import Region

SCHEMA_VERSION = 1
CHECKPOINT_NAME = "state.json"


# --------------------------------------------------------------------------- #
# Configuration and reports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StorageConfig:
    """Explicit durable-storage settings.

    ``directory=None`` keeps the in-memory/temporary behaviour. ``durable``
    enables the journal, fsync and crash recovery; a bare ``Path`` passed to
    ``Runtime.open(storage=...)`` is equivalent to ``durable=True``.
    """

    directory: Optional[Path] = None
    durable: bool = False
    fsync: bool = True
    checkpoint_bytes: int = 64 << 20
    remove_orphans: bool = True
    fault_hook: Optional[Callable[[str], None]] = None

    def __post_init__(self):
        if self.directory is not None:
            object.__setattr__(self, "directory", Path(self.directory))
        if not isinstance(self.durable, bool) or not isinstance(self.fsync, bool):
            raise TypeError("durable and fsync must be booleans")
        if not isinstance(self.remove_orphans, bool):
            raise TypeError("remove_orphans must be a boolean")
        if (
            not isinstance(self.checkpoint_bytes, int)
            or isinstance(self.checkpoint_bytes, bool)
            or self.checkpoint_bytes < 0
        ):
            raise ValueError("checkpoint_bytes must be a non-negative integer")
        if self.fault_hook is not None and not callable(self.fault_hook):
            raise TypeError("fault_hook must be callable")


@dataclass(frozen=True)
class RecoveryReport:
    """What a durable ``Runtime.open`` replayed from disk."""

    replayed_records: int
    discarded_records: int
    orphans_removed: int
    last_seq: int
    checkpoint_loaded: bool


# --------------------------------------------------------------------------- #
# JSON encoding helpers
# --------------------------------------------------------------------------- #


def _canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _record_crc(seq: int, record_type: str, body: dict) -> str:
    return sha256(_canonical({"seq": seq, "type": record_type, "body": body})).hexdigest()


def _region_to_json(region: Region) -> dict:
    return {"starts": list(region.starts), "stops": list(region.stops)}


def _region_from_json(payload: dict) -> Region:
    return Region(tuple(payload["starts"]), tuple(payload["stops"]))


def _descriptor_to_json(descriptor: MatrixDescriptor) -> dict:
    return {
        "dtype": descriptor.dtype,
        "shape": list(descriptor.shape),
        "page_shape": list(descriptor.page_shape),
        "layout": {
            "layout_id": descriptor.layout.layout_id,
            "axis_order": list(descriptor.layout.axis_order),
            "layout_epoch": descriptor.layout.layout_epoch,
        },
    }


def _descriptor_from_json(payload: dict) -> MatrixDescriptor:
    layout = payload["layout"]
    return MatrixDescriptor(
        payload["dtype"],
        tuple(payload["shape"]),
        tuple(payload["page_shape"]),
        LayoutDescriptor(
            layout["layout_id"],
            tuple(layout["axis_order"]),
            int(layout["layout_epoch"]),
        ),
    )


def _key_to_json(key: PageKey) -> dict:
    return {
        "object_id": key.object_id,
        "segment_id": key.segment_id,
        "coordinate": list(key.coordinate),
    }


def _key_from_json(payload: dict) -> PageKey:
    return PageKey(
        payload["object_id"], payload["segment_id"], tuple(payload["coordinate"])
    )


def page_body(page_version: PageVersion, storage: dict) -> dict:
    return {
        "page_version_id": page_version.page_version_id,
        "page_key": _key_to_json(page_version.page_key),
        "content_generation": page_version.content_generation,
        "valid_region": _region_to_json(page_version.valid_region),
        "dtype": page_version.dtype,
        "content_checksum": page_version.content_checksum,
        "storage": storage,
    }


def _page_from_json(payload: dict):
    page_version = PageVersion(
        page_version_id=payload["page_version_id"],
        page_key=_key_from_json(payload["page_key"]),
        content_generation=int(payload["content_generation"]),
        valid_region=_region_from_json(payload["valid_region"]),
        dtype=payload["dtype"],
        content_checksum=payload["content_checksum"],
    )
    return page_version, payload["storage"]


def segment_body(segment: SegmentVersion) -> dict:
    return {
        "segment_version_id": segment.segment_version_id,
        "shape": list(segment.shape),
        "layout_epoch": segment.layout_epoch,
        "segment_id": segment.segment_id,
        "descriptor": _descriptor_to_json(segment.require_descriptor()),
        "page_map": [
            [_key_to_json(key), version_id] for key, version_id in segment.page_map.entries
        ],
    }


def _segment_from_json(payload: dict) -> SegmentVersion:
    return SegmentVersion(
        segment_version_id=payload["segment_version_id"],
        shape=tuple(payload["shape"]),
        layout_epoch=int(payload["layout_epoch"]),
        page_map=PageMap(
            tuple((_key_from_json(key), version_id) for key, version_id in payload["page_map"])
        ),
        segment_id=payload["segment_id"],
        descriptor=_descriptor_from_json(payload["descriptor"]),
    )


def manifest_body(manifest: Manifest) -> dict:
    return {
        "manifest_id": manifest.manifest_id,
        "object_id": manifest.object_id,
        "generation": manifest.generation,
        "parent_manifest_id": manifest.parent_manifest_id,
        "segment_version_id": manifest.segment_version_id,
    }


def _manifest_from_json(payload: dict) -> Manifest:
    return Manifest(
        manifest_id=payload["manifest_id"],
        object_id=payload["object_id"],
        generation=int(payload["generation"]),
        parent_manifest_id=payload["parent_manifest_id"],
        segment_version_id=payload["segment_version_id"],
    )


def object_body(record: ObjectRecord) -> dict:
    return {
        "object_id": record.object_id,
        "manifest_id": record.published_manifest_id,
        "group_id": record.group_id,
    }


def group_body(record: GroupRecord, *, deleted: bool = False) -> dict:
    return {
        "group_id": record.group_id,
        "generation": record.generation,
        "parent_group_id": record.parent_group_id,
        "members": dict(record.members),
        "deleted": deleted,
    }


def _group_from_json(payload: dict) -> GroupRecord:
    return GroupRecord(
        group_id=payload["group_id"],
        generation=int(payload["generation"]),
        parent_group_id=payload["parent_group_id"],
        members=dict(payload["members"]),
    )


# --------------------------------------------------------------------------- #
# Journal
# --------------------------------------------------------------------------- #


class Journal:
    """Append-only JSON Lines log; one record per line with a CRC."""

    def __init__(self, path: Path, *, fsync: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        self.last_seq = 0
        self._stream = open(self.path, "ab", buffering=0)

    def append(self, records: Iterable[tuple[str, dict]]) -> int:
        lines = []
        seq = self.last_seq
        for record_type, body in records:
            seq += 1
            lines.append(
                {
                    "seq": seq,
                    "type": record_type,
                    "crc": _record_crc(seq, record_type, body),
                    "body": body,
                }
            )
        payload = b"".join(_canonical(line) + b"\n" for line in lines)
        if payload:
            written = self._stream.write(payload)
            if written != len(payload):
                raise StorageFailure(
                    f"short journal write: {written} of {len(payload)} bytes"
                )
            self._stream.flush()
            if self._fsync:
                os.fsync(self._stream.fileno())
        self.last_seq = seq
        return seq

    @property
    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:
            return 0

    def reset(self) -> None:
        """Drop checkpointed records but keep the global sequence counter."""
        self._stream.close()
        self._stream = open(self.path, "wb", buffering=0)
        if self._fsync:
            os.fsync(self._stream.fileno())

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()


# --------------------------------------------------------------------------- #
# Directory lock
# --------------------------------------------------------------------------- #


class _DirectoryLock:
    """Single-writer guard; rejects a second Runtime on the same directory."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = None

    def acquire(self) -> None:
        handle = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise StorageInUse(
                f"storage directory is already in use: {self.path.parent}"
            ) from exc
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #


@dataclass
class RecoveredState:
    pages: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    manifests: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    groups: list = field(default_factory=list)


def _read_checkpoint(root: Path):
    path = root / CHECKPOINT_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA_VERSION:
        return None
    expected = payload.pop("crc", None)
    if expected is not None and expected != sha256(_canonical(payload)).hexdigest():
        return None
    payload["crc"] = expected
    return payload


def _read_journal(path: Path, *, start_seq: int):
    """Return (records, discarded_bytes). Stops at the first invalid record."""
    if not path.is_file():
        return [], 0
    records = []
    discarded = 0
    expected_seq = None
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                discarded += 1
                break
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                discarded += 1
                break
            if not isinstance(payload, dict):
                discarded += 1
                break
            seq = payload.get("seq")
            record_type = payload.get("type")
            body = payload.get("body")
            crc = payload.get("crc")
            if (
                not isinstance(seq, int)
                or not isinstance(record_type, str)
                or not isinstance(body, dict)
            ):
                discarded += 1
                break
            if crc != _record_crc(seq, record_type, body):
                discarded += 1
                break
            if expected_seq is not None and seq != expected_seq:
                discarded += 1
                break
            expected_seq = seq + 1
            if seq > start_seq:
                records.append((seq, record_type, body))
    return records, discarded


class _StateBuilder:
    def __init__(self):
        self.pages = {}
        self.segments = {}
        self.manifests = {}
        self.objects = {}
        self.groups = {}
        self.last_seq = 0

    def apply(self, seq: int, record_type: str, body: dict) -> None:
        self.last_seq = max(self.last_seq, seq)
        if record_type == "page":
            page_version, storage = _page_from_json(body)
            self.pages[page_version.page_version_id] = (page_version, storage)
        elif record_type == "segment":
            segment = _segment_from_json(body)
            self.segments[segment.segment_version_id] = segment
        elif record_type == "manifest":
            manifest = _manifest_from_json(body)
            self.manifests[manifest.manifest_id] = manifest
        elif record_type == "root":
            object_id = body["object_id"]
            if body.get("manifest_id") is None:
                self.objects.pop(object_id, None)
                return
            current = self.objects.get(object_id)
            group_id = current["group_id"] if current else None
            self.objects[object_id] = {
                "manifest_id": body["manifest_id"],
                "group_id": group_id,
            }
        elif record_type == "group":
            group_id = body["group_id"]
            if body.get("deleted"):
                self.groups.pop(group_id, None)
                for object_id, entry in self.objects.items():
                    if entry["group_id"] == group_id:
                        entry["group_id"] = None
                return
            record = _group_from_json(body)
            self.groups[group_id] = record
            for object_id in record.members:
                entry = self.objects.get(object_id)
                if entry is None:
                    raise DataCorruption(
                        f"journal group {group_id} references unknown object {object_id}"
                    )
                entry["group_id"] = group_id
        else:
            raise DataCorruption(f"unknown journal record type {record_type!r}")

    def load_checkpoint(self, payload: dict) -> None:
        self.last_seq = int(payload.get("last_seq", 0))
        for item in payload.get("pages", ()):
            page_version, storage = _page_from_json(item)
            self.pages[page_version.page_version_id] = (page_version, storage)
        for item in payload.get("segments", ()):
            segment = _segment_from_json(item)
            self.segments[segment.segment_version_id] = segment
        for item in payload.get("manifests", ()):
            manifest = _manifest_from_json(item)
            self.manifests[manifest.manifest_id] = manifest
        for item in payload.get("objects", ()):
            self.objects[item["object_id"]] = {
                "manifest_id": item["manifest_id"],
                "group_id": item.get("group_id"),
            }
        for item in payload.get("groups", ()):
            record = _group_from_json(item)
            self.groups[record.group_id] = record

    def state(self) -> RecoveredState:
        return RecoveredState(
            pages=list(self.pages.values()),
            segments=list(self.segments.values()),
            manifests=list(self.manifests.values()),
            objects=[
                ObjectRecord(object_id, item["manifest_id"], item.get("group_id"))
                for object_id, item in self.objects.items()
            ],
            groups=list(self.groups.values()),
        )


def _fsync_file(path: Path) -> None:
    with open(path, "r+b") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _validate_references(root: Path, builder: _StateBuilder) -> None:
    missing = []
    for page_version, storage in builder.pages.values():
        if storage.get("kind") == "pack":
            path = root / "packs" / storage["file"]
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                missing.append(page_version.page_version_id)
                continue
            if int(storage["offset"]) + int(storage["length"]) > size:
                missing.append(page_version.page_version_id)
        else:
            path = root / "pages" / storage["file"]
            if not path.is_file():
                missing.append(page_version.page_version_id)
    if missing:
        raise DataCorruption(
            "recovered PageVersion(s) reference missing data: " + ", ".join(sorted(missing))
        )


def _remove_orphans(root: Path, builder: _StateBuilder) -> int:
    referenced_packs = set()
    referenced_pages = set()
    for _, storage in builder.pages.values():
        if storage.get("kind") == "pack":
            referenced_packs.add(storage["file"])
        else:
            referenced_pages.add(storage["file"])
    removed = 0
    for directory, referenced, suffix in (
        (root / "packs", referenced_packs, ".pack"),
        (root / "pages", referenced_pages, ".page"),
    ):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            name = path.name
            if name.endswith(".tmp") or (name.endswith(suffix) and name not in referenced):
                path.unlink(missing_ok=True)
                removed += 1
    return removed


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #


class DurabilityManager:
    """Owns the directory lock, journal, checkpoint and recovery for one Runtime."""

    def __init__(self, config: StorageConfig):
        if not isinstance(config, StorageConfig):
            raise TypeError("config must be a StorageConfig")
        if config.directory is None:
            raise ValueError("durable storage requires a directory")
        self.config = config
        self.root = Path(config.directory)
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("journal", "packs", "pages"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._lock = _DirectoryLock(self.root / "runtime.lock")
        self._lock.acquire()
        try:
            self.journal = Journal(
                self.root / "journal" / "log", fsync=config.fsync
            )
        except BaseException:
            self._lock.release()
            raise
        self.crashed = False
        self.discarded_records = 0
        self.last_seq = 0

    # -- write path ------------------------------------------------------- #

    def _fire(self, point: str) -> None:
        hook = self.config.fault_hook
        if hook is None:
            return
        try:
            hook(point)
        except BaseException:
            # A simulated crash must not unwind on-disk state: leave the
            # journal and data files exactly as the crash left them.
            self.crashed = True
            raise

    def record(
        self,
        disk_store,
        *,
        pages=(),
        segments=(),
        manifests=(),
        roots=(),
        groups=(),
        deleted_group_ids=(),
        fsync_data: bool = True,
    ) -> None:
        """Persist one atomic unit: data fsync, then one journal append."""
        if self.crashed:
            raise StorageFailure("durable storage crashed and cannot accept writes")
        if fsync_data:
            disk_store.flush_durable()
        self._fire("before_journal_write")
        records = []
        for page_version in pages:
            storage = disk_store.storage_info(page_version.page_version_id)
            if storage is None:
                raise StorageFailure(
                    f"no durable location for PageVersion {page_version.page_version_id}"
                )
            records.append(("page", page_body(page_version, storage)))
        for segment in segments:
            records.append(("segment", segment_body(segment)))
        for manifest in manifests:
            records.append(("manifest", manifest_body(manifest)))
        for object_id, manifest_id in roots:
            records.append(("root", {"object_id": object_id, "manifest_id": manifest_id}))
        for record in groups:
            records.append(("group", group_body(record)))
        for group_id in deleted_group_ids:
            records.append(
                ("group", {"group_id": group_id, "deleted": True})
            )
        self.last_seq = self.journal.append(records)
        self._fire("after_journal_fsync")

    # -- recovery --------------------------------------------------------- #

    def recover(self) -> tuple[RecoveredState, RecoveryReport]:
        for stale in (self.root / (CHECKPOINT_NAME + ".tmp"),):
            stale.unlink(missing_ok=True)
        builder = _StateBuilder()
        checkpoint = _read_checkpoint(self.root)
        if checkpoint is not None:
            builder.load_checkpoint(checkpoint)
        records, discarded = _read_journal(
            self.journal.path, start_seq=builder.last_seq
        )
        for seq, record_type, body in records:
            builder.apply(seq, record_type, body)
        if not records:
            builder.last_seq = max(
                builder.last_seq,
                self.journal.last_seq,
            )
        else:
            builder.last_seq = max(builder.last_seq, records[-1][0])
        _validate_references(self.root, builder)
        orphans = 0
        if self.config.remove_orphans:
            orphans = _remove_orphans(self.root, builder)
        self.discarded_records = discarded
        self.last_seq = builder.last_seq
        self.journal.last_seq = builder.last_seq
        report = RecoveryReport(
            replayed_records=len(records),
            discarded_records=discarded,
            orphans_removed=orphans,
            last_seq=builder.last_seq,
            checkpoint_loaded=checkpoint is not None,
        )
        return builder.state(), report

    # -- checkpoint ------------------------------------------------------- #

    def checkpoint(self, runtime) -> None:
        if self.crashed:
            return
        payload = {
            "schema": SCHEMA_VERSION,
            "last_seq": self.last_seq,
            "objects": [object_body(item) for item in runtime.object_store.all()],
            "groups": [group_body(item) for item in runtime.group_store.all()],
            "segments": [
                segment_body(item) for item in runtime.manifest_store.all_segments()
            ],
            "manifests": [
                manifest_body(item) for item in runtime.manifest_store.all_manifests()
            ],
            "pages": [],
        }
        for page_version in runtime.page_version_store.all():
            storage = runtime.disk_store.storage_info(page_version.page_version_id)
            if storage is None:
                raise StorageFailure(
                    f"no durable location for PageVersion {page_version.page_version_id}"
                )
            payload["pages"].append(page_body(page_version, storage))
        payload["crc"] = sha256(_canonical(payload)).hexdigest()
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

        temporary = self.root / (CHECKPOINT_NAME + ".tmp")
        with open(temporary, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            if self.config.fsync:
                os.fsync(stream.fileno())
        os.replace(temporary, self.root / CHECKPOINT_NAME)
        if self.config.fsync:
            _fsync_directory(self.root)
        self.journal.reset()

    def maybe_checkpoint(self, runtime) -> bool:
        if self.crashed:
            return False
        if self.journal.size <= self.config.checkpoint_bytes:
            return False
        self.checkpoint(runtime)
        return True

    @property
    def journal_bytes(self) -> int:
        return self.journal.size

    def close(self) -> None:
        try:
            self.journal.close()
        finally:
            self._lock.release()
