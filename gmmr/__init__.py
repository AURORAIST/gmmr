"""GMMR reference runtime with versioned pages and bounded working-set storage."""

import logging

__version__ = "1.2.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())

from .descriptor import LayoutDescriptor, MatrixDescriptor
from .budget import ResourceBudget
from .errors import ResourceBudgetExceeded, RuntimeCloseError
from .metadata import Manifest, PageKey, PageMap, PageVersion, SegmentVersion
from .page_resolver import PageFragment, PageInfo, PageResolver
from .region import Region
from .runtime import GCReport, MemoryHandle, Runtime, RuntimeStats
from .lifecycle import PageLease, PageLifecycleManager
from .device_pool import (
    BytearrayDeviceBackend,
    DeviceBuffer,
    DevicePool,
    DevicePoolReapReport,
    DevicePoolStats,
    TorchCudaBackend,
)
from .device_lease import DeviceLease
from .device_events import CompletedDeviceEvent, ManualDeviceEvent, TorchCudaEvent
from .residency import (
    DeviceReplicaInfo, DeviceResidencyStats, PageDeviceLease, PageResidencyManager,
)
from .snapshot import Snapshot
from .storage import (
    DiskStore, HostStore, PageCache, PageStore, Replica, ReplicaCatalog,
    content_checksum,
)

__all__ = [
    "ResourceBudget", "ResourceBudgetExceeded", "RuntimeCloseError",
    "LayoutDescriptor", "MatrixDescriptor", "Manifest", "PageKey",
    "PageMap", "PageVersion", "SegmentVersion", "PageFragment",
    "PageInfo", "PageResolver", "Region", "MemoryHandle", "Runtime",
    "RuntimeStats", "Snapshot", "HostStore", "DiskStore", "PageCache",
    "PageStore", "Replica", "ReplicaCatalog", "content_checksum",
    "PageLease", "PageLifecycleManager", "GCReport",
    "DevicePool", "DeviceBuffer", "DevicePoolStats", "DevicePoolReapReport",
    "DeviceLease", "CompletedDeviceEvent", "ManualDeviceEvent", "TorchCudaEvent",
    "BytearrayDeviceBackend", "TorchCudaBackend",
    "DeviceReplicaInfo", "DeviceResidencyStats", "PageDeviceLease",
    "PageResidencyManager",
    "CommitResult", "Transaction",
    "AccessPlan", "TileAccess", "StreamingExecutor",
    "StreamingExecutionReport", "StreamingResult",
    "StreamingReductionResult", "AffineOperation", "AddOperation", "SumReducer",
    "StreamingExecutionError", "StreamingPlanError", "TransactionConflict",
    "OverlappedStreamingExecutor", "PinnedHostStagingPool", "PinnedStagingLease",
]

from .transaction import CommitResult, Transaction

from .errors import StreamingExecutionError, StreamingPlanError, TransactionConflict
from .streaming import (
    AccessPlan, AddOperation, AffineOperation, StreamingExecutionReport,
    StreamingExecutor, StreamingReductionResult, StreamingResult, SumReducer,
    TileAccess,
)

from .overlap import OverlappedStreamingExecutor
from .pinned_staging import PinnedHostStagingPool, PinnedStagingLease
