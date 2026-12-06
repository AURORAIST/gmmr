"""Allocate the explicitly configured pools and attach worker shutdown cleanup."""

import atexit
import logging
from pathlib import Path

import torch

from memt_sglang.runtime.execution.executor import MemoryRuntime
from memt_sglang.runtime.residency.config import (
    gpu_slot_capacity,
    materialized_state_capacity,
)
from memt_sglang.runtime.state.capacity import format_report, plan_capacity
from memt_sglang.runtime.state.device import StatePool
from memt_sglang.runtime.state.host import HostStatePool
from memt_sglang.runtime.state.host_budget import HostPoolConfig
from memt_sglang.runtime.state.paged import PagedStatePool

logger = logging.getLogger(__name__)


def _device_budget(device):
    """Total device memory is the ceiling a single worker rank may plan against."""
    if torch.device(device).type != "cuda":
        return None
    return torch.cuda.mem_get_info(device)[1]


def create_state_runtime(shapes, config, device):
    host = None
    backing = config.host_state_backing or None
    if backing and torch.distributed.is_initialized():
        backing = str(Path(backing) / f"rank-{torch.distributed.get_rank()}")
    if config.host_state_capacity:
        host = HostStatePool(
            shapes,
            config=HostPoolConfig(
                config.host_state_capacity,
                config.host_state_max_bytes,
                config.host_state_reserve_bytes,
                backing_path=backing,
            ),
        )
    report = plan_capacity(
        shapes,
        sessions=config.max_sessions_per_rank,
        inflight_commits=config.max_inflight_commits_per_rank,
        materialized=materialized_state_capacity(config),
        host_slots=host.capacity if host is not None else 0,
        # Host residency and explicit GPU-only slots own a physical slot count;
        # otherwise slots derive from materialized states plus in-flight commits.
        gpu_slots=(
            gpu_slot_capacity(config)
            if host is not None or config.gpu_state_slots is not None
            else None
        ),
        state_layout=config.state_layout,
        staging_bytes=host.staging_nbytes if host is not None else 0,
        gpu_budget_bytes=_device_budget(device),
        host_budget_bytes=config.host_state_max_bytes if host is not None else None,
    )
    logger.info("MemT capacity plan:\n%s", format_report(report))
    report.require()
    pool_type = PagedStatePool if config.state_layout == "paged" else StatePool
    gpu = pool_type(
        shapes,
        max_sessions_per_rank=config.max_sessions_per_rank,
        max_inflight_commits_per_rank=config.max_inflight_commits_per_rank,
        device=device,
        gpu_slots=gpu_slot_capacity(config),
    )
    runtime = MemoryRuntime(gpu, host_pool=host)
    atexit.register(runtime.close)
    logger.info(
        "MemT state capacity: mode=%s GPU slots=%d bytes=%d Host slots=%d bytes=%d "
        "pinned staging bytes=%d host backing=%s",
        "host_gpu" if host is not None else "gpu_only",
        gpu.capacity,
        gpu.nbytes,
        host.capacity if host is not None else 0,
        host.nbytes if host is not None else 0,
        host.staging_nbytes if host is not None else 0,
        (host.config.backing_path or "dram") if host is not None else "none",
    )
    return runtime
