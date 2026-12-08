"""Native PoolEntry dispatch, independent indices, and completion-held leases."""

from types import SimpleNamespace

import pytest
import torch

from memt_sglang.protocol import SessionError
from memt_sglang.runtime.state.slots import SlotAllocator
from memt_sglang.runtime.state.types import PhysicalSlotLease
from tests.runtime.test_state_provider import load_patched


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    return load_patched(tmp_path_factory)[1]


class Completion:
    def __init__(self):
        self.ready = self.error = False

    def query(self):
        if self.error:
            raise OSError("completion query failed")
        return self.ready

    def synchronize(self):
        if self.error:
            raise OSError("completion wait failed")
        self.ready = True


def setup(api, device="cpu", completion=None):
    p, b = api.state_pool_module, api.state_pool_bridge_module
    host = {
        "matrix": torch.empty((2, 7, 3, 5), pin_memory=device == "cuda"),
        "vector": torch.empty(
            (2, 7, 4), dtype=torch.int16, pin_memory=device == "cuda"
        ),
    }
    for t in host.values():
        for local in range(2):
            for slot in range(7):
                t[local, slot].fill_(100 * local + slot)
    window = {
        name: torch.full((3, *t.shape[2:]), -1, dtype=t.dtype, device=device)
        for name, t in host.items()
    }
    transfer = p.LayerStateTransfer(
        "host_slots", [11, 4], host, window, device_namespace="gpu_slots"
    )
    entry = b.layer_state_pool_entry("mamba", transfer, window)
    hosts, devices = torch.tensor([6, 1]), torch.tensor([0, 2])
    entry.host_pool.prepare(hosts, devices)
    group = b.LayerStatePoolGroup([entry])
    allocator = SlotAllocator(1, lease_type=PhysicalSlotLease)
    lease = allocator.take_slot()
    held = []

    def validate(layer, h, d, sidecars):
        allocator.validate_slot(lease)
        assert not sidecars
        entry.host_pool.validate_transfer(window, h, d, transfer.layer_map.get(layer))

    def hold(*args):
        owner = object()
        allocator.acquire_transfer(lease, owner)
        held.append(owner)
        return owner

    def release(owner):
        allocator.release_transfer(lease, owner)
        held.remove(owner)

    def drain():
        if device == "cuda":
            torch.cuda.current_stream().synchronize()

    bridge = b.NativePoolTransferBridge(
        group,
        device=device,
        hold=hold,
        release=release,
        validate=validate,
        drain=drain,
        completion=(lambda: completion) if completion else None,
    )
    return SimpleNamespace(
        bridge=bridge,
        group=group,
        entry=entry,
        host=host,
        window=window,
        hosts=hosts,
        devices=devices,
        held=held,
        allocator=allocator,
        lease=lease,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_native_group_remaps_distinct_capacities_and_preserves_inactive_rows(
    api, device, monkeypatch
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("Native bridge acceptance requires CUDA")
    s = setup(api, device)
    expected = {name: t.clone() for name, t in s.host.items()}
    calls = []
    native = api.state_pool_bridge_module.HostPoolGroup
    original = native.load_to_device_per_layer

    def dispatch(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(native, "load_to_device_per_layer", dispatch)
    for global_id, local in [(11, 0), (4, 1)]:
        ticket = s.bridge.load(global_id, s.hosts, s.devices)
        assert s.held and s.bridge.active is ticket
        for name, window in s.window.items():
            for h, d in [(6, 0), (1, 2)]:
                assert torch.equal(window[d].cpu(), expected[name][local, h])
                window[d].add_(7)
                expected[name][local, h].add_(7)
            window[1].fill_(999)
        s.bridge.submit_writeback(ticket)
        assert s.bridge.finish(ticket)
        assert not s.held
    assert len(calls) == 2 and s.bridge.completed == 2
    assert all(torch.equal(t, expected[name]) for name, t in s.host.items())


def test_completion_blocks_reuse_free_and_eviction_and_rejects_late_ticket(api):
    event = Completion()
    s = setup(api, completion=event)
    evictions = []
    s.entry.device_evict_fn = lambda count: evictions.append(count)
    ticket = s.bridge.load(11, s.hosts, s.devices)
    s.bridge.submit_writeback(ticket)
    assert not s.bridge.finish(ticket, wait=False)
    with pytest.raises(SessionError, match="unfinished"):
        s.allocator.return_slot(s.lease)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        s.bridge.load(4, s.hosts, s.devices)
    with pytest.raises(RuntimeError, match="active transfer"):
        s.bridge.evict("mamba", 1)
    event.ready = True
    assert s.bridge.finish(ticket, wait=False)
    s.bridge.evict("mamba", 1)
    assert evictions == [1]
    newer = s.bridge.load(4, s.hosts, s.devices)
    with pytest.raises(RuntimeError, match="Stale"):
        s.bridge.finish(ticket)
    assert s.bridge.active is newer and s.held
    s.bridge.abort(newer)


def test_query_failure_quarantines_real_allocator_lease_until_drain(api):
    event = Completion()
    s = setup(api, completion=event)
    ticket = s.bridge.load(11, s.hosts, s.devices)
    s.bridge.submit_writeback(ticket)
    event.error = True
    with pytest.raises(OSError):
        s.bridge.finish(ticket, wait=False)
    assert s.bridge.failed and s.held
    with pytest.raises(SessionError):
        s.allocator.return_slot(s.lease)
    s.bridge.drain = lambda: (_ for _ in ()).throw(OSError("drain failed"))
    with pytest.raises(OSError):
        s.bridge.abort(ticket)
    assert s.bridge.active is ticket and s.held
    s.bridge.drain = lambda: None
    s.bridge.abort(ticket)
    assert not s.held and s.bridge.active is None
    with pytest.raises(RuntimeError, match="recovery"):
        s.bridge.load(4, s.hosts, s.devices)


def test_inplace_index_mutation_cannot_redirect_writeback(api):
    s = setup(api)
    before = {name: t.clone() for name, t in s.host.items()}
    ticket = s.bridge.load(11, s.hosts, s.devices)
    s.hosts[0] = 5
    with pytest.raises(RuntimeError, match="indices changed"):
        s.bridge.submit_writeback(ticket)
    assert s.bridge.failed and not s.held
    assert all(torch.equal(t, before[name]) for name, t in s.host.items())


def test_inference_mode_indices_are_validated_without_version_counters(api):
    with torch.inference_mode():
        s = setup(api)
        ticket = s.bridge.load(11, s.hosts, s.devices)
        s.devices[0] = 1
        # Even re-preparing the host adapter cannot redirect an admitted ticket.
        s.entry.host_pool.prepare(s.hosts, s.devices)
        with pytest.raises(RuntimeError, match="indices changed"):
            s.bridge.submit_writeback(ticket)
        assert s.bridge.failed and not s.held


@pytest.mark.parametrize(
    "kind",
    ["duplicate_host", "duplicate_device", "host_oob", "device_oob", "different_count"],
)
def test_mapping_rejected_before_native_dispatch(api, kind):
    s = setup(api)
    host, device = [6, 1], [0, 2]
    if kind == "duplicate_host":
        host = [1, 1]
    elif kind == "duplicate_device":
        device = [0, 0]
    elif kind == "host_oob":
        host = [7, 1]
    elif kind == "device_oob":
        device = [0, 3]
    else:
        device = [0]
    with pytest.raises(ValueError):
        s.entry.host_pool.prepare(torch.tensor(host), torch.tensor(device))
    assert s.bridge.active is None and not s.held
    assert all(torch.all(t == -1) for t in s.window.values())


def test_layer_window_rejects_all_layer_backup_and_allocator_takeover(api):
    s = setup(api)
    with pytest.raises(RuntimeError, match="all native layers"):
        s.group.backup_from_device_all_layer(s.window, s.hosts, s.devices, "state_pool")
    with pytest.raises(RuntimeError, match="native-owner"):
        s.group.alloc(1)
    with pytest.raises(RuntimeError, match="native-owner"):
        s.group.free(torch.tensor([1]))


def test_sidecar_uses_its_own_indices_and_native_layer_mapper(api):
    s, extra = setup(api), setup(api)
    extra.entry.name = "sidecar"
    extra.entry.is_primary_index_anchor = False
    extra.hosts = torch.tensor([2, 5])
    extra.devices = torch.tensor([1, 2])
    extra.entry.host_pool.prepare(extra.hosts, extra.devices)
    module = api.state_pool_bridge_module
    group = module.LayerStatePoolGroup([s.entry, extra.entry])
    sidecar = SimpleNamespace(
        name="sidecar", host_indices=extra.hosts, device_indices=extra.devices
    )

    def validate(layer, h, d, transfers):
        s.entry.host_pool.validate_transfer(s.window, h, d, s.entry.layer_mapper(layer))
        assert len(transfers) == 1
        t = transfers[0]
        extra.entry.host_pool.validate_transfer(
            extra.window,
            t.host_indices,
            t.device_indices,
            extra.entry.layer_mapper(layer),
        )

    bridge = module.NativePoolTransferBridge(
        group,
        device="cpu",
        hold=s.bridge.hold,
        release=s.bridge.release,
        validate=validate,
        drain=lambda: None,
    )
    ticket = bridge.load(4, s.hosts, s.devices, pool_transfers=[sidecar])
    assert torch.all(s.window["matrix"][0] == 106)
    assert torch.all(extra.window["matrix"][1] == 102)
    extra.window["matrix"][1].add_(8)
    bridge.submit_writeback(ticket)
    bridge.finish(ticket)
    assert torch.all(extra.host["matrix"][1, 2] == 110)
    assert torch.all(extra.host["matrix"][1, 6] == 106)


@pytest.mark.parametrize("names", [["missing"], ["mamba"], ["missing", "missing"]])
def test_invalid_sidecar_names_are_not_silently_skipped(api, names):
    s = setup(api)
    sidecars = [
        SimpleNamespace(name=name, host_indices=s.hosts, device_indices=s.devices)
        for name in names
    ]
    with pytest.raises(ValueError):
        s.bridge.load(11, s.hosts, s.devices, pool_transfers=sidecars)
    assert not s.held and s.bridge.active is None


def test_unmodified_native_mamba_host_uses_existing_all_layer_protocol(api, request):
    """Exercise real page-first HiCache planes and native CUDA transfer kernels."""
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.mem_cache.memory_pool_host import (
        HostPoolGroup,
        MambaPoolHost,
        PoolEntry,
    )

    device = SimpleNamespace(
        size=3,
        device="cuda",
        num_mamba_layers=2,
        mamba_cache=MambaPool.State(
            conv=[torch.zeros((2, 4, 16, 3), dtype=torch.bfloat16, device="cuda")],
            temporal=torch.zeros((2, 4, 2, 4, 8), device="cuda"),
        ),
    )
    host = MambaPoolHost(device, 2, 0, layout="page_first")

    # Native MambaHost uses cudaHostRegister on mmap planes; its inherited
    # destroy() only knows the KV buffer. The test owns and unregisters these
    # borrowed native buffers before mmap addresses can be reused by later tests.
    def cleanup_native_host():
        from sglang.srt.mem_cache.pool_host.common import _cuda_host_unregister

        torch.cuda.current_stream().synchronize()
        for tensor in [host.temporal_buffer, *host.conv_buffer]:
            _cuda_host_unregister(tensor)

    request.addfinalizer(cleanup_native_host)
    for local in range(2):
        host.temporal_buffer[5, local].fill_(3 + local)
        host.conv_buffer[0][5, local].fill_(5 + local)
    entry = PoolEntry("mamba", host, device, {11: 0, 4: 1}.get, True)
    group = HostPoolGroup([entry])
    hi = torch.tensor([5], dtype=torch.int64, device="cuda")
    di = torch.tensor([2], dtype=torch.int64, device="cuda")
    held = []

    def validate(layer, h, d, sidecars):
        assert layer in (11, 4) and not sidecars
        assert 0 <= int(h[0]) < host.size and 0 <= int(d[0]) < 4

    def hold(*args):
        token = object()
        held.append(token)
        return token

    bridge = api.state_pool_bridge_module.NativePoolTransferBridge(
        group,
        device="cuda",
        hold=hold,
        release=held.remove,
        validate=validate,
        drain=lambda: torch.cuda.current_stream().synchronize(),
        io_backend="kernel",
        writeback="all_layers",
    )
    ticket = bridge.load(11, hi, di)
    # One owner holds both layers through the native model's per-layer loads.
    group.load_to_device_per_layer(device, hi, di, 4, "kernel")
    assert torch.all(device.mamba_cache.temporal[0, 2] == 3)
    assert torch.all(device.mamba_cache.temporal[1, 2] == 4)
    device.mamba_cache.temporal[:, 2].add_(10)
    device.mamba_cache.conv[0][:, 2].add_(10)
    bridge.submit_writeback(ticket)
    bridge.finish(ticket)
    assert not held
    assert torch.all(host.temporal_buffer[5, 0] == 13)
    assert torch.all(host.temporal_buffer[5, 1] == 14)
    assert torch.all(host.conv_buffer[0][5, 0] == 15)
    assert torch.all(host.conv_buffer[0][5, 1] == 16)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordered_batch_holds_native_owner_until_one_final_completion(api, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("CUDA acceptance required")
    s = setup(api, device)
    expected = {name: t.clone() for name, t in s.host.items()}
    record = s.bridge.record
    completions = []

    def completion():
        result = record()
        completions.append(result)
        return result

    s.bridge.record = completion
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge,
        max_layers=2,
        validate_owner=lambda: s.allocator.validate_slot(s.lease),
    )
    for layer, local in [(11, 0), (4, 1)]:
        batch.load(layer, s.hosts, s.devices)
        for name, tensor in s.window.items():
            tensor.add_(7)
            expected[name][local, [6, 1]] += 7
        batch.submit_writeback(layer)
        assert (
            len(completions) == int(local == 1)
            and s.held
            and not s.bridge.active.released
        )
        with pytest.raises(SessionError, match="unfinished"):
            s.allocator.return_slot(s.lease)
        with pytest.raises(RuntimeError, match="active transfer"):
            s.bridge.evict("mamba", 1)
    assert batch.queued_layers == 2 and s.bridge.completed == 0
    batch.finish()
    assert len(completions) == batch.cpu_fences == batch.completed_batches == 1
    assert not s.held and s.bridge.active is None and s.bridge.completed == 2
    assert batch.queued_layers == 0
    assert all(torch.equal(t, expected[name]) for name, t in s.host.items())
    batch.finish()
    assert len(completions) == 1


@pytest.mark.parametrize(
    "damage", ["indices", "binding", "duplicate", "bound", "unfinished"]
)
def test_ordered_batch_rejects_mutation_and_invalid_layer_reuse(api, damage):
    s = setup(api)
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=1 if damage == "bound" else 2, validate_owner=lambda: None
    )
    batch.load(11, s.hosts, s.devices)
    if damage != "unfinished":
        batch.submit_writeback(11)
    if damage == "indices":
        s.hosts[0] = 5
    if damage == "binding":
        s.entry.layer_mapper = lambda i: 0
    with pytest.raises(RuntimeError):
        batch.load(11 if damage == "duplicate" else 4, s.hosts, s.devices)
    assert s.bridge.failed and not s.held and s.bridge.active is None


def test_ordered_batch_failed_drain_keeps_native_lease_quarantined(api):
    s = setup(api)
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )
    batch.load(11, s.hosts, s.devices)
    batch.submit_writeback(11)

    def fail():
        raise OSError("injected drain failure")

    s.bridge.drain = fail
    with pytest.raises(OSError, match="drain failure"):
        batch.abort()
    assert s.bridge.failed and s.bridge.active is not None and s.held
    with pytest.raises(SessionError, match="unfinished"):
        s.allocator.return_slot(s.lease)


def test_ordered_batch_rejects_a_changed_cuda_stream_and_drains_original(api):
    if not torch.cuda.is_available():
        pytest.fail("CUDA acceptance required")
    s = setup(api, "cuda")
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )
    batch.load(11, s.hosts, s.devices)
    s.window["matrix"].add_(1)
    batch.submit_writeback(11)
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="changed CUDA stream"):
            batch.load(4, s.hosts, s.devices)
    assert s.bridge.failed and s.bridge.active is None and not s.held
    assert torch.all(s.host["matrix"][0, 6] == 7)


def test_ordered_batch_completion_failure_never_reports_completed_layers(api):
    event = Completion()
    event.error = True
    s = setup(api, completion=event)
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )
    batch.load(11, s.hosts, s.devices)
    batch.submit_writeback(11)
    with pytest.raises(OSError, match="completion wait failed"):
        batch.finish()
    assert s.bridge.completed == batch.completed_batches == 0
    assert s.bridge.failed and not s.held


def test_ordered_batch_never_aborts_a_foreign_native_ticket(api):
    s = setup(api)
    ticket = s.bridge.load(11, s.hosts, s.devices)
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )
    with pytest.raises(RuntimeError, match="another transfer owner"):
        batch.load(4, s.hosts, s.devices)
    batch.abort()
    assert s.bridge.active is ticket and not ticket.failed and not ticket.released
    assert s.held and not s.bridge.failed and batch.abort_drains == 0
    s.bridge.abort(ticket)


def test_ordered_first_load_failure_keeps_only_its_new_ticket_until_drain(api):
    s = setup(api)
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )

    def failed_copy(*args, **kwargs):
        raise OSError("injected partial copy submission")

    def failed_drain():
        raise OSError("injected drain quarantine")

    s.group.load_to_device_per_layer = failed_copy
    s.bridge.drain = failed_drain
    with pytest.raises(OSError, match="drain quarantine"):
        batch.load(11, s.hosts, s.devices)
    pending = batch.head
    assert pending is s.bridge.active and pending.failed and not pending.released
    assert s.bridge.failed and s.held and s.bridge.completed == 0
    with pytest.raises(SessionError, match="unfinished"):
        s.allocator.return_slot(s.lease)
    # Recovery may release the pin only after a successful drain, never by
    # treating the failed submission as if no work had reached the device.
    s.bridge.drain = lambda: None
    batch.abort()
    assert pending.released and not s.held and s.bridge.active is None
    assert s.bridge.failed


def test_ordered_completion_is_recorded_after_last_copy_before_model_tail(api):
    s = setup(api)
    trace = []
    backup = s.group.backup_from_device_per_layer

    def store(*args, **kwargs):
        result = backup(*args, **kwargs)
        trace.append("writeback")
        return result

    s.group.backup_from_device_per_layer = store

    class Fence:
        def synchronize(self):
            trace.append("wait")

    def record():
        trace.append("record")
        return Fence()

    s.bridge.record = record
    batch = api.state_pool_bridge_module.NativePoolTransferBatch(
        s.bridge, max_layers=2, validate_owner=lambda: None
    )
    for layer in [11, 4]:
        batch.load(layer, s.hosts, s.devices)
        batch.submit_writeback(layer)
    trace.append("unrelated model tail")
    assert s.held and not s.bridge.active.released
    batch.finish()
    assert trace == ["writeback", "writeback", "record", "unrelated model tail", "wait"]
    assert not s.held
