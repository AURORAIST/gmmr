"""Exercise the delivered HiCache transport against canonical CPU storage."""

import importlib.util
import sys
from unittest.mock import patch

import pytest
import torch

from tests.runtime import test_gdn_offload

offload = test_gdn_offload.offload
pool = test_gdn_offload.pool


@pytest.fixture
def transport(offload):
    root, api, module = offload
    path = root / "python/sglang/srt/model_executor/gdn_hicache.py"
    spec = importlib.util.spec_from_file_location("native_gdn_hicache_test", path)
    host = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules, {"sglang.srt.mem_cache.state_pool": api.state_pool_module}
    ):
        spec.loader.exec_module(host)
    return module, host


def test_host_round_trip_uses_distinct_indices_and_preserves_other_slots(transport):
    module, api = transport
    device = pool(module)
    host = api.CanonicalGDNHostPool(device, 4096)
    for layer in range(2):
        device.mamba_cache.temporal[layer, 2].fill_(layer + 3)
        device.mamba_cache.conv[0][layer, 2].fill_(layer + 7)
    h, d = torch.tensor([0]), torch.tensor([2])
    host.backup_from_device_all_layer(device, h, d)
    device.clear_slots(torch.tensor([2]))
    for layer in range(2):
        host.load_to_device_per_layer(device, h, d, layer)
        assert torch.all(device.mamba_cache.temporal[layer, 2] == layer + 3)
        assert torch.all(device.mamba_cache.conv[0][layer, 2] == layer + 7)
    assert not torch.count_nonzero(device.mamba_cache.temporal[:, 1])
    assert host.backups == 1 and host.loads == 2
    assert host.reservation_bytes <= host.budget_bytes
    assert host.temporal_buffer.device.type == "cpu"


def test_cached_checkpoint_can_restore_node_and_private_slot_in_one_batch(transport):
    module, api = transport
    device = pool(module)
    host = api.CanonicalGDNHostPool(device, 4096)
    for layer in range(2):
        device.mamba_cache.temporal[layer, 3].fill_(10 + layer)
        device.mamba_cache.conv[0][layer, 3].fill_(20 + layer)
    host.backup_from_device_all_layer(device, torch.tensor([0]), torch.tensor([3]))
    for layer in range(2):
        host.load_to_device_per_layer(device, torch.tensor([0, 0]), torch.tensor([1, 2]), layer)
        for tensor in [*device.mamba_cache.conv, device.mamba_cache.temporal]:
            assert torch.equal(tensor[layer, 1], tensor[layer, 3])
            assert torch.equal(tensor[layer, 2], tensor[layer, 3])
    assert host.loads == 4


@pytest.mark.parametrize("direction", ["load", "backup"])
def test_repeated_read_source_is_allowed_but_write_destination_collisions_are_not(transport, direction):
    module, api = transport
    device = pool(module)
    host = api.CanonicalGDNHostPool(device, 4096)
    device.mamba_cache.temporal.fill_(7)
    if direction == "backup":
        host.backup_from_device_all_layer(device, torch.tensor([0, 1]), torch.tensor([2, 2]))
        assert torch.equal(host.temporal_buffer[0], host.temporal_buffer[1])
        before = host.temporal_buffer.clone()
        with pytest.raises(ValueError, match="unique"):
            host.backup_from_device_all_layer(device, torch.tensor([0, 0]), torch.tensor([1, 2]))
        assert torch.equal(host.temporal_buffer, before)
    else:
        before = device.mamba_cache.temporal.clone()
        with pytest.raises(ValueError, match="unique"):
            host.load_to_device_per_layer(device, torch.tensor([0, 1]), torch.tensor([2, 2]), 0)
        assert torch.equal(device.mamba_cache.temporal, before)


def test_host_budget_rejects_before_allocating_checkpoint_planes(
    transport, monkeypatch
):
    module, api = transport
    device = pool(module)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *a, **kw: pytest.fail("allocated before budget admission"),
    )
    with pytest.raises(ValueError, match="checkpoint and scratch"):
        api.CanonicalGDNHostPool(device, 1)


def test_transfer_rejects_dummy_and_active_forward_before_mutating(transport):
    module, api = transport
    device = pool(module)
    host = api.CanonicalGDNHostPool(device, 4096)
    with pytest.raises(ValueError, match="dummy"):
        host.backup_from_device_all_layer(device, torch.tensor([0]), torch.tensor([0]))
    device.begin_forward()
    with pytest.raises(RuntimeError, match="race an active"):
        host.load_to_device_per_layer(device, torch.tensor([0]), torch.tensor([1]), 0)
    device.end_forward(True)
    assert host.backups == host.loads == 0


def test_native_cache_write_filter_is_specific_to_server_namespace(transport):
    _, api = transport
    assert api.uncacheable_write("memt-write:epoch:attempt")
    assert not api.uncacheable_write("memt-query:published")
    assert not api.uncacheable_write(None)


def test_delivered_native_request_marks_writes_uncacheable(offload, transport):
    from array import array

    from sglang.srt.sampling.sampling_params import SamplingParams

    root, _, _ = offload
    _, api = transport
    path = root / "python/sglang/srt/managers/schedule_batch.py"
    spec = importlib.util.spec_from_file_location("native_cache_request_test", path)
    requests = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = requests
    with patch.dict(sys.modules, {"sglang.srt.model_executor.gdn_hicache": api}):
        spec.loader.exec_module(requests)
        for key, skip in [
            (None, False),
            ("memt-query:published", False),
            ("memt-write:private", True),
        ]:
            request = requests.Req(
                "cache-test",
                "text",
                array("q", [1, 2]),
                SamplingParams(max_new_tokens=1),
                extra_key=key,
            )
            assert request.skip_radix_cache_insert is skip


def test_host_ram_preflight_preserves_native_reserve(transport, monkeypatch):
    from types import SimpleNamespace

    module, api = transport
    device = pool(module)
    monkeypatch.setattr(
        api.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=api.HICACHE_HOST_MEMORY_RESERVE_BYTES + 1),
    )
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **kw: pytest.fail("allocated before host preflight")
    )
    with pytest.raises(ValueError, match="Insufficient host memory"):
        api.CanonicalGDNHostPool(device, 4096)


@pytest.mark.parametrize("layers", [1, 3, 7])
@pytest.mark.parametrize("selection", ["sparse", "dense"])
def test_backup_uses_smaller_copy_count_and_preserves_bits(transport, layers, selection):
    from types import SimpleNamespace

    from torch.utils._python_dispatch import TorchDispatchMode

    module, api = transport
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=[(2, 3), (4, 1)], temporal=(2, 3, 5)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    device = module.GDNOffloadPool(
        size=3, cache_params=params, mamba_layer_ids=list(range(layers)),
        device="cpu", hbm_bytes=6 << 20, host_bytes=16 << 10,
    )
    host = api.CanonicalGDNHostPool(device, 16 << 10)
    targets = [*host.conv_buffer, host.temporal_buffer]
    sources = [*device.mamba_cache.conv, device.mamba_cache.temporal]
    for source in sources:
        bits = source.view(torch.uint8)
        bits.copy_(torch.arange(bits.numel()).remainder(256).to(torch.uint8).reshape(bits.shape))
    expected = [t.clone() for t in targets]
    pairs = [(0, 3), (2, 1)] if selection == "sparse" else [(0, 1), (1, 2), (2, 3)]
    for target, source in zip(expected, sources):
        for h, d in pairs:
            for layer in range(layers):
                target[h, layer, 0].copy_(source[layer, d])
    pointers = [t.data_ptr() for t in targets + sources]

    class Copies(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    with Copies() as copies:
        host.backup_from_device_all_layer(
            device, torch.tensor([h for h, _ in pairs]), torch.tensor([d for _, d in pairs])
        )
    assert copies.count == len(targets) * (2 if selection == "sparse" else min(3, layers))
    assert pointers == [t.data_ptr() for t in targets + sources]
    for actual, reference in zip(targets, expected):
        assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert host.backups == len(pairs)


def test_hicache_rejects_custom_backends_and_missing_pool_registration(offload):
    from types import SimpleNamespace

    from tests.runtime.test_gdn_state_provider import make_runner

    _, api, _ = offload
    runner = make_runner()
    runner.device = "cuda"
    runner.kv_cache_configurator.hybrid_gdn_config = object()
    runner.server_args = SimpleNamespace(
        disable_radix_cache=False,
        enable_gdn_state_hicache=True,
        enable_hierarchical_cache=True,
        gdn_state_offload=True,
        radix_cache_backend="custom",
    )
    with pytest.raises(ValueError, match="built-in cache backend"):
        api.gdn_provider_module._validate_mode(runner)
    runner.server_args = SimpleNamespace(enable_gdn_state_hicache=True)
    with pytest.raises(ValueError, match="provider and bounded offload"):
        api.gdn_provider_module.setup_gdn_state_provider(runner)
