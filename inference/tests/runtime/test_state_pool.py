"""Run the delivered pool core with non-GDN geometry and actual CPU/CUDA copies."""

import os

import pytest
import torch

from tests.runtime.test_state_provider import load_patched


@pytest.fixture(scope="module")
def pools(tmp_path_factory):
    return load_patched(tmp_path_factory)[1].state_pool_module


def test_slot_rules_are_explicit_and_not_gdn_defaults(pools):
    plan = pools.StateSlotPlan.from_indices(
        "different_algorithm", 7, [5, -9, 1, 2, 5], padding=-9, dummy=5
    )
    assert plan.ranges == ((1, 3), (5, 6)) and plan.count == 3
    assert pools.StateSlotPlan.from_indices("state", 7, [-9], padding=-9).count == 0
    with pytest.raises(ValueError, match="unique"):
        pools.StateSlotPlan.from_indices("state", 7, [0, 0])
    with pytest.raises(ValueError, match="outside"):
        pools.StateSlotPlan.from_indices("state", 7, [-1])


@pytest.mark.parametrize(
    "namespace,capacity,ranges",
    [
        ("", 3, ()),
        ("a", True, ()),
        ("a", 0, ()),
        ("a", 3, ((-1, 1),)),
        ("a", 3, ((0, 4),)),
        ("a", 3, ((1, 1),)),
        ("a", 3, ((0, 2), (1, 3))),
        ("a", 3, ((2, 3), (0, 1))),
        ("a", 3, ((0.0, 1),)),
        ("a", 3, ((0, 1, 2),)),
    ],
)
def test_invalid_ranges_are_rejected(pools, namespace, capacity, ranges):
    with pytest.raises(ValueError):
        pools.StateSlotPlan(namespace, capacity, ranges)


@pytest.mark.parametrize(
    "indices,padding,dummy",
    [
        ([True], None, None),
        ([1.0], None, None),
        ([7], None, None),
        ([1], 0, None),
        ([1], None, -1),
        ([1], None, 7),
    ],
)
def test_invalid_adapter_slot_declarations(pools, indices, padding, dummy):
    with pytest.raises(ValueError):
        pools.StateSlotPlan.from_indices(
            "state", 7, indices, padding=padding, dummy=dummy
        )


def buffers(device):
    pin = device == "cuda"
    host = {
        "matrix": torch.empty((3, 7, 2, 5), dtype=torch.float64, pin_memory=pin),
        "vector": torch.empty((3, 7, 4), dtype=torch.int16, pin_memory=pin),
        "scalar": torch.empty((3, 7), dtype=torch.int32, pin_memory=pin),
    }
    for tensor in host.values():
        for local in range(3):
            for slot in range(7):
                tensor[local, slot].fill_(local * 100 + slot)
    window = {
        name: torch.full(t.shape[1:], -7, dtype=t.dtype, device=device)
        for name, t in host.items()
    }
    return host, window


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_independent_algorithm_uses_mixed_planes_and_sparse_global_layers(
    pools, device
):
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA acceptance was explicitly required")
        pytest.skip("CUDA is unavailable")
    host, window = buffers(device)
    expected = {name: t.clone() for name, t in host.items()}
    before = torch.cuda.memory_allocated() if device == "cuda" else None
    transfer = pools.LayerStateTransfer("other_state", [11, 2, 7], host, window)
    if device == "cuda":
        assert torch.cuda.memory_allocated() == before
    pointers = [t.data_ptr() for t in window.values()]
    plan = pools.StateSlotPlan.from_indices(
        "other_state", 7, [6, 1, 2, 0, 0, -9], padding=-9, dummy=0
    )
    assert plan.ranges == ((0, 3), (6, 7))
    assert transfer.bytes_per_slot == 92
    for cycle in range(2):
        for local, global_id in enumerate([11, 2, 7]):
            assert transfer.load_layer(global_id, plan) == 4 * 92
            for name, target in window.items():
                for slot in [0, 1, 2, 6]:
                    assert torch.equal(target[slot].cpu(), expected[name][local, slot])
                    target[slot].add_(cycle + local + 1)
                    expected[name][local, slot].add_(cycle + local + 1)
                target[3:6].fill_(999)
            assert transfer.store_layer(global_id, plan) == 4 * 92
            if device == "cuda":
                torch.cuda.current_stream().synchronize()
    assert all(torch.equal(t, expected[name]) for name, t in host.items())
    assert [t.data_ptr() for t in window.values()] == pointers
    empty = pools.StateSlotPlan("other_state", 7, ())
    assert transfer.load_layer(11, empty) == transfer.store_layer(11, empty) == 0
    assert all(torch.equal(t, expected[name]) for name, t in host.items())


def test_namespace_capacity_and_global_layer_mismatches_never_copy(pools):
    host, window = buffers("cpu")
    transfer = pools.LayerStateTransfer("state", [11, 2, 7], host, window)
    for layer, plan in [
        (11, pools.StateSlotPlan("request_indices", 7, ((1, 2),))),
        (11, pools.StateSlotPlan("state", 6, ((1, 2),))),
        (0, pools.StateSlotPlan("state", 7, ((1, 2),))),
        (True, pools.StateSlotPlan("state", 7, ((1, 2),))),
    ]:
        with pytest.raises(ValueError):
            transfer.load_layer(layer, plan)
        assert all(torch.all(t == -7) for t in window.values())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_read_fanout_is_directional_and_does_not_weaken_write_uniqueness(pools, device):
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA acceptance was explicitly required")
        pytest.skip("CUDA is unavailable")
    host, window = buffers(device)
    transfer = pools.LayerStateTransfer("state", [11, 2, 7], host, window)
    mapping = pools.StateSlotMapping.from_indices("state", "state", 7, 7,
                                                  [2, 2], [1, 4], read_source="host")
    assert transfer.load_mapped_layer(11, mapping) == 2 * transfer.bytes_per_slot
    for name, tensor in window.items():
        assert torch.equal(tensor[1].cpu(), host[name][0, 2])
        assert torch.equal(tensor[4].cpu(), host[name][0, 2])
    with pytest.raises(ValueError, match="backwards"):
        transfer.store_mapped_layer(11, mapping)
    with pytest.raises(ValueError, match="unique"):
        pools.StateSlotMapping.from_indices("state", "state", 7, 7,
                                           [2, 3], [1, 1], read_source="host")
    with pytest.raises(ValueError, match="unique"):
        pools.StateSlotMapping.from_indices("state", "state", 7, 7,
                                           [2, 2], [1, 4])


@pytest.mark.parametrize("source", [True, 0, "unknown", []])
def test_invalid_read_source_declaration_is_rejected(pools, source):
    with pytest.raises(ValueError, match="read source"):
        pools.StateSlotMapping("state", "state", 7, 7, (), read_source=source)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_read_fanout_preserves_source_and_unique_host_targets(pools, device):
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA acceptance was explicitly required")
        pytest.skip("CUDA is unavailable")
    host, window = buffers(device)
    transfer = pools.LayerStateTransfer("state", [11, 2, 7], host, window)
    for tensor in window.values():
        tensor[2].fill_(42)
    mapping = pools.StateSlotMapping.from_indices("state", "state", 7, 7,
                                                  [1, 4], [2, 2], read_source="device")
    assert transfer.store_mapped_layer(11, mapping) == 2 * transfer.bytes_per_slot
    if device == "cuda":
        torch.cuda.current_stream().synchronize()
    for name, tensor in window.items():
        assert torch.equal(host[name][0, 1], tensor[2].cpu())
        assert torch.equal(host[name][0, 4], tensor[2].cpu())
        assert torch.all(host[name][0, 3] == 3)
    with pytest.raises(ValueError, match="backwards"):
        transfer.load_mapped_layer(11, mapping)


def test_all_planes_validated_before_first_copy(pools):
    host, window = buffers("cpu")
    transfer = pools.LayerStateTransfer("state", [11, 2, 7], host, window)
    window["scalar"].resize_(1, 7)
    with pytest.raises(RuntimeError, match="changed"):
        transfer.load_layer(11, pools.StateSlotPlan("state", 7, ((1, 2),)))
    assert torch.all(window["matrix"] == -7)


@pytest.mark.parametrize("change", ["names", "dtype", "shape", "alias", "layers"])
def test_invalid_bindings_fail_without_mutating_windows(pools, change):
    host, window = buffers("cpu")
    layers = [11, 2, 7]
    if change == "names":
        del window["scalar"]
    elif change == "dtype":
        window["scalar"] = window["scalar"].to(torch.float32)
    elif change == "shape":
        window["vector"] = window["vector"][:, :2]
    elif change == "alias":
        window["scalar"] = host["scalar"][0]
    else:
        layers = [11, 11, 7]
    before = {name: t.clone() for name, t in window.items()}
    with pytest.raises(ValueError):
        pools.LayerStateTransfer("state", layers, host, window)
    assert all(torch.equal(t, before[name]) for name, t in window.items())
