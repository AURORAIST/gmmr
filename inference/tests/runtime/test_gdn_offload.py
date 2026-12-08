"""Execute the shipped offload implementation, including real CUDA transfers."""

import ast
import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.runtime.test_gdn_state_provider import make_runner
from tests.runtime.test_state_provider import load_patched, source_method


@pytest.fixture(scope="module")
def offload(tmp_path_factory):
    root, api = load_patched(tmp_path_factory)
    path = root / "python/sglang/srt/model_executor/gdn_offload.py"
    spec = importlib.util.spec_from_file_location("native_gdn_offload_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.mem_cache.state_pool": api.state_pool_module,
            "sglang.srt.mem_cache.state_pool_bridge": api.state_pool_bridge_module,
        },
    ):
        spec.loader.exec_module(module)
    return root, api, module


def pool(module, device="cpu", **budgets):
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=[(11, 3)], temporal=(2, 3, 5)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    return module.GDNOffloadPool(
        size=3,
        cache_params=params,
        mamba_layer_ids=[1, 4],
        device=device,
        hbm_bytes=budgets.get("hbm_bytes", 4 << 20),
        host_bytes=budgets.get("host_bytes", 2232),
    )


def prepare(value, ids=None):
    metadata = SimpleNamespace(
        mamba_cache_indices=torch.tensor(
            list(range(value.size + 1)) if ids is None else ids, dtype=torch.int64
        ),
        has_mamba_track_mask=False,
    )
    value.prepare_slots(metadata)
    return metadata


def test_budget_rejected_before_any_state_allocation(offload, monkeypatch):
    _, _, module = offload
    with monkeypatch.context() as patch:
        patch.setattr(
            torch, "zeros", lambda *a, **kw: pytest.fail("allocated before admission")
        )
        patch.setattr(
            torch, "empty", lambda *a, **kw: pytest.fail("allocated before admission")
        )
        with pytest.raises(ValueError, match="budget exceeded"):
            pool(module, hbm_bytes=(4 << 20) - 1)
        with pytest.raises(ValueError, match="budget exceeded"):
            pool(module, host_bytes=2231)
    value = pool(module)
    assert value.plan.host_payload_bytes == 1488
    assert value.plan.gpu_window_bytes == value.plan.host_scratch_bytes == 744
    assert value.plan.gpu_reservation_bytes == 4 << 20
    assert value.mamba_cache.temporal.device.type == "cpu"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_reuse_single_window_preserves_all_layers_and_slots(offload, device):
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA offload acceptance was explicitly required")
        pytest.skip("CUDA is unavailable")
    _, _, module = offload
    value = pool(module, device)
    pointers = [t.data_ptr() for t in [*value.window.conv, value.window.temporal]]
    for cycle in range(3):
        value.begin_forward()
        prepare(value, [1])
        for local in range(2):
            with value.layer_context(local) as state:
                assert state is value.mamba2_layer_cache(local)
                state.conv[0][1].add_(local + 1)
                state.temporal[1].add_(10 * (local + 1))
        value.end_forward(True)
        for local in range(2):
            assert torch.all(
                value.mamba_cache.conv[0][local, 1] == (cycle + 1) * (local + 1)
            )
            assert torch.all(
                value.mamba_cache.temporal[local, 1] == 10 * (cycle + 1) * (local + 1)
            )
    assert pointers == [
        t.data_ptr() for t in [*value.window.conv, value.window.temporal]
    ]
    assert value.h2d_bytes == value.d2h_bytes == 6 * (744 // 4)
    assert value.layers_completed == 6
    assert value.metadata_reads == 3
    if device == "cuda":
        assert value.mamba_cache.temporal.is_pinned()


def test_host_clear_and_overlapping_cow_have_native_snapshot_semantics(offload):
    _, _, module = offload
    value = pool(module)
    for local in range(2):
        for slot in range(4):
            value.mamba_cache.temporal[local, slot].fill_(10 * local + slot)
    before = value.mamba_cache.temporal.clone()
    value.copy_from(torch.tensor([1, 2]), torch.tensor([2, 1]))
    assert torch.equal(value.mamba_cache.temporal[:, 1], before[:, 2])
    assert torch.equal(value.mamba_cache.temporal[:, 2], before[:, 1])
    value.clear_slots(torch.tensor([1, 3]))
    assert torch.count_nonzero(value.mamba_cache.temporal[:, [1, 3]]) == 0
    assert torch.equal(value.mamba_cache.temporal[:, 2], before[:, 1])
    with pytest.raises(ValueError):
        value.clear_slots(torch.tensor([4]))
    with pytest.raises(ValueError):
        value.copy_from(torch.tensor([1, 2]), torch.tensor([2, 2]))
    with pytest.raises(ValueError):
        value.copy_from(torch.tensor([1] * 5), torch.tensor([0, 1, 2, 3, 0]))


def test_no_cached_layer_access_outside_lease_and_failure_prevents_reuse(offload):
    _, _, module = offload
    value = pool(module)
    with pytest.raises(RuntimeError, match="outside"):
        value.mamba2_layer_cache(0)
    value.begin_forward()
    prepare(value)
    with pytest.raises(ValueError, match="injected"):
        with value.layer_context(0) as state:
            state.temporal.add_(1)
            raise ValueError("injected model failure")
    assert value.failed and value.layer is None
    with pytest.raises(RuntimeError, match="restart"):
        value.end_forward(False)
    with pytest.raises(RuntimeError, match="failed"):
        value.begin_forward()


def test_layer_order_and_window_rebinding_are_guarded(offload):
    _, _, module = offload
    value = pool(module)
    value.begin_forward()
    prepare(value)
    with value.layer_context(0):
        pass
    with pytest.raises(RuntimeError, match="omitted"):
        value.end_forward(True)
    value = pool(module)
    value.window = SimpleNamespace(
        conv=value.window.conv, temporal=value.window.temporal.clone()
    )
    with pytest.raises(RuntimeError, match="rebound"):
        value.begin_forward()


def test_backend_calls_are_bracketed_by_actual_delivered_decorator(offload):
    root, _, module = offload
    path = root / "python/sglang/srt/layers/attention/linear/gdn_backend.py"
    methods = [
        n
        for n in ast.walk(ast.parse(path.read_text()))
        if isinstance(n, ast.FunctionDef)
        and n.name in ("forward_decode", "forward_extend")
    ]
    assert len(methods) == 2
    assert all(
        any(
            isinstance(d, ast.Name) and d.id == "gdn_layer_state"
            for d in m.decorator_list
        )
        for m in methods
    )
    value = pool(module)
    backend = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(mamba_pool=value, mamba_map={1: 0, 4: 1}),
        forward_metadata=SimpleNamespace(mamba_cache_indices=torch.tensor([1])),
    )

    @module.gdn_layer_state
    def execute(backend, layer):
        state = backend.req_to_token_pool.mamba_pool.mamba2_layer_cache(
            backend.req_to_token_pool.mamba_map[layer.layer_id]
        )
        state.temporal[1].add_(3)
        return 7

    value.begin_forward()
    assert execute(backend, SimpleNamespace(layer_id=1)) == 7
    assert execute(backend, SimpleNamespace(layer_id=4)) == 7
    value.end_forward(True)
    assert torch.all(value.mamba_cache.temporal[:, 1] == 3)
    assert value.metadata_reads == 1


def test_native_planner_deducts_window_with_dummy_slot(offload, monkeypatch):
    root, _, module = offload
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.gdn_offload", module)
    runner = make_runner()
    args = SimpleNamespace(
        max_mamba_cache_size=3,
        max_running_requests=3,
        gdn_state_offload=True,
        gdn_offload_hbm_bytes=4 << 20,
        gdn_offload_host_bytes=2232,
    )
    args.override = lambda *a, **kw: vars(args).update(kw)
    config = SimpleNamespace(
        server_args=args,
        mambaish_config=runner.kv_cache_configurator.mambaish_config,
        layer_info=runner.kv_cache_configurator.layer_info,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        ps=SimpleNamespace(attn_dp_size=1),
    )
    handle = source_method(
        root / "python/sglang/srt/mem_cache/kv_cache_configurator.py",
        "KVCacheConfigurator",
        "_handle_max_mamba_cache",
        {},
    )
    assert handle(config, 1.0) == 1.0 - (4 << 20) / (1 << 30)
    assert module.configurator_offload_plan(config).host_payload_bytes == 1488


def test_offload_pool_binds_real_cpu_storage_to_provider_lifecycle(offload):
    _, api, module = offload
    runner = make_runner()
    runner.req_to_token_pool.mamba_pool = pool(module)
    provider = api.gdn_provider_module.NativeGDNStateProvider()
    provider.plan = lambda runner: api.StateProviderPlan("gdn", 0, "native")
    api.register_state_provider(runner.model, provider)
    runner.state_providers = api.StateProviderManager.for_runner(runner)
    runner.state_providers.initialize()
    runner.state_providers.after_kv_initialized()
    assert provider.binding.pool_id == "native_mamba_host"
    with runner.state_providers.forward_step(object()):
        prepare(provider.pool)
        for local in range(2):
            with provider.pool.layer_context(local) as state:
                state.temporal.add_(1)
    assert not provider.pool.active and not provider.pool.failed
    runner.state_providers.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_slots_and_dummy_preserve_entire_inactive_backing(offload, device):
    if device == "cuda" and not torch.cuda.is_available():
        if os.environ.get("MEMT_TEST_REQUIRE_CUDA") == "1":
            pytest.fail("CUDA offload acceptance was explicitly required")
        pytest.skip("CUDA is unavailable")
    _, _, module = offload
    value = pool(module, device)
    hosts = [*value.mamba_cache.conv, value.mamba_cache.temporal]
    windows = [*value.window.conv, value.window.temporal]
    for host in hosts:
        for local in range(2):
            for slot in range(4):
                host[local, slot].fill_(100 * local + slot)
    expected = [t.clone() for t in hosts]
    value.begin_forward()
    metadata = prepare(value, [3, -1, 0, 1, 0])
    assert value.transfer_ranges == ((0, 2), (3, 4))
    for local in range(2):
        value.prepare_slots(metadata)
        with value.layer_context(local):
            for host, gpu, reference in zip(hosts, windows, expected, strict=True):
                for slot in [0, 1, 3]:
                    assert torch.equal(gpu[slot].cpu(), host[local, slot])
                    gpu[slot].add_(2)
                    reference[local, slot].add_(2)
                # Even an overwritten inactive GPU row must never be published.
                gpu[2].fill_(999)
    value.end_forward(True)
    assert all(torch.equal(a, b) for a, b in zip(hosts, expected, strict=True))
    assert value.h2d_bytes == value.d2h_bytes == 2 * 3 * (744 // 4)
    assert value.copy_ranges_total == 4 and value.metadata_reads == 1
    value.copy_from(torch.tensor([3]), torch.tensor([2]))
    value.begin_forward()
    prepare(value, [2])
    for local in range(2):
        with value.layer_context(local) as state:
            assert torch.equal(state.temporal[2].cpu(), expected[-1][local, 3])
    value.end_forward(True)
    assert value.metadata_reads == 2


def test_all_padding_batch_copies_no_state(offload):
    _, _, module = offload
    value = pool(module)
    value.begin_forward()
    prepare(value, [-1, -1])
    for local in range(2):
        with value.layer_context(local) as state:
            state.temporal.fill_(77)
    value.end_forward(True)
    assert value.h2d_bytes == value.d2h_bytes == value.slot_layers_copied == 0
    assert torch.count_nonzero(value.mamba_cache.temporal) == 0


@pytest.mark.parametrize(
    "indices,tracking",
    [
        (torch.tensor([1, 1]), False),
        (torch.tensor([4]), False),
        (torch.tensor([-2]), False),
        (torch.tensor([[1]]), False),
        (torch.tensor([1.0]), False),
        (torch.tensor([1]), True),
    ],
)
def test_unsupported_slot_declarations_fail_before_transfer(offload, indices, tracking):
    _, _, module = offload
    value = pool(module)
    value.begin_forward()
    with pytest.raises(ValueError):
        value.prepare_slots(
            SimpleNamespace(
                mamba_cache_indices=indices,
                has_mamba_track_mask=tracking,
            )
        )
    assert value.failed and value.h2d_bytes == value.d2h_bytes == 0


def test_changed_metadata_or_missing_plan_prevents_layer_execution(offload):
    _, _, module = offload
    value = pool(module)
    value.begin_forward()
    metadata = prepare(value, [1])
    metadata.mamba_cache_indices = torch.tensor([2])
    with pytest.raises(RuntimeError, match="changed"):
        value.prepare_slots(metadata)
    assert value.failed
    value = pool(module)
    value.begin_forward()
    with pytest.raises(RuntimeError, match="lease is invalid"):
        with value.layer_context(0):
            pytest.fail("cannot use state before declaring slots")


def test_full_pool_audit_detects_inactive_state_corruption(offload):
    _, api, _ = offload
    runner = make_runner()
    auditor = api.gdn_provider_module.GDNStateAuditor(runner)
    from tests.runtime.test_gdn_state_provider import batch

    auditor.record(batch())
    before = auditor.snapshot()["records"][-1]
    runner.req_to_token_pool.mamba_pool.mamba_cache.temporal[0, 2].fill_(42)
    auditor.record(batch())
    after = auditor.snapshot()["records"][-1]
    assert before["hashes"] == after["hashes"]
    assert before["pool_hashes"] != after["pool_hashes"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_capture_preserves_canonical_dummy_without_a_full_pool_snapshot(
    offload, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    _, _, module = offload
    value = pool(module, device)
    tensors = [*value.mamba_cache.conv, value.mamba_cache.temporal]
    for t in tensors:
        t.fill_(3)
    expected = [t.clone() for t in tensors]
    value.begin_forward()
    value.capture_dummy_only = True
    prepare(value, [0, 0, -1])
    for local in range(2):
        with value.layer_context(local) as state:
            state.conv[0][0].fill_(17)
            state.temporal[0].fill_(29)
    value.end_forward(True)
    assert not value.capture_dummy_only
    assert all(
        torch.equal(t, saved) for t, saved in zip(tensors, expected, strict=True)
    )
    # A normal serving forward must still publish its actual state update.
    value.begin_forward()
    prepare(value, [1])
    for local in range(2):
        with value.layer_context(local) as state:
            state.temporal[1].fill_(41)
    value.end_forward(True)
    assert torch.all(value.mamba_cache.temporal[:, 1] == 41)
    assert torch.all(value.mamba_cache.temporal[:, 0] == 3)
    assert (
        sum(t[0, 0].numel() * t.element_size() for t in tensors)
        <= value.plan.host_scratch_bytes
    )


def test_capture_rejects_request_owned_slots_before_transfer(offload):
    _, _, module = offload
    value = pool(module)
    value.begin_forward()
    value.capture_dummy_only = True
    with pytest.raises(ValueError, match="cannot borrow native request slots"):
        prepare(value, [0, 1])
    assert value.h2d_bytes == value.d2h_bytes == 0
    assert value.failed


def test_gdn_graph_admission_matches_validated_offload_scope(offload):
    _, api, _ = offload
    runner = make_runner()
    runner.device = "cuda"
    runner.kv_cache_configurator.hybrid_gdn_config = object()
    runner.server_args = SimpleNamespace(
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        cuda_graph_config={
            "prefill": {"backend": "disabled"},
            "decode": {"backend": "breakable"},
        },
    )
    with pytest.raises(ValueError, match="require bounded state offload"):
        api.gdn_provider_module._validate_mode(runner)
    runner.server_args.gdn_state_offload = True
    runner.server_args.enable_gdn_state_provider = True
    runner.server_args.max_running_requests = 16
    api.gdn_provider_module._validate_mode(runner)


def capacity(module, **options):
    arguments = dict(
        layers=2,
        hbm_bytes=4 << 20,
        host_bytes=2232,
        max_running_requests=16,
        slots_per_request=3,
    )
    arguments.update(options)
    params = arguments.pop(
        "params",
        SimpleNamespace(
            shape=SimpleNamespace(conv=[(11, 3)], temporal=(2, 3, 5)),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        ),
    )
    return module.plan_gdn_capacity(params, **arguments)


def test_auto_capacity_accounts_for_dummy_cpu_cow_without_allocating(
    offload, monkeypatch
):
    _, _, module = offload
    with monkeypatch.context() as patch:
        for name in ["zeros", "empty"]:
            patch.setattr(
                torch, name, lambda *a, **kw: pytest.fail("planner allocated state")
            )
        plan = capacity(module)
    assert plan.real_slots == 3 and plan.offload.slots == 4
    assert plan.state_running_limit == 1
    assert plan.offload.host_payload_bytes + plan.offload.host_scratch_bytes == 2232
    assert plan.limiting_factors == ("canonical_host_budget",)
    with pytest.raises(
        ValueError, match="cannot serve one request.*canonical_host_budget"
    ):
        capacity(module, host_bytes=2231)


def test_auto_capacity_gpu_plane_rounding_and_remaining_memory(offload):
    _, _, module = offload
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=[(257, 31)], temporal=(8, 64, 64)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    for budget, expected in [(4 << 20, 15), ((4 << 20) + 131072, 15), (6 << 20, 31)]:
        plan = capacity(module, params=params, host_bytes=1 << 30, hbm_bytes=budget)
        assert plan.real_slots == expected
        assert plan.offload.gpu_reservation_bytes <= budget
        assert plan.limiting_factors == ("gpu_window_budget",)
    plan = capacity(
        module,
        params=params,
        host_bytes=1 << 30,
        hbm_bytes=6 << 20,
        available_gpu_bytes=4 << 20,
    )
    assert plan.real_slots == 15 and plan.limiting_factors == ("available_gpu_memory",)
    with pytest.raises(ValueError, match="available_gpu_memory"):
        capacity(module, available_gpu_bytes=0)


def test_auto_capacity_hicache_scratch_and_manual_ceiling(offload):
    _, _, module = offload
    plan = capacity(module, host_bytes=186 * 3 * 30, hicache_host_bytes=1148)
    assert plan.real_slots == 3 and plan.minimum_hicache_bytes == 1148
    assert plan.limiting_factors == ("hicache_host_budget",)
    with pytest.raises(ValueError, match="hicache_host_budget"):
        capacity(module, hicache_host_bytes=1147)
    plan = capacity(module, host_bytes=186 * 3 * 30, max_slots=7)
    assert plan.real_slots == 7 and plan.state_running_limit == 2
    assert plan.limiting_factors == ("manual_slot_ceiling",)
    with pytest.raises(ValueError, match="manual_slot_ceiling"):
        capacity(module, max_slots=2)
    plan = capacity(
        module, host_bytes=186 * 3 * 30, slots_per_request=1, max_running_requests=5
    )
    assert plan.real_slots == plan.state_running_limit == 5
    assert plan.limiting_factors == ("requested_running_requests",)


@pytest.mark.parametrize(
    "conv,temporal,dtypes",
    [
        ([(11, 3)], (2, 3, 5), (torch.bfloat16, torch.float32)),
        ([(7, 5), (3, 2)], (3, 2, 7), (torch.float32, torch.float16)),
        ([(3, 2), (5, 7), (11, 3)], (2, 5, 3), (torch.float16, torch.float64)),
    ],
)
@pytest.mark.parametrize("layers", [1, 3, 7])
@pytest.mark.parametrize("ratio", [1, 3, 4])
def test_auto_capacity_matches_exhaustive_feasibility(
    offload, conv, temporal, dtypes, layers, ratio
):
    _, _, module = offload
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=conv, temporal=temporal),
        dtype=SimpleNamespace(conv=dtypes[0], temporal=dtypes[1]),
    )
    # Independent payload oracle: actual tensor layouts, sizes and dtypes.
    planes = [torch.empty(shape, dtype=dtypes[0]) for shape in conv]
    planes.append(torch.empty(temporal, dtype=dtypes[1]))
    per_slot = sum(t.numel() * t.element_size() for t in planes)
    for total_slots_bound in [2, 4, 9, 17, 32]:
        host_bytes = per_slot * (layers + 1) * total_slots_bound
        for host_l2 in [None, per_slot * (layers + 5) + 32]:
            feasible = []
            for real in range(ratio, 33):
                if ratio == 1 and real > 12:
                    continue
                try:
                    candidate = module.plan_gdn_offload(
                        params, layers, real + 1, 8 << 20, host_bytes
                    )
                except ValueError:
                    continue
                if (
                    host_l2 is not None
                    and (host_l2 - candidate.host_scratch_bytes)
                    // (per_slot * layers + 32)
                    < 1
                ):
                    continue
                feasible.append(real)
            options = dict(
                params=params,
                layers=layers,
                hbm_bytes=8 << 20,
                host_bytes=host_bytes,
                max_running_requests=12,
                slots_per_request=ratio,
                hicache_host_bytes=host_l2,
            )
            if not feasible:
                with pytest.raises(ValueError, match="cannot serve one request"):
                    capacity(module, **options)
            else:
                plan = capacity(module, **options)
                assert plan.real_slots == max(feasible)
                assert plan.state_running_limit == min(12, max(feasible) // ratio)


@pytest.mark.parametrize(
    "field,value",
    [
        ("layers", 0),
        ("layers", True),
        ("host_bytes", -1),
        ("hbm_bytes", 4.0),
        ("slots_per_request", 0),
        ("max_running_requests", None),
        ("max_slots", False),
        ("hicache_host_bytes", 0),
        ("available_gpu_bytes", -1),
    ],
)
def test_auto_capacity_rejects_invalid_contracts(offload, field, value):
    with pytest.raises(ValueError, match="GDN"):
        capacity(offload[2], **{field: value})


@pytest.mark.parametrize("shape", [[], [(0, 3)], [(True, 2)], [(3, -1)], [(2, 3, 4)]])
def test_auto_capacity_rejects_invalid_geometry(offload, shape):
    params = SimpleNamespace(
        shape=SimpleNamespace(conv=shape, temporal=(2, 3, 5)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
    )
    with pytest.raises(ValueError, match="GDN"):
        capacity(offload[2], params=params)


def test_auto_plan_is_transmitted_and_checked_before_pool_allocation(offload):
    _, _, module = offload
    params = make_runner().kv_cache_configurator.mambaish_config.mamba2_cache_params
    factory = module.gdn_pool_factory(
        SimpleNamespace(
            server_args=SimpleNamespace(
                gdn_state_offload=True,
                gdn_offload_hbm_bytes=4 << 20,
                gdn_offload_host_bytes=2232,
            ),
            gdn_capacity_plan=capacity(module),
        )
    )
    value = factory(size=3, cache_params=params, mamba_layer_ids=[1, 4], device="cpu")
    diagnostic = value.diagnostics()["capacity_plan"]
    assert diagnostic["real_slots"] == 3 and diagnostic["state_running_limit"] == 1
    with pytest.raises(ValueError, match="plan changed before pool allocation"):
        factory(size=2, cache_params=params, mamba_layer_ids=[1, 4], device="cpu")


def test_auto_native_planner_replaces_legacy_estimate_and_deducts_window_once(
    offload, monkeypatch
):
    root, _, module = offload
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.gdn_offload", module)
    runner = make_runner()
    args = SimpleNamespace(
        max_mamba_cache_size=None,
        max_running_requests=16,
        enable_gdn_state_provider=True,
        gdn_state_offload=True,
        gdn_state_auto_capacity=True,
        enable_gdn_state_hicache=True,
        gdn_offload_hbm_bytes=4 << 20,
        gdn_offload_host_bytes=2232,
        gdn_hicache_host_bytes=4096,
    )
    args.override = lambda *a, **kw: vars(args).update(kw)
    config = SimpleNamespace(
        server_args=args,
        mambaish_config=runner.kv_cache_configurator.mambaish_config,
        layer_info=runner.kv_cache_configurator.layer_info,
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        ps=SimpleNamespace(attn_dp_size=1),
        _calculate_mamba_ratio=lambda: 3,
    )
    handle = source_method(
        root / "python/sglang/srt/mem_cache/kv_cache_configurator.py",
        "KVCacheConfigurator",
        "_handle_max_mamba_cache",
        {},
    )
    assert handle(config, 1.0) == 1.0 - (4 << 20) / (1 << 30)
    assert args.max_mamba_cache_size == config.gdn_capacity_plan.real_slots == 3
    config.spec_algorithm = SimpleNamespace(is_none=lambda: False)
    with pytest.raises(ValueError, match="without speculation"):
        module.configurator_capacity_plan(config, 1.0)
    config.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    config.ps.attn_dp_size = 2
    with pytest.raises(ValueError, match="single-rank"):
        module.configurator_capacity_plan(config, 1.0)


def test_auto_flag_cannot_be_ignored_without_native_provider(offload):
    _, api, _ = offload
    runner = SimpleNamespace(server_args=SimpleNamespace(gdn_state_auto_capacity=True))
    with pytest.raises(ValueError, match="auto capacity requires"):
        api.gdn_provider_module.setup_gdn_state_provider(runner)


def ordered_pool(module, device="cpu"):
    params = make_runner().kv_cache_configurator.mambaish_config.mamba2_cache_params
    return module.GDNOffloadPool(
        size=3,
        cache_params=params,
        mamba_layer_ids=[1, 4],
        device=device,
        hbm_bytes=4 << 20,
        host_bytes=2232,
        transfer_mode="stream_ordered",
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordered_gdn_exact_sparse_reuse_with_one_forward_fence(offload, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("CUDA acceptance required")
    value = ordered_pool(offload[2], device)
    pointers = [t.data_ptr() for t in [*value.window.conv, value.window.temporal]]
    for cycle in range(3):
        value.begin_forward()
        prepare(value, [1, 3])
        for local in range(2):
            with value.layer_context(local) as state:
                state.conv[0][[1, 3]] += local + 1
                state.temporal[[1, 3]] += 10 * (local + 1)
            assert value.native_pool_bridge.active is not None
            with pytest.raises(RuntimeError, match="pending batch"):
                value.clear_slots(torch.tensor([1]))
            with pytest.raises(RuntimeError, match="pending batch"):
                value.copy_from(torch.tensor([1]), torch.tensor([2]))
        value.end_forward(True)
        for local in range(2):
            assert torch.all(
                value.mamba_cache.conv[0][local, [1, 3]] == (cycle + 1) * (local + 1)
            )
            assert torch.all(
                value.mamba_cache.temporal[local, [1, 3]]
                == 10 * (cycle + 1) * (local + 1)
            )
        assert not torch.count_nonzero(value.mamba_cache.temporal[:, [0, 2]])
    assert value.stream_batch.cpu_fences == value.stream_batch.completed_batches == 3
    assert (
        value.synchronous_layer_fences == 0 and value.native_pool_bridge.completed == 6
    )
    assert pointers == [
        t.data_ptr() for t in [*value.window.conv, value.window.temporal]
    ]
    assert (
        value.plan.gpu_reservation_bytes == 4 << 20
        and value.plan.host_payload_bytes + value.plan.host_scratch_bytes == 2232
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordered_gdn_graph_dummy_rollback_uses_confirmed_layer_path(offload, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("CUDA acceptance required")
    value = ordered_pool(offload[2], device)
    value.mamba_cache.temporal.fill_(7)
    before = value.mamba_cache.temporal.clone()
    value.begin_forward()
    value.capture_dummy_only = True
    prepare(value, [0])
    for local in range(2):
        with value.layer_context(local) as state:
            state.temporal[0].add_(999)
    value.end_forward(True)
    assert torch.equal(value.mamba_cache.temporal, before)
    assert value.synchronous_layer_fences == 2 and value.stream_batch.cpu_fences == 0
    assert value.native_pool_bridge.active is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ordered_gdn_omitted_layer_drains_then_requires_worker_restart(offload, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.fail("CUDA acceptance required")
    value = ordered_pool(offload[2], device)
    value.begin_forward()
    prepare(value, [1])
    with value.layer_context(0) as state:
        state.temporal[1].add_(5)
    with pytest.raises(RuntimeError, match="omitted"):
        value.end_forward(True)
    assert value.failed and not value.active and value.native_pool_bridge.active is None
    assert (
        value.stream_batch.completed_batches == 0
        and value.stream_batch.abort_drains == 1
    )
    with pytest.raises(RuntimeError, match="failed"):
        value.begin_forward()


def test_ordered_mode_cannot_be_ignored_without_offload(offload):
    _, api, _ = offload
    with pytest.raises(ValueError, match="require their provider"):
        api.gdn_provider_module.setup_gdn_state_provider(
            SimpleNamespace(
                server_args=SimpleNamespace(gdn_offload_transfer_mode="stream_ordered")
            )
        )
