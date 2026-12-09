"""U1-B/C/D: fixed-geometry D0 protected execution, CPU allocator backend."""
import numpy as np
import pytest

from gmmr import LayoutDescriptor, MatrixDescriptor, Region, ResourceBudget, Runtime
from gmmr.adapters.contract import NumericalPolicy, OperatorDescriptor, ResourceProfile
from gmmr.adapters.update import UpdateExecutionOptions
from gmmr.errors import DeviceOutOfMemory, ResourceBudgetExceeded, TransactionConflict
from gmmr.execution.page_output_plan import ReadRegion
from gmmr.planning.update_compiler import UpdateSpec
from gmmr.planning.completion import ProtectedWindow


DATA = np.arange(15, dtype=np.float32).reshape(5, 3)
DESC = MatrixDescriptor("float32", (5, 3), (2, 2), LayoutDescriptor("logical-c", (0, 1), 0))
COORDS = tuple(np.ndindex(DESC.page_grid))


def runtime(**overrides):
    limits = dict(device_bytes=1024, host_payload_bytes=16384, pinned_bytes=0,
                  storage_bytes=4096, cached_metadata_entries=1024)
    limits.update(overrides)
    return Runtime.open(device="cpu", budget=ResourceBudget(**limits))


def stage(tx, coords=COORDS, delta=1):
    for q in coords:
        region = DESC.page_valid_region(q)
        sl = tuple(slice(a, b) for a, b in zip(region.starts, region.stops))
        tx.write(region, DATA[sl] + delta)


def test_transaction_reserves_tail_bytes_and_commit_releases_metadata():
    with runtime(storage_bytes=2 * DATA.nbytes) as rt:
        h = rt.create_matrix(DESC, DATA)
        with h.snapshot() as old, h.begin_transaction() as tx:
            tx.reserve_update_pages(COORDS)
            assert rt.disk_store.reserved_payload_bytes == DATA.nbytes
            assert rt._planning_metadata_entries == tx._completion.entries
            stage(tx)
            assert rt.disk_store.reserved_payload_bytes == 0
            assert tx.commit().committed
            assert rt._planning_metadata_entries == 0
            np.testing.assert_array_equal(h.read(snapshot=old), DATA)
            np.testing.assert_array_equal(h.read(), DATA + 1)


def test_two_transactions_cannot_overpromise_storage():
    with runtime(storage_bytes=2 * DATA.nbytes) as rt:
        h = rt.create_matrix(DESC, DATA)
        with h.begin_transaction() as a, h.begin_transaction() as b:
            a.reserve_update_pages(COORDS)
            entries = rt._planning_metadata_entries
            with pytest.raises(ResourceBudgetExceeded):
                b.reserve_update_pages(COORDS)
            assert rt._planning_metadata_entries == entries
            assert rt.disk_store.reserved_payload_bytes == DATA.nbytes
            a.rollback()
            b.reserve_update_pages(COORDS)
        assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0


def test_metadata_reservation_blocks_other_transaction_and_legacy_planner():
    with runtime(cached_metadata_entries=68) as rt:
        h = rt.create_matrix(DESC, DATA)
        with h.begin_transaction() as a, h.begin_transaction() as b:
            a.reserve_update_pages(COORDS)
            before = rt._planning_metadata_entries
            assert not rt._try_reserve_planning_entries(40)
            with pytest.raises(ResourceBudgetExceeded):
                b.reserve_update_pages(COORDS)
            assert rt._planning_metadata_entries == before
            stage(a)
            assert a.commit().committed
        assert rt._planning_metadata_entries == 0


def test_incomplete_duplicate_out_of_scope_and_relayout_rejected():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        with h.begin_transaction() as tx:
            with pytest.raises(ValueError):
                tx.reserve_update_pages([COORDS[0]] * 2)
            tx.reserve_update_pages(COORDS[:2])
            with pytest.raises(ValueError):
                tx.commit()
            stage(tx, COORDS[:1])
            with pytest.raises(ValueError):
                stage(tx, COORDS[:1])
            with pytest.raises(ValueError):
                stage(tx, COORDS[2:3])
            with pytest.raises(ValueError):
                tx.resize((6, 3))
            with pytest.raises(ValueError):
                tx.relayout(MatrixDescriptor("float32", (5, 3), (1, 1),
                                             LayoutDescriptor("logical-c", (0, 1), 1)))
        np.testing.assert_array_equal(h.read(), DATA)
        assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0


def test_stale_commit_cleans_both_reservations():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        with h.begin_transaction() as a, h.begin_transaction() as b:
            a.reserve_update_pages(COORDS[:1])
            b.reserve_update_pages(COORDS[:1])
            stage(a, COORDS[:1])
            stage(b, COORDS[:1], delta=2)
            a.commit()
            with pytest.raises(TransactionConflict):
                b.commit()
        assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
        np.testing.assert_array_equal(h.read()[:2, :2], DATA[:2, :2] + 1)


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        # Two reads of the same version must share one input view.
        return (ReadRegion(0, output), ReadRegion(0, output))

    def workspace_bytes(self, output):
        return 8


class Operation:
    policy = Policy()

    def __init__(self, rt, calls, fail_at=None):
        self.rt, self.calls, self.fail_at = rt, calls, fail_at

    def describe_update(self, base, sources):
        return UpdateSpec(base, tuple(base.page_valid_region(q) for q in COORDS))

    def kernel(self, inputs, output, workspace, tile, stream, transition):
        self.calls.append(tile.coordinate)
        assert len(inputs.pages) == 1
        assert workspace.shape == (8,)
        # The reserved extent cannot be allocated by a competing caller.
        assert self.rt.device_pool.stats().allocated_bytes > 0
        with pytest.raises(DeviceOutOfMemory):
            self.rt.device_pool.allocate(self.rt.device_pool.capacity_bytes)
        if isinstance(output, np.ndarray):
            output[...] = inputs.pages[0] + 3
        else:
            import torch
            torch.add(inputs.pages[0], 3, out=output)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("injected protected tile failure")


def operator(rt, calls, fail_at=None):
    return OperatorDescriptor("protected", "update", 1,
                              lambda: Operation(rt, calls, fail_at), Policy(),
                              NumericalPolicy(), ResourceProfile(lambda shape: 8, 4096))


def test_protected_update_uses_one_real_window_and_preserves_snapshot():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        calls = []
        before = rt.device_pool.stats().total_allocations
        with h.snapshot() as old:
            result = rt.execute_update(h, operator(rt, calls),
                                       options=UpdateExecutionOptions(protected_window=True))
            assert result.commit.committed
            np.testing.assert_array_equal(h.read(snapshot=old), DATA)
        assert len(calls) == len(COORDS)
        assert rt.device_pool.stats().total_allocations - before == 1
        assert rt.device_pool.stats().allocated_bytes == 0
        assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
        np.testing.assert_array_equal(h.read(), DATA + 3)


def test_protected_update_failure_rolls_back_and_releases_window():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        calls = []
        with pytest.raises(RuntimeError, match="injected protected tile failure"):
            rt.execute_update(h, operator(rt, calls, 2),
                              options=UpdateExecutionOptions(protected_window=True))
        assert len(calls) == 2
        np.testing.assert_array_equal(h.read(), DATA)
        assert rt.disk_store.used_bytes == DATA.nbytes
        assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
        assert rt.device_pool.stats().allocated_bytes == 0
        assert rt.pending_update_cleanup_count == 0
        rt.execute_update(h, operator(rt, []), options=UpdateExecutionOptions(protected_window=True))
        np.testing.assert_array_equal(h.read(), DATA + 3)


def test_fragmentation_rejects_before_kernel_and_refunds_reservation():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        blocks = [rt.device_pool.allocate(32) for _ in range(32)]
        try:
            for block in blocks[::2]:
                block.close()
            calls = []
            with pytest.raises(DeviceOutOfMemory):
                rt.execute_update(h, operator(rt, calls),
                                  options=UpdateExecutionOptions(protected_window=True))
            assert calls == []
            assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
            np.testing.assert_array_equal(h.read(), DATA)
        finally:
            for b in blocks:
                b.close()


def test_window_reap_failure_keeps_extent_owned(monkeypatch):
    with runtime() as rt:
        owner = ProtectedWindow(rt, 512)
        owner.unknown_transfer = True
        original = rt.device_pool._synchronize_device_after_event_error
        def fail():
            raise RuntimeError("unknown transfer")
        monkeypatch.setattr(rt.device_pool, "_synchronize_device_after_event_error", fail)
        with pytest.raises(RuntimeError, match="unknown transfer"):
            owner.close()
        assert rt.device_pool.stats().allocated_bytes == 512
        monkeypatch.setattr(rt.device_pool, "_synchronize_device_after_event_error", original)
        owner.close()
        assert rt.device_pool.stats().allocated_bytes == 0


def test_window_aligns_typed_views_after_unaligned_allocation():
    with runtime() as rt:
        h = rt.create_matrix(DESC, DATA)
        with rt.device_pool.allocate(1):
            rt.execute_update(h, operator(rt, []), options=UpdateExecutionOptions(protected_window=True))
        assert rt.device_pool.stats().allocated_bytes == 0
        np.testing.assert_array_equal(h.read(), DATA + 3)


def test_protected_window_real_cuda_stream_and_rollback():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA-enabled PyTorch and a real GPU")
    budget = ResourceBudget(device_bytes=1 << 20, host_payload_bytes=1 << 20,
                            pinned_bytes=0, storage_bytes=1 << 20,
                            cached_metadata_entries=1024)
    with Runtime.open(device="cuda:0", budget=budget) as rt:
        rt.retain_backed_outputs = True
        h = rt.create_matrix(DESC, DATA)
        stream = torch.cuda.Stream(device=0)
        options = UpdateExecutionOptions(protected_window=True)
        calls = []
        with h.snapshot() as old:
            with pytest.raises(RuntimeError, match="injected protected tile failure"):
                rt.execute_update(h, operator(rt, calls, 2), options=options, stream=stream)
            assert len(calls) == 2
            assert rt.device_pool.stats().allocated_bytes == 0
            assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
            np.testing.assert_array_equal(h.read(), DATA)
            result = rt.execute_update(h, operator(rt, []), options=options, stream=stream)
            assert result.commit.committed and not result.commit.cleanup_errors
            assert rt.device_pool.stats().allocated_bytes == 0
            assert rt._planning_metadata_entries == rt.disk_store.reserved_payload_bytes == 0
            np.testing.assert_array_equal(h.read(snapshot=old), DATA)
            np.testing.assert_array_equal(h.read(), DATA + 3)
