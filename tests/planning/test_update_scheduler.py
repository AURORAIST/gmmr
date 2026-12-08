import numpy as np
import pytest

from gmmr import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime, Region
from gmmr.execution.page_output_plan import ReadRegion
from gmmr.planning.update_admission import UpdateAdmission
from gmmr.planning.update_compiler import UpdateSpec, compile_snapshot_update
from gmmr.planning.update_executor import stage_update


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class DuplicateLocator(Policy):
    def consumers_of(self, version, bound_plan):
        q = version.page_key.coordinate
        return (q, q, (-1,), (999,), (0,))


@pytest.mark.parametrize("policy", [Policy(), DuplicateLocator()])
@pytest.mark.parametrize("schedule,window,expected_first", [
    ("fifo", 2, (0,)), ("vabp", 2, (0,)),
    ("ve-vabp", 2, (5,)), ("ve-vabp", 1, (0,)),
])
def test_resident_discovery_and_exactly_once(policy, schedule, window, expected_first):
    d = MatrixDescriptor("float32", (12,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(12, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            with h.lease_device_page((5,), snapshot=old):
                pass
            bound = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            summary = stage_update(tx, UpdateAdmission(bound, policy), kernel,
                                   schedule=schedule, ready_window=window)
            assert summary.tile_count == 6
            assert order[0] == expected_first
            assert sorted(order) == [(i,) for i in range(6)]
            tx.commit()
            np.testing.assert_array_equal(h.read(), original + 1)
            np.testing.assert_array_equal(h.read(snapshot=old), original)
