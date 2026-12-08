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


@pytest.mark.parametrize("schedule", ["fifo", "vabp", "ve-vabp"])
def test_pipeline_changed_pages(schedule):
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, (Region((2,), (6,)),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            report = stage_update(tx, UpdateAdmission(p, Policy()), kernel,
                                  pipeline_depth=2, schedule=schedule)
            assert report.depth == 2
            assert report.tile_count == 2
            assert sorted(order) == [(1,), (2,)]
            np.testing.assert_array_equal(h.read(), original)
            tx.commit()
            expected = original.copy()
            expected[2:6] += 1
            np.testing.assert_array_equal(h.read(), expected)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


def test_pipeline_failure_poison():
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                if tile.coordinate == (2,):
                    raise ValueError("injected")
                np.add(inputs.pages[0], 1, out=output)

            with pytest.raises(ValueError, match="injected"):
                stage_update(tx, UpdateAdmission(p, Policy()), kernel, pipeline_depth=2)
            with pytest.raises(RuntimeError, match="must roll back"):
                tx.commit()
        np.testing.assert_array_equal(h.read(), original)


def test_evolution_pipeline_discovers_warm_tail():
    d = MatrixDescriptor("float32", (16,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(16, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=256)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            with h.lease_device_page((7,), snapshot=old):
                pass
            p = compile_snapshot_update(UpdateSpec(d, (Region.full(d.shape),)), h, old)
            order = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                order.append(tile.coordinate)
                np.add(inputs.pages[0], 1, out=output)

            report = stage_update(tx, UpdateAdmission(p, Policy()), kernel,
                                  pipeline_depth=2, schedule="ve-vabp", ready_window=2)
            assert report.tile_count == 8
            assert order[0] == (7,)
            assert sorted(order) == [(i,) for i in range(8)]
            tx.commit()
            np.testing.assert_array_equal(h.read(), original + 1)
            np.testing.assert_array_equal(h.read(snapshot=old), original)
