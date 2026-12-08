import numpy as np
import pytest

from gmmr import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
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


def test_partial_update_stages_only_changed_pages():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(8, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, sparse=((3,),)), h, old)
            admission = UpdateAdmission(p, Policy())
            called = []

            def kernel(inputs, output, workspace, tile, stream, transition):
                called.append(tile.coordinate)
                output[:] = inputs.pages[0]
                output[1] = 99

            assert stage_update(tx, admission, kernel).tile_count == 1
            assert called == [(1,)]
            np.testing.assert_array_equal(h.read(), original)
            tx.commit()
            expected = original.copy()
            expected[3] = 99
            np.testing.assert_array_equal(h.read(), expected)
            np.testing.assert_array_equal(h.read(snapshot=old), original)


def test_failure_after_first_page_forces_rollback():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    original = np.arange(8, dtype=np.float32)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, original)
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(d, sparse=((1,), (3,))), h, old)

            def kernel(inputs, output, workspace, tile, stream, transition):
                if tile.coordinate == (1,):
                    raise ValueError("injected")
                output[:] = inputs.pages[0]
                output[1] = 99

            with pytest.raises(ValueError, match="injected"):
                stage_update(tx, UpdateAdmission(p, Policy()), kernel)
            with pytest.raises(RuntimeError, match="must roll back"):
                tx.commit()
        np.testing.assert_array_equal(h.read(), original)


def test_geometry_change_rejected_before_staging():
    d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
    target = MatrixDescriptor("float32", (10,), (2,), d.layout)
    with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
        h = rt.create_matrix(d, np.arange(8, dtype=np.float32))
        with h.snapshot() as old, h.begin_transaction() as tx:
            p = compile_snapshot_update(UpdateSpec(target, fill_new=True), h, old)
            with pytest.raises(NotImplementedError, match="geometry"):
                stage_update(tx, UpdateAdmission(p, Policy()), lambda *args: None)
            assert not tx._staged_pages.keys()
