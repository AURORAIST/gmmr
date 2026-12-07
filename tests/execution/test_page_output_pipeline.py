"""Bounded two-slot scheduling and transaction semantics on CPU test backend."""
import unittest
import numpy as np

from gmmr import LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from gmmr.errors import StreamingPlanError
from gmmr.execution.page_output_plan import BoundSource, PageOutputPlan, ReadRegion
from gmmr.execution.page_output_pipeline import execute_page_output_pipeline


class Policy:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


class PipelineTests(unittest.TestCase):
    def test_selected_pages_staged_without_publication(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.arange(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            with handle.snapshot() as old, handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())
                def kernel(inputs, out, scratch, tile, stream):
                    self.assertFalse(inputs.pages[0].flags.writeable)
                    with self.assertRaisesRegex(RuntimeError, "active device pipeline"):
                        tx.commit()
                    np.add(inputs.pages[0], 10, out=out)
                report = execute_page_output_pipeline(tx, plan, kernel, coordinates=((0,), (2,)))
                self.assertEqual(report.depth, 2)
                self.assertEqual(report.tile_count, 2)
                np.testing.assert_array_equal(handle.read(), initial)
                tx.commit()
                expected = initial.copy()
                expected[:2] += 10
                expected[4:6] += 10
                np.testing.assert_array_equal(handle.read(), expected)
                np.testing.assert_array_equal(handle.read(snapshot=old), initial)

    def test_second_tile_failure_aborts_first_and_previous_staging(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=4096)) as rt:
            desc = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
            initial = np.zeros(8, dtype=np.float32)
            handle = rt.create_matrix(desc, initial)
            with handle.begin_transaction() as tx:
                plan = PageOutputPlan(rt, (BoundSource(handle, tx.base_snapshot),), desc, Policy())
                def kernel(inputs, out, scratch, tile, stream):
                    out.fill(7)
                    if tile.coordinate == (2,):
                        raise ValueError("injected kernel failure")
                execute_page_output_pipeline(tx, plan, kernel, coordinates=((0,),))
                with self.assertRaisesRegex(ValueError, "injected"):
                    execute_page_output_pipeline(tx, plan, kernel, coordinates=((1,), (2,)))
                with self.assertRaisesRegex(RuntimeError, "must roll back"):
                    tx.commit()
            np.testing.assert_array_equal(handle.read(), initial)
