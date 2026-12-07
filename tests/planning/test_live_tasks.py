"""R3.2c real CPU residency, dependency barriers and bounded lookahead."""
import unittest

import numpy as np

from gmmr import AffineOperation, LayoutDescriptor, MatrixDescriptor, ResourceBudget, Runtime
from gmmr.execution.page_output_plan import ReadRegion
from gmmr.planning import BatchExecutionError, BatchSpec, PageTaskOperation, TaskSpec, VABPExecutor, VABPPlanner


class Identity:
    def validate_output(self, descriptor):
        pass

    def read_regions(self, output):
        return (ReadRegion(0, output),)

    def workspace_bytes(self, output):
        return 0


def op(scale=1, bias=0, fail=False):
    def kernel(inputs, out, workspace, tile, stream):
        np.multiply(inputs.pages[0], scale, out=out)
        out += bias
        if fail and tile.coordinate == (1,):
            raise ValueError("injected")
    return PageTaskOperation(Identity(), kernel, ready_window=1)


class LiveTasksTests(unittest.TestCase):
    def setUp(self):
        self.rt = Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=128))
        self.addCleanup(self.rt.close)
        self.d = MatrixDescriptor("float32", (8,), (2,), LayoutDescriptor("c", (0,), 0))
        self.data = np.arange(8, dtype=np.float32)

    def matrix(self):
        return self.rt.create_matrix(self.d, self.data.copy())

    def test_warm_task_then_new_ready_task_uses_actual_residency(self):
        cold, warm, x, y, z = (self.matrix() for _ in range(5))
        with warm.lease_device_page((0,)):
            pass
        batch = BatchSpec((
            TaskSpec("a-cold", "page", (cold,), op(), destination=x),
            TaskSpec("b-warm", "page", (warm,), op(1, 1), destination=y),
            TaskSpec("c-next", "page", (warm,), op(2), destination=z, after=("b-warm",)),
        ))
        result = VABPExecutor(self.rt).execute(batch)
        self.assertEqual(result.plan.order, ("b-warm", "c-next", "a-cold"))
        self.assertEqual(result.plan.policy, "hierarchical-live-page-batch")
        choices = result.live_tasks.choices
        self.assertEqual([c.prefix_missing_bytes for c in choices], [0, 0, 8])
        self.assertEqual([c.ready_count for c in choices], [2, 2, 1])
        self.assertEqual(result.live_tasks.candidate_count, 5)
        self.assertEqual(result.results["c-next"].live.observed_upload_bytes, 0)
        np.testing.assert_array_equal(x.read(), self.data)
        np.testing.assert_array_equal(y.read(), self.data + 1)
        np.testing.assert_array_equal(z.read(), self.data * 2)

    def test_deferred_choice_binds_new_manifest_not_warm_old_version(self):
        h, frozen = self.matrix(), self.matrix()
        with h.snapshot() as old:
            with h.lease_device_page((0,), snapshot=old):
                pass
            batch = BatchSpec((
                TaskSpec("first", "page", (h,), op(1, 1), destination=h),
                TaskSpec("second", "page", (h,), op(2), destination=h, read_mode="after_dependencies"),
                TaskSpec("frozen", "page", (h,), op(), destination=frozen),
            ))
            result = VABPExecutor(self.rt).execute(batch)
            self.assertEqual(result.plan.order, ("first", "second", "frozen"))
            first, second, last = result.live_tasks.choices
            self.assertEqual(first.source_manifest_ids, (old.manifest_id,))
            self.assertEqual(second.source_manifest_ids, (result.results["first"].commit.manifest_id,))
            self.assertEqual(second.prefix_missing_bytes, 8)
            self.assertEqual(last.source_manifest_ids, (old.manifest_id,))
            for choice in result.live_tasks.choices:
                self.assertEqual(choice.source_manifest_ids, result.results[choice.task_id].source_manifest_ids)
            np.testing.assert_array_equal(h.read(), (self.data + 1) * 2)
            np.testing.assert_array_equal(frozen.read(), self.data)
            np.testing.assert_array_equal(h.read(snapshot=old), self.data)

    def test_bounded_window_and_explicit_baseline(self):
        a, b, x, y = (self.matrix() for _ in range(4))
        with b.lease_device_page((0,)):
            pass
        batch = BatchSpec((TaskSpec("a", "page", (a,), op(), destination=x),
                           TaskSpec("b", "page", (b,), op(), destination=y)))
        result = VABPExecutor(self.rt, live_task_window=1).execute(batch)
        self.assertEqual(result.plan.order, ("a", "b"))
        self.assertEqual([c.scored_count for c in result.live_tasks.choices], [1, 1])
        self.assertEqual(result.live_tasks.choices[0].ready_count, 2)
        baseline = VABPExecutor(self.rt, live_task_window=None).execute(batch)
        self.assertIsNone(baseline.live_tasks)
        self.assertEqual(baseline.plan.policy, "dependency-only-page-batch")
        custom = VABPExecutor(self.rt, planner=VABPPlanner()).execute(batch)
        self.assertIsNone(custom.live_tasks)
        self.assertEqual(custom.plan.order, ("a", "b"))

    def test_failure_preserves_predecessor_and_does_not_run_successor(self):
        h, y = self.matrix(), self.matrix()
        batch = BatchSpec((
            TaskSpec("a", "page", (h,), op(1, 1), destination=h),
            TaskSpec("b", "page", (h,), op(2, fail=True), destination=h, read_mode="after_dependencies"),
            TaskSpec("c", "page", (h,), op(), destination=y, after=("b",), read_mode="after_dependencies"),
        ))
        with self.assertRaises(BatchExecutionError) as cm:
            VABPExecutor(self.rt).execute(batch)
        self.assertEqual(cm.exception.committed_task_ids, ("a",))
        np.testing.assert_array_equal(h.read(), self.data + 1)
        np.testing.assert_array_equal(y.read(), self.data)

    def test_cycle_rejected_before_any_commit_and_mixed_fallback(self):
        a, b = self.matrix(), self.matrix()
        batch = BatchSpec((TaskSpec("a", "page", (a,), op(1, 1), destination=a, after=("b",)),
                           TaskSpec("b", "page", (b,), op(1, 1), destination=b, after=("a",))))
        with self.assertRaisesRegex(ValueError, "cycle"):
            VABPExecutor(self.rt).execute(batch)
        np.testing.assert_array_equal(a.read(), self.data)
        mixed = BatchSpec((TaskSpec("a", "map", (a,), AffineOperation(1, 1), destination=a),
                           TaskSpec("b", "page", (a,), op(2), destination=b, read_mode="after_dependencies")))
        result = VABPExecutor(self.rt).execute(mixed)
        self.assertIsNone(result.live_tasks)
        np.testing.assert_array_equal(b.read(), (self.data + 1) * 2)
