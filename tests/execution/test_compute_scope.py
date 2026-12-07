"""Focused compute-scope ownership and admission on the CPU backend."""
import unittest

from gmmr import ResourceBudget, Runtime
from gmmr.errors import ResourceBudgetExceeded, RuntimeCloseError
from gmmr.execution.compute_scope import DeviceComputeScope, ScratchSpec


class ComputeScopeTests(unittest.TestCase):
    def test_scratch_uses_same_pool_and_blocks_runtime_close(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            spec = ScratchSpec("read", "float32", (4,))
            with DeviceComputeScope(rt, (spec,), page_working_bytes=32) as scope:
                self.assertEqual(scope.admission.scratch_bytes, 16)
                self.assertEqual(scope.admission.scratch_aligned_upper_bytes, 19)
                self.assertEqual(scope.admission.managed_working_upper_bytes, 51)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 16)
                scope.view("read").fill(7)
                with self.assertRaises(RuntimeCloseError):
                    rt.close()
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_alignment_upper_bound_at_admission_boundary(self):
        spec = ScratchSpec("read", "float32", (4,))
        # 16 payload + 3 possible alignment padding + 32 page working bytes.
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=50)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(rt, (spec,), page_working_bytes=32):
                    self.fail("Alignment upper bound must be charged")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=51)) as rt:
            with DeviceComputeScope(rt, (spec,), page_working_bytes=32) as scope:
                self.assertEqual(scope.admission.managed_working_upper_bytes, 51)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 16)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_joint_admission_before_allocation(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(rt, (ScratchSpec("read", "float32", (9,)),),
                                        page_working_bytes=32):
                    self.fail("Over-budget scope")
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_exception_frees_scope(self):
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=64)) as rt:
            with self.assertRaisesRegex(ValueError, "injected"):
                with DeviceComputeScope(rt, (ScratchSpec("read", "float32", (4,)),),
                                        page_working_bytes=32):
                    raise ValueError("injected")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
