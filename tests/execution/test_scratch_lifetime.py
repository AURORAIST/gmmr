"""R2e.2: lifetime planning and same-arena views."""
import unittest
import numpy as np

from gmmr import ResourceBudget, Runtime
from gmmr.errors import ResourceBudgetExceeded
from gmmr.execution.compute_scope import (
    DeviceComputeScope, ScratchLifetime, ScratchLifetimePlan, ScratchSpec,
)


class ScratchLifetimeTests(unittest.TestCase):
    def test_disjoint_reuse_and_overlapping_values(self):
        specs = tuple(ScratchSpec(name, "float32", (4,)) for name in ("read", "q", "k"))
        life = (ScratchLifetime("read", 1, 3), ScratchLifetime("q", 1, 1),
                ScratchLifetime("k", 2, 2))
        plan = ScratchLifetimePlan.build(specs, life, alignment=1)
        places = {p.name: p.offset for p in plan.placements}
        self.assertEqual(places["q"], places["k"])
        self.assertNotEqual(places["q"], places["read"])
        self.assertEqual(plan.arena_bytes, 32)
        self.assertEqual(plan.unshared_bytes, 48)
        self.assertEqual(plan.peak_live_bytes, 32)
        # Arena has 32 bytes, but admission charges up to 3 extra bytes for
        # its placement plus the declared 16-byte page working set.
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=50)) as rt:
            with self.assertRaises(ResourceBudgetExceeded):
                with DeviceComputeScope(rt, specs, lifetimes=life, page_working_bytes=16):
                    self.fail("Arena alignment upper bound must be charged")
            self.assertIsNone(rt._compute_scope)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)
        with Runtime.open(device="cpu", budget=ResourceBudget(device_bytes=51)) as rt:
            with DeviceComputeScope(rt, specs, lifetimes=life, page_working_bytes=16) as scope:
                self.assertEqual(scope.admission.scratch_bytes, 32)
                self.assertEqual(scope.admission.scratch_aligned_upper_bytes, 35)
                self.assertEqual(scope.admission.managed_working_upper_bytes, 51)
                self.assertEqual(rt.device_pool.stats().allocated_bytes, 32)
                scope.advance(1)
                scope.view("read").fill(3)
                scope.view("q").fill(8)
                qptr = scope.view("q").ctypes.data
                scope.advance(2)
                with self.assertRaisesRegex(RuntimeError, "not live"):
                    scope.view("q")
                self.assertEqual(scope.view("k").ctypes.data, qptr)
                scope.view("k").fill(9)
                np.testing.assert_array_equal(scope.view("read"), [3]*4)
                with self.assertRaises(ValueError):
                    scope.advance(1)
            self.assertEqual(rt.device_pool.stats().allocated_bytes, 0)

    def test_equal_phase_conflicts_and_alignment(self):
        specs = (ScratchSpec("a", "uint8", (3,)), ScratchSpec("b", "float32", (2,)))
        life = (ScratchLifetime("a", 0, 1), ScratchLifetime("b", 1, 2))
        plan = ScratchLifetimePlan.build(specs, life, alignment=8)
        self.assertEqual(plan.arena_bytes, 16)
        self.assertEqual(plan.peak_live_bytes, 11)
        self.assertTrue(all(p.offset % 8 == 0 for p in plan.placements))
        with self.assertRaises(ValueError):
            ScratchLifetimePlan.build(specs, life[:1], alignment=8)
