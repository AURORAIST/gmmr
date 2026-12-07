"""R4 CPU integration: MemT Head Pages through GMMR live VABP.

The kernel is replaced with a deterministic NumPy operation. This verifies
coordinate binding, live residency selection, two-slot staging and candidate
rollback without pretending to validate CUDA/Triton numerical kernels.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

try:
    import gmmr
except ModuleNotFoundError as error:
    if error.name != "gmmr":
        raise
    gmmr = None

from memt_sglang.runtime.matrix.compatibility import CompatibilityDescriptor
from memt_sglang.runtime.matrix.contract import MemoryContract
from memt_sglang.runtime.matrix.descriptor import MatrixDescriptor
from memt_sglang.runtime.matrix.gmmr_backend import GMMRMemoryStatePool
from memt_sglang.runtime.matrix.plans import AccessPlan, UpdatePlan


@unittest.skipIf(gmmr is None, "GMMR optional dependency not installed")
class GMMRVABPTests(unittest.TestCase):
    def setUp(self):
        self.runtime = gmmr.Runtime.open(
            device="cpu", budget=gmmr.ResourceBudget(device_bytes=512)
        )
        self.addCleanup(self.runtime.close)
        descriptors = tuple(
            MatrixDescriptor(f"layer.0.head.{index}", (2, 2), (2, 2))
            for index in range(3)
        )
        self.contract = MemoryContract(
            descriptors, CompatibilityDescriptor("MemT-test", "fp32", "head-page")
        )
        self.backend = GMMRMemoryStatePool(
            self.runtime, self.contract,
            {0: tuple(item.matrix_id for item in descriptors)},
            page_bytes=16,
        )
        self.addCleanup(self.drop_all)
        self.regions = tuple(item.region for item in descriptors)
        self.backend.create("source")
        self.backend.create("candidate")
        self.backend.write(
            "source", 0,
            torch.arange(12, dtype=torch.float32).view(1, 3, 2, 2),
        )
        self.backend.set_version("source", 1)
        self.backend.set_version("candidate", 0)

    def drop_all(self):
        for object_id in self.backend.object_ids:
            self.backend.drop(object_id)
        self.backend.collect()

    def _warm_last_head(self, snapshot):
        handle = self.backend._slot("source").handle
        with handle.lease_device_page((2,), snapshot=snapshot, owner="r4-test-warm"):
            pass

    @staticmethod
    def _launch(operands, source, output):
        np.add(source, 1, out=output)

    def _run(self, *, fail_at=None):
        order = []
        with self.backend.step(
            AccessPlan(self.regions, self.regions), request_id="r4-vabp-cpu"
        ) as step:
            step.add_reader("source")
            step.add_writer("source", "candidate", UpdatePlan(self.regions))
            writer = step.bindings(("source",), ("candidate",)).writers[0]
            self._warm_last_head(step._readers["source"].snapshot)

            def prepare(index, scratch_scope=None):
                order.append(index)
                return index

            def read(index, state, scratch_scope=None):
                return None

            def launch(operands, source, output):
                if operands == fail_at:
                    raise RuntimeError(f"injected Head failure: {operands}")
                np.add(source, 1, out=output)

            with patch(
                "memt_sglang.models.common.gmmr_head_scan.launch_prepared_head",
                side_effect=launch,
            ):
                report = writer.write_native_heads(
                    self.backend.groups[0], prepare, read,
                    live_schedule=True, ready_window=3,
                )
                self.assertEqual(report.completed_tiles, 3)
                self.assertEqual(report.pipeline_depth, 2)
                step.commit()
            self.backend.set_version("candidate", 2)
        return order, report

    def _read_all(self, object_id):
        with self.backend._snapshot(object_id) as snapshot:
            return torch.stack([
                self.backend._read(object_id, snapshot, region)
                for region in self.regions
            ]).unsqueeze(0)

    def test_live_vabp_selects_warm_head_but_preserves_head_indices(self):
        order, report = self._run()
        self.assertEqual(order, [2, 0, 1])
        self.assertEqual(report.candidate_count, 6)
        expected = torch.arange(12, dtype=torch.float32).view(1, 3, 2, 2) + 1
        torch.testing.assert_close(self._read_all("candidate"), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            self._read_all("source"),
            torch.arange(12, dtype=torch.float32).view(1, 3, 2, 2),
            rtol=0, atol=0,
        )

    def test_mid_pipeline_failure_does_not_publish_candidate(self):
        with self.assertRaisesRegex(RuntimeError, "injected Head failure"):
            self._run(fail_at=0)
        # Candidate transaction is poisoned and rolled back. The source and
        # previously published candidate roots remain byte-for-byte unchanged.
        torch.testing.assert_close(
            self._read_all("source"),
            torch.arange(12, dtype=torch.float32).view(1, 3, 2, 2),
            rtol=0, atol=0,
        )
        torch.testing.assert_close(
            self._read_all("candidate"),
            torch.zeros((1, 3, 2, 2)),
            rtol=0, atol=0,
        )
        self.assertEqual(self.runtime.stats().active_snapshot_count, 0)


if __name__ == "__main__":
    unittest.main()
