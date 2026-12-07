"""The experiment registry: counters, gauges, timings and reset."""

import unittest

from memt_sglang.runtime import metrics


class MetricsTest(unittest.TestCase):
    def setUp(self):
        metrics.snapshot(reset=True)

    def test_counter_gauge_and_timings(self):
        metrics.inc("create.count")
        metrics.inc("create.count", 2)
        metrics.gauge("writer.queue_depth", 3)
        with metrics.timer("evict.total_ms"):
            pass
        metrics.observe("evict.total_ms", 10.0)

        report = metrics.snapshot()
        self.assertEqual(report["counters"]["create.count"], 3.0)
        self.assertEqual(report["gauges"]["writer.queue_depth"], 3.0)
        timing = report["timings"]["evict.total_ms"]
        self.assertEqual(timing["count"], 2)
        self.assertEqual(timing["max_ms"], 10.0)
        self.assertGreaterEqual(timing["p99_ms"], timing["p50_ms"])

    def test_reset_clears_every_metric(self):
        metrics.inc("x")
        metrics.snapshot(reset=True)
        report = metrics.snapshot()
        self.assertEqual(report["counters"], {})
        self.assertEqual(report["timings"], {})

    def test_merge_sums_counters_and_keeps_worst_tail(self):
        left = {"counters": {"evict.idle": 2}, "timings": {"kv.write_ms": {"count": 2, "sum_ms": 4, "min_ms": 1, "max_ms": 3, "p50_ms": 2, "p95_ms": 3, "p99_ms": 3}}}
        right = {"counters": {"evict.idle": 3}, "timings": {"kv.write_ms": {"count": 1, "sum_ms": 9, "min_ms": 9, "max_ms": 9, "p50_ms": 9, "p95_ms": 9, "p99_ms": 9}}}
        merged = metrics.merge([left, right])
        self.assertEqual(merged["counters"]["evict.idle"], 5.0)
        self.assertEqual(merged["timings"]["kv.write_ms"]["count"], 3)
        self.assertEqual(merged["timings"]["kv.write_ms"]["p99_ms"], 9.0)
        self.assertAlmostEqual(merged["timings"]["kv.write_ms"]["mean_ms"], 13 / 3)


if __name__ == "__main__":
    unittest.main()
