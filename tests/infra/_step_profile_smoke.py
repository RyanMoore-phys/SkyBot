"""WP-31 contracts (GOV-021, RES-012 CMP-01, CMP-03): the step profile and host sampler are off by default, never fatal, and report what they say.

One snapshot read 20 % of the GPU and a load of 1.9 of 12, and the phase timer gave curiosity 26 % and store_ppo 19 % of the step with no breakdown. This replaces one reading with a run.

Run: PYTHONPATH=. python tests/infra/_step_profile_smoke.py
"""
import logging
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from developmental_ai.infra.step_profile import HostSampler, SegmentProfiler, parse_gpu


class Parse(unittest.TestCase):
    def test_reads_a_line_and_refuses_junk(self):
        self.assertEqual(parse_gpu("20, 3396, 8151\n"), (20.0, 3396.0, 8151.0))
        for bad in ("", "n/a, n/a, n/a", "error"):
            self.assertIsNone(parse_gpu(bad))


class Off(unittest.TestCase):
    def test_off_calls_the_segment_directly_and_starts_no_thread(self):
        p = SegmentProfiler(None)
        self.assertFalse(p.enabled)
        self.assertIsNone(p.sampler)
        self.assertEqual(p.run(lambda: 7), 7)
        self.assertEqual(p.seen, 0)
        p.close()


class On(unittest.TestCase):
    def test_profiles_only_the_named_segments_and_returns_the_result(self):
        p = SegmentProfiler({"enabled": True, "segments": [2], "sample_s": 0.01, "top": 5}, reader=lambda: "50, 1000, 8000")

        def work():
            return sum(i for i in range(2000))
        with self.assertLogs("developmental_ai.infra.step_profile", level=logging.INFO) as logs:
            self.assertEqual(p.run(work), 1999000)
            self.assertEqual(p.last_report, "")
            time.sleep(0.05)
            self.assertEqual(p.run(work), 1999000)
        p.close()
        self.assertIn("work", p.last_report)
        text = "\n".join(logs.output)
        self.assertIn("infra/step_profile segment 2", text)
        self.assertIn("gpu_util_mean=50.0", text)

    def test_a_segment_that_raises_propagates(self):
        p = SegmentProfiler({"enabled": True, "segments": [1], "sample_s": 1.0}, reader=lambda: "")

        def boom():
            raise ValueError("x")
        with self.assertRaises(ValueError):
            p.run(boom)
        p.close()


class Sampler(unittest.TestCase):
    def test_a_failing_reader_is_never_fatal_and_yields_no_samples(self):
        def bad():
            raise OSError("no nvidia-smi")
        s = HostSampler(0.01, reader=bad).start()
        time.sleep(0.05)
        s.stop()
        self.assertEqual(s.drain()["gpu_samples"], 0.0)

    def test_drain_empties(self):
        s = HostSampler(0.01, reader=lambda: "10, 100, 200").start()
        time.sleep(0.05)
        s.stop()
        time.sleep(0.02)
        d = s.drain()
        self.assertGreater(d["gpu_samples"], 0.0)
        self.assertEqual(d["gpu_util_max"], 10.0)
        self.assertEqual(s.drain()["gpu_samples"], 0.0)


class Wired(unittest.TestCase):
    def test_the_loop_runs_the_segment_through_it(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "developmental_ai/core/developmental_loop.py"), encoding="utf-8").read()
        self.assertIn("self._collect_segment = lambda: self._segment_profiler.run(_segment)", src)
        self.assertIn("episode_metrics = self._collect_segment()", src)


if __name__ == "__main__":
    unittest.main(verbosity=1)
