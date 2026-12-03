"""WP-30 contracts (GOV-021, ASS-027 rungs 1 to 3): the battery can tell signal from nothing, and labels never reach a model (ADR-002).

Each measure has a falsifier: a planted signal must pass and the shuffled control must not, because a probe can pass on nothing and the last eleven reports of "healthy" telemetry in this
project were measures of something else.

Run: PYTHONPATH=. python tests/world_model/_learning_ladder_smoke.py
"""
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from tools import learning_ladder as LL, rssm_size_experiment as X, reward_channel_audit as RA

CPU = torch.device("cpu")


def fake_data(n=420, size=64, seed=0):
    rng = np.random.default_rng(seed)
    ep = np.repeat(np.arange(n // 60 + 1), 60)[:n]
    d = {"obs": rng.integers(0, 255, (n, 3, size, size), dtype=np.uint8), "act": rng.integers(0, 16, n), "ep": ep, "domain": (ep % 3), "elapsed": np.full(n, .2, np.float32)}
    for k in ("kills", "items", "health", "armor", "ammo", "deaths", "pos_x", "pos_y", "depth", "enemy", "item"):
        d["lab_" + k] = rng.random(n).astype(np.float32)
    d["lab_kills"] = np.cumsum(rng.random(n) < .05).astype(np.float32)
    d["lab_items"] = np.cumsum(rng.random(n) < .05).astype(np.float32)
    d["lab_health"] = (100 - 90 * rng.random(n)).astype(np.float32)
    d["lab_ammo"] = (rng.random(n) * 20).astype(np.float32)
    d["lab_enemy"] = (rng.random(n) < .4).astype(np.float32)
    d["lab_item"] = (rng.random(n) < .4).astype(np.float32)
    d["lab_pos_x"] = (rng.integers(0, 4, n) * 400).astype(np.float32)
    d["lab_pos_y"] = (rng.integers(0, 2, n) * 400).astype(np.float32)
    return d


class NpzLike(dict):
    @property
    def files(self):
        return list(self.keys())


class Pure(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(LL.auroc([1, 2, 3, 4], [0, 0, 1, 1]), 1.0)
        self.assertEqual(LL.auroc([1, 2, 3, 4], [1, 1, 0, 0]), 0.0)
        self.assertEqual(LL.auroc([1, 1, 1, 1], [0, 1, 0, 1]), 0.5)
        self.assertTrue(np.isnan(LL.auroc([1, 2], [1, 1])))

    def test_probe_finds_a_planted_signal_and_not_a_shuffled_one(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 600)
        x = np.concatenate([y[:, None] + .1 * rng.normal(size=(600, 1)), rng.normal(size=(600, 8))], 1)
        ep = np.arange(600) // 10
        r = LL.probe_target(x, y, ep, CPU)
        self.assertGreater(r["balanced_accuracy"], .9)
        self.assertLess(r["shuffled_balanced_accuracy"], .7)

    def test_probe_refuses_too_few_examples(self):
        y = np.zeros(100, int)
        y[:3] = 1
        self.assertIn("error", LL.probe_target(np.random.rand(100, 3), y, np.arange(100) // 5, CPU))

    def test_events_rise_and_fall_only_inside_an_episode(self):
        ep = np.array([0, 0, 0, 1, 1, 1])
        lab = {"kills": np.array([0, 0, 1, 1, 1, 2.]), "items": np.array([0, 0, 0, 5, 5, 5.]), "health": np.array([100, 100, 90, 100, 100, 100.])}
        e = LL.event_mask(lab, np.arange(6), ep)
        self.assertTrue(e["kill"][2] and e["kill"][5] and not e["kill"][3])
        self.assertFalse(e["pickup"].any(), "a counter restart across an episode is no event")
        self.assertTrue(e["damage"][2])

    def test_label_row(self):
        r = LL.label_row({"kills_total": 2, "health": 40, "visible": ["DoomImp", "Clip", "DoomPlayer"], "depth_center": 9})
        self.assertEqual((r["enemy"], r["item"], r["kills"], r["depth"]), (1.0, 1.0, 2.0, 9.0))
        r = LL.label_row({"visible": ["DoomPlayer", "BulletPuff"]})
        self.assertEqual((r["enemy"], r["item"]), (0.0, 0.0))

    def test_summary_divides_by_the_same_seeds_base_and_promotes_nothing(self):
        def bat(z, cap):
            return {"M02_rate": {"z_info": z, "capacity_share": cap}}
        s = LL.summarise([{"arm": "base", "seed": 1, "battery": bat(20.0, .5)}, {"arm": "x", "seed": 1, "battery": bat(10.0, .25)}, {"arm": "x", "seed": 2, "diverged_at": 5}])
        self.assertEqual(s["arms"]["x"]["ratio_to_base"]["z_info"], [.5])
        self.assertEqual(s["arms"]["x"]["diverged"], [2])
        self.assertIs(s["automatic_promotion"], False)


class OnARealModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.m, _, cls.T = X.build("tiny", 64, CPU, seed=0)
        cls.d = NpzLike(fake_data())
        st = X.windows(cls.d["ep"], cls.T, set(np.unique(cls.d["ep"]).tolist()))
        cls.g = LL.gather(cls.m, cls.d, st[:12], cls.T, CPU, X, batch=4)

    def test_gather_shapes_and_kl_nonnegative(self):
        self.assertEqual(self.g["h"].shape[0], self.g["kl"].shape[0])
        self.assertGreaterEqual(float(self.g["kl"].min()), -1e-3)
        self.assertIsNone(self.g["id_error"])
        self.assertTrue((self.g["id"]["rank"] < LL.VALID_ACTIONS).all())

    def test_an_untrained_model_cannot_identify_its_action(self):
        r = LL.m05_action(self.g)
        self.assertLess(r["top1"], .5)
        self.assertAlmostEqual(r["chance_top1"], 1 / 16)

    def test_rate_and_events(self):
        r = LL.m02_rate(self.g, self.m)
        self.assertAlmostEqual(r["capacity_nats"], 16 * np.log(16), places=4)
        e = LL.m03_events(self.g, self.d)
        self.assertEqual(set(e), {"kill", "pickup", "damage"})

    def test_sampling_measure_reads_the_switch(self):
        r = LL.m11_sampling(self.m, self.g, self.d, CPU)
        self.assertLess(r["default"]["spread_mean"], 1e-6)  # rounding only (ASS-013 section 17)
        self.assertGreater(r["stochastic"]["spread_mean"], 1e-3)

    def test_the_acting_measure_reads_every_input_form_and_labels_the_next_frame(self):
        """IMP-04. An untrained prior is near uniform, so the sample should rarely be its argmax, and the probe must see all five forms and the oracle."""
        r = LL.m01_acting(self.m, self.d, CPU, windows=8)
        self.assertEqual(set(r["balanced_accuracy"]), {"posterior_now", "sample", "mode", "probs", "h", "oracle"})
        self.assertIn("enemy_visible", r["balanced_accuracy"]["h"])
        self.assertAlmostEqual(r["capacity_nats"], 16 * np.log(16), places=4)
        self.assertLess(r["sample_is_prior_argmax"], .9)
        self.assertGreater(r["prior_entropy_nats"], 1.0)

    def test_a_failing_measure_records_its_error_and_the_rest_still_report(self):
        bad = NpzLike(fake_data())
        del bad["lab_enemy"]
        out = LL.battery(self.m, bad, CPU, windows=8, quick=True)
        self.assertIn("error", out["M01_probes"])
        self.assertIn("z_info", out["M02_rate"])


@unittest.skipUnless(torch.cuda.is_available(), "needs the GPU; runs on `main`")
class OnTheGpu(unittest.TestCase):
    """Every local pre-flight was on the CPU, and the battery records a failing measure instead of raising it, so a device fault would reach the pilot as a missing number
    (ASS-013 section 17). The real path: a few training steps, the kept checkpoint, the battery, and the same checkpoint read back."""

    def test_the_pilot_path_reports_every_measure(self):
        with tempfile.TemporaryDirectory() as td:
            data = os.path.join(td, "data.npz")
            np.savez(data, **fake_data())
            for arm in ("base", "rate_t4"):
                r = LL.train_arm(arm, 1, 2, data, Path(td), "cuda")
                self.assertNotIn("diverged_at", r)
                self.assertEqual({k: v["error"] for k, v in r["battery"].items() if isinstance(v, dict) and "error" in v}, {}, arm)
                self.assertGreater(r["peak_vram_mb"], 0.0)
            device = torch.device("cuda")
            back = LL.battery(LL.load_checkpoint(os.path.join(td, "rate_t4_s1.pt"), device), np.load(data), device)
            self.assertEqual({k: v["error"] for k, v in back.items() if isinstance(v, dict) and "error" in v}, {})
            self.assertIn("h", LL.m01_acting(LL.load_checkpoint(os.path.join(td, "base_s1.pt"), device), np.load(data), device, windows=4)["balanced_accuracy"])


class LabelsNeverReachAModel(unittest.TestCase):
    def test_training_is_identical_with_and_without_label_columns(self):
        with_labels = fake_data()
        without = {k: v for k, v in with_labels.items() if not k.startswith("lab_")}
        results = []
        for d in (with_labels, without):
            m, B, T = X.build("tiny", 64, CPU, seed=4)
            st = X.windows(d["ep"], T, set(np.unique(d["ep"]).tolist()))[:2]
            o, a, r, c = X.make_batch(d["obs"], d["act"], st, T, CPU)
            torch.manual_seed(1)
            m.train_step(o, a, r, c)
            results.append(m.state_dict())
        for k in results[0]:
            self.assertTrue(torch.equal(results[0][k], results[1][k]), k)


class Pipeline(unittest.TestCase):
    def test_collect_writes_aligned_labels_with_a_fake_engine(self):
        class Env:
            def __init__(self, cfg, seed):
                self.t = 0
                self.seed = seed

            def _info(self):
                return {"executed_action": self.t % 16, "executed_purity": 1.0, "evaluator": {"kills_total": self.t, "health": 100, "visible": ["DoomImp"], "pos_x": self.t, "pos_y": 0, "depth_center": 5.0}}

            def reset(self):
                return np.zeros(3 * 128 * 128, np.float32), {}

            def step(self, a):
                self.t += 1
                return np.full(3 * 128 * 128, (self.t % 200) / 255.0, np.float32), 0.0, False, False, self._info()

            def close(self):
                pass
        real_sleep = LL.time.sleep
        LL.time.sleep = lambda _: None
        try:
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "data.npz")
                LL.collect(p, frames=60, env_factory=lambda c, s: Env(c, s))
                d = np.load(p)
                self.assertEqual(len(d["obs"]), 60)
                self.assertEqual(len(d["lab_kills"]), 60)
                # the label belongs to the frame stored with it: frame value t is the frame after t steps, whose label is kills t
                self.assertAlmostEqual(float(d["obs"][0][0, 0, 0]), float(d["lab_kills"][0]), delta=1.0)
                self.assertTrue(json.load(open(os.path.join(td, "data.json")))["note"].startswith("lab_"))
        finally:
            LL.time.sleep = real_sleep

    def test_reward_audit(self):
        import gzip
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "learning.jsonl.gz")
            with gzip.open(p, "wt") as f:
                for i in range(6):
                    f.write(json.dumps({"segment_steps": 100, "reward": {"stream-0": {"icm_base": 10.0, "novelty": float(i)}, "stream-1": {"icm_base": 10.0, "novelty": float(i)}}}) + "\n")
                f.write("not json\n")
            a = RA.audit(RA.segments(p))
            self.assertEqual(a["segments"], 6)
            self.assertAlmostEqual(a["channels"]["icm_base"]["per_step"], .1)
            self.assertGreater(a["channels"]["novelty"]["last_third"], a["channels"]["novelty"]["first_third"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
