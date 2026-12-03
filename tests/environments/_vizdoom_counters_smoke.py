"""IMP-05, IMP-07 (RES-015 PF-18): the evaluator's player-only counters and the fire grade, on the real engine. Evaluator line only, never a model input (ADR-002).

Found 2026-11-02 on a local probe: a uniform policy with firing removed scored MORE kills on MAP32 than one that could fire (144 to 186 against 102 to 147), and about half as many on MAP01 (9 to 11 against 20 to 24). HITCOUNT and DAMAGECOUNT read
exactly 0 in all six no-fire runs. So KILLCOUNT does not measure the agent, and these two do. The contract that matters: with firing removed they stay 0 while kills may not.

Run: PYTHONPATH=. python tests/environments/_vizdoom_counters_smoke.py
"""
import os
import sys
import tempfile
import unittest
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import yaml

from developmental_ai.environments.vizdoom_env import EVAL_MONSTERS, ViZDoomEnvAdapter
from tools.learning_ladder import MONSTERS


def adapter(**over):
    a = ViZDoomEnvAdapter.__new__(ViZDoomEnvAdapter)
    a.controller = [{}, {"MOVE_FORWARD": 1}, {"ATTACK": 1}, {"MOVE_FORWARD": 1, "ATTACK": 1}]
    a._ev_grade = {f"g_{k}_{w}": 0.0 for k in ("dec", "fire") for w in ("none", "enemy", "aim")}
    a._rt_ev_snapshot = {}
    a._diag_reward, a._diag_prev = {}, None
    a.__dict__.update(over)
    return a


class Pure(unittest.TestCase):
    def test_the_grade_counts_by_what_is_in_view(self):
        a = adapter()
        a._grade_decision(1)
        a._rt_ev_snapshot = {"enemy_in_view": True, "enemy_at_aim": False}
        a._grade_decision(2)
        a._rt_ev_snapshot = {"enemy_in_view": True, "enemy_at_aim": True}
        a._grade_decision(3)
        a._grade_decision(0)
        g = a._ev_grade
        self.assertEqual((g["g_dec_none"], g["g_fire_none"], g["g_dec_enemy"], g["g_fire_enemy"], g["g_dec_aim"], g["g_fire_aim"]), (1, 0, 1, 1, 2, 1))

    def test_pay_can_be_the_players_own_damage_and_ignores_kills(self):
        a = adapter(_diag_reward={"damage": .05, "items": .2})
        self.assertEqual(a._diagnostic_reward({"evaluator": {"kills_total": 0, "items_total": 0, "exits": 0, "hits_total": 0, "damage_total": 0}}), 0.0)
        self.assertAlmostEqual(a._diagnostic_reward({"evaluator": {"kills_total": 9, "items_total": 1, "exits": 0, "hits_total": 1, "damage_total": 20}}), 1.2)

    def test_the_old_pay_still_reads_as_it_did(self):
        a = adapter(_diag_reward={"kills": 1.0, "items": .2, "exits": 10.0})
        a._diagnostic_reward({"evaluator": {"kills_total": 0, "items_total": 0, "exits": 0}})
        self.assertAlmostEqual(a._diagnostic_reward({"evaluator": {"kills_total": 2, "items_total": 5, "exits": 1, "damage_total": 99}}), 13.0)

    def test_aim_is_the_true_centre_column_in_rgb24(self):
        """Found by `pol_20261102_dryrun` on `main`: the width was read as the RGB24 buffer's last axis (3), so "aim" meant the left edge
        and `g_dec_aim` was 0 to 2 of about 4,600 decisions a stream (ASS-013 section 18)."""
        from types import SimpleNamespace as NS
        box = lambda x: NS(object_name="ZombieMan", x=x, width=20)
        for lb in (np.zeros((120, 160), np.uint8), None):
            st = lambda *ls: NS(labels=list(ls), labels_buffer=lb, screen_buffer=np.zeros((120, 160, 3), np.uint8), depth_buffer=None)
            self.assertTrue(ViZDoomEnvAdapter._ev_snapshot(st(box(70)))["enemy_at_aim"])
            self.assertFalse(ViZDoomEnvAdapter._ev_snapshot(st(box(0)))["enemy_at_aim"])
            self.assertTrue(ViZDoomEnvAdapter._ev_snapshot(st(box(0)))["enemy_in_view"])
        st = NS(labels=[box(70)], labels_buffer=None, screen_buffer=np.zeros((3, 120, 160), np.uint8), depth_buffer=None)
        self.assertTrue(ViZDoomEnvAdapter._ev_snapshot(st)["enemy_at_aim"])

    def test_the_two_monster_lists_are_one_list(self):
        self.assertEqual(set(EVAL_MONSTERS), set(MONSTERS))


class Engine(unittest.TestCase):
    """Real ViZDoom, real-time clock, as the trainer plays it. Skips where the engine or the wad is absent."""

    def setUp(self):
        self.cwd = os.getcwd()
        self.td = tempfile.TemporaryDirectory()
        self.rom = os.path.join(ROOT, "roms/doom/freedoom2.wad")
        if not os.path.exists(self.rom):
            self.skipTest("no wad here")
        try:
            import vizdoom  # noqa: F401
        except ImportError:
            self.skipTest("no vizdoom here")
        os.chdir(self.td.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.td.cleanup()

    def play(self, slots, steps=120, maps=("MAP32",), **over):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/games/doom.yaml")))["game"]
        cfg = dict(cfg, rom=self.rom, realtime=False, maps=list(maps), checkpoint={"enabled": False}, stuck={"enabled": False}, audio={"enabled": False}, **over)
        env = ViZDoomEnvAdapter(cfg, image_size=64, seed=3)
        rng = np.random.default_rng(1)
        try:
            env.reset()
            ev = {}
            for _ in range(steps):
                _, _, term, trunc, info = env.step(int(rng.choice(slots)))
                ev = info.get("evaluator", ev)
                if term or trunc:
                    env.reset()
            return ev, env
        finally:
            env.close()

    def test_no_shot_no_damage(self):
        no_fire = [i for i in range(16) if i not in (5, 6)]
        ev, _ = self.play(no_fire, steps=400)
        self.assertEqual(ev["hits_total"], 0.0)
        self.assertEqual(ev["damage_total"], 0.0)

    def test_the_labels_say_when_an_enemy_is_in_view(self):
        ev, env = self.play(list(range(16)), steps=200, evaluator_labels=True)
        self.assertIn("enemy_in_view", env._rt_ev_snapshot)
        self.assertIn("enemy_at_aim", env._rt_ev_snapshot)
        self.assertIn("hits_total", ev)

    def test_the_line_is_unchanged_without_the_switch(self):
        ev, _ = self.play([0, 1], steps=20)
        self.assertFalse(any(k.startswith("g_") for k in ev))
        self.assertNotIn("visible", ev)


if __name__ == "__main__":
    unittest.main(verbosity=1)
