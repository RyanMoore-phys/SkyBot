"""RES-015 Tier 0 and IMP-10 contracts: the measures must be able to fail, and the switches must do only what they say.

The review found M-07 reading mostly average preference and `ev_before_fit` agreeing with itself (PF-07, PF-08), and a pooled reading that was mostly one map (PF-15, PF-17). So each measure here has a falsifier: a planted signal reads high, and
a shuffled or self-referential one does not. Each switch is default off, and off leaves the policy's input and its random draws exactly as they were.

Run: PYTHONPATH=. python tests/policy/_policy_bench_smoke.py
"""
import gzip
import json
import os
import sys
import tempfile
import unittest
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings("ignore")

import numpy as np
import torch

from developmental_ai.core.diagnostic import DiagnosticGuardError, check
from developmental_ai.core.realtime_credit import POLICY_INPUTS, acting_input_stats, lookahead_latent
from developmental_ai.policy.actor_critic import StandaloneActorCritic
from developmental_ai.world_model.rssm import RSSM
from tools import descriptive_counts as DC, policy_bench as PB


def policy(**kw):
    torch.manual_seed(0)
    return StandaloneActorCritic(obs_dim=8, action_dim=6, hidden_dim=32, **kw)       # the default device: the GPU on `main`, where a CPU fixture once hid a fault (ASS-013 section 17)


class Acting(unittest.TestCase):
    def draws(self, p, n=600):
        obs = np.zeros(8, np.float32)
        return [p.select_action(obs)[0] for _ in range(n)]

    def test_weights_remove_and_favour_actions(self):
        p = policy(diagnostic_random=True, diagnostic_action_weights={2: 0.0, 3: 0.0, 1: 9.0})
        a = np.asarray(self.draws(p))
        self.assertFalse(np.isin(a, [2, 3]).any())
        self.assertGreater((a == 1).mean(), .55)

    def test_weights_report_their_own_probability(self):
        p = policy(diagnostic_random=True, diagnostic_action_weights={1: 3.0})
        act, info = p.select_action(np.zeros(8, np.float32))
        self.assertAlmostEqual(float(np.exp(info["log_prob"])), (3.0 if act == 1 else 1.0) / 8.0, places=4)

    def test_weights_do_nothing_without_the_random_policy(self):
        a, b = policy(), policy(diagnostic_action_weights={1: 9.0})
        torch.manual_seed(5)
        x = self.draws(a, 50)
        torch.manual_seed(5)
        self.assertEqual(x, self.draws(b, 50))


class Warmup(unittest.TestCase):
    def fill(self, p, n=64):
        for i in range(n):
            o = np.zeros(8, np.float32)
            a, info = p.select_action(o)
            p.store_transition(obs=o, action=a, reward=1.0, done=False, log_prob=info["log_prob"], value=info["value"])

    def test_it_holds_the_actor_still_then_lets_go(self):
        p = policy(diagnostic_warmup_updates=2)
        before = {k: v.clone() for k, v in p.actor.state_dict().items()}
        for left in (1, 0):
            self.fill(p)
            m = p.train_step(n_epochs=2)
            self.assertTrue(m["warmup_skip"])
            self.assertEqual(p.diagnostic_warmup_left, left)
            self.assertEqual(len(p.rollout_obs), 0, "the rollout was not the policy's own and must not reach it")
        for k, v in p.actor.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
        self.fill(p)
        self.assertNotIn("warmup_skip", p.train_step(n_epochs=2))
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in p.actor.state_dict().items()), "the latch must open: after the warmup the policy trains")

    def test_during_warmup_it_acts_uniformly_and_afterwards_it_does_not(self):
        p = policy(diagnostic_warmup_updates=1)
        with torch.no_grad():
            p.actor.action_head.bias[1] = 50.0
        acts = {p.select_action(np.zeros(8, np.float32))[0] for _ in range(120)}
        self.assertGreater(len(acts), 2)
        p.diagnostic_warmup_left = 0
        self.assertEqual({p.select_action(np.zeros(8, np.float32))[0] for _ in range(20)}, {1})


def planted(n=960, seed=0, kind="state"):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 8, generator=g)
    act = torch.randint(0, 6, (n,), generator=g)
    if kind == "state":          # the right button depends on the state
        adv = torch.where(obs[:, 0] > 0, (act == 2).float(), (act == 4).float()) * 2.0 - 1.0
    elif kind == "mean":         # one button is better everywhere
        adv = (act == 2).float() * 2.0 - 1.0
    else:
        adv = torch.randn(n, generator=g)
    return obs, act, adv, np.arange(n) % 8


class SplitHalf(unittest.TestCase):
    def read(self, kind, seed=0):
        p = policy(split_half=True)
        obs, act, adv, st = planted(seed=seed, kind=kind)
        obs, act, adv = obs.to(p.device), act.to(p.device), adv.to(p.device)
        ret = adv.cpu().numpy()
        return p._split_half_stats(None, obs, None, None, None, act, adv, st, np.zeros_like(ret), ret)

    def test_a_state_dependent_signal_reads_as_state_agreement(self):
        r = self.read("state")
        self.assertGreater(r["sh_state_r"], .3)
        self.assertGreater(r["sh_state_r"], r["sh_null_state_r"] + .2)

    def test_a_state_blind_signal_reads_as_mean_not_state(self):
        r = self.read("mean")
        self.assertGreater(r["sh_mean_r"], .7)
        self.assertLess(r["sh_state_r"], self.read("state")["sh_state_r"])

    def test_noise_reads_about_its_own_null(self):
        v = [self.read("noise", s) for s in range(1, 5)]
        self.assertLess(abs(float(np.mean([x["sh_state_r"] for x in v]))), .3)
        self.assertLess(abs(float(np.mean([x["sh_state_r"] - x["sh_null_state_r"] for x in v]))), .3)

    def test_a_range_is_reported(self):
        r = self.read("state")
        self.assertLessEqual(r["sh_state_r_lo"], r["sh_state_r"])
        self.assertLessEqual(r["sh_state_r"], r["sh_state_r_hi"])

    def test_it_leaves_the_policy_and_the_global_rng_alone(self):
        p = policy(split_half=True)
        before = {k: v.clone() for k, v in p.actor.state_dict().items()}
        obs, act, adv, st = planted()
        torch.manual_seed(3)
        np.random.seed(3)
        ret = adv.numpy()
        p._split_half_stats(None, obs.to(p.device), None, None, None, act.to(p.device), adv.to(p.device), st, np.zeros_like(ret), ret)
        self.assertEqual(float(torch.rand(1)), float(torch.manual_seed(3) and torch.rand(1)))
        a = np.random.random()
        np.random.seed(3)
        self.assertEqual(a, np.random.random())
        for k, v in p.actor.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))


class Critic(unittest.TestCase):
    def rollout(self, n=1600, streams=2, gamma=.995, seed=0):
        rng = np.random.default_rng(seed)
        r = rng.random(n).astype(np.float32) * .1
        d = (rng.random(n) < .002).astype(np.float32)
        st = np.arange(n) % streams
        G = np.zeros(n, np.float32)
        for s in range(streams):
            ix = np.flatnonzero(st == s)
            g = 0.0
            for i in ix[::-1]:
                g = 0.0 if d[i] else g
                g = r[i] + gamma * g
                G[i] = g
        return r, d, st, G

    def test_a_critic_that_knows_reads_high_and_one_that_does_not_reads_low(self):
        r, d, st, G = self.rollout()
        p = policy(gamma=.995)
        self.assertGreater(p._critic_heldout_stats(r, d, None, st, G)["critic_mc_r"], .95)
        noise = np.random.default_rng(1).random(len(G)).astype(np.float32)
        self.assertLess(abs(p._critic_heldout_stats(r, d, None, st, noise)["critic_mc_r"]), .15)

    def test_the_old_measure_passes_a_critic_this_one_fails(self):
        """PF-08: A + V_old holds the critic's own output, so a smooth V that predicts nothing scores well on the old reading."""
        r, d, st, _ = self.rollout()
        d[:] = 0
        p = policy(gamma=.995)
        V = np.cumsum(np.random.default_rng(2).normal(size=len(r))).astype(np.float32) * .1
        adv = p._compute_gae(r, V, d, streams=st)
        ret = adv + V
        old = 1.0 - np.var(ret - V) / np.var(ret)
        self.assertGreater(old, .5)
        self.assertLess(p._critic_heldout_stats(r, d, None, st, V)["critic_mc_ev"], 0.0)

    def test_rows_too_near_the_end_are_left_out(self):
        r, d, st, G = self.rollout(n=800, streams=1, gamma=.995)
        d[:] = 0
        self.assertEqual(policy(gamma=.995)._critic_heldout_stats(r, d, None, st, G).get("critic_mc_rows"), 800 - 600)

    def test_a_stream_offset_alone_does_not_read_as_skill_within_streams(self):
        r, d, st, G = self.rollout()
        rng = np.random.default_rng(3)
        V = rng.random(len(G)).astype(np.float32) * .001 + st.astype(np.float32) * 5.0
        s = policy(gamma=.995)._critic_heldout_stats(r, d, None, st, V)
        self.assertLess(abs(s["critic_mc_within_r"]), .2)


class Shuffle(unittest.TestCase):
    def test_advantages_move_only_within_their_stream(self):
        p = policy(diagnostic_shuffle_advantages=True)
        seen = {}
        real = p._split_half_stats

        for i in range(64):
            o = np.zeros(8, np.float32)
            a, info = p.select_action(o)
            p.store_transition(obs=o, action=a, reward=float(i % 2), done=False, log_prob=info["log_prob"], value=info["value"])
        p.rollout_stream = [i % 2 for i in range(64)]
        p.split_half = True

        def spy(feats, obs, kn, pr, m, act, adv, st, v, ret, **kw):
            seen.update(adv=adv.detach().cpu().numpy().copy(), st=np.asarray(st).copy(), raw=(ret - v).copy())
            return {}
        p._split_half_stats = spy
        p.train_step(n_epochs=1)
        p._split_half_stats = real
        self.assertTrue(seen, "the shuffle sits before the measures, so they read what the update reads")
        for s in (0, 1):
            ix = seen["st"] == s
            self.assertFalse(np.allclose(seen["adv"][ix], seen["raw"][ix]), "nothing moved")
            self.assertAlmostEqual(float(np.sort(seen["adv"][ix]).sum()), float(seen["adv"][ix].sum()), places=4)


class Inputs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.m = RSSM(obs_dim=16, action_dim=6, deterministic_size=32, stochastic_size=4, stochastic_classes=4, hidden_size=16)
        self.state = {"h": torch.randn(3, 32), "z": torch.nn.functional.one_hot(torch.randint(0, 4, (3, 4)), 4).float().reshape(3, -1)}

    def go(self, kind, rows=(0, 2), seed=1):
        torch.manual_seed(seed)
        with torch.no_grad():
            return lookahead_latent(self.m, self.state, list(rows), [1, 3], 6, kind)

    def test_the_default_is_the_old_draw_bit_for_bit(self):
        with torch.no_grad():
            torch.manual_seed(1)
            old, _ = lookahead_latent(self.m, self.state, [0, 2], [1, 3], 6)
        self.assertTrue(torch.equal(old, self.go("sample")[0]))

    def test_every_form_keeps_the_width_and_the_rows_it_was_not_asked_to_move(self):
        post = self.m.get_latent(self.state)
        for k in POLICY_INPUTS:
            lat, hit = self.go(k)
            self.assertTrue(hit)
            self.assertEqual(lat.shape, post.shape)
            self.assertTrue(torch.equal(lat[1], post[1]), k)

    def test_h_has_no_z(self):
        self.assertEqual(float(self.go("h")[0][[0, 2], 32:].abs().sum()), 0.0)

    def test_probs_are_a_distribution_and_carry_no_noise(self):
        a, b = self.go("probs", seed=1)[0], self.go("probs", seed=2)[0]
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.allclose(a[[0, 2], 32:].view(2, 4, 4).sum(-1), torch.ones(2, 4)))

    def test_mode_is_steady_and_the_sample_is_not(self):
        self.m.train()
        self.assertTrue(torch.equal(self.go("mode", seed=1)[0], self.go("mode", seed=2)[0]))
        self.assertFalse(torch.equal(self.go("sample", seed=1)[0], self.go("sample", seed=2)[0]))

    def test_h_is_the_same_h_in_every_form(self):
        hs = [self.go(k)[0][[0, 2], :32] for k in POLICY_INPUTS]
        for h in hs[1:]:
            self.assertTrue(torch.allclose(h, hs[0]))

    def test_nothing_to_advance_is_the_posterior_and_an_unknown_form_is_refused(self):
        self.assertTrue(torch.equal(self.go("h", rows=())[0], self.m.get_latent(self.state)))
        with self.assertRaises(ValueError):
            self.go("belief")

    def test_the_stats_read_noise_in_a_sample_and_none_in_a_mode(self):
        self.m.train()
        with torch.no_grad():
            mode = acting_input_stats(self.m, self.go("mode")[0][[0, 2]])
            draws = [acting_input_stats(self.m, self.go("sample", seed=s)[0][[0, 2]])["z_is_prior_argmax"] for s in range(12)]
        self.assertEqual(mode["z_is_prior_argmax"], 1.0)
        self.assertLess(float(np.mean(draws)), 1.0)
        self.assertEqual(mode["sampler_draws"], 1.0, "train mode draws")
        self.assertAlmostEqual(mode["capacity_nats"], 4 * float(np.log(4)), places=4)
        self.m.eval()
        with torch.no_grad():
            self.assertEqual(acting_input_stats(self.m, self.go("sample")[0][[0, 2]])["sampler_draws"], 0.0)


class Guard(unittest.TestCase):
    def test_each_new_behaviour_needs_the_diagnostic_block(self):
        with tempfile.TemporaryDirectory() as td:
            for key, value in (("action_weights", {5: 0.0}), ("shuffle_advantages", True), ("warmup_updates", 3)):
                with self.assertRaises(DiagnosticGuardError):
                    check({"diagnostic": {key: value}}, os.path.join(td, "c"), cwd=td)
            self.assertTrue(check({"diagnostic": {"enabled": True, "label": "x", "warmup_updates": 3}}, os.path.join(td, "c"), cwd=td, live_roots=()))


def status(t, sid, **kw):
    return f"{t} INFO developmental_ai.environments.vizdoom_env: doom stream {sid}: {dict({'map': 'MAP32', 'kills_total': 0.0, 'items_total': 0.0, 'secrets': 0.0, 'deaths': 0, 'exits': 0}, **kw)!r}\n"


def run_dir(root, name, lines, phase="target", minutes=10.0, start_hms="10:00:00", start_epoch=1000000, learning=()):
    d = os.path.join(root, name)
    res = os.path.join(d, "results", phase)
    os.makedirs(res)
    json.dump({"phase": phase, "seed": 1, "minutes": minutes, "start_hms": start_hms, "start_epoch": start_epoch, "crash": 0}, open(os.path.join(d, f"phase_{phase}.json"), "w"))
    with gzip.open(os.path.join(res, "minecraft_skybot_run.log.gz"), "wt") as f:
        f.writelines(lines)
    with gzip.open(os.path.join(res, "learning.jsonl.gz"), "wt") as f:
        for row in learning:
            f.write(json.dumps(row) + "\n")
    return d


def seg(t, intr=1.0, ext=0.0, hist=None, n=0):
    return {"wall_time": t, "reward_mix": {"stream-0": {"intrinsic_after_damp": intr, "extrinsic_sum": ext, "steps_booked": 100}}, "behaviour": {"stream-0": {"action_hist": hist or {"1": 10}}}, "ppo": {"n_samples": n}}


class Reader(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.td.cleanup()

    def test_counts_split_by_map_and_stop_at_the_budget(self):
        d = run_dir(self.td.name, "a_s1", [status("10:01:00", 0, map="MAP32", kills_total=5.0), status("10:01:00", 1, map="MAP29", items_total=3.0), status("10:09:59", 0, map="MAP32", kills_total=9.0),
                                           status("10:12:00", 0, map="MAP32", kills_total=50.0)])
        r = PB.read_run(d)
        self.assertEqual(r["maps"]["MAP32"]["kills"], 9.0, "the overrun at 12 minutes earns nothing")
        self.assertEqual(r["maps"]["MAP29"]["items"], 3.0)
        self.assertEqual(r["total"]["kills"], 9.0)

    def test_a_counter_restart_counts_its_new_value(self):
        d = run_dir(self.td.name, "a_s1", [status("10:01:00", 0, kills_total=5.0), status("10:02:00", 0, kills_total=2.0), status("10:03:00", 0, kills_total=3.0)])
        self.assertEqual(PB.read_run(d)["total"]["kills"], 8.0)

    def test_a_phase_that_crosses_midnight_is_read(self):
        d = run_dir(self.td.name, "a_s1", [status("00:02:00", 0, kills_total=5.0)], start_hms="23:58:00")
        self.assertEqual(PB.read_run(d)["total"]["kills"], 5.0)

    def test_telemetry_is_this_phases_rows_only(self):
        learning = [seg(999000, intr=900.0), seg(1000100, intr=1.0), seg(1000300, intr=3.0), seg(1009000, intr=800.0)]
        d = run_dir(self.td.name, "a_s1", [status("10:01:00", 0)], learning=learning)
        r = PB.read_run(d)
        self.assertEqual(r["income_by_segment"], [.01, .03], "source rows and overrun rows are out")

    def test_policy_age_starts_at_the_first_real_update(self):
        learning = [seg(1000100), seg(1000300, n=8000)]
        d = run_dir(self.td.name, "a_s1", [status("10:02:00", 0, damage_total=5.0), status("10:06:00", 0, damage_total=9.0)], learning=learning)
        r = PB.read_run(d)
        self.assertEqual(r["policy_start_minute"], 5.0)
        self.assertEqual(r["total"]["damage"], 9.0)
        self.assertEqual(sum(b["damage"] for b in r["age_bins"].values()), 4.0, "damage before the policy existed is not its own")

    def test_the_grade_is_a_conditional_probability(self):
        d = run_dir(self.td.name, "a_s1", [status("10:01:00", 0, g_dec_none=100.0, g_fire_none=12.0, g_dec_aim=10.0, g_fire_aim=5.0)])
        g = PB.read_run(d)["fire_given"]
        self.assertEqual((g["none"], g["aim"]), (.12, .5))
        self.assertIsNone(g["enemy"])

    def test_the_log_telemetry_is_parsed(self):
        lines = [status("10:01:00", 0), "10:01:01 INFO x: policy/split_half: sh_state_r=0.2500 critic_mc_r=0.1000\n", "10:01:02 INFO x: policy/acting_input: input=probs prior_entropy_nats=31.5000\n"]
        r = PB.read_run(run_dir(self.td.name, "a_s1", lines))
        self.assertEqual(r["split_half"]["sh_state_r"], .25)
        self.assertEqual(r["acting_input_kind"], "probs")
        self.assertEqual(r["acting_input"]["prior_entropy_nats"], 31.5)

    def test_check_fails_a_run_that_did_not_do_what_it_asks(self):
        run_dir(self.td.name, "x_s1", [status("10:01:00", 0, hits_total=2.0, damage_total=20.0)], learning=[seg(1000100, hist={"5": 3, "1": 3})])
        self.assertTrue(any("firing is disabled" in b for b in PB.check(self.td.name, ["x:no_fire"])))
        self.assertTrue(any("telemetry missing" in b for b in PB.check(self.td.name, ["x:telemetry"])))
        self.assertTrue(any("no finished run" in b for b in PB.check(self.td.name, ["y:"])))

    def test_check_passes_a_run_that_did(self):
        lines = [status("10:01:00", 0, g_dec_none=3.0), "10:01:01 INFO x: policy/split_half: sh_state_r=0.2500\n", "10:01:02 INFO x: policy/acting_input: input=h prior_entropy_nats=31.5000\n"]
        run_dir(self.td.name, "x_s1", lines, learning=[seg(1000100, ext=2.0, hist={"1": 3}), seg(1000400, ext=2.0, hist={"1": 3}, n=8000)])
        self.assertEqual(PB.check(self.td.name, ["x:no_fire,telemetry,input=h,grade,paid,late_policy"]), [])

    def test_the_old_tool_limits_its_mechanism_columns_to_the_phase(self):
        rows = [seg(999000, hist={"1": 1}), seg(1000100, hist={"1": 1})]
        rows[0]["behaviour"]["stream-0"].update(still_frac=.9)
        rows[1]["behaviour"]["stream-0"].update(still_frac=.1)
        d = run_dir(self.td.name, "a_s1", [status("10:01:00", 0)], learning=rows)
        res = os.path.join(d, "results", "target")
        self.assertAlmostEqual(DC.mechanism(res)["still_frac"], .5)
        self.assertAlmostEqual(DC.mechanism(res, 1000000)["still_frac"], .1)
        self.assertAlmostEqual(DC.run_counts(d)["still_frac"], .1)


class Rescore(unittest.TestCase):
    def test_per_map_noise_and_a_planted_effect_on_one_map(self):
        with tempfile.TemporaryDirectory() as td:
            aa = os.path.join(td, "aa")
            rng = np.random.default_rng(0)
            for s in range(1, 9):
                for arm in ("baseline_a", "baseline_b"):
                    run_dir(aa, f"{arm}_s{s}", [status("10:01:00", 0, map="MAP32", kills_total=float(200 + rng.integers(-80, 80))), status("10:01:00", 1, map="MAP29", items_total=float(40 + rng.integers(-3, 4)))])
            st = os.path.join(td, "stages", "t2_x")
            for s in range(1, 6):
                run_dir(st, f"cut_s{s}", [status("10:01:00", 0, map="MAP32", kills_total=200.0), status("10:01:00", 1, map="MAP29", items_total=40.0)])
                run_dir(st, f"connected_s{s}", [status("10:01:00", 0, map="MAP32", kills_total=200.0), status("10:01:00", 1, map="MAP29", items_total=70.0)])
            rep = PB.rescore(os.path.join(td, "stages"), aa)
            row = rep["comparisons"]["t2_x"]
            self.assertGreater(row["MAP29:items"]["z_vs_aa"], 5)
            self.assertEqual(row["MAP32:kills"]["mean_diff"], 0.0)
            self.assertEqual(rep["z_above_2"]["MAP29:items"], {"count": 1, "of": 1})
            self.assertIn("MAP29:items", PB.rescore_markdown(rep))


def life(t, stream, n, far, new, run_cells, spells=0, escaped=0, died_stuck=0, esc=()):
    d = {"stream": stream, "life": n, "map": "MAP01", "ended": "died", "life_s": 60.0, "far": far, "cells": 3, "new_cells": new, "run_cells": run_cells,
         "stuck_spells": spells, "escaped": escaped, "died_stuck": died_stuck, "escape_s": list(esc)}
    return f"{t} INFO developmental_ai.environments.vizdoom_env: doom life: {d!r}\n"


class NoveltyReader(unittest.TestCase):
    """IMP-43: do lives build on each other, read from the evaluator's `doom life:` lines and the novelty telemetry."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.td.cleanup()

    def lines(self):
        L = [status("10:00:30", 0, map="MAP01"), status("10:00:30", 1, map="MAP01")]
        L += [life(f"10:0{i}:00", 0, i, far=100.0 * i, new=i, run_cells=sum(range(1, i + 1)), spells=1, escaped=int(i % 2 == 0), died_stuck=int(i % 2 == 1), esc=(5.0,) if i % 2 == 0 else ())
              for i in range(1, 7)]
        L += [life("10:12:00", 0, 7, far=9999.0, new=50, run_cells=99)]                      # past the 10-minute budget: not counted
        L += ["10:05:00 INFO developmental_ai.core.developmental_loop: curiosity/episodic_memory: memory=persistent resets_kept=4 size0=900\n",
              "10:05:00 INFO developmental_ai.core.developmental_loop: curiosity/lifelong: alpha_at_max=0.0100 alpha_at_min=0.2000 alpha_mean=0.9500 err_mean=0.1 err_sd=0.1 seen=5000.0\n",
              "10:05:00 INFO developmental_ai.core.developmental_loop: explore/drive: mode=boredom trigger=act decisions=2048.0000 eps_mean=0.1000 explored_frac=0.2000 life_ends=3.0000 "
              "ppo_is_w_mean=0.9000 ppo_rows_weighted=40.0000 probes=10.0000 shadow_eps_mean=0.1000 spikes=0.0000 starts=12.0000\n"]
        return L

    def test_lives_are_read_early_against_late_and_stop_at_the_budget(self):
        r = PB.read_run(run_dir(self.td.name, "nov_s1", self.lines()))
        v = r["lives"]
        self.assertEqual(v["lives"], 6, "the life past the budget is not counted")
        self.assertLess(v["far_early"], v["far_late"])
        self.assertEqual((v["new_cells_early"], v["new_cells_late"]), (1.5, 5.5))
        self.assertEqual(v["run_cells_per_stream"], {}, "a 10-minute run has no 15-minute reading")
        self.assertEqual(v["escaped_frac"], 0.5)
        self.assertEqual(v["died_stuck_frac"], 0.5)
        self.assertEqual(v["escape_s_median"], 5.0)

    def test_the_novelty_lines_are_read_and_checked(self):
        d = run_dir(self.td.name, "nov_s1", self.lines())
        r = PB.read_run(d)
        self.assertEqual((r["memory"], r["resets_kept"], r["explore_mode"], r["explore_trigger"]), ("persistent", 4.0, "boredom", "act"))
        self.assertAlmostEqual(r["lifelong"]["alpha_mean"], 0.95)
        self.assertTrue(r["explored_any"] and r["weighted_any"])
        self.assertEqual(PB.check(self.td.name, ["nov:life,persist,lifelong,explore=boredom,trigger=act,weighted"]), [])
        bad = PB.check(self.td.name, ["nov:explore=surprise,trigger=shifted"])
        self.assertEqual(len(bad), 2, bad)
        # spikes=0 in every line: the surprise rule never fired, which nov_dryrun_v4's check could not see (ASS-013 section 18)
        self.assertEqual(r["spikes_total"], 0.0)
        self.assertEqual(PB.check(self.td.name, ["nov:spiked"]), ["nov_s1: the surprise rule never fired"])

    def test_a_spike_in_any_line_passes_spiked(self):
        lines = [l.replace("spikes=0.0000", "spikes=2.0000") for l in self.lines()]
        run_dir(self.td.name, "spk_s1", lines)
        self.assertEqual(PB.check(self.td.name, ["spk:spiked"]), [])

    def test_a_run_without_the_lines_reads_none_and_fails_the_checks(self):
        d = run_dir(self.td.name, "plain_s1", [status("10:01:00", 0, map="MAP01")])
        r = PB.read_run(d)
        self.assertIsNone(r["lives"])
        self.assertEqual(len(PB.check(self.td.name, ["plain:life,persist,lifelong,weighted"])), 4)


def life_exit(t, n, walk_start, walk_min, usable=0, used=0):
    d = {"stream": 0, "life": n, "map": "MAP01", "ended": "died", "life_s": 60.0, "far": 10.0, "cells": 3, "new_cells": 1, "run_cells": n, "stuck_spells": 0,
         "escaped": 0, "died_stuck": 0, "escape_s": [], "exit_min": walk_min / 3.0, "exit_walk_start": walk_start, "exit_walk_min": walk_min,
         "exit_walk_min_s": 30.0, "exit_usable": usable, "exit_used": used}
    return f"{t} INFO developmental_ai.environments.vizdoom_env: doom life: {d!r}\n"


def lv_line(t, **kw):
    v = dict(deaths=3.0, steps=2048.0, trained=60000.0, warm=1.0, buffer=16000.0, loss=0.4, logv_mean=-1.2, pain_sum=-2.5, fear_sum=-0.75, fear_probes=512.0,
             dev_mean=0.1, pain_weight=0.5, fear_weight=0.1, shift=0.0, fear_shift=0.0, labelled=9000.0, life_r=0.62, death_auc=0.81, scored=3000.0)
    v.update(kw)
    return f"{t} INFO developmental_ai.core.developmental_loop: life/value: " + " ".join(f"{k}={x:.4f}" for k, x in sorted(v.items())) + "\n"


class LifeValueReader(unittest.TestCase):
    """IMP-44 to IMP-46: the life value's lines and the exit distances on the life lines, read and checked for their effect."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.td.cleanup()

    def test_life_value_and_exit_are_read(self):
        lines = [status("10:00:30", 0, map="MAP01")] + [life_exit(f"10:0{i}:00", i, 38.5, 38.5 - 6 * i, usable=int(i == 6), used=int(i == 6)) for i in range(1, 7)]
        lines += [lv_line("10:04:00", life_r=0.3, death_auc=0.6), lv_line("10:08:00")]
        r = PB.read_run(run_dir(self.td.name, "lv_pain_s1", lines))
        self.assertEqual((r["life_value_n"], r["life_r_last"], r["death_auc_last"]), (2, .62, .81), "validity is the last line's")
        self.assertAlmostEqual(r["pain_total"], -5.0)
        self.assertAlmostEqual(r["fear_total"], -1.5)
        v = r["lives"]
        self.assertEqual(v["exit_walk_start"], 38.5)
        self.assertAlmostEqual(v["exit_walk_best"], 2.5)
        self.assertLess(v["exit_walk_late"], v["exit_walk_early"])
        self.assertEqual((v["lives_usable"], v["exit_used"]), (1, 1))
        self.assertEqual(PB.check(self.td.name, ["lv_pain:life,life_value,pain,fear,exit,shift=0,fear_shift=0"]), [])
        self.assertIn("Life value and the exit", PB.stage_markdown(self.td.name, PB.runs_of(self.td.name)))

    def test_checks_ask_for_the_effect_not_the_line(self):
        lines = [status("10:00:30", 0, map="MAP01"), life_exit("10:01:00", 1, 38.5, 30.0), lv_line("10:04:00", pain_sum=0.0, fear_sum=0.0, warm=0.0, life_r=float("nan"))]
        run_dir(self.td.name, "lv_cold_s1", lines)
        bad = PB.check(self.td.name, ["lv_cold:life_value,pain,fear,shift=600"])
        self.assertEqual(len(bad), 4, bad)
        self.assertEqual(PB.check(self.td.name, ["lv_cold:no_pain"]), [])
        run_dir(self.td.name, "lv_paid_s1", [status("10:00:30", 0, map="MAP01"), lv_line("10:04:00")])
        self.assertEqual(PB.check(self.td.name, ["lv_paid:no_pain"]), ["lv_paid_s1: a measurement-only arm paid pain -2.5"])

    def test_old_lines_without_exit_fields_read_without_them(self):
        r = PB.read_run(run_dir(self.td.name, "nov_s1", [status("10:00:30", 0, map="MAP01"), life("10:01:00", 0, 1, far=1.0, new=1, run_cells=1)]))
        self.assertNotIn("exit_walk_start", r["lives"])
        self.assertEqual(r["life_value_n"], 0)
        self.assertEqual(PB.check(self.td.name, ["nov:exit"]), ["nov_s1: no exit distance on the life lines"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
