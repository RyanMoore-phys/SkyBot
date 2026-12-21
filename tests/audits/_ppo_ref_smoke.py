"""Contracts for the single-file reference PPO (tools/reftest/ppo_ref.py; GOV-034; owner 2026-12-06: "add a single-file
PPO reference to the plan").

  A  GAE equals a hand-worked example (T = 3, gamma 0.9, lambda 0.8, a terminal at the last step and one mid-run).
     Falsifier: the same recursion ignoring `dones` gives different numbers.
  B  With learning rate 0 the weights are bit-identical after a full update and the largest minibatch KL is about 0:
     the ratio starts at exactly 1 (no hidden mismatch between acting and training).
  C  It learns: on the colour -> action bandit, the last 256 episodes of 8,192 decisions average above +0.8
     (seed 1; CPU). Falsifier: with learning rate 0 they stay near 0.
  D  Continuous actions (GOV-037 5.6 A1): on the continuous colour bandit (reward -(a - target)^2, targets +-0.5) the
     last 256 episodes of 8,192 decisions average at least 0.4 above the same run at learning rate 0 (the falsifier,
     about -0.79: the untrained Gaussian, clipped) and above -0.4; the summary says continuous. The mean is learned
     fast; the spread shrinks slowly (Adam moves log-std by about lr a step: -0.03 after 8 updates, -0.11 after 32,
     measured 2026-12-18), so the bar is on the learned mean, not on a low-noise return.
  E  Best-guess evaluation (A1b): on `cont_bandit_edge` (targets +-0.9), after 8,192 decisions acting on the Gaussian's
     MEAN (clipped) scores above -0.10 over 200 fresh episodes, and above its own stochastic last-256 mean (the
     exploration noise removed); with learning rate 0 it scores below -0.5 (a zero mean: -0.81). Falsifier: the lr-0
     run. Targets +-0.9 because on +-0.5 the learned mean OVERSHOOTS the clip (measured 2026-12-18: best guess -0.250,
     exactly the clipped +-1 action's score and a zero mean's), so +-0.5 cannot tell learned from unlearned.
  F  The time-out bootstrap is added AFTER reward scaling (SB3's order; CodeRabbit on PR #4, ASS-013 section 51): with
     rewards of size 100, the stored reward equals the scaled reward plus gamma * V exactly, and the scaler's statistics
     equal a twin's that never saw the bootstrap. Falsifier: the old order (scale(r + boot)) misses on both.
  G  Each stream is reset exactly once before its first step (stream 0 was reset twice from 2026-12-18, skipping its
     first seeded episode). Falsifier: the count is read from a wrapper on every env, so a second reset shows as 2.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_ppo_ref_smoke.py
"""
import csv
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import ppo_ref as P  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def last_mean(out, k=256):
    with open(os.path.join(out, "episodes.csv")) as f:
        rows = [float(r["return"]) for r in csv.DictReader(f)]
    return float(np.mean(rows[-k:]))


def main():
    g, lam = 0.9, 0.8
    r = np.array([[0.0], [1.0], [2.0]], np.float32)
    v = np.array([[0.5], [0.4], [0.3]], np.float32)
    d = np.array([[0.0], [1.0], [1.0]], np.float32)
    a = P.gae(r, v, d, np.array([9.9], np.float32), g, lam)
    # by hand: t=2 terminal: 2 - 0.3 = 1.7; t=1 terminal: 1 - 0.4 = 0.6; t=0: 0 + 0.9*0.4 - 0.5 + 0.72*0.6 = 0.292
    want = np.array([[0.292], [0.6], [1.7]], np.float32)
    nodone = P.gae(r, v, np.zeros_like(d), np.array([9.9], np.float32), g, lam)
    check("A", np.allclose(a, want, atol=1e-6) and not np.allclose(nodone, want, atol=1e-3),
          f"gae {a.ravel().round(4).tolist()} vs hand {want.ravel().tolist()}; ignoring dones {nodone.ravel().round(3).tolist()}")

    torch.manual_seed(0)
    out = tempfile.mkdtemp()
    before = {}
    orig = P.Agent.__init__

    def capture(self, *aa, **kk):
        orig(self, *aa, **kk)
        before["agent"] = self
        before["w"] = [p.detach().clone() for p in self.parameters()]
    P.Agent.__init__ = capture
    try:
        s0 = P.train("bandit", 1024, 1, out, lr=0.0, threads=2, log=lambda *_: None)
    finally:
        P.Agent.__init__ = orig
    same = all(torch.equal(x, y.detach()) for x, y in zip(before["w"], before["agent"].parameters()))
    check("B", same and abs(s0["approx_kl_max"]) < 1e-6,
          f"lr 0: weights unchanged {same}; largest minibatch KL {s0['approx_kl_max']:.2e}")

    out1, out0 = tempfile.mkdtemp(), tempfile.mkdtemp()
    s1 = P.train("bandit", 8192, 1, out1, threads=2, log=lambda *_: None)
    P.train("bandit", 8192, 1, out0, lr=0.0, threads=2, log=lambda *_: None)
    m1, m0 = last_mean(out1), last_mean(out0)
    check("C", m1 > 0.8 and abs(m0) < 0.3, f"learns: last 256 episodes {m1:+.3f} (lr 0: {m0:+.3f}); {s1['seconds']} s")
    outc, outc0 = tempfile.mkdtemp(), tempfile.mkdtemp()
    sc = P.train("cont_bandit", 8192, 1, outc, threads=2, log=lambda *_: None)
    P.train("cont_bandit", 8192, 1, outc0, lr=0.0, threads=2, log=lambda *_: None)
    mc, mc0 = last_mean(outc), last_mean(outc0)
    check("D", sc["continuous"] and mc - mc0 >= 0.4 and mc > -0.4,
          f"continuous learns: last 256 episodes {mc:+.3f} (lr 0: {mc0:+.3f}); log-std {sc['log_std']}")
    oute, oute0 = tempfile.mkdtemp(), tempfile.mkdtemp()
    se = P.train("cont_bandit_edge", 8192, 1, oute, threads=2, log=lambda *_: None, eval_episodes=200)
    se0 = P.train("cont_bandit_edge", 8192, 1, oute0, lr=0.0, threads=2, log=lambda *_: None, eval_episodes=200)
    ev, ev0, me = se["eval"]["return_mean"], se0["eval"]["return_mean"], last_mean(oute)
    check("E", ev > -0.10 and ev > me and ev0 < -0.5 and 0.0 <= se["eval"]["edge_share"] <= 1.0
          and os.path.exists(os.path.join(oute, "agent.pt")),
          f"best guess {ev:+.3f} vs stochastic {me:+.3f}; lr 0 best guess {ev0:+.3f}")
    rng = np.random.default_rng(0)
    sa, sb, sc_old = P.RunningReturnScale(4, 0.99), P.RunningReturnScale(4, 0.99), P.RunningReturnScale(4, 0.99)
    boot, ok_val, ok_stat, old_hit = np.array([0.5, 0.0, -0.3, 0.0]), True, True, True
    for t in range(50):
        rw, dn = rng.normal(0, 100, 4), np.array([t % 7 == 6] * 4)
        got = P.scaled_reward(sa, rw, dn, boot)
        ref = sb(rw, dn) + boot
        ok_val &= bool(np.array_equal(got, ref))
        ok_stat &= sa.var == sb.var and sa.mean == sb.mean
        old_hit &= not np.allclose(sc_old(rw + boot, dn), ref)
    check("F", ok_val and ok_stat and old_hit,
          f"stored = scaled + bootstrap {ok_val}; statistics untouched {ok_stat}; old order differs {old_hit}")
    counts, real_make = {}, P.make_env

    def counting_make(name, seed):
        env = real_make(name, seed)
        counts[seed] = {"reset": 0, "stepped": False}
        real_reset, real_step = env.reset, env.step

        def reset(*aa, **kk):
            if not counts[seed]["stepped"]:
                counts[seed]["reset"] += 1
            return real_reset(*aa, **kk)

        def step(*aa, **kk):
            counts[seed]["stepped"] = True
            return real_step(*aa, **kk)
        env.reset, env.step = reset, step
        return env
    P.make_env = counting_make
    try:
        P.train("bandit", 1024, 1, tempfile.mkdtemp(), threads=2, log=lambda *_: None)
    finally:
        P.make_env = real_make
    check("G", bool(counts) and all(c["reset"] == 1 for c in counts.values()),
          f"resets before the first step per stream: {[c['reset'] for c in counts.values()]}")
    print(f"[ppo-ref] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
