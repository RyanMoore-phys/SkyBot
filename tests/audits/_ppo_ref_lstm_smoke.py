"""Contracts for the recurrent reference PPO (tools/reftest/ppo_ref.py `--memory lstm`; ASS-043 section 9; owner 2026-12-10:
"yes, go ahead with the LSTM reference after 3.15").

  A  The forced maze played frame by frame (`maze_seq:hidden`): every trial is 6 frames; the cue is on frame 1 only (frames
     0 and 2-5 are identical for red and blue, frame 1 is not); only frame 5 `decides`; the choice ends the trial at +1 on
     the cue's side and -1 on the other. `maze_seq:visible` keeps the cue on the junction frame (red and blue differ).
  B  The recurrent update re-runs exactly what was acted (both arms with a strong policy head, std 10, so the choice
     depends on the state): with learning rate 0, over 3 rollouts (so later rollouts start
     mid-episode with a carried state), the largest minibatch KL is below 1e-7 (measured: exactly 0). Falsifier: an agent
     that drops the saved initial state when training gives a KL above 1e-6 (measured 6.2e-5: only the junction choices
     whose trial straddles a rollout boundary are affected, so the effect is small but never zero).
  C  It learns memory: on `delay_bandit` (a colour, 2 grey frames, then the choice) the LSTM's last 256 episodes of 12,288
     frames average above +0.8. Falsifier: the same trainer without memory (one frame, `stack` 1) stays below +0.3.
  D  `--memory none` never enters the sequence trainer: its summary has no "memory" key (the R0 learner is unchanged).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_ppo_ref_lstm_smoke.py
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


def trial(env, choice):
    frames, decides, rewards = [env.reset()], [env.decides], []
    while True:
        o, r, te, tr = env.step(choice)
        rewards.append(r)
        if te or tr:
            return frames, decides, rewards
        frames.append(o)
        decides.append(env.decides)


def cue_of(env):
    return env.maze.cue


def last_mean(out, n=256):
    with open(os.path.join(out, "episodes.csv")) as f:
        rows = list(csv.DictReader(f))
    return float(np.mean([float(r["return"]) for r in rows[-n:]]))


# ---- A ------------------------------------------------------------------------------------------------------------------
env = P.MazeSeq("hidden", seed=3)
by_cue = {}
ok_len = ok_dec = ok_rew = True
for k in range(40):
    choice = k % 2
    fr, de, rw = trial(env, choice)
    c = cue_of(env)
    ok_len &= len(fr) == 6
    ok_dec &= de == [False] * 5 + [True]
    side = 0 if c == "red" else 1
    ok_rew &= rw[:-1] == [0.0] * 5 and rw[-1] == (1.0 if choice == side else -1.0)
    by_cue.setdefault(c, fr)
red, blue = by_cue["red"], by_cue["blue"]
same = [bool(np.array_equal(red[i], blue[i])) for i in range(6)]
check("A1", ok_len and ok_dec, "every hidden trial is 6 frames and only the junction frame decides")
check("A2", ok_rew, "the choice pays +1 on the cue's side and -1 on the other, nothing before")
check("A3", same == [True, False, True, True, True, True], f"cue on frame 1 only (frames equal across cues: {same})")
vis = P.MazeSeq("visible", seed=3)
vb = {}
for k in range(20):
    fr, _, _ = trial(vis, 0)
    vb.setdefault(cue_of(vis), fr)
check("A4", not np.array_equal(vb["red"][5], vb["blue"][5]), "visible: the junction frame shows the cue")

# ---- B ------------------------------------------------------------------------------------------------------------------
# Both arms use a STRONG policy head (orthogonal std 10, not 0.01): an untrained head is nearly flat, so its choice hardly
# depends on the state and a dropped state would go unseen (first local run: KL 1.1e-8 for the falsifier).
class StrongHead(P.LSTMAgent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        P.layer(self.pi, std=10.0)


class DropsInit(StrongHead):
    def forward(self, x, state, start):
        if torch.is_grad_enabled():                  # training pass only: forget the rollout's saved initial state
            state = self.zero_state(state[0].shape[1])
        return super().forward(x, state, start)


orig = P.LSTMAgent
try:
    P.LSTMAgent = StrongHead
    with tempfile.TemporaryDirectory() as d:
        s = P.train_seq("maze_seq:hidden", 3 * 8 * 128, 1, d, "lstm", lr=0.0, threads=2, log=lambda *_: None)
    P.LSTMAgent = DropsInit
    with tempfile.TemporaryDirectory() as d:
        sb = P.train_seq("maze_seq:hidden", 3 * 8 * 128, 1, d, "lstm", lr=0.0, threads=2, log=lambda *_: None)
finally:
    P.LSTMAgent = orig
check("B1", s["approx_kl_max"] < 1e-7, f"lr 0: the update re-runs what was acted (KL max {s['approx_kl_max']:.2e})")
check("B2", sb["approx_kl_max"] > 1e-6, f"falsifier: dropping the saved state gives KL max {sb['approx_kl_max']:.2e}")

# ---- C ------------------------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as d:
    P.train_seq("delay_bandit", 12288, 1, d, "lstm", threads=2, log=lambda *_: None)
    m_lstm = last_mean(d)
with tempfile.TemporaryDirectory() as d:
    P.train_seq("delay_bandit", 12288, 1, d, "stack", stack=1, threads=2, log=lambda *_: None)
    m_none = last_mean(d)
check("C1", m_lstm > 0.8, f"LSTM learns the delayed colour (last 256 episodes {m_lstm:+.3f})")
check("C2", m_none < 0.3, f"falsifier: one frame, no memory, stays near chance ({m_none:+.3f})")

# ---- D ------------------------------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as d:
    sn = P.train("bandit", 1024, 1, d, threads=2, log=lambda *_: None)
check("D1", "memory" not in sn, "memory none runs the unchanged R0 learner")

print(f"[ppo_ref_lstm] {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
