"""Contracts for GOV-026 OC-2 / GOV-030 step 0.7: slots seeded from the mover residual (`slots.seed: mover`).

The slot module was designed to start from hints (SAViSlots.initial: "the PEAK OF THE MOVER RESIDUAL ... what the ego-motion
warp could not explain") and was never given one in training: every window started from the free slots. OC-2 seeds slot 0 at
the residual map's peak at a window's first frame and at each episode start (PR-5). Where nothing moved, the slots start free.

Contracts (CPU, the real WorldModel, small sizes):
  A  OFF IS UNCHANGED: seed 'none' gives losses identical to a model built without the argument; an unknown mode raises.
  B  THE SEED SITS ON THE MOVER: on frames where only a bright square moves, the hint given to the slot module lies on the
     square (within one residual cell) and the counter reads seeded == asked.
  C  NOTHING MOVED, NOTHING SEEDED (falsifier): on static frames the counter reads seeded 0 and the slot module gets no hint.
  D  WIRING (source): the loop passes slot_seed from slots.seed; configs/universal.yaml has seed: none.

Run:
    PYTHONPATH=. python tests/world_model/_slot_seed_smoke.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")
SMALL = {"num_slots": 3, "slot_dim": 16, "flow_size": 16, "flow_photo_size": 16, "slots": True}
T = 6


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def build(**kw):
    m, _, _ = X.build("tiny", 32, DEV, wm=dict(SMALL, **kw), seed=0)
    return m


def frames(moving=True, n=40):
    base = np.full((3, 32, 32), 60, np.uint8)
    obs = np.repeat(base[None], n, 0).copy()
    if moving:
        for t in range(n):
            x = (t * 2) % 24
            obs[t, :, 10:18, x:x + 8] = 230
    return obs, np.zeros(n, np.int64)


def losses(m, o, a, r, c):
    torch.manual_seed(5)
    with torch.no_grad():
        return {k: float(v) for k, v in m.compute_loss(o, a, r, c).items()}


def spy_hints(m):
    got = []
    init = m.slot_module.initial

    def spy(fm, hints=None):
        got.append(None if hints is None else hints.detach().clone())
        return init(fm, hints)
    m.slot_module.initial = spy
    return got


def main() -> int:
    print("[slot-seed] GOV-026 OC-2")
    obs, act = frames()
    o, a, r, c = X.make_batch(obs, act, np.array([0, 10]), T, DEV)
    # ---- A
    la, lb = losses(build(), o, a, r, c), losses(build(slot_seed="none"), o, a, r, c)
    try:
        build(slot_seed="center")
        raised = False
    except ValueError:
        raised = True
    check("A", la == lb and raised, "seed none identical to no argument (%d keys); unknown mode raised %s" % (len(la), raised))

    # ---- B
    m = build(slot_seed="mover")
    got = spy_hints(m)
    losses(m, o, a, r, c)
    hints = [h for h in got if h is not None]
    st = dict(m.slot_seed_stats)
    ok_b = False
    msg = f"no hint given; stats {st}"
    if hints:
        h = hints[0][0, 0]                                       # window 0 starts at frame 0: the square at x 0..8, y 10..18
        sq = torch.tensor([(4 / 32) * 2 - 1, (14 / 32) * 2 - 1])  # its centre in [-1, 1]
        cell = 2.0 / 8                                           # one cell of the 8 x 8 residual map
        d = float((h - sq).abs().max())
        ok_b = d <= cell + 1e-6 and st["seeded"] == st["asked"] > 0
        msg = f"hint {h.tolist()} vs square centre {sq.tolist()} (|d| {d:.3f} <= {cell}); stats {st}"
    check("B", ok_b, msg)

    # ---- C
    obs_s, act_s = frames(moving=False)
    o2, a2, r2, c2 = X.make_batch(obs_s, act_s, np.array([0, 10]), T, DEV)
    m = build(slot_seed="mover")
    got = spy_hints(m)
    losses(m, o2, a2, r2, c2)
    st = dict(m.slot_seed_stats)
    check("C", st["seeded"] == 0 and st["asked"] > 0 and all(h is None for h in got),
          f"static frames: stats {st}; hints given {sum(h is not None for h in got)}")

    # ---- D
    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    check("D", 'slot_seed=str(_slot_cfg.get("seed", "none"))' in loop and re.search(r"^slots:\n(?:  .*\n)*?  seed: none", cfg, re.M)
          is not None, "loop passes slots.seed; universal.yaml seed: none")
    print(f"[slot-seed] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
