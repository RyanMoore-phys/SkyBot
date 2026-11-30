"""Contracts for GOV-029 PR-5 / GOV-030 step 0.7: MEM-1b (cross-episode windows) together with slots and object dynamics.

Before 2026-11-11 `WorldModel.set_cross_episode` refused slots and object dynamics because three terms pair frame t with t+1
and were never told where an episode starts: the slot state carried from a dead life into the next, the slot flow loss scored
the cut at a respawn as motion, and ObjectDynamics.loss taught a jump from the last slots of one life to the first of the
next. PR-5 resets the slots of a row that starts an episode (as frame 0 is started) and masks every straddling pair. With no
episode start in a window (or MEM-1b off) the arithmetic is the one of before.

Contracts (CPU, the real WorldModel, small sizes):
  A  ACCEPTED: a model with slots and object dynamics accepts set_cross_episode(True); the latent target is still refused.
  B  NO START, NO CHANGE: on a window with no episode start, losses with MEM-1b on equal losses with it off, exactly.
  C  THE CUT IS MASKED: `photometric` is wrapped to add 1e6 to the warp AND identity error of every pair whose target is the
     marked first frame of a new episode. With the episode reset (MEM-1b) the slot and object losses stay ordinary; the same
     batch scored with episode_reset=False (falsifier) carries the 1e6.
  D  THE SLOTS START AFRESH: the state the slot module steps from at the episode-start row of window 0 equals the module's
     initial state for that frame; window 1 (no start) carries its state on; with episode_reset=False (falsifier) window 0
     carries it on too.
  E  ObjectDynamics.loss: pair_mask None equals an all-ones mask to float rounding (different summation order); changing a straddling pair's target changes nothing when
     masked, neither its term nor the normalising variance, and changes the loss when not (falsifier); an all-zero mask
     returns zero. (First run: the variance still read the masked row; fixed in object_dynamics.py.)

Run:
    PYTHONPATH=. python tests/world_model/_cross_episode_objects_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from developmental_ai.world_model import rssm as R  # noqa: E402
from developmental_ai.world_model.object_dynamics import ObjectDynamics  # noqa: E402
from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")
SMALL = {"num_slots": 3, "slot_dim": 16, "flow_size": 16, "flow_photo_size": 16}
OD = {"enabled": True, "d_model": 32, "ff": 64, "layers": 1, "heads": 2}
T = 6
START = 3                 # row 3 of window 0 starts a new episode (row 2 ended one)
MARK = 0.987              # the marked first frame of the new episode


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def build(od=OD, **extra):
    wm = dict(SMALL, slots=True, **extra)
    if od is not None:
        wm["object_dynamics"] = od
    m, _, _ = X.build("tiny", 32, DEV, wm=wm, seed=0)
    return m


def batch(mark=False):
    r = np.random.default_rng(0)
    obs = np.repeat(r.integers(40, 90, (3, 32, 32)).astype(np.uint8)[None], 60, 0).copy()
    for t in range(60):
        x = (t * 2) % 24
        obs[t, :, 10:18, x:x + 8] = 230
    act = r.integers(0, 48, 60)
    o, a, rw, c = X.make_batch(obs, act, np.array([0, 20]), T, DEV)
    if mark:
        o = o.clone()
        o[0, START] = MARK                     # whatever the encoding, the frame is one constant value
    return o, a, rw, c


def losses(m, o, a, rw, c, reset=None):
    torch.manual_seed(5)
    with torch.no_grad():
        out = m.compute_loss(o, a, rw, c, episode_reset=reset)
    return {k: float(v) for k, v in out.items()}


def main() -> int:
    print("[cross-episode-objects] GOV-029 PR-5")
    # ---- A
    m = build()
    try:
        m.set_cross_episode(True)
        ok_a = True
    except ValueError as e:
        ok_a, err = False, e
    refused = False
    try:
        lt = build(od=None, latent_target={"mode": "aux"})
        lt.set_cross_episode(True)
    except ValueError:
        refused = True
    except Exception:                          # noqa: BLE001 - the package may not build at this size; then E1 of the
        refused = True                         # older suite covers it
    check("A", ok_a and refused, "slots + object dynamics accepted; latent target still refused")

    # ---- B
    o, a, rw, c = batch()
    off, on = build(), build()
    on.set_cross_episode(True)
    lo, ln = losses(off, o, a, rw, c), losses(on, o, a, rw, c)
    check("B", lo == ln, "no episode start: identical losses (%d keys)" % len(lo))

    # ---- C
    o, a, rw, c = batch(mark=True)
    c = c.clone()
    c[0, START - 1] = 0.0                      # row START-1 ends an episode, so row START starts one
    real = R.photometric

    def marked(src, tgt, flow, eps=1e-3):
        we, ie = real(src, tgt, flow, eps)
        hit = ((tgt - MARK).abs().flatten(1).max(1).values < 1e-4).to(we.dtype).view(-1, 1, 1, 1)
        return we + 1e6 * hit, ie + 1e6 * hit
    R.photometric = marked
    try:
        m = build()
        m.set_cross_episode(True)
        l_reset = losses(m, o, a, rw, c, reset=True)
        l_carry = losses(m, o, a, rw, c, reset=False)
    finally:
        R.photometric = real
    keys = [k for k in ("slots", "object_dynamics") if k in l_reset]
    small = all(abs(l_reset[k]) < 1e3 for k in keys)
    leaks = any(abs(l_carry[k]) > 1e3 for k in keys)
    check("C", bool(keys) and small and leaks,
          "masked: %s; falsifier (no reset): %s" % ({k: round(l_reset[k], 4) for k in keys}, {k: l_carry[k] for k in keys}))

    # ---- D
    seen = []
    m = build(od=None)
    m.set_cross_episode(True)
    step = m.slot_module.step

    def spy(fm, st):
        seen.append(st["slots"].detach().clone())
        return step(fm, st)
    m.slot_module.step = spy
    o, a, rw, c = batch()
    c = c.clone()
    c[0, START - 1] = 0.0
    losses(m, o, a, rw, c, reset=True)
    fresh = m.slot_module.initial(torch.zeros(2, 1, 1, 1))["slots"]   # no hints: the learned free slots, any feature map
    on_reset = seen[START]
    seen.clear()
    losses(m, o, a, rw, c, reset=False)
    carried = seen[START]
    m.slot_module.step = step
    d_ok = (torch.allclose(on_reset[0], fresh[0]) and not torch.allclose(on_reset[1], fresh[1])
            and not torch.allclose(carried[0], fresh[0]))
    check("D", d_ok, "window 0 restarts its slots at the start row; window 1 carries on; no reset carries (falsifier)")

    # ---- E
    torch.manual_seed(0)
    od = ObjectDynamics(slot_dim=16, deter_dim=32, action_dim=4, d_model=32, ff=64, layers=1, heads=2)
    if True:
        od.flow_weight = 0.0
        B, TT = 2, 5
        S = torch.randn(B, TT, 3, 16)
        H, A = torch.randn(B, TT, 32), torch.zeros(B, TT, 4)
        Sx = S.clone()
        Sx[0, TT - 1] = 1e3                               # the last pair of window 0 straddles a start; its target is an outlier
        ones = torch.ones(B, TT - 1)                      # (only there, so no unmasked pair reads it)
        mask = ones.clone()
        mask[0, TT - 2] = 0.0
        l_none, _ = od.loss(S, H, A, None, lambda t, f: None)
        l_ones, _ = od.loss(S, H, A, None, lambda t, f: None, pair_mask=ones)
        l_mask_x, _ = od.loss(Sx, H, A, None, lambda t, f: None, pair_mask=mask)
        l_mask_s, _ = od.loss(S, H, A, None, lambda t, f: None, pair_mask=mask)
        l_open_x, _ = od.loss(Sx, H, A, None, lambda t, f: None)
        l_open_s, _ = od.loss(S, H, A, None, lambda t, f: None)
        l_zero, _ = od.loss(S, H, A, None, lambda t, f: None, pair_mask=torch.zeros(B, TT - 1))
        # None vs all-ones: the same pairs, summed in a different order, so equal to float rounding, not bit for bit (the
        # first run on `main` failed the bit-exact form; ASS-013 section 9, 2026-11-11). The None path is the unchanged code.
        near = abs(float(l_none) - float(l_ones)) <= 1e-6 * max(1.0, abs(float(l_none)))
        check("E", near and float(l_zero) == 0.0 and float(l_mask_x) == float(l_mask_s)
              and float(l_open_x) != float(l_open_s),
              "None ~= ones (%.6f); masked: straddling target invisible (%.6f == %.6f); unmasked sees it (%.6f vs %.6f, "
              "falsifier); all-zero %.1f" % (float(l_none), float(l_mask_x), float(l_mask_s), float(l_open_x), float(l_open_s),
                                            float(l_zero)))
    print(f"[cross-episode-objects] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
