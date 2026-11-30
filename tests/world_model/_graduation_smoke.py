"""Contracts for the graduation instrument (GOV-030 Phase 1, AF-03; tools/graduation.py). Measurement only.

A world is passed on held-out episodes when the world model USES its actions (action_effect: true against shuffled actions),
predicts change (open-loop error below copy-last) and CARRIES information (z_info above a floor). Raw error alone is not
enough: on the dot world a model at 150 steps read the lowest error of its run (0.60 x copy-last) with 0.07 nats in its
latent (calibration run of 2026-11-11, recorded in GOV-030 section 10).

Contracts (CPU, the real WorldModel at tiny size, 32-pixel pictures):
  A  RECORD: random play in a minimal world gives uint8 CHW pictures, slots 0..4 and a life index that rises at each life
     end; the same seed gives the same recording.
  B  AN UNTRAINED MODEL FAILS: action_effect about 0 and open_loop_rel above 1.
  C  A TRAINED MODEL PASSES: 300 steps on the dot world.
  D  FALSIFIER, ACTIONS IGNORED: the same 300 steps on the same frames with the action column shuffled (the model cannot learn
     what its buttons do) fails on action_effect.
  E  FALSIFIER, THE INFORMATION FLOOR: a reading with low error but an empty latent (the step-150 pattern) is refused.
  F  SHORT LIVES (ASS-034 Amendment 2): on the chaser (median life about 14 steps) the window shrinks until at least MIN_WINDOWS
     windows fit inside single lives and the reading is finite; forced to 32 frames (falsifier) it is UNMEASURABLE, not NaN.
  G  NOTHING FITS: lives of 5 steps give an unmeasurable reading that names the reason, and no window length.

Run:
    PYTHONPATH=. python tests/world_model/_graduation_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools import graduation as G  # noqa: E402
from tools import rssm_size_experiment as X  # noqa: E402

FAILS = []
DEV = torch.device("cpu")


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def main() -> int:
    print("[graduation] GOV-030 AF-03")
    d1, d2 = G.record("dot", 3000, seed=0), G.record("dot", 3000, seed=0)
    ok_a = (d1["obs"].dtype == np.uint8 and d1["obs"].shape[1:] == (3, 32, 32) and set(np.unique(d1["act"])) <= set(range(5))
            and np.all(np.diff(d1["ep"]) >= 0) and d1["ep"].max() >= 10 and np.array_equal(d1["obs"], d2["obs"]))
    check("A", ok_a, f"{len(d1['act'])} steps, {int(d1['ep'].max()) + 1} lives, seeded {np.array_equal(d1['obs'], d2['obs'])}")
    obs, act, ep = d1["obs"], d1["act"], d1["ep"]
    m, _, _ = X.build("tiny", 32, DEV, seed=0)
    r0 = G.score(m, obs, act, ep, DEV)
    check("B", not r0["graduated"] and abs(r0["action_effect"]) < 0.05 and r0["open_loop_rel"] > 1.0,
          f"untrained: action_effect {r0['action_effect']:.3f}, rel {r0['open_loop_rel']:.2f}, {r0['why_not']}")
    G.train(m, obs, act, ep, 300, DEV)
    r1 = G.score(m, obs, act, ep, DEV)
    check("C", r1["graduated"], f"trained 300: action_effect {r1['action_effect']:.3f}, rel {r1['open_loop_rel']:.3f}, z {r1['z_info']:.1f}")
    m2, _, _ = X.build("tiny", 32, DEV, seed=0)
    G.train(m2, obs, np.random.default_rng(3).permutation(act), ep, 300, DEV)
    r2 = G.score(m2, obs, act, ep, DEV)
    check("D", not r2["graduated"] and r2["action_effect"] < G.A_MIN,
          f"trained on shuffled actions: action_effect {r2['action_effect']:.3f} (< {G.A_MIN}), {r2['why_not']}")
    # ---- F, G (ASS-034 Amendment 2): short lives get a window that fits; an unmeasurable reading says so, never NaN
    dc = G.record("chaser", 3000, seed=505)
    L = G.pick_seq(dc["ep"])
    mc, _, _ = X.build("tiny", 32, DEV, seed=0)
    r_fit = G.score(mc, dc["obs"], dc["act"], dc["ep"], DEV, seq=L)
    r_32 = G.score(mc, dc["obs"], dc["act"], dc["ep"], DEV, seq=32)
    finite = all(np.isfinite(r_fit[k]) for k in ("action_effect", "open_loop_rel", "z_info"))
    check("F", L is not None and L < 32 and finite and not r_fit.get("unmeasurable") and r_fit["windows"] >= G.MIN_WINDOWS
          and r_32.get("unmeasurable") and r_32["graduated"] is False,
          f"chaser (median life {int(np.median(np.bincount(dc['ep'])))}): window {L}, {r_fit['windows']} windows, finite {finite}; "
          f"forced 32 (falsifier): {r_32['why_not']}")
    short = {"obs": d1["obs"][:600], "act": d1["act"][:600], "ep": np.repeat(np.arange(120), 5)}
    r_none = G.score(mc, short["obs"], short["act"], short["ep"], DEV)
    check("G", r_none.get("unmeasurable") and r_none["graduated"] is False and G.pick_seq(short["ep"]) is None,
          f"lives of 5 steps: {r_none['why_not']}")
    fake = {"action_effect": 0.103, "open_loop_rel": 0.601, "z_info": 0.07}
    v = G.graduated(fake)
    check("E", not v["graduated"] and any("z_info" in w for w in v["why_not"]), f"low error, empty latent: {v['why_not']}")
    print(f"[graduation] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
