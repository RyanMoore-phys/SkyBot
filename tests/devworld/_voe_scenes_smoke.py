"""Contracts for D0's scene generator (tools/devworld/voe_scenes.py; GOV-035 stage D0; owner 2026-12-06: "Please follow my
choices and make this happen"). Needs MuJoCo (pylib_bench) and MUJOCO_GL=egl: run on `main`. Seeds 1 and 2 per event.

  A  Matched pairs: possible and impossible frames are THE SAME before the onset and DIFFER after it, for every event.
     "The same" is the renderer's precision, measured 2026-12-06: MuJoCo's EGL renderer is not bit-exact. The same clip
     rendered twice differs by at most 1 level in about 8 of 12,288 pixel values. So the pairs must agree within 1 level,
     in at most 0.5 % of values. "Differ" is a real visual change: at least 20 values change by more than 30 levels in
     some frame after the onset. (Falsifier built in: a pair that differed before onset, or never, fails.)
  B  The possible clip follows physics and the impossible clip carries exactly its violation (true positions):
       permanence  possible ends past the screen (x > 0.35); impossible is parked out of view from the onset
       solidity    possible ends in front of the wall (x < 0.36); impossible ends beyond it (x > 0.55)
       support     possible falls to the floor (z < 0.15); impossible stays up (z > 0.7)
       continuity  possible is seen in the gap (|x| < 0.2 in some frame); impossible never is
       gravity     possible falls (z < 0.15); impossible rises above its start
  C  Deterministic to the renderer's precision: the same (event, variant, seed) agrees within A's tolerance; another
     seed gives a real visual change.
  D  Frames are 40 x 64 x 64 x 3 uint8 and not blank.

Run (on main):
    MUJOCO_GL=egl PYTHONPATH=.:/workspace/experiments/reftest_20261123/pylib_bench /workspace/devai/venv_mc/bin/python tests/devworld/_voe_scenes_smoke.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "devworld"))
import voe_scenes as V  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def same(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return int(d.max(initial=0)) <= 1 and float((d > 0).mean()) <= 0.005


def changed(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return any(int((d[t] > 30).sum()) >= 20 for t in range(d.shape[0]))


def physics_ok(ev, pp, ip):
    if ev == "permanence":
        on = ip["onset"]
        return pp["pos"][-1, 0] > 0.35 and np.allclose(ip["pos"][on + 1:], V.HIDE, atol=1e-6)
    if ev == "solidity":
        return pp["pos"][-1, 0] < 0.36 and ip["pos"][-1, 0] > 0.55
    if ev == "support":
        return pp["pos"][-1, 2] < 0.15 and ip["pos"][-1, 2] > 0.7
    if ev == "continuity":
        return bool((np.abs(pp["pos"][:, 0]) < 0.2).any()) and not bool((np.abs(ip["pos"][:, 0]) < 0.2).any())
    if ev == "gravity":
        return pp["pos"][-1, 2] < 0.15 and ip["pos"][-1, 2] > ip["pos"][0, 2]
    return False


def main():
    rows, a_ok, b_ok, d_ok = [], True, True, True
    for ev in V.EVENTS:
        for seed in (1, 2):
            pp, ip = V.make_pair(ev, seed)
            on = pp["onset"]
            same_before = on is not None and on == ip["onset"] and same(pp["frames"][:on], ip["frames"][:on])
            differ_after = on is not None and changed(pp["frames"][on:], ip["frames"][on:])
            a_ok &= bool(same_before and differ_after)
            phys = physics_ok(ev, pp, ip)
            b_ok &= bool(phys)
            d_ok &= pp["frames"].shape == (V.T, V.SIZE, V.SIZE, 3) and pp["frames"].dtype == np.uint8 \
                and float(pp["frames"].std()) > 5.0
            rows.append(f"{ev}/{seed}: onset {on}, same-before {same_before}, differ-after {differ_after}, physics {phys}, "
                        f"end x/z possible {pp['pos'][-1, 0]:+.2f}/{pp['pos'][-1, 2]:.2f} impossible "
                        f"{ip['pos'][-1, 0]:+.2f}/{ip['pos'][-1, 2]:.2f}")
    for r in rows:
        print("   ", r)
    check("A", a_ok, "every pair the same (to the renderer's precision) before its onset and visibly different after")
    check("B", b_ok, "possible clips follow physics; each impossible clip carries exactly its violation")
    c1 = V.make_clip("permanence", "possible", 7)["frames"]
    c2 = V.make_clip("permanence", "possible", 7)["frames"]
    c3 = V.make_clip("permanence", "possible", 8)["frames"]
    check("C", same(c1, c2) and changed(c1, c3), "same seed agrees to the renderer's precision; another seed changes visibly")
    check("D", d_ok, "frames 40 x 64 x 64 x 3 uint8, not blank")
    print(f"[voe-scenes] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
