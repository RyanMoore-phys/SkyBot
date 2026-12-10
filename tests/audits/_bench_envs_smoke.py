"""Contracts for the MiniGrid and Crafter adapters (tools/reftest/bench_envs.py; GOV-034 R2b, R4b, R6; owner 2026-12-06:
"Meanwhile build the MiniGrid and Crafter adapters"). Needs pylib_bench on PYTHONPATH (minigrid, crafter): run on `main`.

  A  Each Bench-* id builds the way gym_pixels builds it (gym.make(id, render_mode="rgb_array")), gives uint8 frames of
     the documented shape (DoorKey and Memory 56 x 56 x 3 first-person, Crafter 64 x 64 x 3) and the documented action
     count (7, 7, 17), and render() equals the last observation after reset and after a step.
  B  MiniGrid endings: a success (the inner env reporting terminated with reward 0.9) TERMINATES with info died False /
     success True; random play to the step limit TRUNCATES (terminated False) with info died False. The frame is the
     first-person view, not the full grid (falsifier: the full-grid frame has another shape).
  C  Crafter endings: with length 30 the episode TRUNCATES at step 30 with died False and an achievements list; a death
     (the inner env reporting discount 0) TERMINATES with died True.
  D  The same seed gives the same first frame (both envs); a different seed a different Crafter world.
  E  ppo_ref.make_env("gym:Bench-MiniGrid-DoorKey-5x5-v0") steps through the reference's wrapper.

Run (on main):
    PYTHONPATH=. /workspace/devai/venv_py315/bin/python tests/audits/_bench_envs_smoke.py
(Python 3.15, 2026-12-10: MiniGrid and Crafter are installed in venv_py315 itself; pylib_bench was the 3.10 route.)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import gymnasium as gym  # noqa: E402
import bench_envs  # noqa: E402,F401

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def main():
    shapes, good = {}, True
    for gid, shape, n in (("Bench-MiniGrid-DoorKey-5x5-v0", (56, 56, 3), 7), ("Bench-MiniGrid-MemoryS7-v0", (56, 56, 3), 7),
                          ("Bench-Crafter-v0", (64, 64, 3), 17)):
        e = gym.make(gid, render_mode="rgb_array")
        o, _ = e.reset(seed=3)
        ok = o.shape == shape and o.dtype == np.uint8 and int(e.action_space.n) == n and np.array_equal(e.render(), o)
        o2 = e.step(1)[0]
        ok &= bool(np.array_equal(e.render(), o2))
        shapes[gid] = (o.shape, int(e.action_space.n))
        good &= ok
    check("A", good, f"shapes and action counts {shapes}; render() equals the observation")

    m = bench_envs.MiniGridPixels("DoorKey-5x5")
    m.reset(seed=5)
    full = m.env.unwrapped.get_frame(highlight=False, tile_size=8)
    inner = m.env.step
    m.env.step = lambda a: (lambda o, r, te, tr, i: (o, 0.9, True, False, i))(*inner(a))
    o, r, te, tr, info = m.step(2)
    m2 = bench_envs.MiniGridPixels("DoorKey-5x5", max_steps=20)
    m2.reset(seed=6)
    out = None
    for t in range(40):
        out = m2.step(0)                        # turning left forever never succeeds
        if out[2] or out[3]:
            break
    check("B", te and not tr and info == {"died": False, "success": True}
          and out[3] and not out[2] and out[4].get("died") is False and t == 19 and full.shape != o.shape,
          f"success: terminated {te}, info {info}; limit 20: truncated at step {t + 1}, info {out[4]}; "
          f"full-grid frame {full.shape} vs first-person {o.shape}")

    c = bench_envs.CrafterPixels(length=30)
    c.reset(seed=1)
    res = None
    for t in range(40):
        res = c.step(0)
        if res[2] or res[3]:
            break
    trunc_ok = res[3] and not res[2] and res[4].get("died") is False and isinstance(res[4].get("achievements"), list) \
        and t == 29
    c2 = bench_envs.CrafterPixels()
    c2.reset(seed=1)
    inner_c = c2.env.step
    c2.env.step = lambda a: (lambda o, r, d, i: (o, r, True, {**i, "discount": 0.0}))(*inner_c(a))
    o, r, te, tr, info = c2.step(0)
    check("C", trunc_ok and te and not tr and info.get("died") is True,
          f"length 30: truncated at step {t + 1}, info {res[4]}; patched death: terminated {te}, truncated {tr}, "
          f"died {info.get('died')}")

    same = {}
    for gid in ("Bench-MiniGrid-DoorKey-5x5-v0", "Bench-Crafter-v0"):
        a = gym.make(gid).reset(seed=11)[0]
        b = gym.make(gid).reset(seed=11)[0]
        same[gid] = bool(np.array_equal(a, b))
    cdiff = not np.array_equal(gym.make("Bench-Crafter-v0").reset(seed=11)[0], gym.make("Bench-Crafter-v0").reset(seed=12)[0])
    check("D", all(same.values()) and cdiff, f"same seed same first frame {same}; Crafter seeds 11 vs 12 differ {cdiff}")

    import ppo_ref
    w = ppo_ref.make_env("gym:Bench-MiniGrid-DoorKey-5x5-v0", 1)
    o0 = w.reset()
    o1, r1, te1, tr1 = w.step(2)
    check("E", w.n_actions == 7 and o0.shape == (56, 56, 3) and isinstance(r1, float),
          f"ppo_ref gym: wrapper n_actions {w.n_actions}, frame {o0.shape}")
    print(f"[bench-envs] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
