"""A0, the reach world (tools/devworld/reach_world.py; GOV-037 5.6). Needs MuJoCo (+ MUJOCO_GL=egl headless).

A  observations are uint8 64 x 64 x 3 from the first-person camera `eye`; episodes truncate at T; the reward is minus
   the hand-to-target distance (diagnostic, ADR-011)
B  the arm obeys its actions: held actions bring the joints to their mapped targets (within 0.05 rad in 20 steps), and
   angles are in RADIANS (the MJCF default is degrees: the first build pinned the arm at 1.4 degrees, 2026-12-18)
C  pixels follow movement: a moving arm changes the frames, a still arm with a still target does not
D  every placed target is reachable: holding the joint solution (contracts only, never a learner's skill) reaches it
   within REACHED in at most 10 steps, for 40 seeds
E  FALSIFIER: a random policy and a still arm reach it in at most 1 of 40 episodes (the task is not solved by chance)
F  the same seed gives the same episode: positions EXACTLY; frames to the renderer's measured precision: at most 1
   level, in at most 2 % of values. Measured 2026-12-18 on `main`'s GPU (NVIDIA EGL), inside and outside Slurm: never
   more than 1 level, in 0 to 0.13 % of values in a lone process and up to 0.65 % inside this suite (5 runs, job 825);
   0.1 % (job 822) and 0.5 % (job 823) bars failed on that noise. 2 % is 3 x the largest measured share; the LEVEL
   bound is what would catch real nondeterminism.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "devworld"))
import reach_world as R  # noqa: E402


def to_action(q):
    lo, hi = np.array([R.J1[0], R.J2[0]]), np.array([R.J1[1], R.J2[1]])
    return (np.asarray(q) - lo) / (hi - lo) * 2 - 1


def near(a, b, share=0.001):
    d = np.abs(a.astype(int) - b.astype(int))
    return int(d.max()) <= 1 and float((d > 0).mean()) <= share


def main():
    env = R.ReachWorld(seed=0)
    o, i = env.reset(seed=1)
    assert o.dtype == np.uint8 and o.shape == (64, 64, 3) and o.std() > 5, (o.dtype, o.shape)
    assert env.model.camera("eye") is not None
    n = 0
    trunc = False
    while not trunc:
        o, r, term, trunc, i = env.step(np.zeros(2))
        n += 1
        assert abs(r + i["dist"]) < 1e-12 and not term
    assert n == R.T, n
    print(f"[A] 64x64x3 uint8 first-person frames, truncation at {R.T}, reward = -distance: PASS")

    for q in ([0.8, -1.2], [-1.5, 2.0], [0.0, 0.0]):
        env.reset(seed=2)
        for _ in range(20):
            env.step(to_action(q))
        assert np.allclose(env.data.qpos[:2], q, atol=0.05), (q, env.data.qpos[:2])
    assert env.model.jnt_range[0, 1] == R.J1[1], env.model.jnt_range       # radians: not converted from degrees
    print("[B] the joints reach their commanded targets; angles in radians: PASS")

    env.reset(seed=3)
    f0, *_ = env.step(to_action([0.0, 0.0]))
    f1, *_ = env.step(to_action([0.0, 0.0]))
    for _ in range(30):                                   # let it settle: position control takes about 1 s
        f1, *_ = env.step(to_action([0.0, 0.0]))
    f2, *_ = env.step(to_action([0.0, 0.0]))
    assert near(f1, f2, share=0.02), "a still arm changed the frame"      # the renderer's measured precision (see F)
    for _ in range(5):
        f3, *_ = env.step(to_action([1.2, -1.0]))
    assert not near(f2, f3), "a moving arm did not change the frame"
    print("[C] frames change with movement and not without: PASS")

    first = []
    for s in range(40):
        env.reset(seed=100 + s)
        q = R.ik(env.target())
        assert q is not None
        hit = None
        for t in range(10):
            *_, i = env.step(to_action(q))
            if i["reached"]:
                hit = t
                break
        assert hit is not None, (s, i["dist"])
        first.append(hit)
    print(f"[D] all 40 targets reachable (first reached by step {max(first) + 1}): PASS")

    reached = {"random": 0, "still": 0}
    for s in range(40):
        for pol in reached:
            env.reset(seed=100 + s)
            rng = np.random.default_rng(s)
            for _ in range(R.T):
                *_, i = env.step(rng.uniform(-1, 1, 2) if pol == "random" else np.zeros(2))
            reached[pol] += int(i["reached"])
    assert max(reached.values()) <= 1, reached
    print(f"[E] falsifier: random {reached['random']}/40, still {reached['still']}/40 reached: PASS")

    env.close()          # one GL context at a time: F failed intermittently on `main` with an earlier env still open (822, 823)

    def episode(seed):
        e = R.ReachWorld(seed=0)
        o, _ = e.reset(seed=seed)
        frames, pos = [o], []
        rng = np.random.default_rng(seed)
        for _ in range(15):
            o, *_ = e.step(rng.uniform(-1, 1, 2))
            frames.append(o)
            pos.append(e.hand())
        e.close()
        return frames, np.array(pos)
    fa, pa = episode(7)
    fb, pb = episode(7)
    assert np.array_equal(pa, pb), "same seed, different positions"
    diffs = [np.abs(a.astype(int) - b.astype(int)) for a, b in zip(fa, fb)]
    lv, sh = max(int(d.max()) for d in diffs), max(float((d > 0).mean()) for d in diffs)
    assert lv <= 1 and sh <= 0.02, f"same seed: frames differ by up to {lv} levels in {sh:.4%} of values"
    print("[F] the same seed repeats the episode: PASS")
    print("[reach-world] ALL PASS")


if __name__ == "__main__":
    main()
