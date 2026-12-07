"""Contracts for D0's watch world (tools/devworld/watch_env.py; GOV-035 stage D0; owner 2026-12-06: "keep building D0").
A synthetic clip set stands in for the rendered one (no MuJoCo needed): every frame encodes (clip, t) in its pixels.

  A  Train mode, built as gym_pixels builds it (gym.make("watch_env:DevWorld-Watch-v0", render_mode="rgb_array")): one
     native action; reset shows frame 0 of a possible clip; each step shows the next frame, reward 0; after frame 39 the
     episode TERMINATES with info died False; render() equals the observation.
  B  Actions change nothing: the same reset seed gives the same frames whatever is "pressed" (any action value).
  C  Train clips are only the POSSIBLE ones: an impossible probe clip's frames never appear in train mode; different
     reset seeds draw different clips.
  D  Probe mode plays the held-out pairs in a fixed order (pair 0 possible, pair 0 impossible, pair 1 possible, ...)
     and `current` names each (event, variant, onset, pair) correctly.
  E  Refuses to start without DEVWORLD_CLIPS or with an unknown mode.

Run:
    PYTHONPATH=. ./venv/bin/python tests/devworld/_watch_env_smoke.py
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "devworld"))

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def clipset(path, n_train=6, n_pairs=3, T=40):
    def frames(tag, i):
        f = np.zeros((T, 64, 64, 3), np.uint8)
        for t in range(T):
            f[t, 0, 0] = (tag, i, t)
        return f
    np.savez_compressed(path, train_frames=np.stack([frames(1, i) for i in range(n_train)]),
                        train_event=np.array(["permanence"] * n_train),
                        probe_possible=np.stack([frames(2, i) for i in range(n_pairs)]),
                        probe_impossible=np.stack([frames(3, i) for i in range(n_pairs)]),
                        probe_event=np.array(["solidity", "support", "gravity"][:n_pairs]),
                        probe_onset=np.array([11, 1, 1][:n_pairs]), meta=np.array("{}"))


def main():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "clips.npz")
    clipset(path)
    os.environ["DEVWORLD_CLIPS"] = path
    os.environ["DEVWORLD_MODE"] = "train"
    import gymnasium as gym
    import watch_env as W  # noqa: F401
    e = gym.make("watch_env:DevWorld-Watch-v0", render_mode="rgb_array")
    o, _ = e.reset(seed=5)
    ok = int(e.action_space.n) == 1 and o[0, 0, 0] == 1 and o[0, 0, 2] == 0 and np.array_equal(e.render(), o)
    out = None
    for t in range(1, 40):
        out = e.step(0)
        ok &= out[1] == 0.0 and int(out[0][0, 0, 2]) == t and np.array_equal(e.render(), out[0])
        if t < 39:
            ok &= not out[2]
    check("A", bool(ok) and out[2] and not out[3] and out[4].get("died") is False,
          f"one action, frames advance 0..39, reward 0, terminated at frame 39 with died {out[4].get('died')}")

    def run(seed, acts):
        env = W.WatchEnv()
        o, _ = env.reset(seed=seed)
        fs = [o.copy()]
        for a in acts:
            fs.append(env.step(a)[0].copy())
        return np.stack(fs)
    check("B", np.array_equal(run(9, [0] * 10), run(9, [5, -3, 0, 99, 1, 2, 3, 4, 5, 6])),
          "the same seed shows the same frames whatever action is given")

    seen = set()
    for s in range(30):
        env = W.WatchEnv()
        o, _ = env.reset(seed=s)
        seen.add((int(o[0, 0, 0]), int(o[0, 0, 1])))
    check("C", all(tag == 1 for tag, _ in seen) and len(seen) >= 4,
          f"train mode shows possible training clips only (tags {sorted({t for t, _ in seen})}), {len(seen)} distinct of 6")

    p = W.WatchEnv(mode="probe")
    seq, good = [], True
    for k in range(6):
        o, _ = p.reset(seed=123 + k)
        c = p.current
        exp_tag = 2 if k % 2 == 0 else 3
        good &= int(o[0, 0, 0]) == exp_tag and int(o[0, 0, 1]) == k // 2 and c["pair"] == k // 2 \
            and c["variant"] == ("possible" if k % 2 == 0 else "impossible") \
            and c["event"] == ["solidity", "support", "gravity"][k // 2] and c["onset"] == [11, 1, 1][k // 2]
        seq.append((c["pair"], c["variant"]))
    check("D", good, f"probe order {seq}")

    refused = 0
    del os.environ["DEVWORLD_CLIPS"]
    try:
        W.WatchEnv()
    except ValueError:
        refused += 1
    try:
        W.WatchEnv(clips=path, mode="bogus")
    except ValueError:
        refused += 1
    check("E", refused == 2, f"refused without a clip set and with an unknown mode ({refused} of 2)")
    print(f"[watch-env] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
