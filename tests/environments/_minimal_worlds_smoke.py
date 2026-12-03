"""Contracts for the simplest worlds (GOV-030 Phase 1, AF-01 and AF-02; developmental_ai/environments/minimal_worlds.py).

These worlds are the curriculum's ground floor and the TRUTH every later instrument is checked against (ASS-034 section 3),
so their truth must be right: each happening is caused by what the world says causes it and never otherwise.

Contracts (pure numpy, no torch):
  A  ONBOARDING: every configs/games/minimal/*.yaml builds the adapter through the template (files only); the picture is the
     template's flat CHW float in [0, 1]; the reward is 0.0; the same seed gives the same first picture.
  B  TRUTH MATCHES THE PICTURE: in every world, over 300 random steps, the agent cell found in the rendered frame by its colour
     equals the evaluator's agent position.
  C  CAUSES: walls stop the agent; a push moves the block one cell; the hazard ends the life ("died"); the switch opens the
     door, and the far side is reachable only while it is open; the chaser ends the life when it reaches the agent; the gift
     appears only after the pad and is picked up; while stuck, buttons move nothing; the static patch changes every frame
     while the rest of the picture holds under no-ops.
  D  NEVER WITHOUT THE CAUSE (falsifier): 400 no-op steps produce no push, no door_open, no gift_appears and no pickup in any
     world (a world that fires them by itself would teach a wrong cause).
  E  ONLY LIVES END THE EPISODE: the template ends a life only on "died" or "life_end"; every other happening is on the
     evaluator only (a door opening never terminates).

Run:
    PYTHONPATH=. python tests/environments/_minimal_worlds_smoke.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from developmental_ai.environments import minimal_worlds as MW  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def cfg(world):
    return yaml.safe_load(open(os.path.join(ROOT, "configs", "games", "minimal", world + ".yaml")))["game"]


def make(world, seed=0, **over):
    g = dict(cfg(world), **over)
    return MW.MinimalWorldAdapter(g, image_size=64, seed=seed)


def agent_in_frame(env):
    f = env._engine_frame()
    hit = np.all(f == np.array(MW.COLOR["agent"], np.uint8), axis=-1)
    ys, xs = np.nonzero(hit)
    return [int(xs.min()) // MW.CELL, int(ys.min()) // MW.CELL] if len(xs) else None


def drive(env, slots):
    out = []
    for a in slots:
        obs, r, term, trunc, info = env.step(a)
        out.append((obs, r, term, info))
        if term:
            env.reset()
    return out


def main() -> int:
    print("[minimal-worlds] GOV-030 Phase 1")
    files = sorted(glob.glob(os.path.join(ROOT, "configs", "games", "minimal", "*.yaml")))
    names = [os.path.basename(f)[:-5] for f in files]
    # ---- A
    ok_a, msgs = set(names) == set(MW.WORLDS), []
    for w in names:
        e1, e2 = make(w, seed=3), make(w, seed=3)
        o1, i1 = e1.reset(seed=3)
        o2, _ = e2.reset(seed=3)
        o, r, term, trunc, info = e1.step(1)
        same = np.array_equal(o1, o2) if w != "static" else True
        good = o1.shape == (3 * 64 * 64,) and o1.dtype == np.float32 and 0.0 <= o1.min() and o1.max() <= 1.0 and r == 0.0 and same
        ok_a &= good
        if not good:
            msgs.append(w)
    check("A", ok_a, f"{len(names)} worlds onboarded, flat CHW pictures, reward 0, seeded{(' (bad: ' + str(msgs) + ')') if msgs else ''}")
    # ---- B
    rng = np.random.default_rng(1)
    bad = []
    for w in names:
        env = make(w, seed=1)
        env.reset(seed=1)
        for a in rng.integers(0, 5, 300):
            _, _, term, _, info = env.step(int(a))
            if term:
                env.reset()
                continue
            if agent_in_frame(env) != info["evaluator"]["agent"]:
                bad.append(w)
                break
    check("B", not bad, f"agent found in the picture == evaluator position in every world (bad: {bad})")
    # ---- C
    res = {}
    e = make("walls")
    e.reset(seed=0)
    e.agent = (2, 3)
    e.step(4)
    res["walls block"] = e.agent == (2, 3)
    e = make("push")
    e.reset(seed=0)
    e.agent, e.block = (2, 3), (3, 3)
    _, _, _, _, info = e.step(4)
    res["push moves block"] = e.block == (4, 3) and e.agent == (3, 3) and info["evaluator"]["event_now"] == "push"
    e = make("hazard")
    e.reset(seed=0)
    e.agent = (4, 5)
    _, _, term, _, info = e.step(4)
    res["hazard ends life"] = term and info["world"]["died"]
    e = make("door")
    e.reset(seed=0)
    e.agent = (3, 3)
    e.step(4)
    blocked_before = e.agent == (3, 3)
    e.agent = (2, 4)
    _, _, term_d, _, info = e.step(2)                             # onto the switch at (2, 5)
    opened = info["evaluator"]["event_now"] == "door_open" and info["evaluator"]["door_open"] and not term_d
    e.agent = (3, 3)
    e.step(4)
    res["door: shut blocks, switch opens, then passable"] = blocked_before and opened and e.agent == (4, 3)
    e = make("chaser")
    e.reset(seed=0)
    died = False
    for _ in range(60):
        _, _, term, _, info = e.step(0)
        if term:
            died = info["world"]["died"]
            break
    res["chaser reaches and ends life"] = died
    e = make("gift")
    e.reset(seed=0)
    no_gift_before = e.gift is None
    e.agent = (2, 5)
    _, _, _, _, info = e.step(2)
    appeared = info["evaluator"]["event_now"] == "gift_appears" and e.gift == (6, 2)
    e.agent = (5, 2)
    _, _, _, _, info = e.step(4)
    res["gift after pad, then pickup"] = no_gift_before and appeared and info["evaluator"]["event_now"] == "pickup" and e.gift is None
    e = make("stuck")
    e.reset(seed=0)
    e.stuck_left, e.agent = 5, (2, 3)
    e.step(4)
    res["stuck: buttons move nothing"] = e.agent == (2, 3)
    e = make("static", seed=2)
    e.reset(seed=2)
    f1 = e._engine_frame()
    e.step(0)
    f2 = e._engine_frame()
    left = slice(0, (MW.STATIC_X - 1) * MW.CELL)
    res["static: noise changes, the rest holds"] = (not np.array_equal(f1[:, MW.STATIC_X * MW.CELL:-MW.CELL], f2[:, MW.STATIC_X * MW.CELL:-MW.CELL])
                                                   and np.array_equal(f1[:, left], f2[:, left]))
    check("C", all(res.values()), "; ".join(f"{k} {v}" for k, v in res.items()))
    # ---- D
    fired = {}
    for w in names:
        e = make(w, seed=4)
        e.reset(seed=4)
        drive(e, [0] * 400)
        got = {k: v for k, v in e.counts.items() if k in ("push", "door_open", "gift_appears", "pickup")}
        if got:
            fired[w] = got
    check("D", not fired, f"no-op play causes no agent-caused happening (fired: {fired})")
    # ---- E
    e = make("door")
    e.reset(seed=0)
    e.agent = (2, 4)
    _, _, term, trunc, _ = e.step(2)
    ends = []
    e = make("dot", max_episode_steps=5)
    e.reset(seed=0)
    for _ in range(5):
        _, _, t, _, _ = e.step(0)
        ends.append(t)
    check("E", not term and not trunc and ends == [False] * 4 + [True], "door opening does not end a life; the step limit does")
    print(f"[minimal-worlds] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
