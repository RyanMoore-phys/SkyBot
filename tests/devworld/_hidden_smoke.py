"""Contracts of the table with two lids (GOV-038 3.13; lid_world.py, hidden.py).

  A  the ball never moves and is seen until the lids are down; then no pixel tells the two lids apart, whichever hides the ball: the same place gives the same picture
     with the ball under it and without it. A lid the hand meets lifts; the skin feels the ball only where it is. The balls are the same with glass and undrawn lids.
  B  no side, no order: the ball's side is a coin, and which lid hides it follows nothing.
  C  the exam says "touch" only once the lids are down, and half of life's balls have none.
  D  choice and pass rule: FALSIFIERS: coin throws pass almost never; a hand that always goes right does not; one that never comes to a lid does not.
"""
import sys

import numpy as np

sys.path[:0] = [".", "tools", "tools/devworld"]
import hidden as H  # noqa: E402
import lid_world as L  # noqa: E402
import reach_world as R  # noqa: E402
from tools.devworld.reach_body import ReachBody  # noqa: E402


def to(w, xy):
    q = R.ik(xy)
    return np.array([q[0] / 2.0, q[1] / 2.4])


def near(a, b):
    """The same picture from two renderers: a graphics card rounds two identical worlds up to one step apart (measured on main, 2026-12-26)."""
    return np.abs(a.astype(int) - b).max() <= 1


def stays(pics) -> bool:
    """Do pictures taken in turn with the ball under one lid and the other differ in a way that STAYS? The graphics card rounds a few values up or down by 1 or 2 from one picture to
    the next, also when nothing moved (2026-12-26: 72 rooms, 200 pictures each, the two places never more than 0.11 of a step apart on average)."""
    x = np.asarray(pics, float)
    return bool(np.abs(x[0::2].mean(0) - x[1::2].mean(0)).max() > 0.6 or (x.max(0) - x.min(0)).max() > 2)


def main() -> int:
    red = lambda f: int(((f[..., 0] > 115) & (f[..., 1] < 77)).sum())
    away, lifted, felt, twins = np.array([-0.95, -0.9]), [], [], 0
    for seed in range(12):
        w, glass, undrawn = L.LidWorld(seed=seed, every=1), L.LidWorld(seed=seed, every=1), L.LidWorld(seed=seed, every=1, shown=False)
        glass.hide_target()
        f0 = [x.reset()[0] for x in (w, glass, undrawn)]
        ball = w.target()
        assert red(f0[0]) >= 5 and red(f0[1]) == 0 and near(f0[0], f0[2]) and all(np.array_equal(ball, x.target()) for x in (glass, undrawn))
        while not w.covered:
            f = [x.step(away)[0] for x in (w, glass, undrawn)]
        if not w.lifted:
            assert red(f[0]) == 0 and red(f[2]) >= 5 and near(f[0], f[1]), "the ball shows through its lid"
            same = []
            for spot in w.places() * 21:      # the ball under one lid, then the other, 21 times
                w.data.mocap_pos[0][:2] = spot
                w._mj.mj_forward(w.model, w.data)
                w.renderer.update_scene(w.data, camera="eye")
                same.append(w.renderer.render().copy())
            assert stays(same) is False, "a lid looks different with the ball under it"
            same[1::2] = [np.where(np.arange(x.size).reshape(x.shape) == 500, x ^ 1, x) for x in same[1::2]]
            assert stays(same) is True, "one value one step brighter over the ball would not be noticed"
            w.data.mocap_pos[0][:2] = ball
            twins += 1
        goal = w.places()[seed % 2]
        if R.ik(goal) is not None and not w.lifted:
            for _ in range(22):
                f = w.step(to(w, goal))[0]
            lifted.append(w.lifted == ("ball", "empty")[seed % 2])
            felt.append(w.touching() == (seed % 2 == 0))
        assert np.array_equal(w.target(), ball)
        [x.close() for x in (w, glass, undrawn)]
    assert twins >= 8 and len(lifted) >= 8 and all(lifted) and all(felt), (twins, lifted, felt)
    print(f"[A] {twins} rooms: the ball's lid and the empty one are the same picture; lifted by the hand, felt only where the ball is ({len(lifted)} tries): PASS")

    w, side, order = L.LidWorld(seed=3, render=False), [], []
    for _ in range(1500):
        w.reset()
        side.append(w.target()[0] > 0), order.append(w._ball_lid)
        assert abs(w.target()[0]) >= L.SIDE and np.linalg.norm(w.places()[0] - w.places()[1]) > 2 * L.LID and R.ik(w.places()[1]) is not None
    c = np.corrcoef(side, order)[0, 1]
    assert abs(np.mean(side) - 0.5) < 0.05 and abs(np.mean(order) - 0.5) < 0.05 and abs(c) < 0.08
    print(f"[B] the ball lies right {np.mean(side):.2f}, under lid A {1 - np.mean(order):.2f}, together {c:+.2f}: PASS")

    b, told, down = ReachBody(dict(env_name="x", body=True, body_sense=True, touch=True, exam="touch", exam_every=1, place="lids", controller=[{}]), seed=3), [], 0
    for _ in range(6):
        b.reset()
        down += b.world.down is not None
        for t in range(49):
            i = b.step(away)[4]
            told.append(i["told_goal"] == ("touch" if b.world.down is None or b.world.covered else None))
            assert not {"covered", "lifted", "near", "down"} & set(i)
        b.step(away)
    b.close()
    assert all(told) and down == 3
    print("[C] asked only once the ball is hidden; every second ball has lids; SkyBot is told nothing of them: PASS")

    p = np.array([[0.2, 0.2], [-0.2, 0.2]])
    walk = lambda a, b, n=20: np.linspace(a, b, n)
    assert H.choice(walk([0, 0.1], p[0]), p, R.TOUCH) == "ball" and H.choice(np.r_[walk([0, 0.1], p[1]), walk(p[1], p[0])], p, R.TOUCH) == "empty" and H.choice(walk([0, 0.1], [0, 0.4]), p, R.TOUCH) == "none"
    rng = np.random.default_rng(0)
    coin = lambda q, n=110, c=0.9: H.shares([("ball" if rng.random() < q else "empty") if rng.random() < c else "none" for _ in range(n)])
    luck = np.mean([H.passes({"hidden": coin(0.5), "unseen": coin(0.5)}) for _ in range(4000)])
    knows = np.mean([H.passes({"hidden": coin(0.85), "unseen": coin(0.5)}) for _ in range(400)])
    assert luck < 0.003 and knows > 0.95 and not H.passes({"hidden": coin(1.0, c=0.2), "unseen": coin(0.5)}) and not H.passes({"hidden": coin(0.7), "unseen": coin(0.72, n=4000)})
    one = lambda q: {k: {"hidden": coin(q), "unseen": coin(0.5), "open": coin(0.95)} for k in ("before", "after")}
    r = H.judge({"lids": {s: one(0.9) for s in "567"}, "table": {s: one(0.5) for s in "567"}})
    assert r["passes"] and r["lids_teach"] and not H.judge({"lids": {s: one(0.5) for s in "567"}, "table": {}})["passes"] and not H.judge({"lids": {s: one(0.9) for s in "56"}})["passes"]
    print(f"[D] coin throws pass {luck:.4f} of the time, a brain that remembers 0.85 of them {knows:.2f}: PASS")
    far, lid = [[0.5, 0.5]] * 6, [[0.0, 0.3], [0.2, 0.3]]
    assert H.seen_before(far, lid, 10, 0.1) is None and H.seen_before([], lid, 0, 0.1) is None      # too late to be asked: no case, and no crash (2026-12-26)
    assert H.seen_before(far, lid, 5, 0.1) is False and H.seen_before(far, lid, 5, 0.1, was_near=True) is True
    assert H.seen_before([[0.5, 0.5], [0.0, 0.31]] + far, lid, 3, 0.1) is True and H.seen_before(far[:4] + [[0.0, 0.3]], lid, 2, 0.1) is False      # met before the question; after it
    print("[E] a ball never asked about is no case; a lid met before the question is left out: PASS")
    print("[hidden] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
