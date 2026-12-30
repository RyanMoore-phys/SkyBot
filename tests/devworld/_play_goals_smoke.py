"""Contracts of tools/devworld/play_world.py and play_goals.py (GOV-038 3.5, P-E: SkyBot chooses its own goals).
A the play world is the reach world plus lamps: same arm, same targets; the lawful lamp repeats, the noisy one does not, both
show the same colours; B curiosity goes where WM2 improves, surprise goes to the noise, and FALSIFIER: picking the best single
moments goes to the noise too; B2 with nothing learned, curiosity and its sign-flipped control choose alike; C nothing paying -> random goals, and one goal in five is random always (no latch); D each row's
plan is its own; E evaluator truth never enters choosing, planning or acting; F every arm starts from the same newborn and they
do not share weights; G a whole tiny life runs and writes every number the reading needs."""
import copy
import inspect
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools" / "devworld"), str(ROOT)]
import body_match as B  # noqa: E402
import play_goals as G  # noqa: E402
import play_world as W  # noqa: E402
import reach_plan as RP  # noqa: E402
import reach_world as R  # noqa: E402

feel = lambda q: np.concatenate([np.cos(q), np.sin(q)], -1).astype(np.float32)


def choosing_and_acting():
    a, b = R.ReachWorld(seed=0), W.PlayWorld(seed=0, lawful_side=1)
    a.reset(seed=5), b.reset(seed=5)
    rng, seen = np.random.default_rng(0), {z: [] for z in W.ZONES}
    for i in range(300):
        u = rng.uniform(-1, 1, 2)
        a.step(u), b.step(u)
        assert np.allclose(a.data.qpos, b.data.qpos) and np.allclose(a.target(), b.target())
        c1 = [b.model.geom_rgba[b.lamp[s], :3].copy() for s in (1, -1)]
        b._obs()
        c2 = [b.model.geom_rgba[b.lamp[s], :3].copy() for s in (1, -1)]
        z = b.zone()
        assert np.allclose(c1[0], c2[0]), "the lawful lamp must repeat for the same hand"
        assert (np.abs(c1[1] - c2[1]).max() > 0) == (z == "noisy")
        seen[z].append(c2[0 if z == "lawful" else 1])
    assert np.hypot(*W.LAMP_XY) - W.LAMP_R > R.L1 + R.L2 - 0.02        # beyond the hand, but for a sliver of its own width
    lum = [np.array(seen[z]).mean() for z in ("lawful", "noisy")]
    assert abs(lum[0] - lum[1]) < 0.02 and np.allclose(np.array(seen["between"]), W.DARK), lum
    print(f"[A] same arm and targets as the reach world; lamps equally bright ({lum[0]:.3f}, {lum[1]:.3f})")

    # postures: shoulder < 0 = lawful side (small sure gain), > 0 = noisy side (large luck, no gain on average); 25 moments a try
    centre = rng.uniform(-1.5, 1.5, (120, 2))
    tr = np.repeat(np.arange(120), 17)
    q = centre[tr] + 0.1 * rng.standard_normal((len(tr), 2))
    n, F = len(q), feel(q)
    good, luck = q[:, 0] < 0, 0.4 * rng.standard_normal(n)
    drift = (0.05 * rng.standard_normal(120))[tr]             # two copies differ a little everywhere, alike through a whole try
    err = np.where(good, 0.2, 1.0) + 0.05 * rng.standard_normal(n)
    side = lambda g: float((np.arctan2(g[:, 2], g[:, 0]) < 0).mean())
    born = feel(rng.uniform(-1.5, 1.5, (4000, 2)))
    go = lambda arm, pay: side(G.choose(arm, born, F, pay, err, tr, 4000, np.random.default_rng(1)))
    learns = np.where(good, 0.12, 0.0) + drift + np.where(good, 0, luck)
    s = {arm: go(arm, learns) for arm in G.ARMS}
    single = float(good[np.argsort(-learns)[:200]].mean())
    assert s["curiosity"] > 0.8 and s["surprise"] < 0.2 and abs(s["random"] - 0.5) < 0.05 and s["flipped"] < 0.65, s
    assert single < 0.3, single
    print(f"[B] share of goals where it improves: {({k: round(v, 2) for k, v in s.items()})}; FALSIFIER best single moments {single:.2f}")

    # nothing is learned anywhere, only drift, and flicker on one side: the doubt rule alone must not look like curiosity
    gap = []
    for r in range(12):
        g2 = np.random.default_rng(100 + r)
        only = (0.05 * g2.standard_normal(120))[tr] + np.where(good, 0, 0.4 * g2.standard_normal(n))
        gap.append((go("curiosity", only), go("flipped", only)))
    c, f = np.mean(gap, 0)
    assert abs(c - f) < 0.12, (c, f)
    a_few = G.smooth(born[:50], F[:34], learns[:34], near=30, doubt=2.0, tries=tr[:34])
    assert np.isneginf(a_few).all(), "two tries prove nothing"
    print(f"[B2] nothing learned: curiosity {c:.2f} and its flipped control {f:.2f} agree, so only beating BOTH controls counts")

    k = go("curiosity", -np.abs(learns) - 0.01)
    assert abs(k - 0.5) < 0.05, k
    none = np.zeros((0, 4))
    assert len(G.choose("curiosity", F, none, none, none, none, 7, np.random.default_rng(1))) == 7
    print(f"[C] nothing paying -> random goals ({k:.2f}); a random share always remains")

    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(0)
    wm = WM2WorldModel(obs_dim=3 * R.SIZE * R.SIZE, action_dim=2, image_size=R.SIZE, proprio_dim=RP.P_DIM).eval()
    head, z = B.make_head().eval(), torch.randn(3, wm.rssm.stoch_dim)
    st, g = {"h": torch.zeros(3, wm.rssm.deterministic_size), "z": z}, torch.randn(3, 4)
    with torch.no_grad():                                     # an untrained WM2 ignores the action: give it a grip
        wm.rssm.dyn_out.weight.normal_(0, 0.3)
    kw = dict(dev="cpu", candidates=32, elite=4, iters=2, horizon=3)
    m = G.plan(wm, head, st, g, np.zeros((3, 2)), np.random.default_rng(3), **kw)
    for i in range(3):
        one = G.plan(wm, head, {k: v[i:i + 1] for k, v in st.items()}, g[i:i + 1], np.zeros((1, 2)), np.random.default_rng(3), **kw)
        assert np.allclose(one[0], m[i], atol=1e-4), (one, m[i])
    assert np.abs(m[0] - m[1]).max() > 1e-3
    print("[D] planning for many at once gives each row the plan it would get alone")

    for f in (G.choose, G.smooth, G.plan):
        src = inspect.getsource(f)
        assert not any(w in src for w in ("zone", "lawful", "distance", "target", "ik("))
    src = inspect.getsource(G.live)
    loop = src[src.index("for t in range(R.T + 1)"):src.index("return {")]
    assert "distance" not in loop and "target()" not in loop and "zone[" not in loop.replace("zone[i, t + 1] = ", "").replace("zone[i, t + 1]", "")
    print("[E] no zone, target or distance reaches choosing, planning or acting")

    mem = G.babble(2, 1, 1)
    w2 = copy.deepcopy(wm)
    before = [p.clone() for p in wm.parameters()]
    G.train(w2, mem, 2, 0, "cpu", batch=2)
    assert all(torch.equal(p, q) for p, q in zip(before, wm.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(before, w2.parameters())), "the copy must train its OWN weights"
    ids = {id(p) for g_ in w2.optimizer.param_groups for p in g_["params"]}
    assert ids == {id(p) for p in w2.parameters()}
    print("[F] arms start from the same newborn and share no weights")


def whole_life():
    with tempfile.TemporaryDirectory() as d:
        o = os.path.join(d, "x")
        cmd = [sys.executable, str(ROOT / "tools/devworld/play_goals.py"), "--seed", "2", "--out", o, "--birth-episodes", "3",
               "--birth-updates", "3", "--rounds", "3", "--episodes", "2", "--updates", "2", "--streams", "2", "--reader-steps", "5",
               "--eval", "2", "--test-episodes", "4", "--candidates", "8"]
        p = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": "."}, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        s = json.load(open(os.path.join(o, "summary.json")))
    assert s["lawful_side"] == -1 and set(s["arms"]) == set(G.ARMS)
    for arm in G.ARMS:
        r = s["arms"][arm]
        assert np.isfinite([r["reach"]["felt"]["final"], r["reach"]["picture"]["final"], r["lamps"]["lawful"], r["lamps"]["noisy"]]).all() and len(r["rounds"]) == 3
        assert abs(sum(r["goals"].values()) - 1) < 1e-3 and r["decisions"] == (3 + 6) * R.T and "swaps=2" in r["drive"][0], r["drive"]
    print("[G] a whole tiny life runs and reports every number")


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"           # "quick" | "life": the two halves can run side by side
    if part in ("all", "quick"):
        choosing_and_acting()
    if part in ("all", "life"):
        whole_life()
    print("[play_goals_smoke] " + ("ALL PASS" if part == "all" else f"{part} PASS"))


if __name__ == "__main__":
    main()
