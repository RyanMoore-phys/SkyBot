"""SkyBot acts by imagining, in its own loop (policy/body_planner.py; GOV-038 3.8).

A-D use a stand-in world whose slots carry the posture and whose imagination is right, so only the planner is on trial:
  A  newborn it only moves at random, held; then it plans; one goal in five stays random; the brain's own random numbers are untouched.
  B  it learns to read its posture and gets where it wants, its own goals and told ones. FALSIFIERS: a body sense that belongs to other
     moments, and an imagination that ignores the movement: neither gets there.
  B2 WM2 learns too, so what a posture LOOKS like changes all life long. Learning from clips as they look now, it still reaches;
     FALSIFIER: learning from notes of how they looked then (the first version, 2026-12-23: 0.35 m, GOV-038 3.8.1), it does not.
  C  an episode's end clears the aim; a told goal lasts the episode and is never remembered into the next.
  D  saved and loaded it goes on as the same planner.
  E  from_config: off by default; refuses buttons, options, the RSSM and a missing body sense.
  F  touch (GOV-038 3.9): only told "touch", it finds a ball it sees, somewhere new every episode. FALSIFIERS: a ball it cannot see; a touch
     sense that belongs to other moments. Off, the planner moves and learns exactly as it did (a second reader draws nothing from it).
     Saved and loaded it keeps the sense; a posture told after a touch is a posture again.
  G  a young touch reader beside the old one (GOV-038 3.9.15): it takes over only if it tells the newest touches better, never on moments the touch
     reader steered; the loser goes and another is born, so nobody waits for ever. FALSIFIER: a young one taught another moment's touches never wins.
     Raising it moves nothing else, and the replaced first reader goes on exactly as in a life without a young one. Saved and loaded, all of it stays.
Run: PYTHONPATH=. python tests/policy/_body_planner_smoke.py [posture|touch|young]      (the parts share nothing: run them side by side)
"""
import copy
import multiprocessing as mp
import os
import sys
import types

import numpy as np
import torch

from developmental_ai.policy.body_planner import BodyPlanner, angle_gap, from_config

K, D = 5, 64


def feel_of(q):
    return np.concatenate([np.cos(q), np.sin(q)], -1).astype(np.float32)


class Core:
    """Slots = a fixed random picture of the posture q; imagining moves q a quarter of the way to the commanded posture (2 rad x a)."""

    def __init__(self, blind=False):
        g = torch.Generator().manual_seed(0)
        self.M, self.blind = torch.randn(4, K * D, generator=g), blind
        self.M0, self.M1 = self.M, torch.randn(4, K * D, generator=g)

    def grow(self, x):
        """WM2 has learned: the same posture now looks different."""
        self.M = np.cos(x) * self.M0 + np.sin(x) * self.M1

    def z(self, q):
        q = torch.as_tensor(q, dtype=torch.float32)
        return torch.cat([torch.cos(q), torch.sin(q)], -1) @ self.M

    def slots_of(self, st):
        return st["z"].view(-1, K, D)

    def imagine_step(self, st, a):
        q = st["q"] if self.blind else st["q"] + 0.25 * (2 * a - st["q"])
        return {"q": q, "z": self.z(q)}


def live(steps=1000, wrong=False, blind=False, told=False, seed=0, p=None, ends=50, grow=0.0, notes=False):
    core, n = Core(blind), 2
    p = p or BodyPlanner(2, n, "cpu", slot_dim=D, seed=seed, birth=600, candidates=64, learn_steps=24)
    past = []
    rng = np.random.default_rng(seed)
    q, ask, acts = np.zeros((n, 2)), None, []
    for t in range(steps):
        st = {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)}
        a = p.act(core, st)
        assert a.shape == (n, 2) and np.abs(a).max() <= 1
        acts.append(a)
        q = q + 0.25 * (2 * a - q)
        end = t % ends == ends - 1
        if t % ends == 0:
            ask = feel_of(rng.uniform(-1.5, 1.5, (n, 2))) if told and t > steps // 2 else None
        f = feel_of(rng.uniform(-1.8, 1.8, q.shape)) if wrong else feel_of(q)
        f = np.concatenate([f, np.zeros((n, 9), np.float32)], 1)   # the whole body vector: posture first, nothing touched
        p.observe(core, {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)}, torch.as_tensor(f), [end] * n,
                  None if ask is None or end else list(ask))
        past.append((q.copy(), core.z(q), f))
        if t % 8 == 7 and t > 40:                                 # WM2 replays clips of 16 moments out of everything lived
            core.grow(grow * t / steps)
            w = rng.integers(0, t - 16, 8)
            ix = w[:, None] + np.arange(16)
            Q, S, Fl = (np.stack([np.asarray(x[k]) for x in past]) for k in range(3))
            z = torch.as_tensor(S[ix, 0]) if notes else core.z(Q[ix, 0].reshape(-1, 2))
            p.lesson(z.reshape(8, 16, K, D), torch.as_tensor(Fl[ix, 0]))
        if end:
            q = np.zeros((n, 2))
    return p, np.stack(acts)


class Room(Core):
    """The stand-in world with a ball at a posture `b`: the slots show the arm in some places and the ball in others."""

    def __init__(self, glass=False):
        super().__init__()
        self.N, self.glass = torch.randn(4, K * D, generator=torch.Generator().manual_seed(5)), glass

    def see(self, q, b):
        q, b = torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)
        ball = torch.cat([torch.cos(b), torch.sin(b)], -1) @ self.N
        return self.z(q) + (0 if self.glass else 1) * ball

    def imagine_step(self, st, a):
        q = st["q"] + 0.25 * (2 * a - st["q"])
        return {"q": q, "b": st["b"], "z": self.see(q, st["b"])}


def touch_life(glass=False, wrong=False, steps=1500, seed=0):
    """Final gap between hand and ball (rad, worst joint) in the episodes it was told "touch", and the planner."""
    core, n, rng = Room(glass), 2, np.random.default_rng(seed)
    p = BodyPlanner(2, n, "cpu", slot_dim=D, seed=seed, birth=600, candidates=64, learn_steps=12, touch=6)
    q, past, ends, near = np.zeros((n, 2)), [], [], 0.35
    for t in range(steps):
        if t % 30 == 0:
            b, ask = rng.uniform(-1.4, 1.4, (n, 2)), t >= steps * 2 // 3
        st = {"q": torch.as_tensor(q, dtype=torch.float32), "b": torch.as_tensor(b, dtype=torch.float32), "z": core.see(q, b)}
        q = q + 0.25 * (2 * p.act(core, st) - q)
        end, hit = t % 30 == 29, np.abs(q - b).max(1) < near
        f = np.zeros((n, 13), np.float32)
        f[:, :4], f[:, 6] = feel_of(q), (rng.random(n) < 0.06) if wrong else hit
        s1 = {"q": torch.as_tensor(q, dtype=torch.float32), "b": torch.as_tensor(b, dtype=torch.float32), "z": core.see(q, b)}
        p.observe(core, s1, torch.as_tensor(f), [end] * n, ["touch"] * n if ask and not end else None)
        past.append((s1["z"].numpy(), f))
        if t % 4 == 3 and t > 40:
            ix = rng.integers(0, t - 16, 8)[:, None] + np.arange(16)
            Z, Fl = (np.stack([x[k] for x in past[:t]]) for k in range(2)) if t % 40 == 3 or t < 44 else (Z, Fl)
            ix = np.minimum(ix, len(Z) - 1)
            p.lesson(torch.as_tensor(Z[ix, 0]).reshape(8, 16, K, D), torch.as_tensor(Fl[ix, 0]))
        if end:
            if ask:
                ends += np.abs(q - b).max(1).tolist()
            q = np.zeros((n, 2))
    return float(np.mean(ends)), p


def touch() -> int:
    from developmental_ai.policy.body_planner import rank_score
    hit, x = np.array([1, 0, 1, 0, 0], bool), np.array([.9, .1, .4, .4, .2])
    pairs = np.mean([(a > b) + 0.5 * (a == b) for a in x[hit] for b in x[~hit]])
    assert rank_score([.3] * 5, hit) == rank_score([.3] * 5, ~hit) == 0.5 and abs(rank_score(x, hit) - pairs) < 1e-12, "tied readings must not be ranked by their order"
    ok, ask = dict(wm=types.SimpleNamespace(proprio_dim=13, rssm=types.SimpleNamespace(D=64)), wm_kind="wm2", discrete=False, options=False,
                   action_dim=2, n=2, device="cpu"), feel_of(np.array([1.0, -1.0]))
    (good, p), (glass, g), (wrong, _) = touch_life(), touch_life(glass=True), touch_life(wrong=True)
    s = p.stats()
    assert good < 0.5 and glass > 2 * good and wrong > 2 * good and s["told"] > 900 and s["touched"] > 50, (good, glass, wrong, s)
    assert s["touch_seen"] > 0.75 and s["touch_seen"] > g.stats()["touch_seen"] + 0.05, (s, g.stats())
    n = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, touch=6)
    n.load_state_dict(p.state_dict())
    x = torch.randn(4, K, D)
    assert torch.equal(p.skin(x), n.skin(x)) and n.touched == p.touched
    off = BodyPlanner(2, 2, "cpu", slot_dim=D)                    # lived with the sense switched off for a while: nothing learned is lost
    off.load_state_dict(p.state_dict())
    n = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, touch=6)
    n.load_state_dict(off.state_dict())
    assert off.skin is None and torch.equal(p.skin(x), n.skin(x)) and n.touched == p.touched
    n.load_state_dict(BodyPlanner(2, 2, "cpu", slot_dim=D).state_dict())      # a brain from before it had touch
    core, st, f = Room(), {"q": torch.zeros(2, 2), "b": torch.ones(2, 2), "z": Room().see(np.zeros((2, 2)), np.ones((2, 2)))}, torch.zeros(2, 13)
    f[:, :2] = 1.0
    p.observe(core, st, f, [False, False], ["touch", None])
    was = p.want[0]
    p.act(core, st)
    p.observe(core, st, f, [False, False], [ask, None])
    assert was == "touch" and p.want[0] == "posture" and p.kind[0] == "told"
    p.observe(core, st, f, [True, False], ["touch", None])
    assert p.kind[0] == "random" and p.want[0] == "posture"
    for bad in (lambda: BodyPlanner(2, 2, "cpu").observe(core, st, f, [False] * 2, ["touch", None]), lambda: BodyPlanner(2, 2, "cpu", touch=2),
                lambda: from_config({"body_planner": {"enabled": True, "touch": 13}}, **ok)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("not refused")
    same = [live(700, told=True, p=BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, birth=300, candidates=64, touch=k)) for k in (-1, 6)]
    assert np.array_equal(same[0][1], same[1][1]) and same[0][0].skin is None and "touched" not in same[0][0].stats()
    assert all(torch.equal(a, b) for a, b in zip(same[0][0].reader.state_dict().values(), same[1][0].reader.state_dict().values()))
    print(f"[F] told only \"touch\", it ends {good:.2f} rad from a ball it sees; falsifiers: a glass ball {glass:.2f}, another moment's touch {wrong:.2f}; "
          f"a touch looks like one {s['touch_seen']:.2f} (glass {g.stats()['touch_seen']:.2f}); the posture side is unchanged to the last bit: PASS")
    return 0


def raise_young(teach=600, age=0, elder=False, spoil=False, stuck=None, force=None, seed=0):
    """Lessons and moments of the stand-in room, the same for every planner. `stuck`: from this lesson on the old reader learns nothing more."""
    torch.set_num_threads(2)
    core, rng = Room(), np.random.default_rng(seed)
    p = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, touch=6, touch_young=age, touch_elder=elder)
    before = torch.get_rng_state()

    def moments(n):
        q, b = rng.uniform(-1.5, 1.5, (n, 2)), rng.uniform(-1.4, 1.4, (n, 2))
        near = rng.random(n) < 0.3
        q[near] = b[near] + rng.uniform(-0.3, 0.3, (int(near.sum()), 2))
        f = np.zeros((n, 13), np.float32)
        f[:, :4], f[:, 6] = feel_of(q), np.abs(q - b).max(1) < 0.35
        return q, b, core.see(q, b), torch.as_tensor(f)
    for k in range(teach):
        q, b, z, f = moments(64)
        if k == stuck:
            p.skin_opt.param_groups[0]["lr"] = 0.0
        if spoil and p.young:                                          # the young one alone is taught another moment's touches
            p._touch_steps = lambda net, opt, g: None
            p.lesson(z.reshape(4, 16, K, D), f.reshape(4, 16, 13))
            del p._touch_steps
            good = p.S
            p._touch_steps(p.skin, p.skin_opt, p.skin_rng)
            p.S = good[torch.as_tensor(np.random.default_rng(k).permutation(len(good)))]
            p._touch_steps(p.young["net"], p.young["opt"], p.young["rng"])
            p.S = good
        else:
            if k == force:                                        # a healthy old reader would keep its place
                p.young["age"], p.trial = p.young_age, [(0.0, 1.0, True)] * 20 + [(1.0, 0.0, False)] * 20
            p.lesson(z.reshape(4, 16, K, D), f.reshape(4, 16, 13))
        q, b, z, f = moments(2)
        p.observe(core, {"q": torch.as_tensor(q), "b": torch.as_tensor(b), "z": z}, f, [False, False], None)
    assert torch.equal(before, torch.get_rng_state()), "raising it moved the brain's random numbers"
    return p


def young() -> int:
    same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    with mp.get_context("spawn").Pool(5) as pool:
        plain, on, bad, e, well = [x.get() for x in [pool.apply_async(raise_young, kwds=k) for k in (
            {}, dict(age=200, stuck=12), dict(age=100, spoil=True), dict(age=100, elder=True, force=150), dict(age=60))]]
    assert plain.young is None and "young_tried" not in plain.stats() and "raising" not in plain.state_dict()
    s, t = on.stats(), bad.stats()
    assert on.trials[0]["took"] and 0.6 < on.trials[0]["old"] < on.trials[0]["young"] - 0.03 and s["touch_seen"] > 0.9, (s, on.trials)
    assert on.trials[0]["at"] >= 400, "compared before the young one was as old as a young one is"
    assert t["young_tried"] >= 2 and t["young_took"] == 0 and same(bad.skin, plain.skin) and bad.born == t["young_tried"] + 1, (t, bad.trials)
    assert len(well.trials) >= 5 and not any(x["took"] for x in well.trials) and same(well.skin, plain.skin), well.trials      # a healthy old one stays
    # the replaced first reader, and the posture reader, against a life with no young one: the same clips, the same lessons, to the last bit
    assert e.elder is not None and e.stats()["young_took"] >= 1 and e.trials[0]["took"] and same(e.elder["net"], plain.skin) and not same(e.skin, plain.skin), e.trials
    assert same(e.reader, plain.reader) and np.array_equal(e.Y, plain.Y) and e.rng.random() == plain.rng.random()
    e.trial = [(0.1, 0.2, True)]
    # steered moments are no proof; too few touches: it waits and goes on learning, and with enough of them it is settled
    p = raise_young(teach=40, age=30)
    assert p.born == 1 and p.young["age"] < 12, "born with the old one"
    p.trial, p.young["age"], core, f = [], p.young_age, Room(), torch.zeros(2, 13)
    f[:, :2], f[:, 6] = 1.0, 1.0
    st = {"q": torch.zeros(2, 2), "b": torch.zeros(2, 2), "z": core.see(np.zeros((2, 2)), np.zeros((2, 2)))}
    p.age[:], p.kind, p.want = 10, ["told", "own"], ["touch", "posture"]
    p.observe(core, st, f, [False, False], ["touch", None])
    assert len(p.trial) == 1
    p.trial = [(0.0, 1.0, True)] * 19 + [(1.0, 0.0, False)] * 50
    p._compare()
    assert not p.trials and p.born == 1
    p.trial.append((0.0, 1.0, True))
    net = p.young["net"]
    p._compare()
    assert p.trials[0]["took"] and p.skin is net and p.born == 2 and p.trial == [] and p.young["age"] == 0 and p.elder is None
    p.young["age"] = 4 * p.young_age                              # touches never came: it does not grow old waiting
    p._compare()
    assert p.born == 3 and p.young["age"] == 0 and len(p.trials) == 1
    # saved and loaded; and lived for a while with the switch off
    n = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, touch=6, touch_young=100, touch_elder=True)
    n.load_state_dict(copy.deepcopy(e.state_dict()))
    off = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, touch=6)
    off.load_state_dict(copy.deepcopy(e.state_dict()))
    m = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, touch=6, touch_young=100, touch_elder=True)
    m.load_state_dict(copy.deepcopy(off.state_dict()))
    for x in (n, m):
        assert same(x.skin, e.skin) and same(x.elder["net"], e.elder["net"]) and same(x.young["net"], e.young["net"])
        assert x.young["age"] == e.young["age"] and x.trial == e.trial and x.trials == e.trials and x.born == e.born
        for a, b in ((x.young["opt"], e.young["opt"]), (x.elder["opt"], e.elder["opt"]), (x.skin_opt, e.skin_opt)):
            u, v = (o.state_dict()["state"] for o in (a, b))
            assert u and all(torch.equal(u[i][k], v[i][k]) for i in v for k in v[i]), "an optimizer came back as another's"
    assert off.young is None and off.elder is None and not same(e.young["net"], e.elder["net"])
    if torch.cuda.is_available():                                 # on the card a birth moves no draw either
        c = BodyPlanner(2, 2, "cuda", slot_dim=D, seed=3, touch=6, touch_young=5)
        was = torch.cuda.get_rng_state()
        c._bear()
        assert torch.equal(was, torch.cuda.get_rng_state()), "a birth moved the card's random numbers"
        print("  (on the card too)")
    for k in (dict(touch_young=5), dict(touch=6, touch_elder=True), dict(touch=6, touch_young=-1)):
        try:
            BodyPlanner(2, 2, "cpu", **k)
        except ValueError:
            continue
        raise AssertionError(f"not refused: {k}")
    print(f"[G] a stuck reader is replaced ({on.trials[0]['old']:.2f} against {on.trials[0]['young']:.2f}); falsifier, a young one taught other moments' touches: "
          f"{t['young_took']} of {t['young_tried']}; nothing else moves, the replaced one goes on to the last bit, all of it is saved: PASS")
    return 0


def paid_life(goals, steps=6000, seed=0, sign=1.0, lucky=False, every=0.0):
    """A stand-in life in which the pay is real on ONE side only (the first joint above 0.3) and pure luck, as large, on the other. Share of its aims there."""
    core, p = Core(), BodyPlanner(2, 2, "cpu", slot_dim=D, seed=seed, birth=1500, candidates=8, learn_steps=1, goals=goals)
    p.search.update(horizon=2, iters=1)
    rng, q = np.random.default_rng(seed), np.zeros((2, 2))
    for t in range(steps // 2):
        p.act(core, {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)})
        for i in range(2):                                       # the arm simply goes where it wants to be: choosing is what is asked here
            to = np.arctan2(p.goal[i, 2:], p.goal[i, :2]) if p.kind[i] == "own" else 2 * p.hold_a[i]
            q[i] += 0.4 * (to - q[i])
        good, luck = (q[:, 0] > 0.3) & (not lucky), q[:, 0] < -0.3
        pay = torch.as_tensor(np.where(good, 0.05 * sign, 0.0) + every + np.where(luck, 1.0, 0.2) * rng.normal(0, 0.3, 2))
        f = np.concatenate([feel_of(q), np.zeros((2, 9), np.float32)], 1)
        end = t % 50 == 49
        p.observe(core, {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)}, torch.as_tensor(f), [end] * 2, None, pay=pay)
        if end:
            q = np.zeros((2, 2))
    late = [np.arctan2(a[1][2], a[1][0]) > 0.3 for a in p.aims if a[0] > steps // 2]
    return float(np.mean(late)), p


def _share(kw):
    torch.set_num_threads(1)
    return paid_life(**kw)[0]


def pay() -> int:
    """[H] goals by learning progress (ASS-047 5.3)."""
    from concurrent.futures import ProcessPoolExecutor
    kinds = [dict(goals="random"), dict(goals="progress"), dict(goals="level"), dict(goals="progress", sign=-1.0), dict(goals="progress", lucky=True),
             dict(goals="progress", lucky=True, every=0.05), dict(goals="level", lucky=True, every=0.05), dict(goals="shuffled")]
    with ProcessPoolExecutor(min(15, max(2, (os.cpu_count() or 2) // 2))) as pool:
        share = np.array(list(pool.map(_share, [dict(k, seed=s) for k in kinds for s in range(3)]))).reshape(8, 3).mean(1)
    got, (turned, luck) = dict(zip(("random", "progress", "level"), share[:3].tolist())), share[3:5].tolist()
    assert got["progress"] > got["random"] + 0.15 and got["progress"] > got["level"] + 0.15, got
    shy, shy_level = share[5:7].tolist()                          # the same pay everywhere, only less certain on one side: nothing to aim at (it chose the quiet side 0.84 of the time before the review of 2026-12-26)
    assert abs(shy - got["random"]) < 0.2 and abs(shy_level - got["random"]) < 0.2, ("it shuns uncertainty instead of seeking what it learns", shy, shy_level)
    assert turned < got["random"] and abs(luck - got["random"]) < 0.2, (turned, luck, got)
    _, p = paid_life("progress", steps=3000)
    assert p.stats()["goals_by_pay"] > 0 and p.count["random"] > 0
    q = BodyPlanner(2, 2, "cpu", slot_dim=D, goals="progress")
    q.load_state_dict(p.state_dict())
    assert q.aims == p.aims and len(q.paid) == len(p.paid) and all(np.allclose(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(q.paid, p.paid))
    a, b = paid_life("random", steps=2000)[1], paid_life("random", steps=2000)[1]
    assert a.aims == b.aims and not a.paid
    try:
        paid_life("greedy", steps=2)
        raise AssertionError("an unknown way of choosing was accepted")
    except ValueError:
        pass
    print(f"[H] aims where it learns: progress {got['progress']:.2f}, random {got['random']:.2f}, levelled pay {got['level']:.2f}, shuffled {share[7]:.2f}; the same pay everywhere but noisier on one side: {shy:.2f}, levelled {shy_level:.2f}; falsifiers: pay turned round {turned:.2f}, "
          f"only luck to be had {luck:.2f}; survives a save: PASS")
    return 0


def main() -> int:
    torch.manual_seed(1)
    want = torch.rand(3)
    torch.manual_seed(1)
    p, a = live(told=True)
    assert torch.equal(torch.rand(3), want), "the planner moved the brain's random numbers"
    s = p.stats()
    first = a[:300]
    held = np.mean([(np.diff(first[:, i], axis=0) == 0).all(-1).mean() for i in range(2)])
    old, drawn = p.kind[0], []
    for _ in range(1000):
        p._choose(0)
        drawn.append(p.kind[0] == "own")
    share, p.kind[0] = float(np.mean(drawn)), old
    assert held > 0.6 and 0.75 < share < 0.85 and s["random"] >= p.birth and s["planned"] > 1000, (held, share, s)
    print(f"[A] newborn: random movements held ({held:.2f} of moments), then {share:.2f} of its own aims are postures it has felt, the rest random; other random numbers untouched: PASS")
    w, _ = live(told=True, wrong=True)
    b, _ = live(told=True, blind=True)
    sw, sb = w.stats(), b.stats()
    assert s["told_end_rad"] < 0.12 and s["own_end_rad"] < 0.12 and s["told_start_rad"] > 0.4, s
    assert sw["told_end_rad"] > 3 * s["told_end_rad"] and sb["told_end_rad"] > 3 * s["told_end_rad"], (sw, sb)
    print(f"[B] told goals {s['told_start_rad']:.2f} -> {s['told_end_rad']:.3f} rad, own {s['own_start_rad']:.2f} -> {s['own_end_rad']:.3f}; "
          f"falsifiers: another moment's feeling {sw['told_end_rad']:.2f}, an imagination blind to the movement {sb['told_end_rad']:.2f}: PASS")
    g, h = live(told=True, grow=2.0)[0].stats(), live(told=True, grow=2.0, notes=True)[0].stats()
    assert g["told_end_rad"] < 0.15 and h["told_end_rad"] > 3 * g["told_end_rad"], (g, h)
    print(f"[B2] while its eyes change: clips seen as they look now {g['told_end_rad']:.3f} rad; falsifier, old notes {h['told_end_rad']:.2f}: PASS")
    core, st, f = Core(), {"q": torch.zeros(2, 2), "z": Core().z(np.zeros((2, 2)))}, torch.as_tensor(feel_of(np.zeros((2, 2))))
    ask = feel_of(np.array([1.0, -1.0]))
    n0 = len(p.gaps["told"])
    p.observe(core, st, f, [False, False], [ask, None])
    for _ in range(60):
        p.act(core, st)
        p.observe(core, st, f, [False, False], [ask, None])
    assert p.kind[0] == "told" and p.kind[1] != "told" and len(p.gaps["told"]) == n0
    p.observe(core, st, f, [True, False], [None, None])
    assert p.kind[0] != "told" and len(p.gaps["told"]) == n0 + 1 and p.age[0] == 0 and not p.mu[0].any()
    p.age[:], p.kind = 10, ["told", "own"]
    m = p.at
    p.observe(core, st, f, [False, False], [ask, None])           # told: where it is sent is no aim of its own
    assert p.at == m + 1
    p.observe(core, st, f * 0, [False, False], [None, None])      # a crashed step: no body reading, no posture
    assert p.at == m + 1
    print("[C] a told goal lasts its episode, is read once at its end, does not outlive it and never becomes its own aim; a crashed step is no posture: PASS")
    q = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, learn_steps=24)
    q.load_state_dict(p.state_dict())
    x = torch.randn(4, K, D)
    assert torch.equal(p.reader(x), q.reader(x)) and q.lived == p.lived and q._pairs() == p._pairs()
    small, tiny = BodyPlanner(2, 2, "cpu", slot_dim=D, memory=10), BodyPlanner(2, 2, "cpu", slot_dim=D, memory=6)
    for k in range(13):                                           # a wrapped memory comes back with its NEWEST postures
        small.Y[small.at], small.at = k, (small.at + 1) % 10
    small.full = True
    tiny.load_state_dict(small.state_dict())
    assert sorted(tiny.Y[:, 0]) == [7, 8, 9, 10, 11, 12], tiny.Y[:, 0]
    q, _ = live(300, told=True, p=q, seed=4)
    assert q.stats()["told_end_rad"] < 0.15, q.stats()
    print(f"[D] loaded into a new planner it still reaches ({q.stats()['told_end_rad']:.3f} rad), with no second birth: PASS")
    wm = types.SimpleNamespace(proprio_dim=13, rssm=types.SimpleNamespace(D=64))
    on = {"body_planner": {"enabled": True}}
    ok = dict(wm=wm, wm_kind="wm2", discrete=False, options=False, action_dim=2, n=2, device="cpu")
    assert from_config({}, **ok) is None and from_config(on, **ok) is not None
    paid = {"body_planner": {"enabled": True, "goals": "progress"}}
    try:
        from_config(paid, **ok)
        raise AssertionError("goals by pay were accepted without the drive that pays")
    except ValueError:
        pass
    assert from_config(dict(paid, curiosity={"wm_progress": {"enabled": True}}), **ok).goals == "progress"
    for bad in (dict(wm_kind="rssm_v1"), dict(discrete=True), dict(options=True), dict(wm=types.SimpleNamespace(proprio_dim=0, rssm=wm.rssm)),
                dict(background=True)):
        try:
            from_config(on, **dict(ok, **bad))
        except ValueError:
            continue
        raise AssertionError(f"not refused: {bad}")
    assert abs(float(angle_gap(feel_of(np.array([3.1, 0.0])), feel_of(np.array([-3.1, 0.0])))) - (2 * np.pi - 6.2) / 2) < 1e-4
    print("[E] off by default; what it cannot do is refused: PASS")
    return 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("all", "posture", "touch", "young", "pay"):
        sys.exit(f"no such part: {what}")
    torch.set_num_threads(2)
    rc = (main() if what in ("all", "posture") else 0) or (touch() if what in ("all", "touch") else 0) or (young() if what in ("all", "young") else 0) or (pay() if what in ("all", "pay") else 0)
    print(f"[body_planner] {what.upper()} PASS")
    sys.exit(rc)
