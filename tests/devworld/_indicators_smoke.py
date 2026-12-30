"""ASS-050: the four questions put to kept brains, tried on pretend brains whose answers are known.
A: the small measures. B: the scenes: the twin differs in the ball alone, the pushed ball in a push, act[t] led to picture t. C: pictures reach the brain colours first (the other way
round is taken in silence, and made a brain that sees 0.95 of the ball read 0.20 on 2026-12-30). D: a brain that averages its looks gathers and expects; one that keeps the last look only,
and a blind one, do neither. E: a brain that knows its own movement tells its own change and a push; one that feels its arm but does not see passes `mine` and not `outside`.
F: the scorer: one brain may miss, two may not; a blind brain that passes voids the question; a missing, foreign or differently asked record is refused. G: nothing said about places by ranks alone."""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "tools"), os.path.join(HERE, "..", "..", "tools", "devworld")]
import indicators as I  # noqa: E402


def small(x):
    x = np.moveaxis(x, -1, 1).astype(np.float32) / 255
    return x.reshape(len(x), 3, 32, 2, 32, 2).mean((3, 5))


class Pretend:
    """Slots = (the picture it holds, how much it has seen). A clear look tells much (20), a poor one little (1), and it draws faintly what it has seen little of."""

    def __init__(self, L, how):
        self.L, self.how = L, how

    def see(self, x, noise=0.0, seed=0):
        clear = small(x)
        return (clear + noise * np.random.default_rng(seed).normal(size=clear.shape), 1 if noise else 20), clear

    def start(self, n):
        return np.zeros((n, 3, 32, 32)), 0

    def step(self, z, a):
        return z

    def look(self, eye, z):
        x, tells = eye
        if self.how == "blind":
            return np.full_like(x, 0.5), 1
        if self.how == "last":
            return x, tells
        if self.how == "stubborn" and z[1] >= 20 * I.CLEAR:      # after enough clear looks it looks no more: memory, not seeing
            return z
        if self.how == "settles":                                # needs several looks at anything, however clear, and keeps the last picture only
            return x, z[1] + 1
        return (z[0] * z[1] + x * tells) / (z[1] + tells), z[1] + tells

    def draw(self, z):
        return .5 + (z[0] - .5) * z[1] / (z[1] + 3)

    def past(self, x, act):
        z = self.start(len(x))
        for t in range(x.shape[1]):
            z = self.look(self.see(x[:, t])[0], z)
        return z


class Mover(Pretend):
    """Knows what the world will show after AHEAD moments of a movement: seeing the ball or not."""

    def past(self, x, act):
        return None, 0

    def step(self, z, a):
        return a, z[1] + 1

    def draw(self, z):
        t, key = I.CLEAR - 1 + I.AHEAD, "bare" if self.how == "feels" else "x"
        if z[0] is None or self.how == "ignores":
            return small(self.L[key][:, I.CLEAR - 1])
        own = np.array_equal(z[0], self.L["act"][:, I.CLEAR])
        out = small(self.L[key][:, t]) if own else small(self.L["y"][:, -1])
        return out


def record(kind, s, **change):
    base = {"gather": .3, "expect": .3, "mine": .95, "outside": .2, "space": {"place": .8, "place_pixels": .1, "moves": .5, "dense": .2}}
    if kind == "newborn":
        base = {"gather": 0., "expect": 0., "mine": .5, "outside": 0., "space": {"place": .1, "place_pixels": .1, "moves": .5, "dense": .6}}
    if kind == "blind":
        base = {"gather": 0., "expect": 0., "mine": 1., "outside": .01, "space": {"place": .7, "place_pixels": .1, "moves": .0, "dense": .4}}
    space = {**base["space"], **change.pop("space", {})}
    more = {k: change.pop(k) for k in list(change) if k in ("life", "newborn", "kept", "open_eye", "noise")}
    r = {"life": f"/r/eye_life/{'plain' if kind == 'blind' else 'open'}/plain_s{s}", "newborn": kind == "newborn", "kept": None, "open_eye": kind != "blind", **I.ASKED}
    rows = [{"set": v, **{k: x + (.01 if v == 900 else 0) for k, x in {**base, **change}.items() if k != "space"}, "space": space} for v in I.SETS]
    return {**r, **more, "sets": rows}


def read(change=None, leave=()):
    with tempfile.TemporaryDirectory() as t:
        for kind, seeds in (("open", I.SEEDS), ("newborn", I.SEEDS), ("blind", (22, 24))):
            for s in seeds:
                if f"{kind}_s{s}" not in leave:
                    json.dump(record(kind, s, **json.loads(json.dumps((change or {}).get(f"{kind}_s{s}", {})))), open(f"{t}/{kind}_s{s}.json", "w"))
        return I.score(t)


def refused(f):
    try:
        f()
    except (SystemExit, ValueError):
        return True
    return False


def main():
    d = np.zeros((2, 3, 4, 4))
    d[:, 0, 1, 1] = 1
    assert I.along(d, 0 * d, d) == 1 and I.along(0 * d, 0 * d, d) == 0
    assert I.auc([2, 3], [0, 1]) == 1 and I.auc([1, 1], [1, 1]) == .5 and I.auc([0], [1]) == 0
    assert abs(I.follow([1, 4, 9, 16], [1, 2, 3, 4]) - 1) < 1e-9 and I.follow([1, 1, 1], [1, 2, 3]) == 0
    z = np.random.default_rng(0).normal(size=100000)
    assert abs(I.dense(z) - .637) < .01 and I.dense(np.eye(100)[0]) < .011
    print("A PASS")

    w = I.world()
    L = I.lives(w, 5, 16)
    end = I.CLEAR - 1 + I.AHEAD
    ball = np.abs(L["x"].astype(int) - L["bare"]).sum(-1) > 30
    other = np.abs(L["twin"].astype(int) - L["bare"]).sum(-1) > 30
    assert (np.abs(L["x"].astype(int) - L["twin"]).sum(-1)[~(ball | other)] <= 30).all() and not (ball & other).any(), "the twin differs in more than the ball, or its ball overlaps"
    push = (np.abs(L["nudged"].astype(int) - L["x"][:, end]).sum(-1) > 30).sum((1, 2))
    assert (push > 0).all() and (push < 2 * ball[:, end].sum((1, 2)) + 5).all()
    assert not L["act"][:, 0].any() and (np.abs(L["act"][:, I.CLEAR] - L["else_"]).max(1) > .5).all() and (L["act"][:, I.CLEAR:] == L["act"][:, I.CLEAR:I.CLEAR + 1]).all()
    again = I.lives(w, 5, 2)
    assert all(np.array_equal(again[k], L[k][:2]) for k in L)
    w2 = I.world()                                               # the same movements made anew lead to the same pictures
    w2.reset(seed=int(np.random.default_rng([5, 0]).integers(2 ** 31)))
    same = [np.array_equal(I.picture(w2), L["x"][0, 0])]
    for t in range(1, I.CLEAR + I.AHEAD):
        w2.step(L["act"][0, t])
        same.append(np.array_equal(I.picture(w2), L["x"][0, t]))
    assert all(same), same
    print("B PASS")

    import torch
    from developmental_ai.world_model.wm2 import WM2WorldModel
    b = I.Brain(WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64).eval())
    with torch.no_grad():
        clear = b.see(L["x"][:, 0])[1]
    assert np.allclose(clear, small(L["x"][:, 0]), atol=1e-6) and refused(lambda: b.see(np.moveaxis(L["x"][:, 0], -1, 1)))
    red = clear[:, :, :, :] - small(L["bare"][:, 0])
    assert (red[:, 1].sum((1, 2)) < 0).all() and (np.abs(red[:, 0]).sum((1, 2)) < np.abs(red[:, 1]).sum((1, 2))).all(), "a red ball takes away green, not red"
    print("C PASS")

    got = {h: I.gather_expect(Pretend(L, h), L, .4, 3) for h in ("averages", "last", "blind")}
    assert got["averages"]["gather"] > .1 and got["averages"]["expect"] > .1, got["averages"]
    more = {h: I.gather_expect(Pretend(L, h), L, .4, 3) for h in ("stubborn", "settles")}
    assert more["stubborn"]["expects"]["own"] - max(more["stubborn"]["expects"][k] for k in ("twin", "alone")) > .1 and abs(more["stubborn"]["expect"]) < 1e-6, more["stubborn"]
    assert more["settles"]["looks"]["six"] - more["settles"]["looks"]["one"] > .1 and more["settles"]["gather"] < .02, more["settles"]
    for h in ("last", "blind"):
        assert abs(got[h]["gather"]) < 1e-6 and abs(got[h]["expect"]) < .05, (h, got[h])
    assert abs(got["blind"]["looks"]["six"]) < 1e-6 and got["averages"]["looks"]["clear"] > .4, "a blind brain is credited with nothing"
    print("D PASS")

    own = {h: I.own_change(Mover(L, h), L) for h in ("knows", "ignores", "feels")}
    assert own["knows"]["mine"] == 1 and own["knows"]["outside"] > .05 and own["knows"]["tells"]["own"] == 1, own["knows"]
    assert own["ignores"]["mine"] == .5 and own["ignores"]["outside"] == 0, own["ignores"]
    assert own["feels"]["mine"] > .9 and own["feels"]["outside"] < I.LEAST["outside"] - .02, own["feels"]
    # the real tool's own walk: each picture is met after the movement that led to it, from the start slots on, and a single look starts as an episode does
    seen = []

    class Core:
        init = torch.zeros(5, 64)
        step = staticmethod(lambda z, a: seen.append(("step", a.numpy().copy())) or z + 1)
        attend = staticmethod(lambda eye, z: seen.append(("look", eye.numpy().copy(), float(z.max()))) or (z, None))
        features = staticmethod(lambda v: v)
        decode = staticmethod(lambda z: torch.zeros(len(z), 3, 32, 32))

    class Wm:
        rssm = Core
        _frames = staticmethod(lambda v: (v, torch.zeros(len(v), 3, 32, 32)))
    I.Brain(Wm).past(L["x"][:, :4], L["act"])
    assert [v[0] for v in seen] == ["step", "look"] * 4
    for t in range(4):
        assert np.array_equal(seen[2 * t][1], L["act"][:, t]) and np.allclose(seen[2 * t + 1][1], np.moveaxis(L["x"][:, t], -1, 1) / 255, atol=1e-6)
    seen.clear()
    I.along, keep = (lambda *a: 0.0), I.along
    I.gather_expect(I.Brain(Wm), L, .1, 3)
    I.along = keep
    assert min(v[2] for v in seen if v[0] == "look") == 1, "a look before any step: a state no brain meets"
    print("E PASS")

    say = ("RPT-1", "HOT-1", "AE-2", "HOT-4")
    assert [read()[k] for k in say] == ["shown"] * 4
    assert read({"open_s21": {"gather": .02}})["RPT-1"] == "shown"
    two = read({"open_s21": {"gather": .02}, "open_s23": {"gather": .02}})
    assert two["RPT-1"] == "not shown" and two["HOT-1"] == "shown"
    assert read({"open_s21": {"outside": 0.}, "open_s22": {"outside": 0.}})["AE-2"] == "not shown", "knowing its own change is not enough"
    assert read({"open_s21": {"mine": .6}, "open_s22": {"mine": .6}})["AE-2"] == "not shown"
    v = read({"blind_s24": {"gather": .3}})
    assert v["RPT-1"] == "void" and v["HOT-1"] == "shown" and v["void"] == ["gather"]
    assert read({"blind_s22": {"outside": .3}})["AE-2"] == "void" and read({"blind_s22": {"space": {"place": .9, "moves": .5}}})["HOT-4"] == "void"
    for k, name in (("gather", "RPT-1"), ("expect", "HOT-1"), ("outside", "AE-2"), ("mine", "AE-2")):
        assert read({f"newborn_s{s}": {k: .95 if k == "mine" else .29} for s in (21, 22)})[name] == "not shown", (k, "a newborn has it too")
    for bad in (dict(leave=("newborn_s23",)), dict(leave=("blind_s22",)), dict(change={"open_s22": {"life": "/r/eye_life/plain/plain_s22"}}), dict(change={"open_s22": {"noise": .2}}),
                dict(change={"open_s22": {"kept": "x.pt"}}), dict(change={"newborn_s22": {"newborn": False}}), dict(change={"blind_s22": {"open_eye": True}})):
        assert refused(lambda: read(**bad)), bad
    everyone = [f"{k}_s{s}" for k, seeds in (("open", I.SEEDS), ("newborn", I.SEEDS), ("blind", (22, 24))) for s in seeds]
    assert refused(lambda: read({n: {"noise": .1} for n in everyone})), "all asked alike, but not as registered"
    # a hair above a bar is above it: `gather`'s two sets are alike here, so the bar is the least effect, 0.1
    hair = {"blind_s22": {"gather": .1004 - .005}}
    assert read(hair)["blind"]["gather"][0] == .1 and read(hair)["RPT-1"] == "void", "a blind brain's pass must not be rounded away"
    near = read({f"open_s{s}": {"space": {"place": .2004}} for s in I.SEEDS})
    assert near["questions"]["place"]["holds"] and near["smooth"] and near["HOT-4"] == "shown", near["questions"]["place"]
    print("F PASS")

    assert read({f"newborn_s{s}": {"space": {"dense": .15}} for s in (21, 22)})["HOT-4"] == "not shown", "a newborn is sparser"
    assert read({"open_s21": {"space": {"place": .1}}, "open_s22": {"space": {"moves": .01}}})["HOT-4"] == "not shown", "four brains by halves"
    for part in ({"moves": .01}, {"dense": .5}, {"place": .15}):
        assert read({f"open_s{s}": {"space": part} for s in (21, 22)})["HOT-4"] == "not shown", part
    assert read({f"newborn_s{s}": {"space": {"place": .78}} for s in (21, 22)})["HOT-4"] == "not shown", "what a newborn has is not learned"
    w.close(), w2.close()
    print("G PASS\n[indicators] ALL PASS")


if __name__ == "__main__":
    main()
