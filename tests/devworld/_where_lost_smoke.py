"""Contracts of "where does a hidden ball get lost?" (GOV-038 3.23; where_lost.py).

  A  the moments: the ball is in the picture at -1 and not from 0 on, still there with no lid drawn, never there when of glass; the same balls, movements and lids in all three.
  B  the whole chain on made-up brains whose fault is known. FALSIFIERS: one that keeps the ball, one that loses it by looking, one that then still has it in its scene memory, one
     whose touch sense is deaf to it, one that loses it in the look ahead, one that lost it at once: each must get its own answer.
  C  the readers: find a straight and a bent sign, a ball that changes its slot, and nothing in noise; what the hand met does not count.
  D  the bars, on made-up numbers.      E  nothing but memory can tell; practice and mixed records are refused.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path[:0] = [".", "tools", "tools/devworld"]
import one_brain as O  # noqa: E402
import where_lost as W  # noqa: E402


class Skin(torch.nn.Module):
    """Touch-like where the remembered side (place 0) and the hand's imagined side (place 1) agree. `deaf`: only while the ball was in sight a few imagined moments ago (place 2)."""

    def __init__(self, deaf=False):
        super().__init__()
        self.deaf = deaf

    def forward(self, z):
        return (40.0 * (z[..., 0, 2:3] - 0.25).clamp(min=0) if self.deaf else 4.0) * z[..., 0, :1] * z[..., 0, 1:2]


class Core:
    K, D = 2, 64

    def __init__(self, kind):
        self.kind = kind

    def initial_state(self, n, dev):
        return {"h": torch.zeros(n, 3), "z": torch.zeros(n, self.K * self.D)}

    def slots_of(self, s):
        return s["z"].view(-1, self.K, self.D)

    def observe_step(self, s, act, e):
        red, z, h = e[:, 0], s["z"].clone(), s["h"].clone()
        z[:, 0] = torch.where(red != 0, red, z[:, 0] if self.kind in ("slots", "deaf", "fades ahead") else torch.zeros_like(red))
        z[:, 2] = (red != 0).float()
        h[:, 0] = torch.where(red != 0, red, h[:, 0] if self.kind == "scene" else torch.zeros_like(red))
        z[:, 1] = act[:, 0].sign()
        return {"h": h, "z": z}, {}

    def imagine_step(self, s, act):
        z = s["z"].clone()
        z[:, 2] = z[:, 2] - 0.1                                        # moments imagined since the ball was in sight
        if self.kind in ("lost", "fades ahead"):
            z[:, 0] = torch.where(z[:, 2] < 0.25, torch.zeros_like(z[:, 0]), z[:, 0])
        q = act * torch.tensor([2.0, 2.4])                             # where a held movement ends (reach_world.to_ctrl)
        z[:, 1] = -(torch.sin(q[:, 0]) + torch.sin(q[:, 0] + q[:, 1])).sign()
        return {"h": s["h"], "z": z}


class Brain:
    def __init__(self, kind):
        self.rssm = Core(kind)

    def embed(self, x, body):
        x = x.view(-1, 3, 64, 64)
        red = ((x[:, 0] > 0.45) & (x[:, 1] < 0.3)).float()
        return torch.where(red.sum((1, 2)) > 0, (red * torch.linspace(-1, 1, 64)).sum((1, 2)).sign(), torch.zeros(len(x)))[:, None]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "games"))
        with open(os.path.join(tmp, "games", "reach_seen.yaml"), "w") as f:
            yaml.safe_dump(O.game("table", 5, os.path.join(tmp, "returns.jsonl")), f)
        lived = {how: [W.live((tmp, n, seed, how, 0)) for n, seed in ((90, 1), (60, 2))] for how in W.CONDITIONS}
    red = lambda x: ((x[..., 0, :, :] > 115) & (x[..., 1, :, :] < 77)).sum((-1, -2))
    h, g, o = (lived[k][0] for k in ("hidden", "unseen", "open"))
    assert all(np.array_equal(h[k], x[k]) for k in ("ball", "act", "down", "to") for x in (g, o))
    lag, ok = W.lag_of(h["down"], h["met"])
    pics = lambda d: red(d["x"].reshape(*d["x"].shape[:2], 3, 64, 64))
    was, is_ = (lag == -1) & ok, (lag >= 0) & ok
    assert (pics(h)[was] > 0).mean() > 0.9 and pics(h)[is_].max() == 0 and (pics(o)[is_] > 0).mean() > 0.9 and pics(g).max() == 0
    q = h["to"][:, 0] * np.array([2.0, 2.4])
    x = -0.2 * (np.sin(q[..., 0]) + np.sin(q.sum(-1)))
    assert (x[:, 0] < 0).all() and (x[:, 1] > 0).all() and np.allclose(np.abs(x), np.abs(h["ball"][:, 0, :1]), atol=1e-3), "the two looks ahead do not end at the two places"
    print(f"[A] seen at -1 in {(pics(h)[was] > 0).mean():.2f}, never from 0 on ({is_.sum()} moments), with no lid drawn in {(pics(o)[is_] > 0).mean():.2f}: PASS")

    kept, W.FEWEST, W.LUCK, W.STUDY = (W.FEWEST, W.LUCK, W.STUDY), 10, 0.85, 60      # 60 balls: luck alone reaches 0.6 and more. The other bars are the registered ones
    for kind, says, more in (("slots", "aims right", False), ("shut", "looking spoils it", False), ("scene", "looking spoils it", True),
                             ("deaf", "the touch sense does not take it up", False), ("fades ahead", "lost in the look ahead", False), ("lost", "already lost", False)):
        skin = Skin(kind == "deaf")
        r = {how: W.table(W.walk(Brain(kind), skin, c, "cpu"), W.walk(Brain(kind), skin, f, "cpu"), c, f, "cpu", 64) for how, (c, f) in lived.items()}
        j = W.judge(r)
        assert j["says"] == says and j["scene_knows_more"] is more, (kind, j, r)
        assert r["open"]["slots"][W.LONG] > 0.9 and r["open"]["touch"][W.AIM] > 0.8, r["open"]
        print(f"[B] a brain of the kind '{kind}' is told: {j['says']}{', the scene memory knows more' if more else ''}: PASS")
    (W.FEWEST, W.LUCK, W.STUDY), rng = kept, np.random.default_rng(0)
    X, Xf = (torch.as_tensor(rng.standard_normal((n, 320))) for n in (1500, 600))
    y = lambda v: np.where(v.numpy() > 0, 1.0, -1.0)
    got = {n: float((W.told(a, t, b, "cpu") == u).mean()) for n, a, t, b, u in (
        ("straight", X, y(X[:, 3]), Xf, y(Xf[:, 3])),
        ("bent", X[:, :6], y(X[:, 0] * X[:, 1]), Xf[:, :6], y(Xf[:, 0] * Xf[:, 1])),
        ("noise", X, np.where(rng.random(1500) < 0.5, 1.0, -1.0), Xf, np.where(rng.random(600) < 0.5, 1.0, -1.0)),
        ("nothing", X * 0, y(X[:, 3]), Xf * 0, y(Xf[:, 3])))}
    assert got["straight"] > 0.85 and got["bent"] > 0.85 and 0.44 < got["noise"] < 0.56 and 0.4 < got["nothing"] < 0.6, got
    def wander(n):      # a weak sign in a slot that is another one from ball to ball, known by a mark of its own
        t, which = rng.random(n) < 0.5, rng.integers(5, size=n)
        z = rng.standard_normal((n, 5, 64)) * 0.5
        z[np.arange(n), which, 0] += 3
        z[np.arange(n), which, 1:5] += np.where(t, 0.5, -0.5)[:, None]
        return torch.as_tensor(z.reshape(n, -1)), np.where(t, 1.0, -1.0)
    (a, t), (b, u) = wander(1500), wander(600)
    straight, both = ((W.told(a, t, b, "cpu", slots=w) == u).mean() for w in (0, 64))
    assert both > 0.85 and both > straight + 0.05, (straight, both)
    print(f"[C] a ball that is in another slot each time: {straight:.2f} by the kernel readers alone, {both:.2f} with the one that does not care: PASS")
    down, met = np.array([[0, 0, 1, 1, 1]], bool), np.array([[0, 0, 0, 1, 0]], bool)
    lag, ok = W.lag_of(down, met)
    assert lag.tolist() == [[-2, -1, 0, 1, 2]] and ok.tolist() == [[True, True, True, False, False]]
    print(f"[C] {({k: round(v, 2) for k, v in got.items()})}; once met, never counted again: PASS")

    row = lambda v: {k: v for k in W.LAGS}
    def made(**k):      # a brain by its numbers in the hidden condition
        r = {c: {**{p: row(0.5) for p in (*W.PLACES, *W.FEELS, "touch_rank")}, "balls": row([1900, 450])} for c in W.CONDITIONS}
        r["open"].update(slots=row(0.95), touch=row(0.9))
        r["hidden"].update({"slots": {**row(0.5), -1: 0.95}, **{p: row(v) if isinstance(v, float) else v for p, v in k.items()}})
        return r
    say = lambda **k: W.judge(made(**k))["says"]
    assert say() == "already lost" and say(slots=row(0.9)) == "lost in the look ahead" and say(slots=row(0.9), ahead=0.9) == "the touch sense does not take it up"
    assert say(slots=row(0.9), ahead=0.9, touch_shut=0.9) == "looking spoils it" and say(touch=0.9) == "aims right"      # the touch sense reads nothing but the slots: what it knows they hold
    early = W.judge(made(slots={**row(0.95), 8: 0.5, 16: 0.5}, ahead=0.9, scene=0.9))
    assert early["says"] == "the touch sense does not take it up" and early["at_8"]["slots"] == "no" and early["scene_knows_more"]      # known when it was asked, gone at 8: both are told
    one_side = W.judge(made(touch=0.45, touch_rank=0.93))
    assert one_side["says"] == "already lost" and one_side["likes_one_side"]
    assert W.judge(made(slots={**row(0.64), -1: 0.95}))["at_8"]["slots"] == "partly"
    for c, p, k, v in (("hidden", "picture", 4, 0.7), ("hidden", "body", 2, 0.7), ("unseen", "scene", W.LONG, 0.7), ("unseen", "touch", W.AIM, 0.7), ("hidden", "slots", -1, 0.8), ("open", "slots", W.LONG, 0.8), ("open", "touch", W.AIM, 0.6),
                       ("open", "balls", W.LONG, [1900, 50])):
        bad = made(touch=0.9)
        bad[c][p] = {**bad[c][p], k: v}
        assert W.judge(bad)["says"] == "void", (c, p)
    say = lambda *v: W.verdict({str(i): {"after": {"says": x, "scene_knows_more": i < 2}} for i, x in enumerate(v)})
    assert say("already lost", "already lost", "void")["answer"] == "already lost" and say("already lost", "already lost", "void")["scene_knows_more"] and not say("void", "already lost", "already lost")["scene_knows_more"]
    assert say("already lost", "aims right", "looking spoils it")["answer"] == say("void", "void", "void")["answer"] == "no common answer"
    print("[D] every answer has its case; eight faults void a brain; a liking for one side is no knowledge; two of three agree or there is no answer: PASS")
    with tempfile.TemporaryDirectory() as tmp:
        for how in ("hidden", "unseen"):
            for k in ("x", "body", "down", "met"):
                np.save(os.path.join(tmp, f"{how}_teach_{k}.npy"), lived[how][0][k])
        n = W.same_from_the_lid_on(tmp, "teach")
        assert n["apart"] == 0
        body, under = lived["unseen"][0]["body"].copy(), np.argwhere(is_)
        for moments, caught in ((under[:1], False), (under, True)):      # one jump of the card's rounding is let through; a difference as small that is always there is a leak
            leak = body.copy()
            leak[moments[:, 0], moments[:, 1], 40] += 0.0022
            np.save(os.path.join(tmp, "unseen_teach_body.npy"), leak)
            try:
                W.same_from_the_lid_on(tmp, "teach")
                assert not caught, "a small leak that is always there was let through"
            except AssertionError as e:
                assert caught and "tells a ball" in str(e), e
        np.save(os.path.join(tmp, "unseen_teach_body.npy"), body)
        x = lived["unseen"][0]["x"].copy()
        t = np.argwhere(is_)[0]
        x[t[0], t[1]].flat[7] ^= 64
        np.save(os.path.join(tmp, "unseen_teach_x.npy"), x)
        try:
            W.same_from_the_lid_on(tmp, "teach")
            raise SystemExit("one changed value under the lid was not noticed")
        except AssertionError:
            pass
        rec = {"dry": True, "tree": "t", **W.judge(made())}
        json.dump(rec, open(os.path.join(tmp, "s5_after.json"), "w"))
        run = lambda *more: subprocess.run([sys.executable, "tools/devworld/where_lost.py", "score", tmp, "--seeds", "5", *more], capture_output=True, text=True)
        assert run().returncode != 0 and run("--dry").returncode == 0
        json.dump({**rec, "tree": "u"}, open(os.path.join(tmp, "s5_end.json"), "w"))
        assert run("--dry").returncode != 0
    print(f"[E] hidden and glass are the same to SkyBot in {n['moments']} moments under the lid, one changed value in the picture and a small steady one in the body are noticed; practice and mixed records are refused: PASS")
    print("[where_lost] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
