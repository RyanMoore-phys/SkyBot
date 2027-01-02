"""Contracts of "where does a hidden ball get lost?" (GOV-038 3.23; where_lost.py).

  A  the moments: the ball is in the picture at -1 and not from 0 on, still there with no lid drawn, never there when of glass; the same balls, movements and lids in all three.
  B  the whole chain on made-up brains whose answer is known. FALSIFIERS: one that forgets, one that keeps the side in its slots, one that keeps it only in the scene memory, one
     that keeps it only with its eyes shut: each must get its own answer.
  C  the readers: find a straight and a bent sign, find nothing in noise; what the hand met does not count.
  D  the bars: each fault voids a brain; two of three brains are needed for an answer.
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

sys.path[:0] = [".", "tools", "tools/devworld"]
import one_brain as O  # noqa: E402
import where_lost as W  # noqa: E402


class Skin(torch.nn.Module):
    """Touch-like where the remembered side (slot 0, place 0) and the hand's imagined side (place 1) agree."""

    def forward(self, z):
        return 4.0 * z[..., 0, :1] * z[..., 0, 1:2]


class Core:
    K, D = 2, 4

    def __init__(self, kind):
        self.kind = kind

    def initial_state(self, n, dev):
        return {"h": torch.zeros(n, 3), "z": torch.zeros(n, self.K * self.D)}

    def slots_of(self, s):
        return s["z"].view(-1, self.K, self.D)

    def observe_step(self, s, act, e):
        red, z, h = e[:, 0], s["z"].clone(), s["h"].clone()
        z[:, 0] = torch.where(red != 0, red, z[:, 0] if self.kind == "slots" else torch.zeros_like(red))
        h[:, 0] = torch.where(red != 0, red, h[:, 0] if self.kind in ("slots", "scene") else torch.zeros_like(red))
        z[:, 1] = act[:, 0].sign()
        return {"h": h, "z": z}, {}

    def imagine_step(self, s, act):
        z = s["z"].clone()
        if self.kind == "none":
            z[:, 0] = 0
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

    fewest, W.FEWEST, want = W.FEWEST, 10, {"none": "not carried", "slots": "used", "scene": "scene only", "shut": "wiped by looking"}
    for kind, says in want.items():
        r = {how: W.table(W.walk(Brain(kind), Skin(), c, "cpu"), W.walk(Brain(kind), Skin(), f, "cpu"), c, f, "cpu") for how, (c, f) in lived.items()}
        luck = W.LUCK
        W.LUCK = 0.8                                                   # 60 balls: luck alone reaches 0.6 and more
        W.LEAD, lead = 0.0, W.LEAD
        j = W.judge(r)
        W.LUCK, W.LEAD = luck, lead
        assert j["says"] == says, (kind, j, r)
        assert r["open"]["slots"][W.MAIN] > 0.9 and (kind == "none" or r["open"]["touch"][W.MAIN] > 0.8), r["open"]      # what does not last one imagined moment cannot be aimed at either
        print(f"[B] a brain of the kind '{kind}' is told: {j['says']}: PASS")

    W.FEWEST, rng = fewest, np.random.default_rng(0)
    X, Xf = (torch.as_tensor(rng.standard_normal((n, 320))) for n in (1500, 600))
    y = lambda v: np.where(v.numpy() > 0, 1.0, -1.0)
    got = {n: float((W.told(a, t, b, "cpu") == u).mean()) for n, a, t, b, u in (
        ("straight", X, y(X[:, 3]), Xf, y(Xf[:, 3])),
        ("bent", X[:, :6], y(X[:, 0] * X[:, 1]), Xf[:, :6], y(Xf[:, 0] * Xf[:, 1])),
        ("noise", X, np.where(rng.random(1500) < 0.5, 1.0, -1.0), Xf, np.where(rng.random(600) < 0.5, 1.0, -1.0)),
        ("nothing", X * 0, y(X[:, 3]), Xf * 0, y(Xf[:, 3])))}
    assert got["straight"] > 0.85 and got["bent"] > 0.85 and 0.44 < got["noise"] < 0.56 and 0.4 < got["nothing"] < 0.6, got
    down, met = np.array([[0, 0, 1, 1, 1]], bool), np.array([[0, 0, 0, 1, 0]], bool)
    lag, ok = W.lag_of(down, met)
    assert lag.tolist() == [[-2, -1, 0, 1, 2]] and ok.tolist() == [[True, True, True, False, False]]
    print(f"[C] {({k: round(v, 2) for k, v in got.items()})}; once met, never counted again: PASS")

    row = lambda v: {k: v for k in W.LAGS}
    base = {c: {**{p: row(0.5) for p in (*W.PLACES, "touch")}, "balls": row([2000, 500])} for c in W.CONDITIONS}
    base["open"]["slots"], base["hidden"]["slots"] = row(0.95), {**row(0.5), -1: 0.95}
    assert W.judge(base)["says"] == "not carried"
    for c, p, k, v in (("hidden", "picture", 2, 0.7), ("unseen", "scene", W.MAIN, 0.7), ("hidden", "slots", -1, 0.8), ("open", "slots", W.MAIN, 0.8), ("open", "balls", W.MAIN, [2000, 50])):
        bad = copy.deepcopy(base)
        bad[c][p][k] = v
        assert W.judge(bad)["says"] == "void", (c, p)
    kept = copy.deepcopy(base)
    kept["hidden"]["slots"] = {**row(0.9), 16: 0.5}
    assert W.judge(kept)["says"] == "kept, not used" and W.judge(kept)["last_lag_in_slots"] == 8
    say = lambda *v: W.verdict({str(i): {"after": {"says": x}} for i, x in enumerate(v)})["answer"]
    assert say("scene only", "scene only", "void") == "scene only" and say("scene only", "not carried", "used") == say("void", "void", "void") == "no common answer"
    print("[D] five faults void a brain; two of three agree or there is no answer: PASS")
    print("[where_lost] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
