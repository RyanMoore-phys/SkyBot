"""A lesson flows back through the last round of the slots' sorting only (world_model.wm2.last_round, default off; GOV-039 8.24).

  A  off: the same loss and push as before, to the bit; and the way back is that of the whole sorting written out by hand, both rounds.
  B  on: what is seen and foreseen is the same to the bit; only the push differs.
  C  the way back is the one meant: the push equals that of a sorting written out by hand whose first round is a constant. FALSIFIER: the plain way back does not.
  D  how much of a change in the first slots comes back after 32 moments: almost nothing with it (the price, GOV-039 8.24); a kept brain remembers its way.
"""
import os
import gc
import sys

import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from _gap_token_smoke import clip, loss, model  # noqa: E402


def push(wm, c):
    out = loss(wm, c)
    wm.zero_grad()
    out["total"].backward()
    return out, {k: p.grad.clone() for k, p in wm.named_parameters() if p.grad is not None}


def by_hand(c, f, init, both=False):
    def round_(sl):
        attn = torch.softmax(torch.einsum("bnd,bkd->bnk", c.k(f), c.q(c.norm_s(sl))) / c.D ** 0.5, -1) + 1e-8
        u = torch.einsum("bnk,bnd->bkd", attn / attn.sum(1, keepdim=True), c.v(f))
        sl = c.upd(u.reshape(-1, c.D), sl.reshape(-1, c.D)).view(u.shape)
        return sl + c.mlp_s(sl), attn.mean(1)
    once = round_(init)[0]
    once = once if both else once.detach()
    sl, mass = round_(once)
    return init + (mass / (mass + c.tau.exp()))[..., None] * (sl - init)


def main() -> int:
    c, plain = clip(), model()
    ways = {w: model(last_round=w) for w in (False, True)}
    assert all(torch.equal(v, m.state_dict()[k]) for m in ways.values() for k, v in plain.state_dict().items())
    a, ga = push(plain, c)
    got = {w: push(m, c) for w, m in ways.items()}
    assert all(torch.equal(a[k], got[False][0][k]) for k in a) and all(torch.equal(ga[k], got[False][1][k]) for k in ga)
    print("[A] off: the lesson as before, to the bit: PASS")

    out, g = got[True]
    assert all(torch.equal(a[k], out[k]) for k in a) and g.keys() == ga.keys() and not torch.allclose(g["rssm.q.weight"], ga["rssm.q.weight"], rtol=1e-3)
    print("[B] on: seen and foreseen to the bit as before, the push another: PASS")

    torch.manual_seed(3)
    f, start = torch.randn(4, 64, 64), torch.randn(4, 5, 64)
    def back(m, make):
        s = start.clone().requires_grad_(True)
        m.zero_grad()
        make(s).square().sum().backward()
        return torch.cat([s.grad.flatten(), m.rssm.q.weight.grad.flatten(), m.rssm.upd.weight_hh.grad.flatten()])
    whole = back(plain, lambda s: by_hand(plain.rssm, f, s, both=True))
    assert float((back(plain, lambda s: plain.rssm.attend(f, s)[0]) - whole).norm() / whole.norm()) < 1e-4
    want = back(ways[True], lambda s: by_hand(ways[True].rssm, f, s))
    off = lambda x: float((back(x, lambda s: x.rssm.attend(f, s)[0]) - want).norm() / want.norm())
    assert off(ways[True]) < 1e-4 < 1e-2 < off(ways[False]), (off(ways[True]), off(ways[False]))
    print("[C] the way back is that of a sorting whose first round is a constant; falsifier: the plain one is not: PASS")

    told = {}
    for w, m in ways.items():
        s = start.clone().requires_grad_(True)
        x = s
        for _ in range(32):
            x = m.rssm.attend(f, m.rssm.step(x))[0]
        told["on" if w else "off"] = float(torch.autograd.grad(x.square().sum(), s)[0].norm())
    assert told["off"] > 0.1 and told["on"] < 1e-6 * told["off"], told
    assert type(plain)(**ways[True].init_kwargs).rssm.last_round is True and type(plain)(**plain.init_kwargs).rssm.last_round is False
    print("[D] a newborn, 32 moments back:", {k: f"{v:.2g}" for k, v in told.items()}, "PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c = clip("cuda")
        gc.disable()                                               # freeing one recorded model while the next is being recorded breaks the recording (job 1442)
        three = [model("cuda", last_round=on, record=r, lean=True) for on, r in ((True, False), (True, True), (False, True))]
        *g, full = [torch.cat([v.flatten() for v in push(m, c)[1].values()]) for m in three]
        assert float((g[0] - g[1]).norm() / g[0].norm()) < 1e-3 < 1e-2 < float((g[1] - full).norm() / full.norm())
        print("[E] the recorded walk teaches the same with it: PASS")
    else:
        print("[E] skipped: no CUDA")
    print("[last_round] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
