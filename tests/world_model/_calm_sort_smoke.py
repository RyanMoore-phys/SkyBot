"""No lesson flows back through WHICH slot wins which part of the picture (world_model.wm2.calm_sort, default off; GOV-039 8.32).

  A  off: the same loss and push as before, to the bit.
  B  on: what is seen and foreseen is the same to the bit; only the push differs, and what to look for (`q`, `k`, the eye) is still taught.
  C  the way back is the one meant: that of a sorting written out by hand whose questions are asked by a constant. FALSIFIER: the plain way back is not.
  D  what a slot carries still comes back through 32 moments, where `last_round` leaves next to nothing.
  E  at a tipping point (sharp questions, two slots nearly even) the plain way back multiplies a push many times over; with the switch it does not.
"""
import gc
import os
import sys

import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from _gap_token_smoke import clip, model  # noqa: E402
from _last_round_smoke import push  # noqa: E402


def by_hand(c, f, init, cut):
    sl = init
    for _ in range(2):
        attn = torch.softmax(torch.einsum("bnd,bkd->bnk", c.k(f), c.q(c.norm_s(sl.detach() if cut else sl))) / c.D ** 0.5, -1) + 1e-8
        u = torch.einsum("bnk,bnd->bkd", attn / attn.sum(1, keepdim=True), c.v(f))
        sl = c.upd(u.reshape(-1, c.D), sl.reshape(-1, c.D)).view(u.shape)
        sl = sl + c.mlp_s(sl)
    mass = attn.mean(1)
    return init + (mass / (mass + c.tau.exp()))[..., None] * (sl - init)


def main() -> int:
    c, plain = clip(), model()
    ways = {w: model(calm_sort=w) for w in (False, True)}
    assert all(torch.equal(v, m.state_dict()[k]) for m in ways.values() for k, v in plain.state_dict().items())
    a, ga = push(plain, c)
    got = {w: push(m, c) for w, m in ways.items()}
    assert all(torch.equal(a[k], got[False][0][k]) for k in a) and all(torch.equal(ga[k], got[False][1][k]) for k in ga)
    print("[A] off: the lesson as before, to the bit: PASS")

    out, g = got[True]
    assert all(torch.equal(a[k], out[k]) for k in a) and g.keys() == ga.keys()
    assert not torch.allclose(g["rssm.upd.weight_hh"], ga["rssm.upd.weight_hh"], rtol=1e-3) and all(float(g[k].norm()) > 0 for k in ("rssm.q.weight", "rssm.k.weight", "rssm.enc.0.weight"))
    print("[B] on: seen and foreseen to the bit as before, the push another, and it still learns what to look for: PASS")

    torch.manual_seed(3)
    f, start = torch.randn(4, 64, 64), torch.randn(4, 5, 64)

    def back(m, make, s0=start):
        s = s0.clone().requires_grad_(True)
        m.zero_grad()
        make(s).square().sum().backward()
        return torch.cat([s.grad.flatten(), m.rssm.q.weight.grad.flatten(), m.rssm.upd.weight_hh.grad.flatten()])
    far = lambda x, want: float((back(x, lambda s: x.rssm.attend(f, s)[0]) - want).norm() / want.norm())
    whole, want = back(plain, lambda s: by_hand(plain.rssm, f, s, False)), back(ways[True], lambda s: by_hand(ways[True].rssm, f, s, True))
    assert far(plain, whole) < 1e-4 and far(ways[True], want) < 1e-4 < 1e-3 < far(ways[False], want), (far(plain, whole), far(ways[True], want), far(ways[False], want))
    print("[C] the way back is that of a sorting asked by a constant; falsifier: the plain one is not: PASS")

    told = {}
    for name, m in dict(plain=plain, calm=ways[True], last_round=model(last_round=True)).items():
        s = start.clone().requires_grad_(True)
        x = s
        for _ in range(32):
            x = m.rssm.attend(f, m.rssm.step(x))[0]
        told[name] = float(torch.autograd.grad(x.square().sum(), s)[0].norm())
    assert told["calm"] > .3 * told["plain"] and told["last_round"] < 1e-3 * told["calm"], told
    assert type(plain)(**ways[True].init_kwargs).rssm.calm_sort is True and type(plain)(**plain.init_kwargs).rssm.calm_sort is False
    print("[D] a newborn, 32 moments back:", {k: f"{v:.2g}" for k, v in told.items()}, "PASS")

    tip = {}
    for sharp in (1.0, 300.0):
        for w in (False, True):
            m = model(calm_sort=w)
            with torch.no_grad():
                m.rssm.q.weight.mul_(sharp)
            near = start.clone()
            near[:, 1] = near[:, 0] + 1e-3 * near[:, 1]
            s = near.requires_grad_(True)
            y, luck = m.rssm.attend(f, s)[0], torch.Generator().manual_seed(1)
            pushes = [torch.randn(y.shape, generator=luck) for _ in range(8)]
            tip[sharp, w] = max(float(torch.autograd.grad(y, s, v, retain_graph=True)[0].norm() / v.norm()) for v in pushes)
    assert tip[1.0, False] < 2 and tip[300.0, False] > 10 and tip[300.0, True] < 2, tip
    print("[E] back through one moment, calm questions and razor-sharp ones:", {f"{'sharp' if k[0] > 1 else 'calm'} {'on' if k[1] else 'off'}": round(v, 2) for k, v in tip.items()}, "PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c = clip("cuda")
        gc.disable()                                               # see _last_round_smoke E
        three = [model("cuda", calm_sort=on, record=r, lean=True) for on, r in ((True, False), (True, True), (False, True))]
        with torch.no_grad():                                      # a newborn's questions are so soft that the switch moves its push by 0.0006 only (job 1593): nothing to tell on from off
            for m in three:
                m.rssm.q.weight.mul_(30.0)
        *g, full = [torch.cat([v.flatten() for v in push(m, c)[1].values()]) for m in three]
        same, other = float((g[0] - g[1]).norm() / g[0].norm()), float((g[1] - full).norm() / full.norm())
        assert same < 1e-3 and other > 1e-2, (same, other)
        print("[F] the recorded walk teaches the same with it: PASS")
    else:
        print("[F] skipped: no CUDA")
    print("[calm_sort] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
