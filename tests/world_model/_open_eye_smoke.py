"""An eye that opens (world_model.wm2.open_eye, default off; GOV-038 3.17).

  A  off: the same loss and push as a model that never heard of it, to the bit; on: the same weights, another lesson.
  B  the fault itself: an eye that says one and the same thing, only louder or softer. Without the switch what the slots are given does not move
     (FALSIFIER: the fault is real); with it, it does.
  C  a newborn: two pictures are told apart many times better with it, and a lesson reaches the eye.
  D  one picture is told the same alone and among others; an even picture gives finite numbers; a kept brain remembers the switch; the recorded walk teaches the same (CUDA).
"""
import gc
import os
import sys

import torch
from torch import nn

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from _gap_token_smoke import clip, loss, model  # noqa: E402


def push(m, c):
    out = loss(m, c)
    m.zero_grad(set_to_none=True)
    out["total"].backward()
    return out, torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])


class OneThing(nn.Module):
    """Says `word` at every place, as loud as the picture is bright there, on top of a steady hum."""

    def __init__(self):
        super().__init__()
        self.word = nn.Parameter(torch.randn(64) * 3)

    def forward(self, x):
        return self.word[None, :, None, None] * (5 + nn.functional.avg_pool2d(x.mean(1, keepdim=True), 8))


def main() -> int:
    torch.manual_seed(0)
    c, plain, off, on = clip(), model(), model(open_eye=False), model(open_eye=True)
    assert all(torch.equal(v, m.state_dict()[k]) for m in (off, on) for k, v in plain.state_dict().items()) and plain.state_dict().keys() == on.state_dict().keys()
    (a, ga), (b, gb), (_, gh) = push(plain, c), push(off, c), push(on, c)
    assert all(torch.equal(a[k], b[k]) for k in a) and torch.equal(ga, gb) and not torch.allclose(ga, gh, rtol=1e-2)
    assert plain.init_kwargs["open_eye"] is False and type(plain)(**on.init_kwargs).rssm.open_eye is True
    print("[A] off: the lesson as before, to the bit; on: the same weights, another lesson: PASS")

    x = torch.rand(6, 3, 64, 64)
    x[1:] = x[:1]
    x[1:, :, 24:32, 24:32] = 1.0                                  # a bright spot in all pictures but the first
    def moves(core):
        f = core.features(x)
        return float((f[1:] - f[:1]).norm(dim=-1).amax(1).mean() / f.norm(dim=-1).mean()), f
    got = {}
    for name in ("off", "on"):
        core = model(open_eye=name == "on").rssm
        core.enc = OneThing()
        with torch.no_grad():
            core.enc.word *= 100                                  # louder than the marks of place, as in the blind brains
        m, f = moves(core)
        got[name] = m
    assert got["off"] < 0.02 and got["on"] > 10 * got["off"], got
    print("[B] an eye that says one thing, louder or softer: the spot moves what the slots get by", {k: round(v, 4) for k, v in got.items()}, "PASS")

    new = {}
    for name, m in (("off", plain), ("on", on)):
        d, f = moves(m.rssm)
        new[name] = (d, float(torch.autograd.grad(f[1:].sub(f[:1]).square().sum(), m.rssm.enc[0].weight)[0].norm()))
    assert new["on"][0] > 10 * new["off"][0] and new["on"][1] > 10 * new["off"][1], new
    print("[C] a newborn:", {k: tuple(float(f"{y:.2g}") for y in v) for k, v in new.items()}, "(the spot, the push on the eye) PASS")

    with torch.no_grad():
        y = torch.rand(5, 3, 64, 64)
        assert torch.allclose(on.rssm.features(y)[2:3], on.rssm.features(y[2:3]), atol=1e-4)
        assert torch.isfinite(on.rssm.features(torch.zeros(2, 3, 64, 64))).all()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        gc.disable()                                               # see _last_round_smoke E
        k = clip("cuda")
        g, h, full = [push(m, k)[1] for m in [model("cuda", open_eye=o, record=r, lean=True) for o, r in ((True, False), (True, True), (False, True))]]
        assert float((g - h).norm() / g.norm()) < 1e-3 < 1e-2 < float((h - full).norm() / full.norm())
        print("[D] alone or among others the same; even pictures; remembered; the recorded walk teaches the same: PASS")
    else:
        print("[D] alone or among others the same; even pictures; remembered: PASS; the recorded walk: skipped, no CUDA")
    print("[open_eye] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
