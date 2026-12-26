"""Skipped time is told (world_model.wm2.gap_token, default off; GOV-039 section 3, rule 2).

  A  off: no weight more, the same loss to the bit; a lesson with skipped time is REFUSED, as is `elapsed`, which used to be swallowed.
  B  on, nothing skipped: the same loss to the bit as without the switch.
  C  the first moment after a gap is not scored and the movement before it is not blamed for it; looks ahead stop at the gap.
     FALSIFIER: the same stitched clip untold is scored there, and its loss moves with that movement.
  D  what was seen before the gap still reaches the moments after it, and how long it was matters.
  E  (CUDA) the recorded walk gives the plain walk's loss and gradients on a stitched lesson.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from developmental_ai.world_model.wm2 import WM2WorldModel  # noqa: E402

B, T, S = 3, 32, 64


def model(dev="cpu", **k):
    torch.manual_seed(0)
    wm = WM2WorldModel(obs_dim=3 * S * S, action_dim=2, image_size=S, proprio_dim=4, **k).to(dev)
    with torch.no_grad():                                         # a newborn predicts "nothing changes": let its dynamics speak
        torch.manual_seed(5)
        wm.rssm.dyn_out.weight.normal_(0, 0.05)
    return wm


def clip(dev="cpu", seed=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g).to(dev)  # noqa: E731
    x = (r(B, T, 3, 8, 8).repeat_interleave(8, -1).repeat_interleave(8, -2)).reshape(B, T, -1)
    return dict(observations=x, actions=r(B, T, 2) * 2 - 1, rewards=torch.zeros(B, T, device=dev), continues=torch.ones(B, T, device=dev), proprio=r(B, T, 4))


def loss(wm, c, seed=3, **k):
    np.random.seed(seed)
    torch.manual_seed(seed)
    return wm.compute_loss(**c, **k)


def refused(f):
    try:
        f()
    except (ValueError, NotImplementedError):
        return True
    return False


def main() -> int:
    c, gap = clip(), torch.zeros(B, T)
    gap[:, 16] = torch.tensor([100.0, 600.0, 2400.0])
    off, on = model(), model(gap_token=True)
    same = {k: v for k, v in on.state_dict().items() if "gap_tok" not in k}
    assert same.keys() == off.state_dict().keys() and all(torch.equal(v, off.state_dict()[k]) for k, v in same.items())
    base = loss(off, c)
    assert refused(lambda: loss(off, c, gap=gap)) and refused(lambda: loss(off, c, elapsed=gap)) and refused(lambda: loss(on, c, gap=-gap))
    assert refused(lambda: off.train_step(**c, elapsed=gap)) and torch.equal(loss(off, c, gap=gap * 0)["total"], base["total"])
    print("[A] off: no weight more, the same loss; skipped time is refused, never swallowed: PASS")
    assert torch.equal(loss(on, c)["total"], base["total"]) and torch.equal(loss(on, c, gap=gap * 0)["total"], base["total"])
    print("[B] on with nothing skipped: the same loss to the bit: PASS")

    told, moved = loss(on, c, gap=gap), dict(c, actions=c["actions"].clone())
    moved["actions"][:, 15] *= -1                                 # the movement just before the gap
    again = loss(on, moved, gap=gap)
    assert torch.equal(told["total"], again["total"]), "a movement was blamed for what came after a gap"
    assert not torch.equal(loss(on, moved)["total"], base["total"]), "the falsifier: untold, that movement matters"
    u = on._unroll(c["observations"], c["actions"], c["proprio"], gap=gap)
    e = ((on.rssm.decode(u["pred"][:, 1:].flatten(0, 1)) - u["tgt"][:, 1:].flatten(0, 1)) ** 2).mean((1, 2, 3)).view(B, T - 1)
    keep = torch.arange(T - 1) != 15
    assert torch.allclose(told["kl"], e[:, keep].mean(), rtol=1e-5) and abs(float(e.mean() - e[:, keep].mean())) > 1e-7
    err, g = torch.ones(1, 2, 4), torch.zeros(1, 2, 4)
    err[0, 0, 2:], g[0, 0, 2] = 9.0, 5.0
    assert float(on._fair(err, g)) == 1.0 and float(on._fair(err, g * 0)) > 1.0
    print("[C] the first moment after a gap is not scored, the movement before it is not blamed, looks ahead stop there; falsifier: untold, it is: PASS")

    x = c["observations"].clone().requires_grad_(True)
    v = on._unroll(x, c["actions"], c["proprio"], gap=gap)
    on.rssm.decode(v["pred"][:, 20]).square().sum().backward()
    assert x.grad[:, :16].abs().sum() > 0
    far = on._unroll(c["observations"], c["actions"], c["proprio"], gap=gap * 3)["pred"][:, 16]
    assert (far - u["pred"][:, 16]).abs().max() > 1e-6 and torch.equal(u["pred"][:, :16], on._unroll(c["observations"], c["actions"], c["proprio"])["pred"][:, :16])
    m = on.train_step(**c, gap=gap)
    assert np.isfinite(m["total"]) and on.rssm.gap_tok.weight.grad.abs().sum() > 0
    print("[D] the moments before a gap reach those after it, and its length matters: PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c, gap, got = clip("cuda"), gap.cuda(), []
        for rec in (False, True):
            wm = model("cuda", gap_token=True, record=rec)
            out = loss(wm, c, gap=gap)
            out["total"].backward()
            got.append((float(out["total"]), torch.cat([p.grad.flatten() for p in wm.parameters() if p.grad is not None])))
            assert wm.recorded_batches == int(rec)
        d = float((got[0][1] - got[1][1]).norm() / got[0][1].norm())
        assert abs(got[0][0] - got[1][0]) < 1e-4 * abs(got[0][0]) and d < 1e-3, (got[0][0], got[1][0], d)
        print(f"[E] recorded and plain walk agree on a stitched lesson (gradients {d:.0e} apart): PASS")
    else:
        print("[E] skipped: no CUDA")
    from developmental_ai.world_model.wm2 import gap_code
    g = torch.arange(0, 5000).float()
    code = gap_code(g)
    near = (code[1:] - code[:-1]).norm(dim=1).min()
    old = (torch.log1p(torch.tensor(90.0)) - torch.log1p(torch.tensor(89.0))) / 10
    assert code.shape == (5000, 33) and float(near) > 1.0 and float(old) < 0.002 and torch.isfinite(gap_code(torch.tensor([1e6]))).all()
    assert len(torch.unique(torch.round(code * 1e4), dim=0)) == 5000
    print(f"[gap code] one moment more or less moves it by at least {float(near):.2f} (the logarithm alone: {float(old):.4f} at 90); 5,000 gaps, 5,000 codes: PASS")
    print("[gap_token] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
