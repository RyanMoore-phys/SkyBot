"""Each slot stays itself (world_model.wm2.stay_self, default off; GOV-038 3.20).

  A  off: the same loss, weights and step as a model that never heard of it, to the bit, and no new number is told.
  B  copies are told from nobody: ln(clips x slots). Slots that are themselves in every clip: near 0.
  C  FALSIFIER: slots that wear the same name tag in every clip, and hold nothing of their clip, do NOT pass. Within one picture alone they would.
  D  a pair across two worlds, or with unseen time between, is not asked; one clip alone teaches nothing.
  E  it acts: from birth, a few lessons keep the slots apart where the same lessons without it let them draw together. Nonsense is refused.
  F  (CUDA) the recorded walk teaches the same with it.
"""
import math
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from _gap_token_smoke import B, T, clip, loss, model, refused  # noqa: E402

K, D = 5, 64


def main() -> int:
    c, plain, off, on = clip(), model(), model(stay_self=0.0), model(stay_self=0.1)
    assert all(torch.equal(v, m.state_dict()[k]) for m in (off, on) for k, v in plain.state_dict().items())
    a, b, h = loss(plain, c), loss(off, c), loss(on, c)
    assert a.keys() == b.keys() and "self" not in a and "apart" not in a and all(torch.equal(a[k], b[k]) for k in a)
    assert all(torch.equal(a[k], h[k]) for k in a if k != "total") and torch.isclose(h["total"] - a["total"], 0.1 * h["self"], rtol=1e-3)
    assert on.init_kwargs["stay_self"] == 0.1 and plain.init_kwargs["stay_self"] == 0.0
    print("[A] off: the lesson as before, to the bit; on: every other number the same: PASS")

    ask, one = on._self_loss, torch.eye(D)
    copies = torch.randn(1, 1, 1, D).expand(B, T, K, D)
    own = one[:B * K].view(B, 1, K, D).expand(B, T, K, D)
    assert abs(float(ask(copies)) - math.log(B * K)) < 1e-4 and float(ask(own)) < 0.01
    print(f"[B] copies {float(ask(copies)):.2f} = ln {B * K}, themselves {float(ask(own)):.3f}: PASS")

    tags = one[:K].view(1, 1, K, D).expand(B, T, K, D)
    s = torch.nn.functional.normalize(tags[0, 0], dim=-1)
    alone = float(-torch.log_softmax(s @ s.T / on.SELF_HEAT, -1).diagonal().mean())
    assert abs(float(ask(tags)) - math.log(B)) < 0.01 and alone < 0.01
    print(f"[C] the same name tag in every clip: {float(ask(tags)):.2f} = ln {B}, where one picture alone would say {alone:.3f}: PASS")

    torn = own.clone()
    torn[:, T // 2:] = own.roll(1, 2)[:, T // 2:]                  # every slot is another one from here on
    at = torch.zeros(B, T)
    at[:, T // 2] = 1
    assert float(ask(torn)) > 0.2 and float(ask(torn, is_first=at)) < 0.01 and float(ask(torn, gap=at * 100)) < 0.01 and float(ask(own[:1])) == 0.0
    print("[D] no question across two worlds or over unseen time, none from one clip: PASS")

    def lived(w, n=40):
        wm = model(stay_self=w)
        wm.optimizer.param_groups[0]["lr"] = 1e-3
        np.random.seed(0)
        for i in range(n):
            m = wm.train_step(**{k: v[:, :12] for k, v in clip(seed=i).items()})
        wm.stay_self = 1e-9                                       # asked the same way of both
        return float(loss(wm, clip(seed=99))["apart"]), m
    (without, _), (with_it, m) = lived(0.0), lived(1.0)
    assert with_it > 3 * without and np.isfinite(m["total"]) and m["self"] > 0, (without, with_it)
    assert refused(lambda: model(stay_self=-1.0)) and refused(lambda: model(stay_self=float("nan")))
    print(f"[E] after 40 lessons from birth the slots are {without:.3f} apart without it, {with_it:.3f} with: PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c, got = clip("cuda"), []
        for rec in (False, True):
            wm = model("cuda", stay_self=0.1, record=rec, lean=True)
            out = loss(wm, c)
            out["total"].backward()
            got.append((float(out["total"].detach()), torch.cat([p.grad.flatten() for p in wm.parameters() if p.grad is not None])))
            assert wm.recorded_batches == int(rec)
        d = float((got[0][1] - got[1][1]).norm() / got[0][1].norm())
        assert abs(got[0][0] - got[1][0]) < 1e-4 * abs(got[0][0]) and d < 1e-3, (got[0][0], got[1][0], d)
        print(f"[F] the recorded walk teaches the same with it (gradients differ by {d:.1e}): PASS")
    else:
        print("[F] skipped: no CUDA")
    print("[stay_self] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
