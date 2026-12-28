"""What is drawn worst counts more (world_model.wm2.look_harder, default off; GOV-038 3.15).

  A  off: the same loss, weights and step as a model that never heard of it, to the bit, and no new number is told.
  B  on: a small thing left undrawn gets nearly all of the lesson, where it gets about half without. FALSIFIER: at 1, where nothing counts more, the plain loss.
  C  it weighs what is seen, never what is foreseen: the predictions' losses are the same with it and without.
  D  `reconstruction` stays the plain error, and so does what the replay is told; importance weights are honoured; a setting between 0 and 1 is refused.
"""
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from _gap_token_smoke import B, T, clip, loss, model, refused  # noqa: E402


def main() -> int:
    c, plain, off, on = clip(), model(), model(look_harder=0.0), model(look_harder=8.0)
    assert all(torch.equal(v, m.state_dict()[k]) for m in (off, on) for k, v in plain.state_dict().items())
    a, b, h = loss(plain, c), loss(off, c), loss(on, c)
    assert a.keys() == b.keys() and "look" not in a and all(torch.equal(a[k], b[k]) for k in a)
    assert on.init_kwargs["look_harder"] == 8.0 and plain.init_kwargs["look_harder"] == 0.0
    print("[A] off: the lesson as before, to the bit: PASS")

    seen = torch.full((B * T, 3, 32, 32), 0.5)                    # a drawing with a faint error everywhere and a ball it left out
    seen[:, :, 10:13, 10:13] = 0.95                               # 9 of 1,024 points
    def share(wm):
        drawn = torch.full_like(seen, 0.53).requires_grad_(True)
        with torch.no_grad():
            u = wm._unroll(c["observations"], c["actions"], c["proprio"])
        u["tgt"], first = seen.view(B, T, 3, 32, 32), [drawn]
        wm._unroll = lambda *x, **k: u
        wm._drawn = lambda sl: first.pop() if first else torch.zeros(len(sl), 3, 32, 32)      # the first drawing asked for is that of the seen moments
        out = loss(wm, c)
        out["total"].backward()
        g = drawn.grad.abs().sum((0, 1))
        return float(g[10:13, 10:13].sum() / g.sum()), out
    (without, p), (with_it, q), (one, o) = share(model()), share(model(look_harder=8.0)), share(model(look_harder=1.0))
    assert without < 0.12 and with_it > 3 * without and abs(one - without) < 1e-6 and float(q["look"]) > 3 * float(q["reconstruction"]), (without, with_it, one)
    assert torch.isclose(o["total"], p["total"])
    print(f"[B] a small thing left out of the drawing: {without:.2f} of the push without, {with_it:.2f} with; falsifier: at 1, {one:.2f}: PASS")

    assert all(torch.equal(a[k], h[k]) for k in a if k != "total") and float(h["look"]) > float(h["reconstruction"])
    assert torch.isclose(h["total"] - a["total"], 100.0 * (h["look"] - a["reconstruction"]), rtol=1e-4)
    print("[C] only the drawing of what is seen is weighed; every prediction's loss is untouched: PASS")

    pa, ph = (loss(m, c, per_sample=True)["_per_sample"] for m in (plain, on))
    assert torch.equal(pa, ph)
    only = torch.zeros(B); only[0] = B
    w = loss(on, c, importance_weights=only)
    first = {k: v[:1] for k, v in c.items()}
    assert torch.isclose(w["look"], loss(on, first)["look"], rtol=1e-4) and refused(lambda: model(look_harder=0.5)) and refused(lambda: model(look_harder=-1.0))
    m = on.train_step(**c)
    assert np.isfinite(m["total"]) and m["look"] > m["reconstruction"] and on.updates == 1
    print("[D] the plain error is what is told; weights honoured; nonsense refused: PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c, got = clip("cuda"), []
        for rec in (False, True):
            wm = model("cuda", look_harder=8.0, record=rec, lean=True)
            out = loss(wm, c)
            out["total"].backward()
            got.append((float(out["total"].detach()), torch.cat([p.grad.flatten() for p in wm.parameters() if p.grad is not None])))
            assert wm.recorded_batches == int(rec)
        d = float((got[0][1] - got[1][1]).norm() / got[0][1].norm())
        assert abs(got[0][0] - got[1][0]) < 1e-4 * abs(got[0][0]) and d < 1e-3, (got[0][0], got[1][0], d)
        print(f"[E] the recorded walk teaches the same with it (gradients differ by {d:.1e}): PASS")
    else:
        print("[E] skipped: no CUDA")
    print("[look_harder] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
