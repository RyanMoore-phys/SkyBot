"""The prediction reads the scene memory (world_model.wm2.scene_token, default off; GOV-039 8.6).

  A  off: no weight more, every shared weight the same to the bit; h does not touch the prediction (the witness of the gap).
  B  on: h moves the prediction, and what is learned from predicting reaches the scene memory. FALSIFIER: off, it does not.
  C  on, the looks ahead in training are the very steps imagination takes; the walk is the life lived moment by moment.
  D  on, a prediction without the scene memory is refused, never made silently.
  E  (CUDA) the recorded walk gives the plain walk's loss and gradients.
"""
import sys

import numpy as np
import torch

sys.path[:0] = [".", "tests/world_model"]
from _gap_token_smoke import B, T, clip, loss, model, refused  # noqa: E402


def main() -> int:
    c, off, on = clip(), model(), model(scene_token=True)
    a, b = off.state_dict(), {k: v for k, v in on.state_dict().items() if "scene_tok" not in k}
    assert a.keys() == b.keys() and all(torch.equal(v, a[k]) for k, v in b.items())
    sl, act, h = torch.randn(2, 5, 64), torch.randn(2, 2), torch.randn(2, 256)
    assert torch.equal(off.rssm.step(sl, act, h=h), off.rssm.step(sl, act))
    print("[A] off: no weight more, the same weights, the scene memory does not touch the prediction: PASS")

    assert (on.rssm.step(sl, act, h=h) - on.rssm.step(sl, act, h=-h)).abs().max() > 1e-6
    for wm, reaches in ((on, True), (off, False)):
        wm.zero_grad()
        m = loss(wm, c)
        (m["kl"] + m["horizon"]).backward()
        g = wm.rssm.scene.weight_hh.grad
        assert (g is not None and float(g.abs().sum()) > 0) == reaches, (reaches, g is None)
    print("[B] on: predicting teaches the scene memory; falsifier: off, it never does: PASS")

    with torch.no_grad():
        u = on._unroll(c["observations"], c["actions"], c["proprio"])
        st = {"h": u["h"][:, 9], "z": u["post"][:, 9].reshape(B, -1)}
        ahead, = on._look_ahead(u["post"][:, 9], u["a_in"][:, 10:16], u["h"][:, 9])
        for j in range(6):
            st = on.rssm.imagine_step(st, u["a_in"][:, 10 + j])
            assert torch.allclose(st["z"], ahead[:, j].reshape(B, -1), atol=1e-5), j
        np.random.seed(3)                                         # the plain looks ahead that training scores off the card: the same steps
        on.rssm.scene_tok.weight.mul_(30)                         # loud enough that a memory one moment off shows in the loss
        u = on._unroll(c["observations"], c["actions"], c["proprio"])
        t0s, k, e = np.random.randint(0, T - on.open_loop - 1, size=on.open_loop_starts), on.open_loop, []
        for t0 in t0s:
            z, = on._look_ahead(u["post"][:, t0], u["a_in"][:, t0 + 1:t0 + 1 + k], u["h"][:, t0])
            e.append(float(((on.rssm.decode(z.flatten(0, 1)) - u["tgt"][:, t0 + 1:t0 + 1 + k].flatten(0, 1)) ** 2).mean()))
        got, late = float(loss(on, c)["horizon"]), []
        for t0 in t0s:
            z, = on._look_ahead(u["post"][:, t0], u["a_in"][:, t0 + 1:t0 + 1 + k], u["h"][:, t0 + 1])
            late.append(float(((on.rssm.decode(z.flatten(0, 1)) - u["tgt"][:, t0 + 1:t0 + 1 + k].flatten(0, 1)) ** 2).mean()))
        off_by_one = abs(np.mean(late) - np.mean(e))              # the falsifier: a memory that already holds the next moment
        assert abs(got - np.mean(e)) < 0.05 * off_by_one and off_by_one > 1e-6, (got, np.mean(e), np.mean(late))
        st = on.rssm.initial_state(B, "cpu")
        for t in range(T):
            st, info = on.rssm.observe_step(st, u["a_in"][:, t], on.embed(c["observations"][:, t], c["proprio"][:, t]))
            assert torch.allclose(info["prior_z"], u["pred"][:, t].reshape(B, -1), atol=1e-4), t
    print("[C] a look ahead is imagination, step for step; the walk is the life as lived: PASS")

    assert refused(lambda: on.rssm.step(sl, act)) and refused(lambda: on.rssm.step(sl, None, h=h)) and refused(lambda: model(scene_token=True, action_token=False))
    assert np.isfinite(on.train_step(**c)["total"]) and on.init_kwargs["scene_token"] and np.isfinite(model(scene_token=True, inverse_weight=1.0).train_step(**c)["total"])
    print("[D] on, no prediction is made without the scene memory: PASS")

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.27)
        c, got = clip("cuda"), []
        for rec in (False, True):
            wm = model("cuda", scene_token=True, record=rec)
            out = loss(wm, c)
            out["total"].backward()
            got.append((float(out["total"]), torch.cat([p.grad.flatten() for p in wm.parameters() if p.grad is not None])))
            assert wm.recorded_batches == int(rec)
        d = float((got[0][1] - got[1][1]).norm() / got[0][1].norm())
        assert abs(got[0][0] - got[1][0]) < 1e-4 * abs(got[0][0]) and d < 1e-3, (got[0][0], got[1][0], d)
        print(f"[E] recorded and plain walk agree (gradients {d:.0e} apart): PASS")
    else:
        print("[E] skipped: no CUDA")
    print("[scene_token] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
