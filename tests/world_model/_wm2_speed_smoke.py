"""WM2's speed settings give the same numbers, faster (owner 2026-12-22: "Is there a way we not walk through 32 moments one by one,
but by doing them all at once"; GOV-037 5.6 "Where a decision's time goes").

Arguments: `pieces` (seconds) | `compiled` (a cold compile takes about a minute on a laptop) | nothing = both.
"""
import copy
import sys

import numpy as np
import torch

from developmental_ai.world_model.wm2 import WM2WorldModel


def main(which) -> int:
    gen = torch.Generator().manual_seed(5)
    B, T = 3, 16
    data = dict(observations=torch.rand(B, T, 3 * 64 * 64, generator=gen), actions=2 * torch.rand(B, T, 2, generator=gen) - 1,
                rewards=torch.rand(B, T, generator=gen), continues=torch.ones(B, T), proprio=torch.rand(B, T, 4, generator=gen))

    def losses_and_grads(tweak=None, **kw):
        torch.manual_seed(3)
        m = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=4, **kw)
        with torch.no_grad():                                     # a start whose prediction is not "nothing changes"
            m.rssm.dyn_out.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(4))
        m.train()
        if tweak:
            tweak(m)
        np.random.seed(0)
        out = m.compute_loss(**data)
        out["total"].backward()
        return m, {k: float(v.detach()) for k, v in out.items()}, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    def apart(a, b):
        return float(torch.sqrt(sum(((a[n] - b[n]) ** 2).sum() for n in a)) / torch.sqrt(sum((a[n] ** 2).sum() for n in a)))

    base, l0, g0 = losses_and_grads()
    if "pieces" in which:
        assert base.stride == 0 and not base.compile_step, "speed settings are off by default"
        whole, l1, g1 = losses_and_grads(stride=16)                   # as long as the clip: not cut
        cut, l4, g4 = losses_and_grads(stride=4)
        assert whole.strided_batches == 0 and cut.strided_batches == 1
        worst = max(abs(l0[k] - l4[k]) / max(1e-6, abs(l0[k])) for k in l0)
        assert worst < 1e-4 and apart(g0, g1) < 1e-4, (worst, apart(g0, g1))
        cos = float(sum((g0[n] * g4[n]).sum() for n in g0) / (torch.sqrt(sum((g ** 2).sum() for g in g0.values()))
                                                             * torch.sqrt(sum((g ** 2).sum() for g in g4.values()))))
        assert 1e-3 < apart(g0, g4) and cos > 0.5, (apart(g0, g4), cos)

        def forget(m):                                                # FALSIFIER: pieces that start from nothing, not from the cut's state
            keep = m._walk
            m._walk = lambda h, z, a, f, pr: keep(h * 0, z * 0, a, f, pr)
        _, lf, _ = losses_and_grads(tweak=forget, stride=4)
        off = max(abs(l0[k] - lf[k]) / max(1e-6, abs(l0[k])) for k in ("reconstruction", "kl"))
        assert off > 100 * max(worst, 1e-7), (off, worst)
        print(f"[A] off by default; side-by-side pieces give the same losses (worst {worst:.0e}; falsifier, forgetting at the cuts: "
              f"{off:.0e}); their lesson points the same way (cosine {cos:.3f}): PASS")
    if "compiled" in which:
        comp, lc, gc = losses_and_grads(compile_step=True)
        assert max(abs(l0[k] - lc[k]) / max(1e-6, abs(l0[k])) for k in l0) < 1e-4 and apart(g0, gc) < 1e-4, apart(g0, gc)
        twin = copy.deepcopy(comp)
        assert comp._compiled is not None and twin._compiled is None and torch.isfinite(twin.compute_loss(**data)["total"])
        print(f"[B] the compiled step gives the same lesson ({apart(g0, gc):.0e}) and survives a copy: PASS")
    print("[wm2_speed] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["pieces", "compiled"]))
