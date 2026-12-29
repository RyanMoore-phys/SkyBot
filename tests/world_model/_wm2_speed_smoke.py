"""WM2's recorded walk is the same lesson, faster (owner 2026-12-22: "Is there a way we not walk through 32 moments one by one, but by
doing them all at once"; "If there are better options for the lesson being short than 8 moments, that would be best"; GOV-037 5.6).

A and B run anywhere. C to F need a CUDA card, and say so when there is none.
"""
import copy
import sys

import numpy as np
import torch

from developmental_ai.world_model.wm2 import WM2WorldModel

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def data(B=3, T=16, dev=DEV):
    g = torch.Generator().manual_seed(5)
    return {k: v.to(dev) for k, v in dict(observations=torch.rand(B, T, 3 * 64 * 64, generator=g), proprio=torch.rand(B, T, 4, generator=g),
            actions=2 * torch.rand(B, T, 2, generator=g) - 1, rewards=torch.rand(B, T, generator=g), continues=torch.ones(B, T)).items()}


def make(record, dev=DEV):
    torch.manual_seed(3)
    m = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=4, record=record)
    with torch.no_grad():                                         # a start whose prediction is not "nothing changes"
        m.rssm.dyn_out.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(4))
    return m.to(dev).train()


def lesson(m, d, times=1):
    m.zero_grad(set_to_none=True)
    for _ in range(times):
        np.random.seed(0)
        out = m.compute_loss(**d)
        out["total"].backward()
    return float(out["total"].detach()), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def apart(a, b):
    assert set(a) == set(b), set(a) ^ set(b)
    return float(torch.sqrt(sum(((a[n] - b[n]) ** 2).sum() for n in a) / sum((a[n] ** 2).sum() for n in a)))


def main() -> int:
    d = data()
    assert not WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64).record
    print("[A] off by default: PASS")
    # B. the lesson of a LATE moment reaches the very first picture: nothing is cut (what pieces of 8 would have lost)
    m = make(False)
    f = torch.rand(1, 16, 64, 64, device=DEV, requires_grad=True)
    post = m._walk(f, torch.zeros(1, 16, 2, device=DEV), torch.zeros(1, 16, 4, device=DEV))[1]
    (post[:, -1] ** 2).sum().backward()
    far, near = float(f.grad[:, 0].abs().sum()), float(f.grad[:, -1].abs().sum())
    assert far > 0 and near > 0
    print(f"[B] the last moment teaches the first one, 15 moments back (share {far / near:.1e} of the last): PASS")
    if DEV == "cpu":
        r = make(True)
        lesson(r, d)
        assert r.recorded_batches == 0
        print("[C-F] SKIPPED: no CUDA card here; without one `record` walks plainly")
        print("[wm2_speed] ALL PASS")
        return 0
    base, rec = make(False), make(True)
    (l0, g0), (l1, g1) = lesson(base, d), lesson(rec, d)
    twice0, twice1 = lesson(base, d, 2)[1], lesson(rec, d, 2)[1]
    assert rec.recorded_batches == 3 and base.recorded_batches == 0
    assert abs(l0 - l1) < 1e-5 * abs(l0) and apart(g0, g1) < 1e-5 and apart(twice0, twice1) < 1e-5, (l0, l1, apart(g0, g1), apart(twice0, twice1))
    print(f"[C] the same lesson (apart {apart(g0, g1):.0e}; two lessons added up {apart(twice0, twice1):.0e}): PASS")
    # D. a life of updates stays the same life; the plain model against ITSELF is the floor
    def life(m, n=40):
        np.random.seed(1)
        for i in range(n):
            d2 = {k: v.roll(i, 0) for k, v in d.items()}
            m.train_step(**d2)
        return torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    start = torch.cat([p.detach().reshape(-1) for p in make(False).parameters()])
    a, a2, b = life(make(False)), life(make(False)), life(make(True))
    moved, floor, gap = float((a - start).norm()), float((a - a2).norm()), float((a - b).norm())
    assert gap < 0.02 * moved, (gap, floor, moved)
    print(f"[D] after 40 updates the weights are {gap / moved:.1e} of the way apart (the plain walk against itself {floor / moved:.1e}): PASS")
    # E. a recording cannot go stale: loaded weights, moved weights, a copy
    other = make(False)
    with torch.no_grad():
        for p in other.parameters():
            p.mul_(1.1)
    rec.load_state_dict(other.state_dict())
    e1 = apart(lesson(other, d)[1], lesson(rec, d)[1])
    for p in rec.rssm.parameters():
        p.data = p.data.clone() * 0.9
    for p in other.rssm.parameters():
        p.data = p.data * 0.9
    e2 = apart(lesson(other, d)[1], lesson(rec, d)[1])
    twin = copy.deepcopy(rec)
    assert not twin._tapes
    with torch.no_grad():
        for p in rec.parameters():                                # FALSIFIER: the copy must not read the original's weights
            p.mul_(0.5)
    e3 = apart(lesson(other, d)[1], lesson(twin, d)[1])
    assert max(e1, e2, e3) < 1e-5, (e1, e2, e3)
    guard, rec2 = WM2WorldModel._replay, make(True)
    lesson(rec2, d)
    stale = dict(rec2._tapes)
    for p in rec2.rssm.parameters():
        p.data = p.data.clone() * 0.9
    rec2._tapes = dict(stale, where=tuple(p.data_ptr() for p in rec2.rssm.parameters()))      # FALSIFIER: the guard blinded
    right = make(False)
    for p in right.rssm.parameters():
        p.data = p.data * 0.9
    e4 = apart(lesson(right, d)[1], lesson(rec2, d)[1])
    assert e4 > 1e-3, e4
    print(f"[E] loaded, moved and copied weights are followed ({e1:.0e}, {e2:.0e}, {e3:.0e}; guard blinded {e4:.0e}): PASS")
    # F. other shapes, and a reset inside a clip, fall back to the plain walk with the right answer
    m, n = make(True), make(False)
    walked = 0
    for B, T in ((3, 16), (2, 16), (3, 12), (1, 16), (2, 12), (1, 12)):
        q = data(B, T)
        had = m.recorded_batches
        assert apart(lesson(n, q)[1], lesson(m, q)[1]) < 1e-5, (B, T)
        walked += m.recorded_batches == had
    kept, before = len(m._tapes) - 1, m.recorded_batches
    assert walked >= 6 - kept > 0, ("a lesson walked plainly was counted as recorded", walked, kept)
    cut = torch.zeros(3, 16, device=DEV)
    cut[:, 5] = 1
    assert kept <= m.MAX_TAPES and apart(lesson(n, dict(d, is_first=cut))[1], lesson(m, dict(d, is_first=cut))[1]) < 1e-5
    assert m.recorded_batches == before
    print(f"[F] six clip shapes right with {kept} recordings kept; a reset inside a clip is walked plainly: PASS")
    print("[wm2_speed] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
