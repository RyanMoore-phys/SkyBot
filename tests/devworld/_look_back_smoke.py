"""Contracts of LB-3 and LB-4 (GOV-039 section 5; tools/devworld/look_back.py).

  A  finding: 600 moments away the FIRST suspect is the true press, far more often than the newest, the loudest or a random moment; the other ways of picking are what they say.
     FALSIFIER: the same life and noticing, but what is alike is scrambled: no longer found.
  B  pairs: `right` holds only true pairs; `wrong` holds none, with the same lightings and only presses of this life.
  C  a stitched lesson tells no lie: both halves are lived moments in their order, the gap is exactly the moments skipped, the thing stands where it says,
     and its place is drawn. FALSIFIER: a cause after its effect is refused.
  D  studying: the ordinary half is the same clips in every way; `ordinary` is told no gap; the stitched half tells one a lesson.
  E  `own` reads no truth: the truth's names never reach it.
  G  the measure: a stand-in brain that knows the law foresees the lamp (link 1). FALSIFIERS, each a brain with one thing missing: one that expects a lamp after any memory,
     one that never does, one a moment late, one that is not told the gap: link about 0.
  F  a real WM2 (small) takes a saved brain without gap weights, studies and is read; another brain's weights are refused.
"""
import inspect
import os
import sys
import tempfile

import numpy as np
import torch

sys.path[:0] = [".", "tools/devworld", "tests/devworld"]
import look_back as K  # noqa: E402
import open_questions as Q  # noqa: E402
from _open_questions_smoke import life  # noqa: E402


def seen(on, n, seed=0):
    """What a brain that notices everything would have: a surprise and a picture at every happening."""
    rng = np.random.default_rng(seed)
    s, pic = np.full(n, 1e-4, np.float32), np.zeros((n, 3, 8, 8), np.float32)
    for i, (k, big) in enumerate((("decoy", 2e-3), ("button", 1.5e-3), ("random", 3e-2), ("lawful", 3e-2))):
        t = on[k][on[k] < n]
        s[t] = np.maximum(s[t], big * rng.uniform(0.8, 1.2, len(t)))
        pic[t, 0, i, i] = 1.0
    return s, pic


def main() -> int:
    n, d = 60000, 600
    on = life(1, d, n)
    on = {k: v[v < n] for k, v in on.items()}
    r = K.find(*seen(on, n), on, d, n)
    assert r["found"] and r["looking_first"] > 0.8 and max(r[k + "_first"] for k in ("newest", "surprising", "random")) < 0.3, r
    s1, p1 = seen(on, n)
    mixed = p1.copy()
    at = np.flatnonzero(s1 > 1e-3)
    mixed[at] = p1[np.random.default_rng(3).permutation(at)]
    f = K.find(s1, mixed, on, d, n)
    assert not f["found"] and f["looking_first"] < 0.4 and f["newest_first"] == r["newest_first"], f
    tiny = {k: np.array(v) for k, v in dict(button=[5000, 5700, 6400], lawful=[5600, 6300, 7000], decoy=[], random=[6950]).items()}
    s2, p2 = np.full(8000, 1e-4, np.float32), np.zeros((8000, 3, 8, 8), np.float32)
    s2[tiny["button"]], s2[tiny["lawful"]], s2[6950] = 2e-3, 3e-2, 9e-2
    z = K.find(s2, p2, tiny, 600, 8000)
    assert z["cases"] == 3 and z["newest"] == 1.0 and z["newest_first"] == round(2 / 3, 3) and z["surprising_first"] == round(1 / 3, 3), z
    print(f"[A] found {r}; falsifier (alike scrambled): first suspect right {f['looking_first']}: PASS")

    rng, n1 = np.random.default_rng(0), 20000
    one = {k: v[v < n1] for k, v in life(2, 100, n1).items()}
    right, wrong = (K.pairs_of(w, one, 100, n1, np.random.default_rng(0)) for w in ("right", "wrong"))
    assert len(right) > 80 and all(t - c == 100 for c, t in right) and all(abs(t - c - 100) > 8 and c < t for c, t in wrong)
    assert set(t for _, t in wrong) <= set(t for _, t in right) and len(wrong) > 0.9 * len(right) and set(c for c, _ in wrong) <= set(one["button"].tolist())
    calm = K.quiet(right, one["lawful"], one["button"], n1, np.random.default_rng(5))
    assert len(calm) == len(right) and all(t - c == 100 for c, t in calm)
    for c, t in calm:                                             # every moment a quiet lesson can show: no press in the memory, no lamp lit in the stretch
        assert not ((one["button"] >= c - K.BEFORE - 4) & (one["button"] < c - K.BEFORE + K.FIRST)).any() and not ((one["lawful"] > t - K.Q_AT[1] - 6) & (one["lawful"] < t + K.THEN)).any()
    print(f"[B] {len(calm)} quiet pairs; {len(right)} true pairs, {len(wrong)} wrong ones of the same lightings: PASS")

    ix, gap, at = K.stitch(right, rng)
    c, t = np.array(right).T
    assert ix.shape == (len(right), 32) and (ix[np.arange(len(t)), at] == t).all() and (np.diff(ix, axis=1) >= 1).all() and ix.min() >= 0 and ix.max() < n1
    assert (gap[:, 1:] == np.diff(ix, axis=1) - 1).all() and (gap[:, 0] == 0).all() and ((gap > 0).sum(1) == 1).all() and len(set(at.tolist())) > 8
    assert (ix[np.arange(len(c)), K.BEFORE] == c).all()
    try:
        K.stitch([(500, 480)], rng)
        raise AssertionError("a cause after its effect was accepted")
    except ValueError:
        pass
    print("[C] order, place and gap are true; the wrong way round is refused: PASS")

    class Seen:
        def __init__(self):
            self.x, self.gap = [], []

        def train(self):
            pass

        def train_step(self, x, a, z, o, proprio=None, gap=None):
            self.x.append(x[:, :, 0].numpy()), self.gap.append(None if gap is None else gap.numpy())
            return {"total": 0.0, "kl": 0.0}
    c1 = {"observations": np.zeros((n1, 3), np.uint8), "actions": np.zeros((n1, 2), np.float32), "feel": np.zeros((n1, 6), np.float32)}
    c1["observations"][:, 0] = np.arange(n1) % 251
    got = {}
    for w, p in (("ordinary", None), ("right", right), ("wrong", wrong)):
        got[w] = Seen()
        told = K.learn(got[w], c1, p, 20, 3, "cpu", log=lambda *a, **k: None, calm=calm if p else None)
        assert told == (0 if p is None else 40), (w, told)
    for w in ("right", "wrong"):
        assert all(np.array_equal(a[:2], b[:2]) for a, b in zip(got[w].x, got["ordinary"].x)) and all((g[:2] == 0).all() and (g[2:, K.FIRST] > 0).all() for g in got[w].gap)
    first = lambda ps: {(c - K.BEFORE) % 251 for c, _ in ps}
    assert all(round(float(b[2, 0]) * 255) in first(right) and round(float(b[3, 0]) * 255) in first(calm) for b in got["right"].x)
    assert all(g is None for g in got["ordinary"].gap) and not np.array_equal(got["right"].x[0][2:], got["ordinary"].x[0][2:])
    print("[D] the ordinary half is the same lessons in every way; one gap told a stitched lesson: PASS")

    assert list(inspect.signature(K.own_pairs).parameters) == ["s", "pic", "n", "seed"]
    s0, p0 = seen(on, n)
    blind = K.find(np.zeros_like(s0), p0, on, d, n)               # a brain that notices nothing: every case a miss, not a crash
    assert K.own_pairs(np.zeros_like(s0), p0, n) == [] and not blind["found"] and blind["cases"] > 0 and blind["looking"] == 0.0, blind
    mine = K.own_pairs(*seen(on, n), n)
    law = set(on["lawful"].tolist())
    good = [t in law and K.is_cause(p, t - d) for p, t in mine]
    assert len(mine) > 20 and np.mean(good) > 0.6, (len(mine), np.mean(good))
    print(f"[E] by itself it pairs {len(mine)} happenings, {np.mean(good):.2f} of them truly: PASS")

    lit = np.zeros(n1, bool)
    for t in one["lawful"]:
        lit[t:t + 6] = True
    c3 = dict(c1, observations=np.stack([np.full(n1, 40), lit * 200, np.arange(n1) % 2], 1).astype(np.uint8))      # background, the lamp, a flicker
    c3["feel"][:, 0] = np.isin(np.arange(n1), one["button"])      # the stand-in "sees" a press here

    class Knows:
        """Keeps the picture as it is; after a memory with a press, lights the lamp `100` moments after it."""
        def __init__(self, any_=False, never=False, late=0, untold=False):
            self.rssm, self.how = self, (any_, never, late, untold)

        def eval(self):
            pass

        def decode(self, z):
            return z

        def _unroll(self, x, a, f, gap):
            any_, never, late, untold = self.how
            tgt = x[..., None, None].clone()
            pred = torch.cat([tgt[:, :1], tgt[:, :-1]], 1)
            for i in range(len(x)):
                p = np.flatnonzero(f[i, :K.FIRST, 0].numpy())
                p = p[0] if len(p) else (K.BEFORE if any_ else None)
                if p is not None and not never:
                    due = int(p + 100 - (0 if untold else int(gap[i].sum()))) + late
                    if K.FIRST < due < 32:
                        pred[i, due, 1] = 200 / 255
            return {"tgt": tgt, "pred": pred}
    links = {k: K.foresee(Knows(**kw), c3, one, 100, n1, 0, "cpu") for k, kw in dict(knows={}, any=dict(any_=True), never=dict(never=True), late=dict(late=1), early=dict(late=-1),
                                                                                   untold=dict(untold=True)).items()}
    got = {k: v["link"] for k, v in links.items()}
    assert got["knows"] > 0.99 and all(abs(got[k]) < 0.1 for k in got if k != "knows"), got
    assert links["any"]["right_memory"]["lamp_foreseen"] > 0.99 and links["knows"]["wrong_memory"]["lamp_foreseen"] < 0.1, links
    print(f"[G] link {got}: PASS")

    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.set_num_threads(2)
    m, small = 1500, dict(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=6)
    c2 = {"observations": rng.integers(0, 255, (m, 3 * 64 * 64), np.uint8), "actions": np.zeros((m, 2), np.float32), "feel": np.zeros((m, 6), np.float32)}
    tr = {"button": np.array([200, 500, 900]), "lawful": np.array([300, 600, 1000]), "decoy": np.array([], int), "random": np.array([], int)}
    with tempfile.TemporaryDirectory() as td:
        wm, path = WM2WorldModel(**small), os.path.join(td, "wm.pt")
        torch.save({"init": wm.init_kwargs, "state": wm.state_dict()}, path)
        back, new = K.brain(path, "cpu", gap_token=True)
        assert new and back.gap_token and all(torch.equal(v, back.state_dict()[k]) for k, v in wm.state_dict().items())
        before = {k: v.clone() for k, v in back.state_dict().items()}
        assert K.learn(back, c2, K.pairs_of("right", tr, 100, m, rng), 2, 0, "cpu", log=lambda *a, **k: None) == 4
        assert not torch.equal(before["rssm.gap_tok.weight"], back.state_dict()["rssm.gap_tok.weight"])
        r = K.foresee(back, c2, tr, 100, m, 0, "cpu")
        assert r["right_memory"]["cases"] == r["quiet_memory"]["cases"] == 3 and np.isfinite(r["link"]), r
        assert torch.equal(K.brain(path, "cpu", gap_token=True)[0].rssm.gap_tok.weight, before["rssm.gap_tok.weight"])      # every arm is born the same
        torch.save({"init": wm.init_kwargs, "state": {**wm.state_dict(), "stranger": torch.zeros(1)}}, path)
        try:
            K.brain(path, "cpu", gap_token=True)
            raise AssertionError("another brain's weights were accepted")
        except SystemExit:
            pass
    print("[F] a saved brain learns to be told a gap, is read, and a stranger is refused: PASS")
    print("[look_back] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
