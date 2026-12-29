"""The reader of the young-touch-reader test (tools/devworld/reach_seen_young.py; GOV-038 3.9.15) says yes only for what it should.

  A  `wins`: a better young reader is picked in most draws, an equal one in about half. FALSIFIER: a worse one hardly ever. A young one that is good only
     at full age wins less often than one that was good all along: the draw reads it at the age a life would.
  B  `paired` and `judge`: 3 of 4 brains 0.03 m nearer is a yes. FALSIFIERS: 2 of 4; one brain that much further; a gain inside its own error; three lives; a
     life with no young one, no comparison, too few exams or too little study. Helping and reaching are read apart.
  C  `read` refuses a life whose first reader was not kept, and reads a brain with no takeover as no gain.
Run: PYTHONPATH=.:tools python tests/devworld/_reach_seen_young_smoke.py
"""
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "devworld")]
import reach_seen_young as Y  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    near = rng.random(400) < 0.35                                 # touches come in clumps: a third of the balls, a stretch of moments each
    hit = np.zeros((400, 47), bool)
    for i in np.flatnonzero(near):
        a = rng.integers(0, 40)
        hit[i, a:a + rng.integers(3, 12)] = True
    say = lambda d: hit * d + rng.normal(0, 1, hit.shape) + rng.normal(0, 0.5, (400, 1))
    w = lambda o, y: Y.wins(o, y, hit, *Y.WINDOWS["half"], draws=200)
    old = say(1.8)
    good, equal, worse = ([say(d)] * len(Y.AGES) for d in (2.8, 1.8, 0.8))
    late = [say(0.8)] * (len(Y.AGES) - 1) + [good[-1]]
    g, e, b, l = w(old, good), w(old, equal), w(old, worse), w(old, late)
    assert g > 0.8 and 0.2 < e < 0.8 and b < 0.2 and l < g - 0.2, (g, e, b, l)
    print(f"[A] a better young reader is picked in {g:.2f} of draws, an equal one {e:.2f}, a worse one {b:.2f}, one good only at the very end {l:.2f}: PASS")

    def brain(gain, final=0.08, noise=0.03, **k):
        each = np.full(120, final)
        return {"raised": True, "trials": [{"took": True}], "of": 120, "lessons": 20352, "final_m": final, **Y.paired(each + gain + rng.normal(0, noise, 120), each), **k}
    j = lambda *b: Y.judge({str(i): x for i, x in enumerate(b)}, {})
    up, flat = (lambda **k: brain(0.05, **k)), (lambda **k: brain(0.0, **k))
    r = j(up(), up(), up(), flat())
    assert r["valid"] and r["helps"] and r["reaches"] and r["without"] == [None, 0, 0], r
    far = j(*(up(final=0.14) for _ in range(4)))
    assert far["helps"] and not far["reaches"], far
    for bad in ((up(), up(), flat(), flat()), (up(), up(), up(), brain(-0.05)), tuple(brain(0.04, noise=0.4) for _ in range(4))):
        assert j(*bad)["valid"] and not j(*bad)["helps"], j(*bad)
    for bad in ((up(),) * 3, (up(), up(), up(), up(raised=False)), (up(), up(), up(), up(trials=[])), (up(), up(), up(), up(of=119)), (up(), up(), up(), up(lessons=9000))):
        assert not j(*bad)["valid"] and not j(*bad)["helps"] and not j(*bad)["reaches"], j(*bad)
    print("[B] 3 of 4 nearer is a yes; too few, one worse, lost in its error, or a life that was not the test: no: PASS")

    from developmental_ai.policy.body_planner import SlotReader
    skin, first = SlotReader(64, 1), SlotReader(64, 1)
    keep = Y.P.load, Y.P.exam
    a = types.SimpleNamespace(life="x", seed=0, dry=False)

    def life(took, elder):
        w = {"trials": [{"took": t} for t in took], "elder": {"net": first.state_dict()} if elder else None}
        p = types.SimpleNamespace(skin=skin, kept={"raising": w}, touched=5, count={"learned": 81408}, learn_steps=4)
        Y.P.load = lambda *_: (types.SimpleNamespace(rssm=types.SimpleNamespace(D=64)), p)
        return Y.read(a, "cpu")
    same = lambda n: all(torch.equal(u, v) for u, v in zip(n.state_dict().values(), skin.state_dict().values()))
    Y.P.exam = lambda wm, l, net, dev, seed, balls, moments: {"each": [0.05 if same(net) else 0.12] * balls, "raw": {"seed": seed}}
    try:
        r, none = life([False, True], True), life([False], False)
        assert r["gains"] and abs(r["gain_m"] - 0.07) < 1e-9 and r["of"] == 120 and r["lessons"] == 20352 and r["first_within"] == 0, r
        assert none["gain_m"] == 0.0 and not none["gains"] and none["first_m"] == none["final_m"], none
        try:
            life([True], False)
        except ValueError:
            pass
        else:
            raise AssertionError("a takeover without the first reader was read as no gain")
    finally:
        Y.P.load, Y.P.exam = keep
    print("[C] the first reader is asked beside the acting one; no takeover is no gain; a takeover whose first reader is gone is refused: PASS")
    print("[reach_seen_young] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
