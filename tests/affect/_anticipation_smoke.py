"""GOV-030 AF-16, anticipation (channel R) (owner, 2026-11-18: "start building the next phase and queue it"; ASS-034 Amendment 12).
Mac-ok, a few seconds.

    PYTHONPATH=. python tests/affect/_anticipation_smoke.py

WHY. GOV-030 4.3: "the change a recalled event predicts here becomes channel R (fear and hope before the event)". SkyBot's event
records (AF-10) keep the situation before each surprise spike (context) and what followed (consequence C, the change of its own
predicted remaining life). R recalls the records whose context resembles the current situation and reports their weighted
consequence: fear (R < 0) or hope (R > 0) BEFORE the event recurs. Measured only; it pays nothing until validated (ADR-012).

Contracts:
  A  R reads 0 with no memory, with fewer than min_records records, and for a situation unlike any record (below the floor).
  B  Planted memories: contexts of kind X were followed by C = -1, kind Y by C = +0.5; a situation near X reads R close to -1,
     near Y close to +0.5.
  C  Falsifier: with the consequences shuffled across kinds, R no longer separates X from Y (it tracks the context-consequence
     association, not the mean of all memories).
  D  Causal and refreshed: R uses only records in the store when it is asked; a record added later counts only after the
     store has grown by rebuild_every (no record from the future, no rebuild every step).
  E  Off is unchanged: an appraisal fed S, K, C, N only writes dump rows and a summary with no R (as before AF-16).
  F  The instrument (tools/appraisal_anticipation.py): R that falls in the steps before planted deaths is beyond its circular-shift
     null; R that is noise is not (the falsifier); a dump without R reports R as None.
  H  The wave report (tools/anticipation_report.py): hazard with R falling in 2 of 3 seeds meets P-AF16-1; chaser with noise R
     does not meet P-AF16-2; a job whose dump has no R is INVALID; a wave with no valid job exits 1.
  I  Memory, not the last few seconds (cold review 2026-11-18): a stream's own records from its CURRENT life are not recalled
     (a planted same-life danger reads 0 for that stream, but -1 for another stream and for the next life); falsifier: without
     life starts the same query reads -1.
  J  Cost and robustness at the live scale: 50,000 records, 8 streams: one decision's R in under 40 ms (a full sort took about
     99 ms); a record whose context is not finite or of another width is ignored, not poisoning every R; a full store (a deque
     that drops its oldest) keeps the cache in step with it.
  G  Wiring: the loop computes R before this step's record is stored, only when affect.anticipation is enabled and the event
     store exists, and passes it to the appraisal; configs/universal.yaml ships it OFF.
"""
import json
import os
import random
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from developmental_ai.affect.anticipation import Anticipator  # noqa: E402
from developmental_ai.affect.appraisal import Appraisal  # noqa: E402

FAILS = []
D = 16


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class Store:
    def __init__(self):
        self.records, self.added, self.loaded = [], 0, 0

    def add(self, ctx, c):
        self.records.append({"context": list(map(float, ctx)), "effect": {"consequence": c}})
        self.added += 1


def kinds(seed=0):
    rng = np.random.default_rng(seed)
    X, Y = rng.normal(0, 1, D), rng.normal(0, 1, D)
    return rng, X, Y


def planted(rng, X, Y, n=40, shuffle=False):
    st = Store()
    cons = [-1.0] * n + [0.5] * n
    if shuffle:
        random.Random(1).shuffle(cons)
    for j in range(n):
        st.add(X + rng.normal(0, 0.2, D), cons[j])
    for j in range(n):
        st.add(Y + rng.normal(0, 0.2, D), cons[n + j])
    return st


def main():
    print("[anticipation] A: no memory, too few, unlike anything -> 0")
    rng, X, Y = kinds()
    a = Anticipator(min_records=16)
    r0 = a.values(Store(), [X])[0]
    few = Store()
    for _ in range(5):
        few.add(X, -1.0)
    a2 = Anticipator(min_records=16)
    r1 = a2.values(few, [X])[0]
    st = planted(rng, X, Y)
    a3 = Anticipator(floor=0.95)
    far = -(X + Y)
    r2 = a3.values(st, [far])[0]
    check(r0 == 0.0 and r1 == 0.0 and r2 == 0.0, f"A R {r0}, {r1}, {r2}")

    print("[anticipation] B: planted memories")
    a = Anticipator()
    rx, ry = a.values(st, [X + rng.normal(0, 0.2, D), Y + rng.normal(0, 0.2, D)])
    check(rx < -0.9 and 0.4 < ry < 0.6, f"B near X R={rx:.3f} (expect -1), near Y R={ry:.3f} (expect +0.5)")

    print("[anticipation] C: falsifier, consequences shuffled across kinds")
    rng2, X2, Y2 = kinds()
    sh = planted(rng2, X2, Y2, shuffle=True)
    a = Anticipator()
    sx, sy = a.values(sh, [X2, Y2])
    check(abs(sx - sy) < 0.6 and (ry - rx) > 1.2, f"C shuffled: near X {sx:.3f}, near Y {sy:.3f} (no longer apart); planted gap {ry - rx:.3f}")

    print("[anticipation] D: causal and refreshed by growth")
    rng3, X3, Y3 = kinds(3)
    st = planted(rng3, X3, Y3)
    a = Anticipator(rebuild_every=16)
    before = a.values(st, [X3])[0]
    for _ in range(5):                                          # five hopeful records of kind X: fewer than rebuild_every
        st.add(X3, 5.0)
    same = a.values(st, [X3])[0]
    for _ in range(11):
        st.add(X3, 5.0)
    after = a.values(st, [X3])[0]
    check(same == before and after > before + 1.0 and a.stats["rebuilds"] == 2,
          f"D R {before:.3f} -> {same:.3f} (5 new, not yet) -> {after:.3f} (16 new, rebuilt); rebuilds {a.stats['rebuilds']}")

    print("[anticipation] E: off is unchanged")
    d = tempfile.mkdtemp()
    ap = Appraisal(1, dump=os.path.join(d, "a.jsonl"), report_every=2)
    ap.step({"S": [1.0], "K": [0.5], "C": [-0.1], "N": [0.2]}, ["died"])
    line = ap.step({"S": [1.0], "K": [0.5], "C": [-0.1], "N": [0.2]}, [""])
    ap.close()
    rows = [json.loads(x) for x in open(os.path.join(d, "a.jsonl"))]
    check(all("R" not in r for r in rows) and "R=" not in (line or "") and set(rows[0]) == {"t", "s", "ev", "S", "K", "C", "N"},
          f"E rows {sorted(rows[0])}; line {line!r}")

    print("[anticipation] F: the instrument")
    import appraisal_anticipation as T

    def dump(path, r_fall, seed):
        g = np.random.default_rng(seed)
        with open(path, "w") as fh:
            t = 0
            for life in range(40):
                L = int(g.integers(40, 80))
                for k in range(L):
                    t += 1
                    died = k == L - 1
                    near = L - 1 - k
                    R = (-1.0 if (r_fall and 1 <= near <= 6) else 0.0) + float(g.normal(0, 0.1))
                    row = {"t": t, "s": 0, "g": "hazard", "ev": "died" if died else "", "C": float(g.normal(0, 0.1))}
                    if r_fall is not None:
                        row["R"] = R
                    fh.write(json.dumps(row) + "\n")
    p1, p2, p3 = (os.path.join(d, x) for x in ("fall.jsonl", "noise.jsonl", "none.jsonl"))
    dump(p1, True, 1)
    dump(p2, False, 2)
    dump(p3, None, 3)
    r_fall = T.analyse(T.load(p1), n_null=100)["hazard"]["R"]
    r_noise = T.analyse(T.load(p2), n_null=100)["hazard"]["R"]
    r_none = T.analyse(T.load(p3), n_null=100)["hazard"]["R"]
    check(r_fall["beyond_chance"] is True and r_fall["auroc_fall_before_death"] > 0.9 and r_noise["beyond_chance"] is False
          and r_none is None, f"F fall AUROC {r_fall['auroc_fall_before_death']:.3f} beyond {r_fall['beyond_chance']}; noise "
                              f"{r_noise['auroc_fall_before_death']:.3f} beyond {r_noise['beyond_chance']}; no R -> {r_none}")

    print("[anticipation] H: the wave report")
    import anticipation_report as AR
    w = os.path.join(d, "wave")
    for world, seed, fall in (("hazard", 1, True), ("hazard", 2, True), ("hazard", 3, False), ("chaser", 1, False), ("chaser", 2, False),
                              ("chaser", 3, None)):
        jd = os.path.join(w, world, f"tour_s{seed}")
        os.makedirs(jd, exist_ok=True)
        json.dump({"legs": [{"game": world, "trained": True}]}, open(os.path.join(jd, "result.json"), "w"))
        dump(os.path.join(jd, "appraisal.jsonl"), fall, 10 + seed)
    rep = AR.build(w)
    pr = rep["predictions"]
    check(pr["P-AF16-1 hazard"]["met"] is True and pr["P-AF16-1 hazard"]["seeds_beyond"] == [1, 2] and pr["P-AF16-2 chaser"]["met"] is False
          and 3 in rep["invalid"].get("chaser", {}), f"H hazard {pr['P-AF16-1 hazard']['seeds_beyond']}, chaser met "
                                                     f"{pr['P-AF16-2 chaser']['met']}, invalid {rep['invalid']}")
    os.makedirs(os.path.join(d, "empty"), exist_ok=True)
    check(AR.main(["--wave", os.path.join(d, "empty"), "--out", os.path.join(d, "o")]) == 1, "H an empty wave exits 1")

    print("[anticipation] I: memory, not the last few seconds")
    rng4, X4, Y4 = kinds(4)
    st = planted(rng4, X4, Y4)
    for r in st.records:
        r["stream"], r["step"] = 0, 100                          # every X/Y record written by stream 0 at step 100
    a = Anticipator()
    same_life, other_stream, next_life = a.values(st, [X4, X4, None], life_start=[50, 50, 0])[0], None, None
    a2 = Anticipator()
    other_stream = a2.values(st, [None, X4], life_start=[50, 50])[1]
    a3 = Anticipator()
    next_life = a3.values(st, [X4], life_start=[101])[0]
    a4 = Anticipator()
    no_life = a4.values(st, [X4])[0]
    check(same_life == 0.0 and other_stream < -0.9 and next_life < -0.9 and no_life < -0.9,
          f"I same life {same_life}, other stream {other_stream:.3f}, next life {next_life:.3f}, without life starts {no_life:.3f}")

    print("[anticipation] J: cost and robustness at the live scale")
    import time
    from collections import deque
    g = np.random.default_rng(5)
    big = Store()
    big.records = deque(maxlen=50000)
    for j in range(50000):
        big.records.append({"context": g.normal(0, 1, 64).tolist(), "effect": {"consequence": float(g.normal())}, "stream": j % 8, "step": j})
    big.added = 50000
    a = Anticipator()
    qs = [g.normal(0, 1, 64) for _ in range(8)]
    a.values(big, qs, life_start=[0] * 8)
    t0 = time.perf_counter()
    for _ in range(5):
        a.values(big, qs, life_start=[0] * 8)
    per = (time.perf_counter() - t0) / 5 * 1e3
    bad = Store()
    rngb, Xb, Yb = kinds(6)
    bad = planted(rngb, Xb, Yb)
    bad.add([float("nan")] * D, -1.0)
    bad.records.append({"context": [1.0] * (D + 3), "effect": {"consequence": -1.0}})
    bad.added += 1
    rb = Anticipator().values(bad, [Yb])[0]
    for j in range(300):                                       # the deque drops its oldest: the cache follows it
        big.records.append({"context": g.normal(0, 1, 64).tolist(), "effect": {"consequence": 0.0}, "stream": 0, "step": 60000 + j})
        big.added += 1
    a.values(big, qs)
    check(per < 40 and 0.4 < rb < 0.6 and a._raw.shape[0] == len(big.records) == 50000 and a._step[-1] == 60299 and a._step[0] == 300,
          f"J {per:.1f} ms a decision at 50,000 records; with a NaN and a ragged record R near Y {rb:.3f}; cache rows {a._raw.shape[0]}, "
          f"steps {a._step[0]}..{a._step[-1]}")

    print("[anticipation] G: wiring")
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    an = (cfg.get("affect") or {}).get("anticipation") or {}
    i_r = src.find('_vals["R"] = self._aff_ant.values(self._aff_store')
    i_add = src.find("self._aff_store.add(rec, truth=")
    check(src.count("Anticipator(") == 1 and 0 < i_r < i_add and src.count("line = ap.step(_vals, events, tags") == 1
          and 'if _anc.get("enabled") and getattr(self, "_aff_store", None) is not None' in src and an.get("enabled") is False,
          f"G R before the store add ({i_r} < {i_add}); config off ({an})")

    print("[anticipation] " + ("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
