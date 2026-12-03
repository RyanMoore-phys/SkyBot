"""Contracts for tools/appraisal_validate.py (GOV-030 Phase 2 step 3, AF-07). Synthetic dumps with KNOWN answers.

  A  AUROC: equals the pairwise probability on a small hand case, ties counted half; 0.5 for identical samples.
  B  KNOWN SIGNAL: a channel raised one step after each `died` reads AUROC near 1 at lag 1 and near 0.5 at lag 0; the shuffled
     control reads about 0.5 (the falsifier: an instrument that always finds a signal would fail it).
  C  SCORING AS WRITTEN: a dump built to meet P-AF07-1 scores it met; the same dump with the signal removed scores it not met;
     a world with no deaths scores it unmeasurable (None), never met.
  D  NO DUMP FAILS: an empty or missing dump exits 1.

Run:
    PYTHONPATH=. python tests/affect/_appraisal_validate_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402
import appraisal_validate as V  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def dump(path, worlds, signal=True, seed=0, T=3000):
    rng = np.random.default_rng(seed)
    with open(path, "w") as fh:
        for w in worlds:
            ev = np.where(rng.random(T) < 0.03, "died", "")
            for t in range(T):
                spike = signal and t > 0 and ev[t - 1] == "died"
                s = (3.0 if spike else 1.0) + 0.2 * rng.standard_normal()
                fh.write(json.dumps({"t": t, "s": 0, "g": w, "ev": str(ev[t]), "S": s, "K": 0.1}) + "\n")


def main() -> int:
    print("[appraisal-validate] GOV-030 AF-07")
    a = V.auroc([3, 2], [1, 2])          # pairs: 3>1, 3>2, 2>1, 2=2 (half) -> 3.5 / 4
    check("A", abs(a - 0.875) < 1e-12 and abs(V.auroc([1, 1], [1, 1]) - 0.5) < 1e-12, f"hand case {a}")
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "d.jsonl")
        dump(p, ["hazard", "chaser"])
        rows = V.table(V.load(p))
        r1, r0 = V._get(rows, "hazard", "died", "S", 1), V._get(rows, "hazard", "died", "S", 0)
        check("B", r1["auroc"] > 0.95 and abs(r0["auroc"] - 0.5) < 0.1 and abs(r1["shuffled"] - 0.5) < 0.1,
              f"lag 1 {r1['auroc']:.3f}, lag 0 {r0['auroc']:.3f}, shuffled {r1['shuffled']:.3f}")
        met = V.score(rows)["P-AF07-1"]["met"]
        dump(p, ["hazard", "chaser"], signal=False)
        not_met = V.score(V.table(V.load(p)))["P-AF07-1"]["met"]
        dump(p, ["hazard"])
        none = V.score(V.table(V.load(p)))["P-AF07-1"]["met"]
        check("C", met is True and not_met is False and none is None, f"met {met}; without the signal {not_met}; chaser absent {none}")
        empty = os.path.join(td, "e.jsonl")
        open(empty, "w").close()
        check("D", V.main(["--dump", empty, "--out", td]) == 1 and V.main(["--dump", os.path.join(td, "x"), "--out", td]) == 1,
              "empty and missing dumps exit 1")
        # E (Amendment 6): with NO signal and ~30 events per world, the first form's single-shuffle band fails by chance on some
        # of 20 seeds, while the circular-shift null's mean stays in its band on every seed; a real signal is beyond chance.
        old_fail, new_ok = 0, 0
        for sd in range(20):
            dump(p, ["hazard", "chaser"], signal=False, seed=100 + sd, T=1000)
            sc = V.score(V.table(V.load(p), seed=sd, n_null=60))
            old_fail += not sc["instrument_valid"]
            new_ok += bool(sc["instrument_valid_v2"])
        dump(p, ["hazard", "chaser"], T=1000)
        beyond = V._get(V.table(V.load(p), n_null=60), "hazard", "died", "S", 1)["beyond_chance"]
        check("E", new_ok == 20 and beyond is True,
              f"null-only dumps: old band failed {old_fail}/20, Amendment 6 valid {new_ok}/20; real signal beyond chance {beyond}")
        # F FALSIFIER: an instrument biased by +0.1 (a broken AUROC) must fail the Amendment 6 check.
        real = V.auroc
        V.auroc = lambda a, b: None if real(a, b) is None else min(1.0, real(a, b) + 0.1)
        try:
            dump(p, ["hazard", "chaser"], signal=False, T=1000)
            bad = V.score(V.table(V.load(p), n_null=60))["instrument_valid_v2"]
        finally:
            V.auroc = real
        check("F", bad is False, f"a +0.1-biased AUROC reads instrument_valid_v2 = {bad}")
    print(f"[appraisal-validate] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
