"""Contracts for tools/fast_fix_report.py (GOV-032 FT-1/FT-2; ASS-036 Amendment 5). Synthetic wave folders with KNOWN answers.

  A  MEASURES: deaths (leg 0, last third) and return (leg 3, first quarter) are exact on planted counts; the shares (static,
     hazard, familiar) and the death split by who chose are read from the right legs' fast-learner counters.
  B  THE CLAIMS: with fast arms far below slow (deaths) and fast_key far below fast (return), P-FL-1r, P-FT-3, P-FK-2 and
     P-FB-1 claim; fast_random equal to slow makes P-FR-1 claim; the shares make P-FT-1, P-FT-2, P-FK-1 true.
     FALSIFIER: the same wave with every fast arm equal to slow (and fast_key equal to fast, static shares high) claims nothing.
  C  INVALID: a job with three legs, or a fast arm without its static-leg counters, is invalid and not scored.
  D  THE SHIPPED REPORT RUNS: main() writes fast_fix.json with every prediction key.

Run:
    PYTHONPATH=. python tests/environments/_fast_fix_report_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fast_fix_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def leg_rows(n, death_every=None):
    return [{"t": t, "s": 0, "ev": ("died" if death_every and t % death_every == 0 else "")} for t in range(1, n + 1)]


def job(wave, arm, seed, d0, d3, legs=4, static=0.4, hazard=0.3, familiar=0.5, counters=True):
    d = os.path.join(wave, arm, f"tour_s{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "appraisal.jsonl"), "w") as f:
        for de in [d0, None, None, d3][:legs]:
            for r in leg_rows(400, de):
                f.write(json.dumps(r) + "\n")
    fast = arm.startswith("fast")

    def fl(i):
        if not fast or (i == 2 and not counters):
            return None
        share = {0: hazard, 2: static}.get(i, 0.2)
        return {"acted": share * 1000, "decisions": 1000, "estimates": (familiar if i == 3 else 0.5) * 1000,
                "deaths_acted": 2, "deaths_slow": 6}
    res = {"legs": [{"game": g, "trained": True, "seconds": 10.0, **({"fast_learner": fl(i)} if fl(i) else {})}
                    for i, g in enumerate(["hazard", "gift", "static", "hazard"][:legs])]}
    json.dump(res, open(os.path.join(d, "result.json"), "w"))


def build(w, good):
    for s in range(11, 21):
        j = s % 3
        job(w, "slow", s, 20 + j, 20 + j)
        job(w, "slow_aa", s, 20 + (j + 1) % 3, 20 + (j + 1) % 3)
        if good:
            job(w, "fast", s, 80, 20 + j, static=0.4, familiar=0.3)
            job(w, "fast_random", s, 20 + j, 20 + j)
            job(w, "fast_trust", s, 80, 20 + j, static=0.01, hazard=0.2)
            job(w, "fast_key", s, 80, 80, familiar=0.7)
            job(w, "fast_both", s, 80, 80, static=0.01)
        else:
            for a in ("fast", "fast_random", "fast_trust", "fast_key", "fast_both"):
                job(w, a, s, 20 + j, 20 + j, static=0.4, hazard=0.01, familiar=0.3)


def main() -> int:
    print("[fast-fix-report] GOV-032 FT-1/FT-2")
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w")
        job(w, "fast", 1, 20, 40, static=0.25, hazard=0.3, familiar=0.6)
        legs = json.load(open(os.path.join(w, "fast", "tour_s1", "result.json")))["legs"]
        m = R.job(os.path.join(w, "fast", "tour_s1", "appraisal.jsonl"), legs)
        # leg 0: last third = 134 rows (t 267..400), every 20 -> 7 deaths; leg 3 first quarter t 1..100, every 40 -> 2 deaths
        ok = (abs(m["deaths"] - 1000 * 7 / 134) < 1e-9 and abs(m["return"] - 20.0) < 1e-9 and abs(m["static_share"] - 0.25) < 1e-9
              and abs(m["hazard_share"] - 0.3) < 1e-9 and abs(m["familiar"] - 0.6) < 1e-9
              and abs(m["split_fast"] - 1000 * 2 / 300) < 1e-9 and abs(m["split_slow"] - 1000 * 6 / 700) < 1e-9)
        check("A", ok, f"measures { {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} }")

        g, b = os.path.join(td, "g"), os.path.join(td, "b")
        build(g, True)
        build(b, False)
        rg, rb = R.report(g), R.report(b)
        want = ("P-FL-1r", "P-FR-1", "P-FT-1", "P-FT-2", "P-FT-3", "P-FK-1", "P-FK-2", "P-FB-1")
        check("B", all(rg[k] is True for k in want) and not any(rb[k] for k in want),
              f"planted effects: {[(k, rg[k]) for k in want]}; none planted: {[(k, rb[k]) for k in want]}")

        c = os.path.join(td, "c")
        build(c, True)
        job(c, "slow", 11, 20, 20, legs=3)
        job(c, "fast_trust", 12, 80, 20, counters=False)
        rc = R.report(c)
        check("C", rc["invalid"].get("slow") == [11] and rc["invalid"].get("fast_trust") == [12],
              f"invalid {rc['invalid']}")

        out = os.path.join(td, "out")
        rc_main = R.main(["--wave", g, "--out", out])
        rep = json.load(open(os.path.join(out, "fast_fix.json")))
        check("D", rc_main == 0 and all(k in rep for k in R.KEYS), f"main() rc {rc_main}; keys present {all(k in rep for k in R.KEYS)}")
    print(f"[fast-fix-report] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
