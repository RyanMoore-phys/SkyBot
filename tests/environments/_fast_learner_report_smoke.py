"""Contracts for tools/fast_learner_report.py (GOV-032; ASS-036). Synthetic wave folders with KNOWN answers.

  A  LEGS AND MEASURES: a dump whose step counter restarts per leg is split into its four legs, and deaths, the one-shot
     difference, pickups and savings are exact on planted counts.
  B  THE CLAIM: a fast arm with far fewer deaths than slow on every seed claims P-FL-1; an arm equal to slow does not (falsifier).
  C  INVALID AND THE STATIC CHECK: a job with only three legs is invalid; P-FL-5 reads the fast arm's acted share in leg 2.

Run:
    PYTHONPATH=. python tests/environments/_fast_learner_report_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fast_learner_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def leg_rows(n, death_every=None, pickup_every=None, q1_death_every=None):
    rows = []
    for t in range(1, n + 1):
        ev = ""
        if q1_death_every and t <= n // 4 and t % q1_death_every == 0:
            ev = "died"
        elif death_every and t % death_every == 0:
            ev = "died"
        if pickup_every and t % pickup_every == 0:
            ev = "pickup"
        rows.append({"t": t, "s": 0, "ev": ev})
    return rows


def job(wave, arm, seed, death_every, legs=4, acted_static=0.0):
    d = os.path.join(wave, arm, f"tour_s{seed}")
    os.makedirs(d, exist_ok=True)
    plan = [dict(death_every=death_every, q1_death_every=10), dict(pickup_every=20), {}, dict(death_every=death_every, q1_death_every=40)]
    with open(os.path.join(d, "appraisal.jsonl"), "w") as f:
        for p in plan[:legs]:
            for r in leg_rows(400, **p):
                f.write(json.dumps(r) + "\n")
    fl = lambda share: {"acted": share * 100, "decisions": 100}  # noqa: E731
    res = {"legs": [{"game": g, "trained": True, "seconds": 10.0, "fast_learner": fl(acted_static if i == 2 else 0.3)}
                    for i, g in enumerate(["hazard", "gift", "static", "hazard"][:legs])]}
    json.dump(res, open(os.path.join(d, "result.json"), "w"))


def main() -> int:
    print("[fast-learner-report] GOV-032")
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w")
        job(w, "slow", 1, 20)
        legs = R.legs_from_dump(os.path.join(w, "slow", "tour_s1", "appraisal.jsonl"))
        m = R.job_measures(os.path.join(w, "slow", "tour_s1", "appraisal.jsonl"))
        # leg 0 (400 steps): last third = rows 266..399 (134 rows, t 267..400) with deaths every 20 -> 7; first quarter (t 1..100)
        # every 10 -> 10 (100 per 1,000); second quarter every 20 -> 5 (50); leg 1 pickups every 20 in the last third -> 7;
        # leg 3 first quarter: the every-20 schedule still applies there -> 5 (50 per 1,000)
        check("A", len(legs) == 4 and abs(m["deaths"] - 1000 * 7 / 134) < 1e-9 and abs(m["oneshot"] - (-50.0)) < 1e-9
              and abs(m["pickups"] - 1000 * 7 / 134) < 1e-9 and abs(m["savings"] - (50.0 - 100.0)) < 1e-9,
              f"legs {len(legs)}; measures {({k: round(v, 3) for k, v in m.items()})}")

        for s in range(1, 7):
            job(w, "slow", s, 20 + s % 3)
            job(w, "slow_aa", s, 20 + (s + 1) % 3)
            job(w, "fast", s, 80, acted_static=0.01)
        rep = R.report(w)
        e = os.path.join(td, "e")
        for s in range(1, 7):
            job(e, "slow", s, 20 + s % 3)
            job(e, "slow_aa", s, 20 + (s + 1) % 3)
            job(e, "fast", s, 20 + s % 3)
        eq = R.report(e)
        check("B", rep["P-FL-1"] is True and eq["P-FL-1"] is False, f"fewer deaths claims {rep['P-FL-1']}; equal arm claims {eq['P-FL-1']}")

        job(w, "slow", 9, 20, legs=3)
        rep2 = R.report(w)
        check("C", rep2["invalid"].get("slow") == [9] and rep2["P-FL-5"] is True, f"invalid {rep2['invalid']}; P-FL-5 {rep2['P-FL-5']}")
    print(f"[fast-learner-report] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
