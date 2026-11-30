"""Contracts for tools/fast_consolidation_report.py (GOV-032 FL-3a; ASS-036 Amendment 1). Synthetic wave folders, KNOWN answers.

  A  MEASURES: the third leg's deaths per 1,000 (whole leg and first half) are exact on planted counts.
  B  THE CLAIM: a distill arm with far fewer hot-stove deaths than fast on every seed claims P-FL3-1; an equal arm does not
     (falsifier); P-FL3-3 reads the imitation counters.
  C  INVALID: a job whose third leg kept the fast learner, or did not restore the whole policy, or has two legs, is invalid.

Run:
    PYTHONPATH=. python tests/environments/_fast_consolidation_report_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fast_consolidation_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def job(wave, arm, seed, stove_every, legs=3, fast_off=True, resumed=("world_model", "policy_full"), distill=0.0):
    d = os.path.join(wave, arm, f"tour_s{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "appraisal.jsonl"), "w") as f:
        for li in range(legs):
            every = stove_every if li == 2 else 20
            for t in range(1, 401):
                f.write(json.dumps({"t": t, "s": 0, "ev": "died" if t % every == 0 else ""}) + "\n")
    fl = {"acted": 30, "decisions": 100, "distill_updates": distill, "distill_agree_sum": 0.5 * distill}
    res = {"legs": [{"game": "hazard", "trained": True, "fast_learner": fl if i < 2 else None,
                     "fast_off": (i == 2 and fast_off), "resumed": list(resumed)} for i in range(legs)]}
    json.dump(res, open(os.path.join(d, "result.json"), "w"))


def main() -> int:
    print("[fast-consolidation-report] GOV-032 FL-3a")
    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w")
        job(w, "fast", 1, 25)
        m = R.job_measures(os.path.join(w, "fast", "tour_s1", "appraisal.jsonl"))
        # leg 2: 400 steps, death every 25 -> 16 (40 per 1,000); first half t 1..200 -> 8 of 200 (40 per 1,000); acting legs every 20
        check("A", abs(m["stove"] - 40.0) < 1e-9 and abs(m["stove_early"] - 40.0) < 1e-9 and abs(m["acting"] - 50.0) < 1e-9,
              f"measures {m}")
        for s in range(1, 7):
            job(w, "fast", s, 20 + s % 3)
            job(w, "fast_aa", s, 20 + (s + 1) % 3)
            job(w, "distill", s, 80, distill=4.0)
        rep = R.report(w)
        e = os.path.join(td, "e")
        for s in range(1, 7):
            job(e, "fast", s, 20 + s % 3)
            job(e, "fast_aa", s, 20 + (s + 1) % 3)
            job(e, "distill", s, 20 + s % 3, distill=4.0)
        eq = R.report(e)
        check("B", rep["P-FL3-1"] is True and eq["P-FL3-1"] is False and rep["P-FL3-3"] is True,
              f"fewer deaths claims {rep['P-FL3-1']}; equal claims {eq['P-FL3-1']}; mechanism {rep['P-FL3-3']}")
        job(w, "fast", 7, 20, fast_off=False)
        job(w, "fast", 8, 20, resumed=("world_model",))
        job(w, "fast", 9, 20, legs=2)
        rep2 = R.report(w)
        check("C", sorted(rep2["invalid"].get("fast", [])) == [7, 8, 9], f"invalid {rep2['invalid']}")
    print(f"[fast-consolidation-report] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
