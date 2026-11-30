"""Contracts for tools/lifelong_fixes_report.py (GOV-031; ASS-035). Synthetic wave folders with KNOWN answers.

  A  MEASURES: a tour whose curves are known gives the exact learn, retain, return and savings values.
  B  INVALID, NEVER SCORED: a leg whose curve did not change, or a fix arm whose own counter is missing, is listed invalid.
  C  THE CLAIM RULE: an arm better than the control on every seed by far more than the A/A noise claims; an arm equal to the
     control does not (the falsifier).
  E  PAIN PAID IS READ FROM WHAT THE PRODUCER RETURNS (2026-11-18; ASS-013 section 38: the check read `pain_paid`, a key
     LifeValue.summary() never returns, and the GOV-031 dry run failed with pain paid). A REAL LifeValue summary with pain
     weight 0.5 counts as paid; the same with weight 0 does not (the falsifier).
  F  PAIN PAID OVER THE WHOLE LEG (2026-11-19; ASS-035 Result 1: the loop's report called summary() last, so the harness's
     end-of-leg summary read an empty window and all 10 pain seeds of the emotion wave were scored invalid). A real LifeValue
     that paid, whose window was emptied by a report just before the read, counts as paid (`pain_total`); the old reading of
     the window (`pain_sum`) calls it unpaid (the falsifier); weight 0 is unpaid either way; `summaries_before` counts the
     report.
  D  EMOTION: deaths per 1,000 decisions in the last third and decisions per death (one extra life per stream) are exact on a
     planted dump (100 decisions, 10 deaths, one stream: 100 / 11); a pain arm whose life value never paid is invalid.

Run:
    PYTHONPATH=. python tests/environments/_lifelong_fixes_report_smoke.py
"""
import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import lifelong_fixes_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def tour(scale=1.0, noise=0.0, untrained=False, counters=None):
    c = counters or {}
    legs = [{"game": "a", "curve": [1.0, 0.1], "trained": True, **c},
            {"game": "b", "curve": [1.0, 0.2 * scale + noise], "trained": not untrained, **c},
            {"game": "a", "curve": [0.4 * scale, 0.05 * scale], "trained": True, "matrix": {"a": 0.05, "b": 0.4}, **c}]
    return {"legs": legs}


def write(wave, arm, seed, r, dump_rows=None, job="tour"):
    d = os.path.join(wave, arm, f"{job}_s{seed}")
    os.makedirs(d, exist_ok=True)
    json.dump(r, open(os.path.join(d, "result.json"), "w"))
    if dump_rows is not None:
        with open(os.path.join(d, "appraisal.jsonl"), "w") as f:
            for x in dump_rows:
                f.write(json.dumps(x) + "\n")


def main() -> int:
    print("[lifelong-fixes-report] GOV-031")
    m = R.lifelong_measures(tour())
    exp = {"learn": math.log(0.2), "retain": ((math.log(0.05) - math.log(0.1)) + (math.log(0.4) - math.log(0.2))) / 2, "return": math.log(0.4) - math.log(0.1),
           "savings": math.log(0.05) - math.log(0.1)}
    check("A", all(abs(m[k] - exp[k]) < 1e-9 for k in exp), f"measures {({k: round(v, 4) for k, v in m.items()})}")

    with tempfile.TemporaryDirectory() as td:
        w = os.path.join(td, "w")
        for s in range(1, 6):
            write(w, "control", s, tour(noise=0.001 * s))
            write(w, "control_aa", s, tour(noise=0.001 * (6 - s)))
            write(w, "fix1_balance", s, tour(scale=0.5, counters={"recon_balance": {"calls": 3}}))
            write(w, "fix2_look", s, tour(noise=0.001 * s, counters={"look_strata": {"windows": 9}}))
            write(w, "fix3_teacher", s, tour(scale=0.5))                         # no counter -> invalid
            write(w, "fix5_context", s, tour(untrained=True, counters={"context": True}))
        rep = R.cmd_lifelong(type("A", (), {"wave": w})())
        inv = rep["invalid"]
        check("B", sorted(inv) == ["fix3_teacher", "fix5_context"], f"invalid arms {sorted(inv)}")
        v = rep["verdicts"]["arms"]
        check("C", v["fix1_balance"]["learn"]["claim"] is True and v["fix2_look"]["learn"]["claim"] is False,
              f"better arm claims {v['fix1_balance']['learn']['claim']}; equal arm claims {v['fix2_look']['learn']['claim']}")

        e = os.path.join(td, "e")
        rows = [{"t": t, "s": 0, "ev": "died" if t % 10 == 9 else ""} for t in range(300)]
        for s in range(1, 4):
            write(e, "measured", s, {"legs": [{"game": "hazard"}]}, rows, job="hazard")
            write(e, "measured_aa", s, {"legs": [{"game": "hazard"}]}, rows, job="hazard")
            write(e, "pain_fear", s, {"legs": [{"game": "hazard", "life_value": {"pain_paid": 0}}]}, rows, job="hazard")
        em = R.emotion_measures(os.path.join(e, "measured", "hazard_s1", "appraisal.jsonl"))
        rep2 = R.cmd_emotion(type("A", (), {"wave": e})())
        check("D", abs(em["deaths"] - 100.0) < 1e-9 and abs(em["life"] - 100 / 11) < 1e-9 and sorted(rep2["invalid"]) == ["pain_fear"],
              f"deaths/1000 {em['deaths']}, life {em['life']}; invalid {sorted(rep2['invalid'])}")
    sys.path.insert(0, ROOT)
    import torch
    from developmental_ai.core.life_value import LifeValue
    paid = {}
    for w in (0.5, 0.0):
        lv = LifeValue(latent_dim=8, streams=2, device="cpu", warmup=1, pain_weight=w, batch=8, train_every=4, seed=0)
        g = torch.Generator().manual_seed(0)
        for t in range(300):
            lv.observe(torch.randn(2, 8, generator=g), [t % 37 == 36, False], [False, False])
        paid[w] = R.pain_was_paid(lv.summary())
    check("E", paid[0.5] is True and paid[0.0] is False, f"a real summary: weight 0.5 paid {paid[0.5]}, weight 0 paid {paid[0.0]}")
    after = {}
    for w in (0.5, 0.0):
        lv = LifeValue(latent_dim=8, streams=2, device="cpu", warmup=1, pain_weight=w, batch=8, train_every=4, seed=0)
        g = torch.Generator().manual_seed(0)
        for t in range(300):
            lv.observe(torch.randn(2, 8, generator=g), [t % 37 == 36, False], [False, False])
        lv.summary()                                   # the loop's report, right at the end of the leg
        after[w] = lv.summary()                        # what the harness reads
    old_reading = abs(float(after[0.5]["pain_sum"])) > 0.0
    check("F", R.pain_was_paid(after[0.5]) is True and old_reading is False and R.pain_was_paid(after[0.0]) is False
          and after[0.5]["summaries_before"] == 1.0 and after[0.5]["steps_total"] == 300.0,
          f"after a report: paid {R.pain_was_paid(after[0.5])} (pain_total {after[0.5]['pain_total']:.4f}); the window alone "
          f"reads paid {old_reading}; weight 0 paid {R.pain_was_paid(after[0.0])}; summaries before {after[0.5]['summaries_before']}")
    print(f"[lifelong-fixes-report] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
