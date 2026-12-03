"""Contracts for tools/rumination_report.py (GOV-030 AF-20; ASS-034 Amendment 14). Synthetic waves with KNOWN answers.
  A  THE MEASURES: a dump whose death rate is 40 per 1,000 in the first third and 10 in the last reads fall = log(41/11) and
     deaths = 10; a flat rate reads fall about 0 (the falsifier).
  B  VALIDITY: an untrained leg, no dream batch, a distillation that never opened, or (rumin arm) no failure start drawn is
     INVALID; the reasons are named.
     B2 P-AF20-3/4 are read over every seed that ran (cold review 2026-11-18: over valid seeds only they could not fail);
     the per-arm counts (ran, valid, invalid) are reported.
  C  VERDICTS: a rumin arm whose death rate falls in every seed (controls flat, the A/A twin a different draw) claims
     P-AF20-1 and P-AF20-2, and P-AF20-3/4 hold; a rumin arm as flat as its controls claims neither (the falsifier).
  D  An empty or all-invalid wave exits 1.
Run:
    PYTHONPATH=. python tests/environments/_rumination_report_smoke.py
"""
import json
import math
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rumination_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def dump(path, rates, seed, n=3000):
    """Two streams; each third of n rows dies at the given rate per 1,000 (exact counts, random places)."""
    g = random.Random(seed)
    with open(path, "w") as fh:
        for s in (0, 1):
            for k, rate in enumerate(rates):
                m = n // 3
                deaths = set(g.sample(range(m), int(round(rate * m / 1000.0))))
                for j in range(m):
                    fh.write(json.dumps({"t": k * m + j, "s": s, "ev": "died" if j in deaths else ""}) + "\n")


def job(wave, arm, seed, rates, trained=True, batches=10, gate=0.3, drawn=40):
    d = os.path.join(wave, arm, f"hazard_s{seed}")
    os.makedirs(d, exist_ok=True)
    dr = {"batches": batches, "gate": gate, "distills": 5,
          "failure": ({"drawn": drawn, "asked": 50} if arm == "rumin" else None)}
    json.dump({"legs": [{"game": "hazard", "trained": trained, "dreams": dr}]}, open(os.path.join(d, "result.json"), "w"))
    dump(os.path.join(d, "appraisal.jsonl"), rates, seed * 31 + len(arm))


def wave(td, name, rumin_rates):
    w = os.path.join(td, name)
    for s in range(1, 6):
        g = random.Random(s)
        job(w, "control", s, [20 + g.uniform(-3, 3) for _ in range(3)])          # each third its own draw: A/A SD > 0
        job(w, "control_aa", s, [20 + g.uniform(-3, 3) for _ in range(3)])
        job(w, "rumin", s, rumin_rates)
    return w


def main() -> int:
    print("[rumination-report] GOV-030 AF-20")
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = os.path.join(td, "a.jsonl"), os.path.join(td, "b.jsonl")
        dump(p1, [40, 25, 10], 1)
        dump(p2, [20, 20, 20], 2)
        t1, t2 = R.thirds(p1), R.thirds(p2)
        f1 = math.log((1 + t1[0]) / (1 + t1[1]))
        f2 = math.log((1 + t2[0]) / (1 + t2[1]))
        check("A", abs(t1[0] - 40) < 1 and abs(t1[1] - 10) < 1 and abs(f1 - math.log(41 / 11)) < 0.05 and abs(f2) < 0.05,
              f"thirds {t1}, fall {f1:.3f} (want {math.log(41 / 11):.3f}); flat fall {f2:.3f}")
        w = wave(td, "w", [40, 25, 10])
        job(w, "control", 6, [20] * 3, trained=False)
        job(w, "control", 7, [20] * 3, batches=0)
        job(w, "control", 8, [20] * 3, gate=0.0)
        job(w, "rumin", 9, [20] * 3, drawn=0)
        rep = R.build(w)
        inv = rep["invalid"]
        check("B", inv.get("control", {}).get(6) == "untrained leg" and inv.get("control", {}).get(7) == "no dream batch trained"
              and inv.get("control", {}).get(8) == "the dream distillation never opened"
              and inv.get("rumin", {}).get(9) == "no failure start drawn", f"invalid {inv}")
        pr = rep["predictions"]
        check("B2", pr["P-AF20-3 failure starts drawn in every valid rumin seed"] is False
              and pr["P-AF20-4 dreams reached the policy in every valid seed (instrument)"] is False
              and rep["counts"]["rumin"] == {"ran": 6, "valid": 5, "invalid": 1},
              f"P-AF20-3/4 read every seed that ran, so a seed without a draw or an open gate fails them (cold review): {pr}; "
              f"counts {rep['counts'].get('rumin')}")
        pr = R.build(wave(td, "w1", [40, 25, 10]))["predictions"]
        check("C1", all(pr.values()), f"falling rumin: {pr}")
        pr2 = R.build(wave(td, "w2", [20, 20, 20]))["predictions"]
        check("C2", not pr2["P-AF20-1 the death rate falls faster with failure dreams (claim)"]
              and not pr2["P-AF20-2 fewer deaths in the last third (claim)"], f"flat rumin claims nothing: {pr2}")
        w3 = os.path.join(td, "w3")
        job(w3, "control", 1, [20] * 3, trained=False)
        rc = R.main(["--wave", w3, "--out", os.path.join(td, "o")])
        rc2 = R.main(["--wave", os.path.join(td, "none"), "--out", os.path.join(td, "o2")])
        check("D", rc == 1 and rc2 == 1, f"all-invalid rc {rc}, missing rc {rc2}")
    print("[rumination-report] " + ("ALL PASS" if not FAILS else f"FAILED {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
