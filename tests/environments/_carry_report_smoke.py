"""Contracts for tools/carry_report.py (GOV-030 AF-17; ASS-034 Amendment 13). Synthetic waves with KNOWN answers.
  A  B-1 DEPENDENCE: lives whose first 10 actions repeat how the last life ended read a large positive dependence; lives whose
     actions are drawn at random read about 0 (the falsifier).
  B  VALIDITY: a dump without the action column, an untrained leg, or a carry seed whose counters show no death lived through
     (or no window trained through a death) is INVALID.
  C  VERDICTS: a carry arm with high dependence on every seed claims P-AF17-1 and, with deaths unchanged, keeps P-AF17-2; a carry
     arm with many more deaths makes the harm claim, so P-AF17-2 is False (the falsifier).
  D  An empty or all-invalid wave exits 1.
  E  THE TWINS DIFFER (2026-11-18, ASS-013 section 38: a CPU tour is deterministic, so a same-seed twin is an exact copy and the
     A/A SD is 0): in every wave of tools/portability_wave.py AA_OFFSET_WAVES, each `*_aa` job runs at a different seed from the
     control job of the same name; falsifier: with the offset set to 0 the check fails.
Run:
    PYTHONPATH=. python tests/environments/_carry_report_smoke.py
"""
import json
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import carry_report as R  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def dump(path, carry, seed, lives=40, die_every=None, actions=True):
    g = random.Random(seed)
    t = 0
    with open(path, "w") as fh:
        last = g.randrange(6)
        for life in range(lives):
            L = die_every or g.randint(30, 60)
            mode = last if carry else g.randrange(6)       # carry: the new life starts the way the last ended
            for k in range(L):
                t += 1
                if k < 10:
                    a = mode
                elif k >= L - 10:
                    a = (life * 7 + seed) % 6                  # how this life ends differs life to life
                else:
                    a = g.randrange(6)
                died = k == L - 1
                row = {"t": t, "s": 0, "ev": "died" if died else ""}
                if actions:
                    row["a"] = a
                fh.write(json.dumps(row) + "\n")
            last = (life * 7 + seed) % 6


def job(wave, arm, seed, carry, die_every=None, actions=True, counters=True, trained=True):
    d = os.path.join(wave, arm, f"hazard_s{seed}")
    os.makedirs(d, exist_ok=True)
    gen = seed + (100 if arm.endswith("_aa") else 0)            # the A/A twin is another draw (identical twins have SD 0)
    leg = {"game": "hazard", "trained": trained, "curve": [0.5, 0.1 + 0.001 * gen]}
    if arm == "carry" and counters:
        leg["carry"] = {"act": {"deaths_kept": 40, "crash_resets": 0}, "train": {"windows": 100, "crossing": 20}}
    json.dump({"legs": [leg]}, open(os.path.join(d, "result.json"), "w"))
    dump(os.path.join(d, "appraisal.jsonl"), carry, gen, die_every=die_every, actions=actions)


def main() -> int:
    print("[carry-report] GOV-030 AF-17")
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = os.path.join(td, "c.jsonl"), os.path.join(td, "r.jsonl")
        dump(p1, True, 1)
        dump(p2, False, 2)
        dc, dr = R.dependence(p1), R.dependence(p2)
        check("A", dc is not None and dc > 0.5 and dr is not None and abs(dr) < 0.15, f"dependence carry {dc:.3f}, random {dr:.3f}")
        w = os.path.join(td, "w")
        for s in range(1, 6):
            job(w, "control", s, False)
            job(w, "control_aa", s, False)
            job(w, "carry", s, True)
        job(w, "control", 6, False, actions=False)
        job(w, "control", 7, False, trained=False)
        job(w, "carry", 6, True, counters=False)
        rep = R.build(w)
        inv = rep["invalid"]
        check("B", 6 in inv.get("control", {}) and 7 in inv.get("control", {}) and 6 in inv.get("carry", {}), f"invalid {inv}")
        pr = rep["predictions"]
        check("C1", pr["P-AF17-1 dependence higher with carry (claim)"] is True and pr["P-AF17-2 deaths not worse (no harm claim)"] is True
              and pr["P-AF17-4 mechanism in every valid carry seed"] is True, f"predictions {pr}")
        w2 = os.path.join(td, "w2")
        for s in range(1, 6):
            job(w2, "control", s, False)
            job(w2, "control_aa", s, False)
            job(w2, "carry", s, True, die_every=12)                 # dies far more often
        pr2 = R.build(w2)["predictions"]
        check("C2", pr2["P-AF17-2 deaths not worse (no harm claim)"] is False, f"many more deaths -> harm claim: {pr2}")
        w3 = os.path.join(td, "w3")
        job(w3, "control", 1, False, actions=False)
        rc = R.main(["--wave", w3, "--out", os.path.join(td, "o")])
        rc2 = R.main(["--wave", os.path.join(td, "none"), "--out", os.path.join(td, "o2")])
        check("D", rc == 1 and rc2 == 1, f"all-invalid rc {rc}, missing rc {rc2}")
    import portability_wave as W

    def twins_differ():
        bad = []
        for wave in W.AA_OFFSET_WAVES:
            js = W.jobs(wave)
            seeds = {j[0]: j[1][j[1].index("--seed") + 1] for j in js if "--seed" in j[1]}
            for name, s in seeds.items():
                arm, job_name = name.split("/", 1)
                if arm.endswith("_aa"):
                    ctrl = [v for k, v in seeds.items() if k.split("/", 1)[1] == job_name and not k.split("/", 1)[0].endswith("_aa")]
                    if not ctrl or any(c == s for c in ctrl):
                        bad.append((wave, name))
        return bad
    ok_now = twins_differ()
    off = W.AA_SEED_OFFSET
    W.AA_SEED_OFFSET = 0
    try:
        ok_zero = twins_differ()
    finally:
        W.AA_SEED_OFFSET = off
    check("E", not ok_now and len(ok_zero) > 0, f"twins differ in every offset wave ({not ok_now}); with offset 0, {len(ok_zero)} twins copy their control")
    print("[carry-report] " + ("ALL PASS" if not FAILS else f"FAILED {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
