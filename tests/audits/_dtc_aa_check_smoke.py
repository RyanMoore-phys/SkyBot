"""Contracts for the defend_the_center A/A-floor scorer (tools/reftest/dtc_aa_check.py; ASS-038 section 4.6; owner
2026-12-03: "keep working on adjustments right now and do a and b"). Each contract names its falsifier.

  A  instrument check: planted `base` runs whose last tenth equals ASS-038 4.5's published values read instrument_ok True.
     Falsifier: one run moved by 0.5 in score reads False and names that seed.
  B  the floor: planted twins differing from base by known amounts give aa_sd = the sample SD of those differences and
     floor = power_plan's t floor (family 10, df 4) times that SD; a zero-mean A/A does not claim.
  C  signs (the owner's ASS-040 recheck): twins planted HIGHER than base read twin_vs_base_better > 0; the falsifier plants
     them lower and must read < 0.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_dtc_aa_check_smoke.py
"""
import contextlib
import io
import json
import os
import statistics as st
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dtc_aa_check as DC  # noqa: E402
from power_plan import kofn_verdict, kofn_floor_t  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, seed, score_last, len_last, n=100, prefix="dtc", arm="base"):
    d = os.path.join(root, f"{prefix}_{arm}_defend_the_center_s{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "returns.jsonl"), "w") as f:
        for e in range(n):
            last = e >= n - n // 10
            f.write(json.dumps({"return": score_last if last else 0.0, "len": len_last if last else 80.0}) + "\n")


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = DC.score(root, kofn_verdict)
    return rc, json.loads(buf.getvalue())


def main():
    # A
    root = tempfile.mkdtemp()
    for s, (sc, ln) in DC.BASE_45.items():
        plant(root, s, sc, ln)
    deltas_len = {1: 4.0, 2: -6.0, 3: 2.0, 4: -1.0, 5: 3.0}
    for s in DC.SEEDS:
        plant(root, s + 1000, DC.BASE_45[s][0], DC.BASE_45[s][1] + deltas_len[s])
    rc, out = run(root)
    bad = tempfile.mkdtemp()
    for s, (sc, ln) in DC.BASE_45.items():
        plant(bad, s, sc + (0.5 if s == 3 else 0.0), ln)
    rc_b, out_b = run(bad)
    check("A", rc == 0 and out["instrument_ok"] and rc_b == 1 and not out_b["instrument_ok"]
          and out_b["instrument_mismatch"] == [3],
          f"published values reproduced {out['instrument_ok']}; falsifier (seed 3 moved) {out_b['instrument_ok']} "
          f"naming {out_b['instrument_mismatch']}")

    # B
    d = [deltas_len[s] for s in DC.SEEDS]
    sd = st.stdev(d)
    f_t = kofn_floor_t(5, 0.05 / 10, 4)
    L = out["length"]
    check("B", abs(L["aa_sd"] - round(sd, 3)) < 1e-9 and abs(L["floor"] - round(f_t * sd, 3)) < 1e-3
          and L["aa_claims"] is False and out["pairs"] == 5,
          f"aa_sd {L['aa_sd']} (want {sd:.3f}); floor {L['floor']} (want {f_t * sd:.3f}); A/A claims {L['aa_claims']}")

    # C
    hi, lo = tempfile.mkdtemp(), tempfile.mkdtemp()
    for s, (sc, ln) in DC.BASE_45.items():
        plant(hi, s, sc, ln)
        plant(lo, s, sc, ln)
        plant(hi, s + 1000, sc + 1.0, ln + 10.0)
        plant(lo, s + 1000, sc - 1.0, ln - 10.0)
    _, oh = run(hi)
    _, ol = run(lo)
    check("C", all(x > 0 for x in oh["length"]["twin_vs_base_better"] + oh["score"]["twin_vs_base_better"])
          and all(x < 0 for x in ol["length"]["twin_vs_base_better"] + ol["score"]["twin_vs_base_better"]),
          f"twins higher read {oh['length']['twin_vs_base_better']}; falsifier (lower) {ol['length']['twin_vs_base_better']}")
    os.remove(DC.run_dir(root, "base", 1005))
    rc, partial = run(root)
    check("D", rc == 1 and partial["missing_twins"] == [1005] and "length" not in partial,
          "four pairs cannot produce the registered five-pair floor")
    with tempfile.TemporaryDirectory() as sizing_root:
        for prefix, budget in (("dtc", 16384), ("dtc32k", 32768)):
            for arm in ("paid", "base"):
                for seed in (1, 2, 3):
                    plant(sizing_root, seed, seed + (2 if arm == "paid" else 0), 80 + seed, prefix=prefix, arm=arm)
                    target = os.path.join(sizing_root, f"{prefix}_{arm}_{DC.SCEN}_s{seed}")
                    os.makedirs(os.path.join(target, "tour"), exist_ok=True)
                    with open(os.path.join(target, "tour", "result.json"), "w") as f:
                        json.dump({"pass": True, "seed": seed, "order": [f"ref_{DC.SCEN}"], "streams": 2,
                                   "seg": 256, "segs": budget // 256, "legs": [{"steps": budget * 2}]}, f)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            DC.sizing(sizing_root)
        measures = json.loads(buf.getvalue())
        check("E", all(m["score_last"]["gap_in_sd"] == 2 for m in measures.values()),
              "paid minus base is two within-arm SDs at both budgets")
    import dtc_budget_check as budget_check
    report = {"16384": {"len_last": {"gap_in_sd": 1.1}, "score_last": {"gap_in_sd": 2.0}},
              "32768": {"len_last": {"gap_in_sd": 0.9}, "score_last": {"gap_in_sd": 2.2}}}
    check("F", budget_check.decision(report) == {"len_last": False, "score_last": True},
          "mixed budget response keeps the measures separate")
    with tempfile.TemporaryDirectory() as root:
        from pathlib import Path
        root = Path(root)
        d = root / f"dtc32k_base_{DC.SCEN}_s1"
        (d / "tour").mkdir(parents=True)
        result = {"pass": True, "order": [f"ref_{DC.SCEN}"], "seed": 1, "streams": 2, "seg": 256,
                  "segs": 128, "legs": [{"steps": 65536}]}
        (d / "tour/result.json").write_text(json.dumps(result))
        rows = [{"stream": e, "steps": step, "len": 128, "return": 1}
                for step in range(128, 32769, 128) for e in (0, 1)]
        path = d / "returns.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        check("G", budget_check.verify_run(root, "dtc32k", "base", 1, 32768)["len_last"] == 128,
              "complete per-stream returns accepted")
        path.write_text("\n".join(json.dumps(r) for r in rows if r["stream"] == 0 or r["steps"] < 16000))
        try:
            budget_check.verify_run(root, "dtc32k", "base", 1, 32768)
        except ValueError:
            pass
        else:
            raise AssertionError("truncated stream accepted")
    print(f"[dtc-aa-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
