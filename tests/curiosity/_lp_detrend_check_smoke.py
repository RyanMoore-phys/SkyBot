"""The `lpd` stages' check and report (tools/lp_detrend_check.py; GOV-024 D4, owner 2026-11-07). Mac-ok, about a second.

    PYTHONPATH=. python tests/curiosity/_lp_detrend_check_smoke.py

WHY. A dry-run check must ask for the switch's EFFECT, not its log line (CLAUDE.md section 0: revision 5's surprise rule
logged and fired on 0 of about 1,000 probes). The effect of `curiosity.lp_detrend` is that the IMP-21 detrend branch runs,
so the gate counts it (`detrended`, telemetry only) and the check reads that count from learning.jsonl.

Contracts:
  A  The counter: with lp_detrend off the branch never runs (0) on fast-learning histories; on, it runs on them (> 0), and
     pop_gate_stats reports it and resets it. The gate's verdicts are unchanged by counting (same paid set as before).
  B  The check on synthetic stage directories: an `on` arm with detrended > 0 and an `off` arm with 0 PASS; an `on` arm
     whose branch never ran FAILS; an `off` arm that ran it FAILS; a traceback FAILS; a run with no records FAILS.
  C  The report: pass rate = passed_sig / evaluated per arm and seed; P-LPD-1 is met only when every paired seed's ratio
     is >= 2, and the command exits non-zero on an empty stage (an empty measurement is a broken instrument).
"""
import json
import os
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import numpy as np  # noqa: E402

import lp_detrend_check as C  # noqa: E402
import lp_gate_power as G  # noqa: E402
from developmental_ai.curiosity.learning_progress import LearningProgressCuriosity as LPC  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def stand_in(detrend):
    return types.SimpleNamespace(lp_sig_z=2.33, lp_rho_max=0.9, lp_abs_frac=0.05, lp_sig_k=0.5, lp_detrend=detrend)


def make_run(stage, arm, seed, records, log="segment ok\n"):
    d = os.path.join(stage, "runs", f"{arm}_s{seed}", "devai", "runlogs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "learning.jsonl"), "w") as f:
        for cur in records:
            f.write(json.dumps({"schema": "x", "curiosity": cur, "ledger_signed": {"episodic": 0.8, "learning_progress": 0.1}}) + "\n")
    open(os.path.join(d, "doom_run.log"), "w").write(log)


def main():
    print("[lp-detrend-check] A: the counter")
    rng = np.random.default_rng(5)
    hs = [G.history(rng, 30, 8.0, 0.05, 0.0) for _ in range(40)]
    off, on = stand_in(False), stand_in(True)
    p_off = [LPC._lp_from_history(off, h) for h in hs]
    p_on = [LPC._lp_from_history(on, h) for h in hs]
    check(getattr(off, "_gs_detrended", 0) == 0 and getattr(on, "_gs_detrended", 0) > 0,
          f"A1 detrended off {getattr(off, '_gs_detrended', 0)}, on {getattr(on, '_gs_detrended', 0)}")
    plain = stand_in(True)
    plain_paid = [LPC._lp_from_history(plain, h) for h in hs]
    check(p_on == plain_paid and sum(1 for x in p_on if x > 0) >= sum(1 for x in p_off if x > 0),
          f"A2 counting changes no verdict; paid on {sum(1 for x in p_on if x > 0)} vs off {sum(1 for x in p_off if x > 0)} of 40")
    lpc = LPC.__new__(LPC)
    lpc._bucket_err = {}
    lpc._reset_gate_stats()
    lpc._gs_detrended = 7
    s1, s2 = lpc.pop_gate_stats(), lpc.pop_gate_stats()
    check(s1.get("detrended") == 7 and s2.get("detrended") == 0, f"A3 pop_gate_stats reports {s1.get('detrended')} then {s2.get('detrended')}")

    print("[lp-detrend-check] B: the dry-run check")
    with tempfile.TemporaryDirectory() as t:
        good = os.path.join(t, "good")
        make_run(good, "on", 1, [{"evaluated": 40, "passed_sig": 3, "detrended": 12}])
        make_run(good, "off", 1, [{"evaluated": 38, "passed_sig": 1, "detrended": 0}])
        check(not C.check(good, ["on:on", "off:off"]), "B1 a working pair passes")
        never = os.path.join(t, "never")
        make_run(never, "on", 1, [{"evaluated": 40, "passed_sig": 3, "detrended": 0}])
        check(bool(C.check(never, ["on:on"])), "B2 an on arm whose branch never ran fails")
        leak = os.path.join(t, "leak")
        make_run(leak, "off", 1, [{"evaluated": 40, "passed_sig": 3, "detrended": 2}])
        check(bool(C.check(leak, ["off:off"])), "B3 an off arm that ran the branch fails")
        tb = os.path.join(t, "tb")
        make_run(tb, "on", 1, [{"evaluated": 40, "passed_sig": 3, "detrended": 5}], log="Traceback (most recent call last)\n")
        check(bool(C.check(tb, ["on:on"])), "B4 a traceback fails")
        empty = os.path.join(t, "empty")
        make_run(empty, "on", 1, [])
        check(bool(C.check(empty, ["on:on"])) and bool(C.check(os.path.join(t, "none"), ["on:on"])),
              "B5 no records, or no run at all, fails")

        print("[lp-detrend-check] C: the report")
        ab = os.path.join(t, "ab")
        for s, (a, b) in enumerate(((0.10, 0.02), (0.09, 0.03), (0.12, 0.05)), start=1):
            make_run(ab, "on", s, [{"evaluated": 100, "passed_sig": int(round(a * 100)), "detrended": 9}])
            make_run(ab, "off", s, [{"evaluated": 100, "passed_sig": int(round(b * 100)), "detrended": 0}])
        r = C.report(ab, "on", "off")
        check(r["seeds_paired"] == [1, 2, 3] and abs(r["arms"]["on"][1]["pass_rate"] - 0.10) < 1e-9 and r["P-LPD-1"]["met"],
              f"C1 rates and ratios {r['pass_rate_ratio_on_over_off']}, P-LPD-1 met")
        make_run(ab, "on", 3, [{"evaluated": 100, "passed_sig": 6, "detrended": 9}])     # 0.06 / 0.05 = 1.2 < 2
        r2 = C.report(ab, "on", "off")
        check(not r2["P-LPD-1"]["met"], f"C2 one seed below 2 x -> not met ({r2['pass_rate_ratio_on_over_off']})")
        rc_empty = C.main(["--report", os.path.join(t, "nothing"), "--on", "on", "--off", "off"])
        rc_ok = C.main(["--report", ab, "--on", "on", "--off", "off", "--out", os.path.join(t, "rep", "lpd")])
        check(rc_empty == 1 and rc_ok == 0 and os.path.isfile(os.path.join(t, "rep", "lpd.md")),
              f"C3 empty stage exits {rc_empty} (want 1); a real one {rc_ok} and writes the report")

    if FAILS:
        print(f"[lp-detrend-check] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[lp-detrend-check] ALL PASS")


if __name__ == "__main__":
    main()
