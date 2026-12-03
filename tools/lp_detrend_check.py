"""Checks and reads the `lpd` stages of GOV-024 (IMP-21, `curiosity.lp_detrend`) from a stage directory's run logs only.

    PYTHONPATH=. python tools/lp_detrend_check.py --check-stage STAGE_DIR --arm ARM:on --arm ARM:off   (the dry-run check)
    PYTHONPATH=. python tools/lp_detrend_check.py --report STAGE_DIR --on ARM --off ARM --out FILE      (the A/B reading)

Runs live in STAGE_DIR/runs/<arm>_s<seed>/devai/runlogs/ (tools/eval_runner.py) until the campaign prunes devai/; then the
copies in results/<phase>/ (gz) are read (kept_texts). The learning-progress gate's counters are
the `curiosity` section of every learning.jsonl record (LearningProgressCuriosity.pop_gate_stats: evaluated, passed_abs,
passed_sig, paid, detrended).

THE CHECK asks for the EFFECT of the switch, not its log line (CLAUDE.md section 0, revision 5): in an `on` arm the gate
must have scored histories (evaluated > 0) AND the detrend branch must have run (detrended > 0); in an `off` arm the gate
must have scored histories and the branch must NEVER have run (detrended == 0). Any traceback in a run log fails.

THE REPORT gives, per arm and seed, the gate's pass rate passed_sig / evaluated and the income shares from the signed
ledger, and scores P-LPD-1 as written in GOV-024 section 3 before the run: the `on` arm's pass rate is at least 2 x the
`off` arm's in EVERY seed (seeds paired by number). It is a prediction score, not a behaviour claim; a claim would use
the rule of ASS-007 Amendment 9 on a behaviour measure.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys


def kept_texts(run, name):
    """Every copy of runlogs/<name> for one run, as text: the live tree (devai/runlogs/) if it is still there, else the copies
    eval_run.sh keeps in results/<phase>/ (plain or .gz). The campaign PRUNES devai/ when a run's stage finishes, before a
    check stage reads it (2026-11-07: cmp_20261105_dryrun_check and gap_20261107_lpd_dryrun_check both failed 'no run log'
    on runs whose kept logs show the switch working); a check must read what the prune keeps."""
    import gzip
    out = []
    for f in sorted(glob.glob(os.path.join(run, "devai", "runlogs", name))):
        out.append(open(f, errors="replace").read())
    if not out:
        for f in sorted(glob.glob(os.path.join(run, "results", "*", name)) + glob.glob(os.path.join(run, "results", "*", name + ".gz"))):
            opener = gzip.open if f.endswith(".gz") else open
            with opener(f, "rt", errors="replace") as fh:
                out.append(fh.read())
    return out


def runs_of(stage, arm):
    return sorted(glob.glob(os.path.join(stage, "runs", f"{arm}_s*")))


def seed_of(run):
    m = re.search(r"_s(\d+)$", run.rstrip("/"))
    return int(m.group(1)) if m else None


def read_run(run):
    """Sum the gate counters and signed income over every learning.jsonl record of one run."""
    gate = collections.Counter()
    income = collections.Counter()
    records = 0
    for text in kept_texts(run, "learning.jsonl"):
        for line in text.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            sec = rec.get("sections", rec)
            cur = sec.get("curiosity") or {}
            if isinstance(cur, dict) and cur:
                records += 1
                for k in ("evaluated", "passed_abs", "passed_sig", "paid", "detrended"):
                    v = cur.get(k)
                    if isinstance(v, (int, float)):
                        gate[k] += v
            led = sec.get("ledger_signed") or {}
            if isinstance(led, dict):
                for k, v in led.items():
                    if isinstance(v, (int, float)):
                        income[k] += v
    text = "".join(kept_texts(run, "*_run.log"))
    return {"records": records, "gate": dict(gate), "income": dict(income), "has_log": bool(text),
            "traceback": "Traceback" in text}


def check(stage, wanted):
    bad = []
    for spec in wanted:
        arm, _, mode = spec.partition(":")
        runs = runs_of(stage, arm)
        if not runs:
            bad.append(f"{arm}: no run")
        for r in runs:
            x = read_run(r)
            g = x["gate"]
            if not x["has_log"]:
                bad.append(f"{r}: no run log")
            if x["traceback"]:
                bad.append(f"{r}: traceback in the run log")
            if x["records"] == 0:
                bad.append(f"{r}: no learning.jsonl curiosity records")
                continue
            if g.get("evaluated", 0) <= 0:
                bad.append(f"{r}: the gate scored no history (evaluated {g.get('evaluated', 0)})")
            if mode == "on" and g.get("detrended", 0) <= 0:
                bad.append(f"{r}: lp_detrend is on but the detrend branch never ran (detrended {g.get('detrended', 0)})")
            if mode == "off" and g.get("detrended", 0) != 0:
                bad.append(f"{r}: lp_detrend is off but the detrend branch ran {g.get('detrended')} times")
            print(f"CHECK {r}: {mode} records {x['records']} gate {g}")
    for b in bad:
        print("CHECK FAIL", b)
    print("CHECK", "PASS" if not bad else f"FAIL ({len(bad)})")
    return bad


def rate(g):
    return (g.get("passed_sig", 0) / g["evaluated"]) if g.get("evaluated") else None


def shares(inc):
    tot = sum(abs(v) for v in inc.values())
    return {k: round(abs(v) / tot, 4) for k, v in sorted(inc.items())} if tot > 0 else {}


def report(stage, on, off):
    rows = {}
    for arm in (on, off):
        for r in runs_of(stage, arm):
            x = read_run(r)
            rows.setdefault(arm, {})[seed_of(r)] = {"gate": x["gate"], "pass_rate": rate(x["gate"]), "income_shares": shares(x["income"]),
                                                    "records": x["records"], "traceback": x["traceback"]}
    seeds = sorted(set(rows.get(on, {})) & set(rows.get(off, {})))
    ratios = {}
    for s in seeds:
        a, b = rows[on][s]["pass_rate"], rows[off][s]["pass_rate"]
        ratios[s] = (None if a is None or b is None else (float("inf") if b == 0 and a > 0 else (a / b if b > 0 else None)))
    met = bool(seeds) and all(v is not None and v >= 2.0 for v in ratios.values())
    return {"on": on, "off": off, "seeds_paired": seeds, "arms": rows, "pass_rate_ratio_on_over_off": ratios,
            "P-LPD-1": {"rule": "on/off pass rate >= 2 in every paired seed (GOV-024 section 3)", "met": met}}


def md(rep):
    out = ["# lpd: the learning-progress gate with and without IMP-21's detrend", "",
           "| arm | seed | evaluated | passed_sig | pass rate | detrended | income shares |", "|---|---|---|---|---|---|---|"]
    for arm, by in rep["arms"].items():
        for s, v in sorted(by.items()):
            g = v["gate"]
            pr = "n/a" if v["pass_rate"] is None else f"{v['pass_rate']:.4f}"
            out.append(f"| {arm} | {s} | {g.get('evaluated', 0)} | {g.get('passed_sig', 0)} | {pr} | {g.get('detrended', 0)} | "
                       f"{json.dumps(v['income_shares'])} |")
    out += ["", f"Pass-rate ratio on / off by seed: {rep['pass_rate_ratio_on_over_off']}",
            f"**P-LPD-1 ({rep['P-LPD-1']['rule']}): {'met' if rep['P-LPD-1']['met'] else 'NOT met'}.**", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-stage")
    ap.add_argument("--arm", action="append", default=[], help="ARM:on or ARM:off (check mode)")
    ap.add_argument("--report")
    ap.add_argument("--on")
    ap.add_argument("--off")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.check_stage:
        return 1 if check(a.check_stage, a.arm) else 0
    if a.report:
        rep = report(a.report, a.on, a.off)
        text = md(rep)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
            open(a.out + ".md", "w").write(text)
        print(text)
        empty = not rep["seeds_paired"] or any(v.get("records", 0) == 0 for by in rep["arms"].values() for v in by.values())
        return 1 if empty else 0
    ap.error("--check-stage or --report")


if __name__ == "__main__":
    sys.exit(main())
