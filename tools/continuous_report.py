#!/usr/bin/env python3
"""The continuous run's progression report and its evaluation-only checkpoints (GOV-027; owner, 2026-11-09: "lots of checkpoints
set up (never rewards to literally check things as they are happening"). Reads the kept logs only; starts nothing; pays nothing.

    python tools/continuous_report.py --stage STAGE --out FILE      (writes FILE.json and FILE.md)

One row per training day (runs/main/results/<phase>/) and per probe (runs/probe_dNN/results/target/). The CHECKPOINTS are
flags with the first day they were seen, never inputs to learning:

  C1 first exit           any stream finished a map (an `exits` count above 0 on a `doom stream` line)
  C2 lives last longer     the day's median life is at least 1.5 x day 1's
  C3 the agent hits        player hits per hour at least 2 x day 1's (hits, not kills: RES-015 PF-18)
  C4 lives build           the share of late lives reaching a NEW place is at least 2 x day 1's
  C5 nearer the exit       the day's best walking distance to the exit is at least 5 cells below day 1's
  C6 the model tracks      the world model's error on the newest experience is at most 0.5 x day 1's
  C7 learns new maps       a probe's error on the held-out maps falls by at least 2 x within its 30 minutes
  C8 learns them faster    a probe's late error is at most 0.5 x the first probe's late error
  C9 curiosity speaks      learning progress at least 10 % of income
  I1 integrity             no crash, splice share (if measured) at most 0.1 %

Every number is descriptive: one run, no seeds, no claim (ASS-007 Amendment 9 needs five).
"""
from __future__ import annotations

import argparse
import ast
import glob
import gzip
import json
import math
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mem1_live_report as LR  # noqa: E402

LIFE = re.compile(r"doom life: (\{.*\})\s*$")


def _texts(phase_dir, pattern):
    for f in sorted(glob.glob(os.path.join(phase_dir, pattern))):
        op = gzip.open if f.endswith(".gz") else open
        try:
            with op(f, "rt", errors="replace") as fh:
                yield fh.read()
        except (OSError, EOFError):
            continue


def lives(phase_dir):
    out = []
    for text in _texts(phase_dir, "minecraft_skybot_run.log*"):
        for line in text.splitlines():
            m = LIFE.search(line)
            if m:
                try:
                    out.append(ast.literal_eval(m.group(1)))
                except (ValueError, SyntaxError):
                    pass
    return out


def learning(phase_dir):
    gate, income = {}, {}
    for text in _texts(phase_dir, "learning.jsonl*"):
        for line in text.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            sec = rec.get("sections", rec)
            cur = sec.get("curiosity") or {}
            if isinstance(cur, dict):
                for k in ("evaluated", "passed_sig"):
                    if isinstance(cur.get(k), (int, float)):
                        gate[k] = gate.get(k, 0) + cur[k]
            led = sec.get("ledger_signed") or {}
            if isinstance(led, dict):
                for k, v in led.items():
                    if isinstance(v, (int, float)):
                        income[k] = income.get(k, 0.0) + v
    pos = {k: v for k, v in income.items() if v > 0}
    tot = sum(pos.values())
    shares = {k: round(v / tot, 4) for k, v in pos.items()} if tot else {}
    return gate, shares


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def phase_row(phase_dir, minutes):
    r = LR.read_phase(phase_dir)
    lv = lives(phase_dir)
    gate, shares = learning(phase_dir)
    streams = r["streams"].values()
    hours = max(minutes / 60.0, 1e-9)
    third = max(1, len(lv) // 3)
    late = lv[-third:] if lv else []
    tail = r.get("tail") or {}
    return {
        "minutes": minutes,
        "fresh_first": r["fresh"][0] if r["fresh"] else None,
        "fresh_last3": statistics.mean(r["fresh"][-3:]) if len(r["fresh"]) >= 3 else None,
        "act_ms": med(r["act_ms"]),
        "exits": sum(int(s.get("exits", 0) or 0) for s in streams),
        "deaths_per_h": sum(int(s.get("deaths", 0) or 0) for s in streams) / hours,
        "hits_per_h": sum(float(s.get("hits_total", 0) or 0) for s in streams) / hours,
        "damage_per_h": sum(float(s.get("damage_total", 0) or 0) for s in streams) / hours,
        "maps": sorted({s.get("map") for s in streams if s.get("map")}),
        "lives": len(lv),
        "life_s_median": med([x.get("life_s") for x in lv]),
        "late_new_place_share": (sum(1 for x in late if (x.get("new_cells") or 0) > 0) / len(late)) if late else None,
        "best_exit_walk": min((x.get("exit_walk_min") for x in lv if x.get("exit_walk_min") is not None), default=None),
        # the ledger names learning progress `novelty` (episodic novelty is `episodic`): GOV-024 section 7.9's shares
        "lp_share": shares.get("novelty"),
        "income_shares": shares,
        "gate_pass_rate": (gate.get("passed_sig", 0) / gate["evaluated"]) if gate.get("evaluated") else None,
        "splice_share": (tail["stale_spliced"] / tail["windows"]) if tail.get("windows") else None,
        "crashed": any(os.path.exists(os.path.join(phase_dir, f)) for f in ("crash_history", "CRASHLOOP", "crash_history.gz")),
    }


def collect(stage):
    state_p = os.path.join(stage, "continuous_state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    days, probes = {}, {}
    main = os.path.join(stage, "runs", "main", "results")
    for ph in sorted(glob.glob(os.path.join(main, "*"))):
        name = os.path.basename(ph)
        m = re.match(r"cont_d(\d+)", name)
        day = 1 if name == "source" else (int(m.group(1)) if m else None)
        if day is None:
            continue
        meta = os.path.join(stage, "runs", "main", f"phase_{name}.json")
        minutes = json.load(open(meta)).get("minutes", 1440) if os.path.exists(meta) else 1440
        days[day] = dict(phase_row(ph, float(minutes)), phase=name)       # a retried day: the later phase wins
    for pd in sorted(glob.glob(os.path.join(stage, "runs", "probe_d*", "results", "target"))):
        day = int(re.search(r"probe_d(\d+)", pd).group(1))
        meta = os.path.join(os.path.dirname(os.path.dirname(pd)), "phase_target.json")
        minutes = json.load(open(meta)).get("minutes", 30) if os.path.exists(meta) else 30
        probes[day] = phase_row(pd, float(minutes))
    return state, days, probes


def checkpoints(days, probes):
    out = {}
    d1 = days.get(min(days)) if days else None
    p1 = probes.get(min(probes)) if probes else None

    def first(pred, rows):
        for k in sorted(rows):
            try:
                if pred(rows[k]):
                    return k
            except (TypeError, ZeroDivisionError):
                continue
        return None

    def ratio_ok(key, factor, rows, base, below=False):
        if not base or base.get(key) in (None, 0):
            return None
        b = base[key]
        return first(lambda r: r[key] is not None and ((r[key] <= factor * b) if below else (r[key] >= factor * b)), rows)
    out["C1 first exit"] = first(lambda r: r["exits"] > 0, days)
    out["C2 lives last longer (median life >= 1.5 x day 1)"] = ratio_ok("life_s_median", 1.5, days, d1)
    out["C3 the agent hits (hits/h >= 2 x day 1)"] = ratio_ok("hits_per_h", 2.0, days, d1)
    out["C4 lives build (late new-place share >= 2 x day 1)"] = ratio_ok("late_new_place_share", 2.0, days, d1)
    out["C5 nearer the exit (best walk <= day 1 - 5 cells)"] = (
        first(lambda r: r["best_exit_walk"] is not None and r["best_exit_walk"] <= d1["best_exit_walk"] - 5, days)
        if d1 and d1.get("best_exit_walk") is not None else None)
    out["C6 the model tracks (newest-experience error <= 0.5 x day 1)"] = ratio_ok("fresh_last3", 0.5, days, d1, below=True)
    out["C7 learns new maps (probe error falls >= 2 x within the probe)"] = first(
        lambda r: r["fresh_first"] and r["fresh_last3"] and r["fresh_last3"] <= 0.5 * r["fresh_first"], probes)
    out["C8 learns them faster (probe late error <= 0.5 x the first probe's)"] = ratio_ok("fresh_last3", 0.5, probes, p1, below=True)
    out["C9 curiosity speaks (learning progress >= 10 % of income)"] = first(lambda r: (r["lp_share"] or 0) >= 0.10, days)
    out["I1 integrity holds (no crash; splices <= 0.1 %)"] = (
        "yes" if days and all(not r["crashed"] and (r["splice_share"] is None or r["splice_share"] <= 0.001) for r in days.values())
        else ("no" if days else None))
    return out


def md(rep):
    L = ["# Continuous run: progression (GOV-027)", "", f"Generated {rep['generated_utc']} from the kept logs only. One run, "
         "descriptive; checkpoints are evaluation-only flags, never rewards.", "", "## Checkpoints (first day seen)", ""]
    for k, v in rep["checkpoints"].items():
        L.append(f"- **{k}:** {'not yet' if v is None else v}")
    cols = ["exits", "deaths_per_h", "hits_per_h", "damage_per_h", "life_s_median", "late_new_place_share", "best_exit_walk",
            "fresh_last3", "lp_share", "gate_pass_rate", "splice_share", "act_ms"]
    L += ["", "## Training days", "", "| day | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for d, r in sorted(rep["days"].items(), key=lambda kv: int(kv[0])):
        L.append(f"| {d} | " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    pc = ["fresh_first", "fresh_last3", "deaths_per_h", "hits_per_h", "life_s_median", "maps"]
    L += ["", "## Held-out probes (a copy of the brain, discarded after)", "", "| day | " + " | ".join(pc) + " |",
          "|---" * (len(pc) + 1) + "|"]
    for d, r in sorted(rep["probes"].items(), key=lambda kv: int(kv[0])):
        L.append(f"| {d} | " + " | ".join(_fmt(r.get(c)) for c in pc) + " |")
    L += ["", f"Run state: days done {rep['state'].get('days_done')}, events {len(rep['state'].get('events', []))}."]
    return "\n".join(L) + "\n"


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=None, metavar="DAYS",
                    help="dry-run check: exit 1 unless DAYS days and their probes ran, each read the world model, nothing crashed, "
                         "and the final brain was kept")
    a = ap.parse_args(argv)
    state, days, probes = collect(a.stage)
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "state": state,
           "days": {str(k): v for k, v in days.items()}, "probes": {str(k): v for k, v in probes.items()},
           "checkpoints": checkpoints(days, probes)}
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    open(a.out + ".md", "w").write(md(rep))
    if a.check is not None:
        bad = []
        if sorted(days) != list(range(1, a.check + 1)):
            bad.append(f"days {sorted(days)}, want 1..{a.check}")
        if sorted(probes) != list(range(1, a.check + 1)):
            bad.append(f"probes {sorted(probes)}, want 1..{a.check}")
        bad += [f"day {d}: no world-model reading" for d, r in days.items() if r["fresh_last3"] is None]
        bad += [f"probe {d}: no world-model reading" for d, r in probes.items() if r["fresh_last3"] is None]
        bad += [f"day {d}: crashed" for d, r in days.items() if r["crashed"]]
        bad += [f"probe {d}: rc {v.get('rc')}" for d, v in (state.get("probes") or {}).items() if v.get("rc") != 0]
        if not os.path.isdir(os.path.join(a.stage, "snapshots", "final")):
            bad.append("no final snapshot")
        for b in bad:
            print("CHECK FAIL " + b)
        print("CHECK PASS" if not bad else f"CHECK FAIL ({len(bad)})")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
