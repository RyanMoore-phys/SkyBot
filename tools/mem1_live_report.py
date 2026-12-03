"""Reads and scores the live A/Bs of GOV-025 from the kept run logs only. Starts nothing.

    PYTHONPATH=. python tools/mem1_live_report.py check  --stage STAGE_DIR --arm ARM [--needs nds,xep,seam]   (exit 1 = hold)
    PYTHONPATH=. python tools/mem1_live_report.py report --stage STAGE_DIR --out FILE [--kind mem1|seam]      (FILE.json/.md)

Layout (tools/eval_runner.py): STAGE_DIR/runs/<arm>_s<seed>/results/<phase>/minecraft_skybot_run.log[.N][.gz]. Each run: 30
minutes on the source maps, then 30 minutes on the held-out maps with the source phase's brain AND replay (the live analogue of
the tour).

  --kind mem1 (GOV-025 section 15; owner, 2026-11-08: "Queue a live A/B of MEM-1 on main", option 2; Amendment 1, the pair arm,
  owner 2026-11-08: "Do all of them"): mem1_base (configs/universal.yaml unchanged), mem1_base_aa (its A/A twin: real-time Doom
  is not deterministic), mem1_nds50 (world_model.new_data_share 0.5 over 8192 rows) and mem1_pair (the same plus
  world_model.cross_episode_windows, MEM-1b). Alpha 0.05 over P-ML-1 and P-ML-5.
  --kind seam (GOV-025 section 17, Amendment 1 in section 18): seam_base, seam_base_aa, seam_m256 (world_model.replay_seam_margin
  256) and seam_tail (world_model.replay_tail_guard true); every arm measures splices (replay_tail_guard false in the others).

The measure (pre-registered): the world model's reconstruction error on each stream's NEWEST window, never sampled for training
(`fresh=` on the `infra/autoscale:` line), in the TARGET phase, the mean of its last 3 readings (about the last 10 minutes).
Lower is better; scored as log(control / arm). The A/A floor is the SD over seeds of log(aa / control). Claims use the owner's
rule (ASS-007 Amendment 9, `power_plan.kofn_verdict`). Behaviour (damage, hits, deaths, exits per map) is descriptive only.
The `check` asks for each switch's EFFECT in the real trainer from its own counter line (`replay/new_data_share:`,
`replay/cross_episode:`, `replay/seam_margin:`), never only its configuration (ASS-013 section 18).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import power_plan as PP  # noqa: E402

LAST_K = 3
COST_LIMIT = 1.10
# GOV-025 section 18, Amendment 2 (2026-11-08, after the dry run and before the A/B): the guard must cut the measured splice share
# to at most 1 % of the unguarded arm's. The dry run read 335 of 47,103 windows spliced unguarded (0.71 %) and 1 of 57,431 guarded.
TAIL_CUT = 0.01
FRESH = re.compile(r"infra/autoscale:.*?\bfresh=([0-9.eE+-]+)")
ACT = re.compile(r"infra/autoscale:.*?\bact_ms=([0-9.eE+-]+)")
NDS = re.compile(r"replay/new_data_share: calls=(\d+) asked=(\d+) drawn=(\d+) pool=(\d+)")
XEP = re.compile(r"replay/cross_episode: calls=(\d+) windows=(\d+) crossing=(\d+) starts=(\d+)")
SEAM = re.compile(r"replay/seam_margin: calls=(\d+) windows=(\d+) newer_than_default=(\d+)")
TAIL = re.compile(r"replay/tail_guard: calls=(\d+) windows=(\d+) stale_spliced=(\d+) guarded=(\d+) on=(\d)")
STREAM = re.compile(r"doom stream (\d+): (\{.*\})\s*$")


def _log_files(phase_dir):
    """The run log and its rotations, OLDEST first (log.N ... log.1, log), each plain or gzipped."""
    fs = glob.glob(os.path.join(phase_dir, "minecraft_skybot_run.log*"))

    def age(f):
        m = re.search(r"\.log\.(\d+)", os.path.basename(f))
        return -int(m.group(1)) if m else 0
    return sorted(fs, key=age)


def _lines(phase_dir):
    for f in _log_files(phase_dir):
        op = gzip.open if f.endswith(".gz") else open
        try:
            with op(f, "rt", errors="replace") as fh:
                for ln in fh:
                    yield ln.rstrip("\n")
        except (OSError, EOFError):
            continue


def read_phase(phase_dir):
    """fresh and act_ms per autoscale line; MEM-1's last cumulative counters; the last stats dict of each stream."""
    out = {"fresh": [], "act_ms": [], "nds": None, "xep": None, "seam": None, "tail": None, "streams": {}}
    for ln in _lines(phase_dir):
        m = FRESH.search(ln)
        if m:
            out["fresh"].append(float(m.group(1)))
            a = ACT.search(ln)
            if a:
                out["act_ms"].append(float(a.group(1)))
        m = NDS.search(ln)
        if m:
            out["nds"] = dict(zip(("calls", "asked", "drawn", "pool"), map(int, m.groups())))
        m = XEP.search(ln)
        if m:
            out["xep"] = dict(zip(("calls", "windows", "crossing", "starts"), map(int, m.groups())))
        m = SEAM.search(ln)
        if m:
            out["seam"] = dict(zip(("calls", "windows", "newer_than_default"), map(int, m.groups())))
        m = TAIL.search(ln)
        if m:
            out["tail"] = dict(zip(("calls", "windows", "stale_spliced", "guarded", "on"), map(int, m.groups())))
        m = STREAM.search(ln)
        if m:
            try:
                out["streams"][int(m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
    return out


def load(stage):
    data = {}
    for d in sorted(glob.glob(os.path.join(stage, "runs", "*_s*"))):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        tgt = os.path.join(d, "results", "target")
        if not os.path.isdir(tgt):
            continue
        r = read_phase(tgt)
        if len(r["fresh"]) < LAST_K:
            continue                         # an incomplete target phase is not scored
        r["score"] = statistics.mean(r["fresh"][-LAST_K:])
        src = os.path.join(d, "results", "source")
        r["source"] = read_phase(src) if os.path.isdir(src) else None
        data.setdefault(arm, {})[seed] = r
    return data


def behaviour(r):
    per_map = {}
    for s in r["streams"].values():
        mp = per_map.setdefault(s.get("map", "?"), {"streams": 0, "damage": 0.0, "hits": 0.0, "deaths": 0, "exits": 0})
        mp["streams"] += 1
        mp["damage"] += float(s.get("damage_total", 0) or 0)
        mp["hits"] += float(s.get("hits_total", 0) or 0)
        mp["deaths"] += int(s.get("deaths", 0) or 0)
        mp["exits"] += int(s.get("exits", 0) or 0)
    return per_map


def med(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def aa_sd(data, base, aa):
    b, a = data.get(base, {}), data.get(aa, {})
    d = [math.log(a[s]["score"] / b[s]["score"]) for s in sorted(set(a) & set(b)) if a[s]["score"] > 0 and b[s]["score"] > 0]
    return statistics.stdev(d) if len(d) >= 2 else None


def rule(data, base, aa, arm, family, statement):
    """The owner's claim rule on log(control / arm) of the target-phase score, floor from the A/A twin."""
    b, x = data.get(base, {}), data.get(arm, {})
    seeds = sorted(set(b) & set(x) & set(data.get(aa, {})))
    sd = aa_sd(data, base, aa)
    diffs = {s: math.log(b[s]["score"] / x[s]["score"]) for s in seeds if b[s]["score"] > 0 and x[s]["score"] > 0}
    if sd is None or sd <= 0:
        v = {"claim": False, "reason": "not scorable (fewer than 2 seeds or a zero A/A SD)"}
    else:
        v = PP.kofn_verdict(list(diffs.values()), sd, alpha=0.05, family=family)
    return dict(v, diffs=diffs, statement=statement)


def share_ok(rs, pred):
    hits = {s: bool(pred(r)) for s, r in sorted(rs.items())}
    return hits, bool(hits) and sum(hits.values()) >= math.ceil(0.8 * len(hits))


def cost(data, base, arm):
    b, x = data.get(base, {}), data.get(arm, {})
    ratio = {s: (statistics.median(x[s]["act_ms"]) / statistics.median(b[s]["act_ms"]))
             if x[s]["act_ms"] and b[s]["act_ms"] else None for s in sorted(set(b) & set(x))}
    mr = med(list(ratio.values()))
    return {"ratio": ratio, "median": mr, "met": mr is not None and mr <= COST_LIMIT}


def _drew(r):
    return r.get("nds") and r["nds"]["asked"] and r["nds"]["drawn"] / r["nds"]["asked"] >= 0.5


def score(data):
    """GOV-025 section 15 as amended before any run (Amendment 1): the pair arm joins; alpha over P-ML-1 and P-ML-5."""
    out = {"seeds": sorted(set(data.get("mem1_base", {})) & set(data.get("mem1_base_aa", {}))),
           "aa_sd_log": aa_sd(data, "mem1_base", "mem1_base_aa")}
    out["P-ML-1"] = rule(data, "mem1_base", "mem1_base_aa", "mem1_nds50", 2,
                         "held-out maps: with MEM-1 the world model's error on the newest experience (mean of the last 3 "
                         "target-phase readings) ends below the control (claim rule)")
    hits, ok = share_ok(data.get("mem1_nds50", {}), _drew)
    out["P-ML-2"] = {"statement": "the instrument: at the end of the target phase MEM-1 has drawn at least half of what it asked "
                                  "for, in >= 80 % of seeds", "per_seed": hits, "met": ok}
    c1, c2 = cost(data, "mem1_base", "mem1_nds50"), cost(data, "mem1_base", "mem1_pair")
    out["P-ML-3"] = {"statement": f"cost: each arm's median acting time per decision is at most {COST_LIMIT} x the control's",
                     "mem1_nds50": c1, "mem1_pair": c2, "met": c1["met"] and (c2["met"] or not data.get("mem1_pair"))}
    out["P-ML-4"] = {"statement": "expectation, written before the run (not a claim): P-ML-1 makes NO claim, because on a full "
                                  "ring the newest 4,192 rows of each stream are never sampled (GOV-025 section 15)",
                     "met": not out["P-ML-1"].get("claim", False)}
    out["P-ML-5"] = rule(data, "mem1_base", "mem1_base_aa", "mem1_pair", 2,
                         "held-out maps: with MEM-1 AND MEM-1b (windows across episode ends) the error ends below the control "
                         "(claim rule)")
    hits, ok = share_ok(data.get("mem1_pair", {}), lambda r: _drew(r) and r.get("xep") and r["xep"]["crossing"] > 0)
    out["P-ML-6"] = {"statement": "the pair's instrument: MEM-1 drew at least half and MEM-1b sampled windows holding an episode "
                                  "start, in >= 80 % of seeds", "per_seed": hits, "met": ok}
    out["P-ML-7"] = {"statement": "expectation (not a claim): the pair does not differ from MEM-1 alone beyond the A/A SD in "
                                  "median, because Doom's lives are mostly longer than the 32-step window"}
    a, p = data.get("mem1_nds50", {}), data.get("mem1_pair", {})
    d = [math.log(a[s]["score"] / p[s]["score"]) for s in sorted(set(a) & set(p)) if a[s]["score"] > 0 and p[s]["score"] > 0]
    out["P-ML-7"].update(median=med(d), band=out["aa_sd_log"],
                         met=(med(d) is not None and out["aa_sd_log"] is not None and abs(med(d)) <= out["aa_sd_log"]))
    return out


def score_seam(data):
    """GOV-025 section 17's predictions, with Amendment 1 (section 18, before any run): the tail-guard arm; alpha 0.05 over
    P-SM-1 and P-TG-1. Every arm carries the splice measurement (replay_tail_guard false or true)."""
    out = {"seeds": sorted(set(data.get("seam_base", {})) & set(data.get("seam_base_aa", {}))),
           "aa_sd_log": aa_sd(data, "seam_base", "seam_base_aa")}
    out["P-SM-1"] = rule(data, "seam_base", "seam_base_aa", "seam_m256", 2,
                         "held-out maps: with a 256-row seam margin the world model's error on the newest experience (mean of "
                         "the last 3 target-phase readings) ends below the control (claim rule)")
    hits, ok = share_ok(data.get("seam_m256", {}), lambda r: r.get("seam") and r["seam"]["newer_than_default"] > 0)
    none_in_base = not any(r.get("seam") for r in data.get("seam_base", {}).values())
    out["P-SM-2"] = {"statement": "the instrument: the margin arm trained on windows newer than the default allowed in >= 80 % of "
                                  "seeds, and the control printed no seam counter", "per_seed": hits, "met": ok and none_in_base}
    out["P-SM-3"] = dict(cost(data, "seam_base", "seam_m256"),
                         statement=f"cost: the margin arm's median acting time per decision is at most {COST_LIMIT} x the control's")
    out["P-SM-4"] = {"statement": "safety: every margin seed finished its target phase (no crash, no NaN that stopped a run)",
                     "seeds": sorted(data.get("seam_m256", {})), "met": len(data.get("seam_m256", {})) == len(out["seeds"]) > 0}
    out["P-TG-1"] = rule(data, "seam_base", "seam_base_aa", "seam_tail", 2,
                         "held-out maps: with the tail guard the error on the newest experience ends below the control (claim rule)")
    base = data.get("seam_base", {})

    def _share(r):
        return (r["tail"]["stale_spliced"] / r["tail"]["windows"]) if r.get("tail") and r["tail"]["windows"] else None

    def _cut(seed, r):
        g, c = _share(r), (_share(base[seed]) if seed in base else None)
        return bool(r.get("tail") and r["tail"]["on"] == 1 and r["tail"]["guarded"] > 0 and g is not None and c and g <= TAIL_CUT * c)
    g_hits = {s_: _cut(s_, r) for s_, r in sorted(data.get("seam_tail", {}).items())}
    g_ok = bool(g_hits) and sum(g_hits.values()) >= math.ceil(0.8 * len(g_hits))
    c_hits, c_ok = share_ok(base, lambda r: r.get("tail") and r["tail"]["stale_spliced"] > 0)
    out["P-TG-2"] = {"statement": "the instrument (Amendment 2, before the A/B): the guard arm refused starts and its spliced share "
                                  f"was at most {TAIL_CUT:.0%} of the control's in the same seed, and the control spliced some, each "
                                  "in >= 80 % of seeds (was: NO spliced window; the dry run read 1 of 57,431)",
                     "guard_per_seed": g_hits, "control_per_seed": c_hits, "met": g_ok and c_ok}
    out["P-TG-3"] = dict(cost(data, "seam_base", "seam_tail"),
                         statement=f"cost: the guard arm's median acting time per decision is at most {COST_LIMIT} x the control's")
    sp = [r["tail"]["stale_spliced"] / r["tail"]["windows"] for r in data.get("seam_base", {}).values()
          if r.get("tail") and r["tail"]["windows"]]
    out["P-TG-4"] = {"statement": "expectation, written before the run (not a claim): P-TG-1 makes NO claim, because the splice "
                                  "touches about 0.3 to 0.9 % of windows; the guard is a correctness fix judged by P-TG-2 and by "
                                  "doing no harm", "control_splice_share_median": med(sp),
                     "met": not out["P-TG-1"].get("claim", False)}
    return out


def summary(data, arms):
    rows = {}
    for a in arms:
        rs = data.get(a, {})
        rows[a] = {"seeds": sorted(rs),
                   "target_fresh_last3": {s: r["score"] for s, r in sorted(rs.items())},
                   "target_fresh_median": med([r["score"] for r in rs.values()]),
                   "source_fresh_last3_median": med([statistics.mean(r["source"]["fresh"][-LAST_K:]) for r in rs.values()
                                                     if r.get("source") and len(r["source"]["fresh"]) >= LAST_K]),
                   "act_ms_median": med([statistics.median(r["act_ms"]) for r in rs.values() if r["act_ms"]]),
                   "counters_target": {s: {k: r.get(k) for k in ("nds", "xep", "seam", "tail")} for s, r in sorted(rs.items())},
                   "behaviour_target": {s: behaviour(r) for s, r in sorted(rs.items())}}
    return rows


def md(rep, title):
    L = [f"# {title}", "", f"Generated {rep['generated_utc']} from the kept run logs only.", "",
         "| arm | seeds | target fresh error (median over seeds) | source fresh error | act ms |", "|---|---|---|---|---|"]
    for a, x in rep["arms"].items():
        L.append(f"| {a} | {x['seeds']} | {x['target_fresh_median']} | {x['source_fresh_last3_median']} | {x['act_ms_median']} |")
    L += ["", f"A/A SD of the log measure: {rep['scores'].get('aa_sd_log')}", "", "## Predictions, scored as written", ""]
    for k, p in rep["scores"].items():
        if not k.startswith("P-"):
            continue
        verdict = p.get("claim", p.get("met"))
        L.append(f"- **{k}: {'MET' if verdict else 'NOT met'}.** {p.get('statement', '')} "
                 f"`{json.dumps({kk: vv for kk, vv in p.items() if kk != 'statement'}, default=str)[:400]}`")
    L += ["", "Behaviour on the held-out maps (descriptive, per map; damage and hits, not kills, RES-015 PF-18) is in the JSON."]
    return "\n".join(L) + "\n"


NEEDS = {"nds": lambda r: bool(r["nds"] and r["nds"]["asked"] > 0 and r["nds"]["drawn"] > 0),
         "xep": lambda r: bool(r["xep"] and r["xep"]["crossing"] > 0),
         "seam": lambda r: bool(r["seam"] and r["seam"]["newer_than_default"] > 0),
         # GOV-025 section 18: the guard ran (refused starts, sampled no splice); `tailseen` = the measurement line exists
         "tail": lambda r: bool(r["tail"] and r["tail"]["on"] == 1 and r["tail"]["guarded"] > 0 and r["tail"]["stale_spliced"] == 0),
         "tailseen": lambda r: bool(r["tail"] and r["tail"]["windows"] > 0)}


def _tail_share(r):
    return (r["tail"]["stale_spliced"] / r["tail"]["windows"]) if r.get("tail") and r["tail"]["windows"] else None


def check(stage, arm, needs=("nds",), ref=None):
    """A dry run must show each switch's EFFECT in the real trainer (not only its log line), and the reading the report scores."""
    runs = sorted(glob.glob(os.path.join(stage, "runs", f"{arm}_s*", "results", "*")))
    if not runs:
        print(f"CHECK FAIL: no run of {arm} under {stage}")
        return 1
    ok = True
    for ph in runs:
        r = read_phase(ph)
        got = {n: NEEDS[n](r) for n in needs if n != "tailcut"}
        if "tailcut" in needs:          # Amendment 2: the guard's share is at most TAIL_CUT of the reference arm's, same seed
            seed_dir = os.path.basename(os.path.dirname(os.path.dirname(ph))).rsplit("_s", 1)[-1]
            rr = read_phase(os.path.join(stage, "runs", f"{ref}_s{seed_dir}", "results", os.path.basename(ph))) if ref else {}
            g, c = _tail_share(r), (_tail_share(rr) if rr else None)
            got["tailcut"] = bool(r["tail"] and r["tail"]["on"] == 1 and r["tail"]["guarded"] > 0 and g is not None and c
                                  and g <= TAIL_CUT * c)
            print(f"    tail share {g} against {ref}'s {c} (limit {TAIL_CUT} x)")
        good = all(got.values()) and bool(r["fresh"])
        print(f"{os.path.relpath(ph, stage)}: {arm} needs {list(needs)} -> {got}; nds={r['nds']} xep={r['xep']} seam={r['seam']} tail={r['tail']} "
              f"autoscale readings={len(r['fresh'])} -> {'OK' if good else 'FAIL'}")
        ok = ok and good
    print("CHECK PASS" if ok else "CHECK FAIL: a switch showed no effect, or the autoscale reading is missing")
    return 0 if ok else 1


MEM1_ARMS = ("mem1_base", "mem1_base_aa", "mem1_nds50", "mem1_pair")
SEAM_ARMS = ("seam_base", "seam_base_aa", "seam_m256", "seam_tail")


def main(argv=None):
    import time
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--stage", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--needs", default="nds", help="comma list of nds, xep, seam, tail, tailseen, tailcut (needs --ref)")
    c.add_argument("--ref", default=None, help="tailcut: the unguarded arm whose spliced share the guard must cut")
    r = sub.add_parser("report")
    r.add_argument("--stage", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--kind", choices=("mem1", "seam"), default="mem1")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return check(a.stage, a.arm, tuple(x for x in a.needs.split(",") if x), a.ref)
    data = load(a.stage)
    arms, scorer, title = ((MEM1_ARMS, score, "GOV-025 section 15: MEM-1 live A/B") if a.kind == "mem1"
                           else (SEAM_ARMS, score_seam, "GOV-025 section 17: write-seam margin live A/B"))
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": summary(data, arms), "scores": scorer(data)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    open(a.out + ".md", "w").write(md(rep, title))
    print(md(rep, title)[:4000])
    return 0 if rep["scores"]["seeds"] else 1


if __name__ == "__main__":
    sys.exit(main())
