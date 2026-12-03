"""Reads and scores GOV-028's live A/Bs from the kept run logs only, and checks dry runs. Starts nothing.

    python tools/xfer_report.py report --kind xfer|seam2 --stage STAGE_DIR --out FILE          (FILE.json / FILE.md)
    python tools/xfer_report.py check  --glob 'STAGE/runs/<arm>_s*/results/<phase>' --needs a,b,c  (exit 1 = hold)
    python tools/xfer_report.py check  --glob 'STAGE/runs/*/results/*' --decision PROMOTE/decision.json

--kind xfer (GOV-028 section 3; owner, 2026-11-09: "I am testing whether or not MEM-1 helps the learning transition from simple
env to a more complicated one"): each run is 30 minutes on three of ViZDoom's training scenarios (doom_center, doom_health,
doom_corridor), then the SAME brain (weights and replay, loop.portable_brain) 30 minutes on Doom's held-out maps. Arms:
xfer_base (the replay fix and the portable brain), xfer_base_aa (its A/A twin: real-time Doom is not deterministic) and xfer_mem
(the same plus MEM-1 and MEM-1b). Alpha 0.05 over P-XF-1 and P-XF-2.

--kind seam2 (GOV-028 section 4, Amendment 3 to GOV-025 sections 17 and 18): seam_base (measuring splices), seam_base_aa,
seam_fix (margin 256 + tail guard) and seam_tail (tail guard alone). Alpha 0.05 over P-SF-1 and P-TG-1.

THE MEASURE, ALIGNED BY READING INDEX (the MEM-1 live audit, GOV-025 section 21: a phase stops at the first segment boundary after
its clock, so a slower arm can get one reading fewer and its "last 3 readings" come earlier). `fresh=` on each
`infra/autoscale:` line is the world model's error on each stream's NEWEST window (never trained on); a 30-minute phase prints
about 9. Only the phase's OWN log files are read (revision 23b, R-1: the target folder also holds the previous phase's log,
rotated to `.log.1`). Readings are taken by their INDEX, the same for every arm:
  EARLY = the geometric mean of own readings 1..4 (about the first 14 minutes after the change of world): how fast it adapts.
  LATE  = the mean of own readings 6..8 (every complete arm has at least 8): where it is after about half an hour.
A run with fewer than 8 own target readings is incomplete and not scored. Lower is better; scored as log(control / arm); the A/A
floor is the SD over seeds of log(aa / control) of the same measure; claims use the owner's rule (ASS-007 Amendment 9,
power_plan.kofn_verdict). Behaviour (damage, hits, deaths, exits per Doom map) is descriptive only.
"""
from __future__ import annotations

import argparse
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
import mem1_live_report as M  # noqa: E402
import power_plan as PP  # noqa: E402

# Revision 23b (GOV-028 section 8, R-1): readings are the phase's OWN (about 9 per 30-minute phase, one every ~3.4 minutes;
# the pair arm of the MEM-1 live A/B had 8 in four seeds). The rotated log of the previous phase is never read.
EARLY = (1, 4)              # own readings 1..4 of the target phase (1-based, inclusive): about the first 14 minutes
LATE = (6, 8)               # own readings 6..8
MIN_READINGS = 8
COST_LIMIT = M.COST_LIMIT
SPLICE_MAX = 1e-4           # the fix's absolute splice share limit (the dry run of 2026-11-08 read 1 of 57,431 guarded = 1.7e-5)
# GOV-029 IP-1 / IP-2 (ASS-033 A-01, A-02): the both-ways held-out reading and the reserve's leak counter. Absent in logs
# written before them; the report then falls back to the single `fresh=` and says so.
BOTH = re.compile(r"infra/fresh_both: reset=([0-9.eE+-]+) roll=([0-9.eE+-]+) z_reset=([0-9.eE+-]+) z_roll=([0-9.eE+-]+) "
                  r"starts=(\d+) windows=(\d+)")
HELD = re.compile(r"replay/heldout_reserve: calls=(\d+) windows=(\d+) fresh_overlap=(\d+) in_reserve=(\d+) refused=(\d+) "
                  r"rows=(-?\d+) on=(\d)")
PRIMARIES = {"single": "fresh", "reset": "fresh_reset", "roll": "fresh_roll"}
RESERVE_MAX = 1e-4          # reserve on: at most max(1, RESERVE_MAX x windows) sampled windows inside it (a race can leave one)
TAIL_CUT = M.TAIL_CUT
SCENARIOS = ("doom_center", "doom_health", "doom_corridor")
# the loader's own summary line, `RESUMED ['world_model', ...] from DIR` (developmental_loop._resume_components); it lists
# `policy_full` even after a fallback to features only (R-4), so the full restore's own line is required too
RESUMED = re.compile(r"RESUMED \[(.*?)\] from ")
POLICY_FULL = re.compile(r"resume: policy FULL restored")
MOVED = ("world_model", "replay_buffer", "policy_full", "curiosity_full", "dream_actor_full")


HMS = re.compile(r"^(\d{2}):(\d{2}):(\d{2}) ")


def _phase_meta(phase_dir):
    """`phase_<name>.json` beside `results/` (tools/eval_run.sh): start_hms and minutes, or None."""
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(phase_dir))), f"phase_{os.path.basename(phase_dir)}.json")
    try:
        m = json.load(open(p))
        h, mi, se = (int(x) for x in str(m["start_hms"]).split(":"))
        return h * 3600 + mi * 60 + se, float(m.get("minutes") or 30.0)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _first_time(f):
    op = gzip.open if f.endswith(".gz") else open
    try:
        with op(f, "rt", errors="replace") as fh:
            for i, ln in enumerate(fh):
                m = HMS.match(ln)
                if m:
                    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                if i > 5000:
                    break
    except (OSError, EOFError):
        pass
    return None


def own_files(phase_dir):
    """R-1: only the log files THIS phase wrote. The second launch of a root rotates the previous phase's log to `.log.1`, and
    eval_run.sh copies every `minecraft_skybot_run.log*`, so a target folder also holds the source phase's log. A file is the
    phase's own if its first timestamp falls from 2 minutes before the phase start to the phase's length + 60 minutes after it
    (mod 24 h: phases cross midnight). Without a phase record every file is read (the old behaviour)."""
    fs = M._log_files(phase_dir)
    meta = _phase_meta(phase_dir)
    if meta is None:
        return fs
    start, minutes = meta
    keep = []
    for f in fs:
        t = _first_time(f)
        if t is None:
            continue
        after, before = (t - start) % 86400, (start - t) % 86400
        if before <= 120 or after <= minutes * 60 + 3600:
            keep.append(f)
    return keep


def _own_lines(phase_dir):
    for f in own_files(phase_dir):
        op = gzip.open if f.endswith(".gz") else open
        try:
            with op(f, "rt", errors="replace") as fh:
                for ln in fh:
                    yield ln.rstrip("\n")
        except (OSError, EOFError):
            continue


def read_phase(phase_dir):
    """mem1_live_report.read_phase over the phase's OWN log files only (R-1)."""
    import ast
    out = {"fresh": [], "act_ms": [], "nds": None, "xep": None, "seam": None, "tail": None, "streams": {},
           "fresh_reset": [], "fresh_roll": [], "z_reset": [], "z_roll": [], "held": None}
    for ln in _own_lines(phase_dir):
        m = M.FRESH.search(ln)
        if m:
            out["fresh"].append(float(m.group(1)))
            a = M.ACT.search(ln)
            if a:
                out["act_ms"].append(float(a.group(1)))
        for key, rx, names in (("nds", M.NDS, ("calls", "asked", "drawn", "pool")),
                               ("xep", M.XEP, ("calls", "windows", "crossing", "starts")),
                               ("seam", M.SEAM, ("calls", "windows", "newer_than_default")),
                               ("tail", M.TAIL, ("calls", "windows", "stale_spliced", "guarded", "on"))):
            m = rx.search(ln)
            if m:
                out[key] = dict(zip(names, map(int, m.groups())))
        m = BOTH.search(ln)              # "infra/fresh_both: unavailable" does not match: the series hold floats only
        if m:
            for k, v in zip(("fresh_reset", "fresh_roll", "z_reset", "z_roll"), m.groups()[:4]):
                out[k].append(float(v))
        m = HELD.search(ln)
        if m:
            out["held"] = dict(zip(("calls", "windows", "fresh_overlap", "in_reserve", "refused", "rows", "on"), map(int, m.groups())))
        m = M.STREAM.search(ln)
        if m:
            try:
                out["streams"][int(m.group(1))] = ast.literal_eval(m.group(2))
            except (ValueError, SyntaxError):
                pass
    return out


def window(fresh, lo_hi, geometric=False):
    lo, hi = lo_hi
    v = fresh[lo - 1:hi]
    if len(v) < hi - lo + 1 or any(x <= 0 for x in v):
        return None
    return math.exp(statistics.mean(math.log(x) for x in v)) if geometric else statistics.mean(v)


def _run_config(phase_dir):
    for name in ("run_config.yaml", "run_config.yaml.gz"):
        p = os.path.join(phase_dir, name)
        if os.path.exists(p):
            try:
                import yaml
                op = gzip.open if p.endswith(".gz") else open
                with op(p, "rt") as f:
                    return yaml.safe_load(f) or {}
            except Exception:           # noqa: BLE001 - an unreadable config is reported as missing
                return None
    return None


def moved(phase_dir):
    """Which parts of the brain the phase RESTORED from the previous phase, read from its own log lines."""
    ok, full = set(), False
    for ln in _own_lines(phase_dir):
        m = RESUMED.search(ln)
        if m:
            ok |= {x.strip().strip("'\"") for x in m.group(1).split(",")}
        if POLICY_FULL.search(ln):
            full = True
    got = {k: k in ok for k in MOVED}
    got["policy_full"] = got["policy_full"] and full
    return got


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
        if len(r["fresh"]) < MIN_READINGS:
            continue                     # incomplete: not scored
        r["early"] = window(r["fresh"], EARLY, geometric=True)
        r["late"] = window(r["fresh"], LATE)
        r["moved"] = moved(tgt)
        src = os.path.join(d, "results", "source")
        r["source"] = read_phase(src) if os.path.isdir(src) else None
        r["source_games"] = sorted(((_run_config(src) or {}).get("universal") or {}).get("games") or []) if os.path.isdir(src) else []
        data.setdefault(arm, {})[seed] = r
    return data


def aa_sd(data, base, aa, key):
    b, a = data.get(base, {}), data.get(aa, {})
    d = [math.log(a[s][key] / b[s][key]) for s in sorted(set(a) & set(b)) if a[s].get(key) and b[s].get(key)]
    return statistics.stdev(d) if len(d) >= 2 else None


def rule(data, base, aa, arm, key, family, statement):
    b, x = data.get(base, {}), data.get(arm, {})
    seeds = sorted(set(b) & set(x) & set(data.get(aa, {})))
    sd = aa_sd(data, base, aa, key)
    diffs = {s: math.log(b[s][key] / x[s][key]) for s in seeds if b[s].get(key) and x[s].get(key)}
    if sd is None or sd <= 0:
        v = {"claim": False, "reason": "not scorable (fewer than 2 seeds or a zero A/A SD)"}
    else:
        v = PP.kofn_verdict(list(diffs.values()), sd, alpha=0.05, family=family)
    # the twin scored as if it were an arm: what "no effect" looks like in this run (the MEM-1 live audit's check)
    aa_as_arm = {s: math.log(b[s][key] / data[aa][s][key]) for s in seeds if b[s].get(key) and data[aa][s].get(key)}
    return dict(v, diffs=diffs, aa_sd_log=sd, aa_as_arm=aa_as_arm, measure=key, statement=statement)


def _splice_share(r):
    t = r.get("tail")
    return (t["stale_spliced"] / t["windows"]) if t and t["windows"] else None


def fix_ok(r):
    """The replay fix's EFFECT in a phase: windows newer than the old margin allowed were trained, and the guard ran and held
    the splice share under SPLICE_MAX."""
    s, t = r.get("seam"), r.get("tail")
    sh = _splice_share(r)
    # at most one stray splice or SPLICE_MAX of the windows, whichever is larger: the guarded dry run of 2026-11-08 read 1 of
    # 57,431 (cause open), and a short dry run samples only ~10,000 windows after its ring fills (change-preflight rule 4)
    return bool(s and s["newer_than_default"] > 0 and t and t["on"] == 1 and t["guarded"] > 0 and sh is not None
                and t["stale_spliced"] <= max(1, SPLICE_MAX * t["windows"]))


def _drew(r):
    return bool(r.get("nds") and r["nds"]["asked"] and r["nds"]["drawn"] / r["nds"]["asked"] >= 0.5)


def _pair(r):
    return _drew(r) and bool(r.get("xep") and r["xep"]["crossing"] > 0)


def _learns_source(r):
    s = r.get("source")
    if not s or len(s["fresh"]) < MIN_READINGS:
        return None
    a, b = window(s["fresh"], (7, 8)), window(s["fresh"], (1, 2))
    return None if a is None or b is None else a < b


def apply_primary(data, primary="single"):
    """IP-1: early/late from the chosen held-out series. A run without that series (a log from before IP-1) keeps the single
    `fresh=` reading and is flagged, never dropped, so P-XF-1/2 stay scorable as registered."""
    key = PRIMARIES[primary]
    for rs in data.values():
        for r in rs.values():
            ser = r.get(key) or []
            if key != "fresh" and len(ser) >= LATE[1]:
                r["early"], r["late"], r["primary_used"] = window(ser, EARLY, geometric=True), window(ser, LATE), primary
            else:
                r["primary_used"] = "single"
    return data


def instrument(data, primary="single"):
    """IP-1 / IP-2 symmetry: which reading was scored, whether the arms differ in cross-episode training while only the single
    reading exists (ASS-033 A-01: then the comparison is confounded), and each run's sampled share inside the reserve."""
    used = {a: {s: r.get("primary_used", "single") for s, r in sorted(rs.items())} for a, rs in data.items()}
    xep = {a: any(bool(r.get("xep") and r["xep"].get("crossing")) for r in rs.values()) for a, rs in data.items()}
    single_only = any(u == "single" for us in used.values() for u in us.values())
    leak = {a: {s: (r["held"]["in_reserve"] / r["held"]["windows"] if r.get("held") and r["held"]["windows"] else None)
                for s, r in sorted(rs.items())} for a, rs in data.items()}
    return {"primary_asked": primary, "primary_used": used, "cross_episode_arms": sorted(a for a, v in xep.items() if v),
            "confounded_a01": bool(single_only and len(set(xep.values())) > 1),
            "reserve_share": leak, "reserve_counter_seen": any(v is not None for l in leak.values() for v in l.values())}


def score_xfer(data):
    out = {"seeds": sorted(set(data.get("xfer_base", {})) & set(data.get("xfer_base_aa", {})))}
    out["P-XF-1"] = rule(data, "xfer_base", "xfer_base_aa", "xfer_mem", "early", 2,
                         "PRIMARY. Doom after the simple world: with MEM-1 + MEM-1b the world model's error on the newest "
                         "experience over its first 4 own target readings (geometric mean, about 14 minutes) is below the control "
                         "(claim rule)")
    out["P-XF-2"] = rule(data, "xfer_base", "xfer_base_aa", "xfer_mem", "late", 2,
                         "Doom after the simple world: the same error at own target readings 6 to 8 is below the control (claim rule)")
    hits, ok = M.share_ok(data.get("xfer_mem", {}), _pair)
    out["P-XF-3"] = {"statement": "MEM-1 + MEM-1b's instrument: in the target phase MEM-1 drew at least half of what it asked and "
                                  "MEM-1b sampled windows holding an episode start, in >= 80 % of seeds", "per_seed": hits, "met": ok}
    per_arm = {}
    for arm in ("xfer_base", "xfer_base_aa", "xfer_mem"):
        per_arm[arm] = M.share_ok(data.get(arm, {}), fix_ok)
    out["P-XF-4"] = {"statement": f"the replay fix's instrument, every arm: newer windows trained, the guard on and refusing, spliced "
                                  f"share <= {SPLICE_MAX:g}, in >= 80 % of seeds of each arm",
                     "per_arm": {a: h for a, (h, _) in per_arm.items()}, "met": bool(per_arm) and all(o for _, o in per_arm.values())}
    mv = {a: {s: r["moved"] for s, r in sorted(rs.items())} for a, rs in data.items()}
    whole = [all(m.values()) for rs in mv.values() for m in rs.values()]
    out["P-XF-5"] = {"statement": "the brain moved whole: every target phase restored the world model, the replay, the FULL policy, the "
                                  "curiosity model and the dream actor from the simple world (the loader's RESUMED line)", "per_run": mv, "met": bool(whole) and all(whole)}
    out["P-XF-6"] = dict(M.cost(data, "xfer_base", "xfer_mem"),
                         statement=f"cost: the MEM arm's median acting time per decision is at most {COST_LIMIT} x the control's")
    ls = {a: {s: _learns_source(r) for s, r in sorted(rs.items())} for a, rs in data.items()}
    flat = [v for rs in ls.values() for v in rs.values() if v is not None]
    out["P-XF-7"] = {"statement": "expectation (descriptive, not a claim): SkyBot's world model learns the simple world: the source "
                                  "phase's newest-window error at own readings 7 to 8 is below its readings 1 to 2 in >= 80 % of runs",
                     "per_run": ls, "met": bool(flat) and sum(flat) >= math.ceil(0.8 * len(flat))}
    out["P-XF-8"] = {"statement": "expectation written before the run (not a claim): P-XF-1 claims (right after the change most of "
                                  "the replay is the simple world's, which MEM-1 pushes back) and P-XF-2 does not (by reading 6 the "
                                  "ring holds mostly Doom in both arms)",
                     "met": bool(out["P-XF-1"].get("claim")) and not out["P-XF-2"].get("claim")}
    src = {a: {s: r["source_games"] for s, r in sorted(rs.items())} for a, rs in data.items()}
    out["provenance_source_games"] = src
    out["source_games_ok"] = all(set(SCENARIOS) <= set(g) for rs in src.values() for g in rs.values())
    return out


def score_seam2(data):
    out = {"seeds": sorted(set(data.get("seam_base", {})) & set(data.get("seam_base_aa", {})))}
    out["P-SF-1"] = rule(data, "seam_base", "seam_base_aa", "seam_fix", "late", 2,
                         "held-out maps: with the replay fix (margin 256 + tail guard) the newest-window error at own target "
                         "readings 6 to 8 is below the control (claim rule)")
    base = data.get("seam_base", {})

    def _cut(seed, r):
        g, c = _splice_share(r), (_splice_share(base[seed]) if seed in base else None)
        return bool(r.get("tail") and r["tail"]["on"] == 1 and r["tail"]["guarded"] > 0 and g is not None and c and g <= TAIL_CUT * c)

    fx = {s: bool(fix_ok(r) and _cut(s, r)) for s, r in sorted(data.get("seam_fix", {}).items())}
    out["P-SF-2"] = {"statement": f"the fix's instrument: windows newer than the old margin trained, and its spliced share at most "
                                  f"{TAIL_CUT:.0%} of the control's in the same seed (and <= {SPLICE_MAX:g}), in >= 80 % of seeds",
                     "per_seed": fx, "met": bool(fx) and sum(fx.values()) >= math.ceil(0.8 * len(fx))}
    out["P-SF-3"] = dict(M.cost(data, "seam_base", "seam_fix"),
                         statement=f"cost: the fix arm's median acting time per decision is at most {COST_LIMIT} x the control's")
    out["P-SF-4"] = {"statement": "safety: every fix seed finished its target phase", "seeds": sorted(data.get("seam_fix", {})),
                     "met": len(data.get("seam_fix", {})) == len(out["seeds"]) > 0}
    out["P-TG-1"] = rule(data, "seam_base", "seam_base_aa", "seam_tail", "late", 2,
                         "held-out maps: with the tail guard alone the same error is below the control (claim rule)")
    tg = {s: _cut(s, r) for s, r in sorted(data.get("seam_tail", {}).items())}
    c_hits, c_ok = M.share_ok(base, lambda r: bool(r.get("tail") and r["tail"]["stale_spliced"] > 0))
    out["P-TG-2"] = {"statement": f"the guard's instrument: spliced share at most {TAIL_CUT:.0%} of the control's in the same seed, "
                                  "and the control spliced some, each in >= 80 % of seeds",
                     "guard_per_seed": tg, "control_per_seed": c_hits,
                     "met": bool(tg) and sum(tg.values()) >= math.ceil(0.8 * len(tg)) and c_ok}
    out["P-TG-3"] = dict(M.cost(data, "seam_base", "seam_tail"),
                         statement=f"cost: the guard arm's median acting time per decision is at most {COST_LIMIT} x the control's")
    fx_e = rule(data, "seam_base", "seam_base_aa", "seam_fix", "early", 1, "descriptive: the same comparison on own readings 1 to 4")
    out["descriptive_fix_early"] = {k: fx_e.get(k) for k in ("diffs", "mean", "beyond", "aa_sd_log")}
    out["P-SF-5"] = {"statement": "expectation written before the run (not a claim): P-SF-1 claims (the newest ~13 minutes of every "
                                  "stream now train; `fresh=` reads each stream's newest window) and P-TG-1 does not (the splice "
                                  "touched under 1 % of windows)",
                     "met": bool(out["P-SF-1"].get("claim")) and not out["P-TG-1"].get("claim")}
    return out


def summary(data, arms):
    rows = {}
    for a in arms:
        rs = data.get(a, {})
        rows[a] = {"seeds": sorted(rs),
                   "target_early": {s: r["early"] for s, r in sorted(rs.items())},
                   "target_late": {s: r["late"] for s, r in sorted(rs.items())},
                   "target_readings": {s: len(r["fresh"]) for s, r in sorted(rs.items())},
                   "target_fresh_curve": {s: r["fresh"] for s, r in sorted(rs.items())},
                   "early_median": M.med([r["early"] for r in rs.values()]),
                   "late_median": M.med([r["late"] for r in rs.values()]),
                   "source_late_median": M.med([window(r["source"]["fresh"], LATE) for r in rs.values()
                                                if r.get("source") and len(r["source"]["fresh"]) >= MIN_READINGS]),
                   "act_ms_median": M.med([statistics.median(r["act_ms"]) for r in rs.values() if r["act_ms"]]),
                   "counters_target": {s: {k: r.get(k) for k in ("nds", "xep", "seam", "tail", "held")} for s, r in sorted(rs.items())},
                   "behaviour_target": {s: M.behaviour(r) for s, r in sorted(rs.items())}}
    return rows


def md(rep, title):
    L = [f"# {title}", "", f"Generated {rep['generated_utc']} from the kept run logs only. Own readings by index "
         f"(early = target readings {EARLY[0]}-{EARLY[1]}, geometric mean; late = readings {LATE[0]}-{LATE[1]}).", "",
         "| arm | seeds | early (median) | late (median) | source late | act ms |", "|---|---|---|---|---|---|"]
    for a, x in rep["arms"].items():
        L.append(f"| {a} | {x['seeds']} | {x['early_median']} | {x['late_median']} | {x['source_late_median']} | {x['act_ms_median']} |")
    ins = rep["scores"].get("instrument")
    if ins:
        L += ["", f"INSTRUMENT (GOV-029 IP-1/IP-2): primary asked `{ins['primary_asked']}`; confounded by ASS-033 A-01: "
              f"**{ins['confounded_a01']}** (cross-episode arms {ins['cross_episode_arms']}); reserve counter seen: "
              f"{ins['reserve_counter_seen']}. Per-run primary used and leak shares are in the JSON."]
    L += ["", "## Predictions, scored as written", ""]
    for k, p in rep["scores"].items():
        if not k.startswith("P-"):
            continue
        verdict = p.get("claim", p.get("met"))
        L.append(f"- **{k}: {'MET' if verdict else 'NOT met'}.** {p.get('statement', '')} "
                 f"`{json.dumps({kk: vv for kk, vv in p.items() if kk not in ('statement', 'per_run')}, default=str)[:500]}`")
    L += ["", "Behaviour on the held-out maps (descriptive) and every run's full target curve are in the JSON."]
    return "\n".join(L) + "\n"


NEEDS = dict(M.NEEDS)
NEEDS.update({
    "fix": fix_ok,
    "readings": lambda r: len(r["fresh"]) >= 3,
    # PR-3 (GOV-029): the dry run must show the corrected instruments, not only that a switch is configured
    "both": lambda r: len(r["fresh_reset"]) >= 3 and len(r["fresh_roll"]) >= 3,
    "leak": lambda r: bool(r.get("held") and r["held"]["windows"] > 0),
    "reserve": lambda r: bool(r.get("held") and r["held"]["on"] == 1 and r["held"]["windows"] > 0
                              and r["held"]["in_reserve"] <= max(1, RESERVE_MAX * r["held"]["windows"])),
})


def _phase_needs(ph, needs):
    r = read_phase(ph)
    got = {}
    for n in needs:
        if n == "scenarios":
            games = ((_run_config(ph) or {}).get("universal") or {}).get("games") or []
            got[n] = set(SCENARIOS) <= set(games)
        elif n == "moved":
            got[n] = all(moved(ph).values())
        else:
            got[n] = bool(NEEDS[n](r))
    return got, r


def needs_from_decision(path):
    """The dry run of the promoted overlay must show the EFFECT of every switch the rule turned on."""
    j = json.load(open(path))
    d = j.get("switches") or j.get("decision") or {}
    n = ["readings"]
    if d.get("mem1"):
        n.append("nds")
    if d.get("pair"):
        n.append("xep")
    if d.get("fix"):
        n.append("fix")
    elif d.get("tail"):
        n.append("tail")
    else:
        n.append("tailseen")
    if d.get("fresh_both"):
        n.append("both")
    if d.get("heldout_reserve") is not None and d.get("heldout_reserve") is not False:
        n.append("reserve")
    elif "heldout_reserve" in d:
        n.append("leak")
    return n


def check(pattern, needs):
    phases = sorted(p for p in glob.glob(pattern) if os.path.isdir(p))
    if not phases:
        print(f"CHECK FAIL: nothing matches {pattern}")
        return 1
    ok = True
    for ph in phases:
        want = [n for n in needs if not (n == "moved" and os.path.basename(ph) == "source")]
        want = [n for n in want if not (n == "scenarios" and os.path.basename(ph) != "source")]
        got, r = _phase_needs(ph, want)
        good = all(got.values())
        print(f"{ph}: needs {want} -> {got}; readings={len(r['fresh'])} nds={r['nds']} xep={r['xep']} seam={r['seam']} "
              f"tail={r['tail']} -> {'OK' if good else 'FAIL'}")
        ok = ok and good
    print("CHECK PASS" if ok else "CHECK FAIL: a switch showed no effect, the brain did not move whole, or readings are missing")
    return 0 if ok else 1


XFER_ARMS = ("xfer_base", "xfer_base_aa", "xfer_mem")
SEAM2_ARMS = ("seam_base", "seam_base_aa", "seam_fix", "seam_tail")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--glob", required=True, help="phase directories, e.g. 'STAGE/runs/xfer_mem_s*/results/*'")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--needs", help="comma list of " + ", ".join(sorted(set(NEEDS) | {"scenarios", "moved"})))
    g.add_argument("--decision", help="a promote_rule decision.json: needs follow what it turned on")
    r = sub.add_parser("report")
    r.add_argument("--stage", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--kind", choices=("xfer", "seam2"), required=True)
    r.add_argument("--primary", choices=sorted(PRIMARIES), default="single",
                   help="held-out series scored (IP-1); default single = the registered `fresh=`")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        needs = needs_from_decision(a.decision) if a.decision else [x for x in a.needs.split(",") if x]
        return check(a.glob, needs)
    data = apply_primary(load(a.stage), a.primary)
    arms, scorer, title = ((XFER_ARMS, score_xfer, "GOV-028: simple world to Doom, MEM-1 + MEM-1b transfer A/B")
                           if a.kind == "xfer" else (SEAM2_ARMS, score_seam2, "GOV-028: the replay fix live A/B"))
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": summary(data, arms), "scores": dict(scorer(data), instrument=instrument(data, a.primary))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    open(a.out + ".md", "w").write(md(rep, title))
    print(md(rep, title)[:4000])
    return 0 if rep["scores"]["seeds"] else 1


if __name__ == "__main__":
    sys.exit(main())
