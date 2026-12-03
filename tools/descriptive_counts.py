#!/usr/bin/env python3
"""Descriptive outcome counts for finished A/B and A/A runs, from the logs the campaign already keeps (GOV-015 / ASS-013 section 11, ASS-024).

WHY THIS EXISTS. The campaign's own scorer (tools/eval_analyze.py, ASS-007 checkpoints) returned "no scorable checkpoint, no claim" for EVERY T1 and T2
record (ASS-013 section 10): first_kill and first_pickup are already held when the target phase starts, first_exit is never reached by any run. The scorer
therefore says nothing about 17 completed A/Bs, although the runs themselves are intact. What the runs DO hold is in `results/target/`:
`minecraft_skybot_run.log*.gz` carries one status line per stream every ~30 s,

    doom stream 3: {'map': 'MAP01', 'kills_total': 1.0, 'items_total': 3.0, ..., 'deaths': 0, 'exits': 0, ...}

and `learning.jsonl.gz` the per-segment learning telemetry. This tool turns them into per-run counts (kills, items, secrets, deaths, exits, maps seen) and
mechanism measures (action entropy, standing still, cells visited), then compares arms PAIRED BY SEED against the noise of identical arms (the AB-00 A/A pool).

WHAT IT IS NOT. It is DESCRIPTIVE. It is not the five-seed rule of ASS-007 (that rule needs a pre-registered metric with a noise floor and the owner's decision
to use it); it declares no direction favourable (more kills is activity, not skill; the program's success measure stays the adaptability checkpoints); and with
17 comparisons x several measures some will exceed any threshold by chance, which the report says. It is development evidence (ASS-007 14.1).

COUNTING. The status counters are cumulative per stream, but a stream's environment can be rebuilt (the counter restarts). Per stream the tool therefore sums
positive increments and treats a decrease as a restart (the new value is the increment). Rotated logs are read oldest first (`.log.N.gz` ... `.log.1.gz`, then `.log.gz`).

    python3 tools/descriptive_counts.py runs RUN_DIR [RUN_DIR ...]            # one JSON line per run
    python3 tools/descriptive_counts.py report --campaign STAGES_DIR --aa AB00_RUNS_DIR [--out report.md] [--json report.json]
"""
from __future__ import annotations

import ast
import glob
import gzip
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional

COUNTERS = ("kills_total", "items_total", "secrets", "deaths", "exits")
LINE = re.compile(r"doom stream (\d+): (\{.*\})\s*$")
STAMP = re.compile(r"^(\d\d):(\d\d):(\d\d) ")


def _open(path: str):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")


def log_files(results_dir: str) -> List[str]:
    """The run logs of one phase, oldest first: minecraft_skybot_run.log.N ... .log.1, then .log (each optionally .gz)."""
    fs = glob.glob(os.path.join(results_dir, "minecraft_skybot_run.log*"))

    def key(p):
        m = re.search(r"\.log\.(\d+)(?:\.gz)?$", p)
        return (0, -int(m.group(1))) if m else (1, 0)
    return sorted(fs, key=key)


def _hms(h: str) -> int:
    a, b, c = (int(x) for x in h.split(":"))
    return a * 3600 + b * 60 + c


def status_lines(files: List[str], start_s: Optional[int] = None, window_s: Optional[float] = None):
    """Yield (stream, status dict) for every `doom stream N: {...}` line. With `start_s` (the phase's start as seconds of the day, the same convention as the
    scorer's `_hms_to_s`) only lines from the phase window are kept: a rotated log can hold the PREVIOUS phase's lines too (AB-00's target logs do), and
    counting those was the first draft's error. The comparison is modulo one day, so a phase that crosses midnight works."""
    for p in files:
        with _open(p) as fh:
            for ln in fh:
                m = LINE.search(ln)
                if not m:
                    continue
                if start_s is not None:
                    t = STAMP.match(ln)
                    if not t:
                        continue
                    dt = (int(t.group(1)) * 3600 + int(t.group(2)) * 60 + int(t.group(3)) - start_s) % 86400
                    if window_s is not None and dt > window_s:
                        continue
                try:
                    yield int(m.group(1)), ast.literal_eval(m.group(2))
                except (ValueError, SyntaxError):
                    continue


def count_stream_increments(lines) -> Dict[str, float]:
    """Sum, over streams, of the positive increments of each counter; a decrease is a restart (the new value is the increment). Pure on (stream, dict) pairs."""
    prev: Dict[int, Dict[str, float]] = {}
    tot = {k: 0.0 for k in COUNTERS}
    maps: Dict[int, set] = {}
    n = 0
    for sid, d in lines:
        n += 1
        p = prev.setdefault(sid, {k: 0.0 for k in COUNTERS})
        for k in COUNTERS:
            v = float(d.get(k, 0.0) or 0.0)
            tot[k] += (v - p[k]) if v >= p[k] else v
            p[k] = v
        if d.get("map") is not None:
            maps.setdefault(sid, set()).add(str(d["map"]))
    out = {"kills": tot["kills_total"], "items": tot["items_total"], "secrets": tot["secrets"], "deaths": tot["deaths"],
           "exits": tot["exits"], "status_lines": float(n), "streams_seen": float(len(prev)),
           "maps_seen": float(len(set().union(*maps.values())) if maps else 0)}
    return out


def mechanism(results_dir: str, since_epoch: Optional[float] = None) -> Dict[str, float]:
    """Per-run means of a few learning-telemetry measures over the phase's segments and streams (None-safe). `since_epoch` drops earlier phases' rows: a target file also holds the source
    segments, so without it these columns were whole-run (RES-015 PF-17). Older reports were made without it."""
    p = os.path.join(results_dir, "learning.jsonl.gz")
    if not os.path.exists(p):
        return {}
    ent, still, cells, n = [], [], [], 0
    last_cells = {}
    with gzip.open(p, "rt", errors="replace") as fh:
        for ln in fh:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if since_epoch is not None and float(r.get("wall_time", since_epoch)) < float(since_epoch):
                continue
            n += 1
            for sid, b in (r.get("behaviour") or {}).items():
                if isinstance(b, dict):
                    if b.get("action_entropy_bits") is not None:
                        ent.append(float(b["action_entropy_bits"]))
                    if b.get("still_frac") is not None:
                        still.append(float(b["still_frac"]))
            for sid, e in (r.get("exploration") or {}).items():
                if isinstance(e, dict) and e.get("unique_cells_total") is not None:
                    last_cells[sid] = float(e["unique_cells_total"])
    mean = lambda x: (sum(x) / len(x)) if x else float("nan")
    return {"action_entropy_bits": mean(ent), "still_frac": mean(still),
            "unique_cells_total": float(sum(last_cells.values())) if last_cells else float("nan"), "segments": float(n)}


def run_counts(run_dir: str) -> Optional[Dict]:
    """Counts for the TARGET phase of one run directory (None if the run has no usable target log or crashed)."""
    pt = os.path.join(run_dir, "phase_target.json")
    try:
        phase = json.load(open(pt)) if os.path.exists(pt) else {}
    except ValueError:                       # the phase file of a run that is still going is empty or half-written: not a finished run
        return None
    if os.path.exists(pt) and not phase:
        return None
    res = os.path.join(run_dir, "results", "target")
    files = log_files(res)
    if not files:
        return None
    start_s = _hms(phase["start_hms"]) if phase.get("start_hms") else None
    window_s = (float(phase["minutes"]) * 60.0 + 300.0) if phase.get("minutes") else None      # the phase budget plus a margin for the last status lines
    c = count_stream_increments(status_lines(files, start_s, window_s))
    name = os.path.basename(run_dir.rstrip("/"))
    m = re.match(r"^(?P<arm>.+)_s(?P<seed>\d+)$", name)
    out = {"run": name, "arm": m.group("arm") if m else name, "seed": int(m.group("seed")) if m else phase.get("seed"),
           "crash": int(phase.get("crash", 0) or 0), "minutes": phase.get("minutes")}
    out.update(c)
    out.update(mechanism(res, phase.get("start_epoch")))
    return out


def _runs_of(root: str) -> List[Dict]:
    base = os.path.join(root, "runs") if os.path.isdir(os.path.join(root, "runs")) else root
    out = []
    for d in sorted(glob.glob(os.path.join(base, "*_s[0-9]*"))):
        if os.path.isdir(d):
            r = run_counts(d)
            if r:
                out.append(r)
    return out


MEASURES = ("kills", "items", "deaths", "exits", "secrets", "action_entropy_bits", "still_frac", "unique_cells_total")


def _sd(x):
    if len(x) < 2:
        return float("nan")
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def aa_floor(aa_runs: List[Dict]) -> Dict[str, Dict[str, float]]:
    """Noise of identical arms: for each measure the paired differences (arm b minus arm a, same seed) over the A/A pool."""
    a = {r["seed"]: r for r in aa_runs if r["arm"].endswith("_a") or r["arm"] == "baseline_a"}
    b = {r["seed"]: r for r in aa_runs if r["arm"].endswith("_b") or r["arm"] == "baseline_b"}
    seeds = sorted(set(a) & set(b))
    out = {}
    for k in MEASURES:
        d = [b[s][k] - a[s][k] for s in seeds if not (math.isnan(a[s].get(k, float("nan"))) or math.isnan(b[s].get(k, float("nan"))))]
        mean_level = sum([a[s][k] for s in seeds if not math.isnan(a[s].get(k, float("nan")))] or [float("nan")]) / max(1, len(seeds))
        out[k] = {"pairs": len(d), "sd_paired_diff": _sd(d), "level": mean_level}
    return out


def compare(base_runs: List[Dict], changed_runs: List[Dict], floor: Dict[str, Dict[str, float]]) -> Dict:
    """Paired by seed: changed minus baseline for each measure; the mean difference in units of the A/A paired-difference noise of a 5-seed mean."""
    b = {r["seed"]: r for r in base_runs if not r.get("crash")}
    c = {r["seed"]: r for r in changed_runs if not r.get("crash")}
    seeds = sorted(set(b) & set(c))
    out = {"seeds": seeds, "measures": {}}
    for k in MEASURES:
        d = [c[s][k] - b[s][k] for s in seeds if not (math.isnan(b[s].get(k, float("nan"))) or math.isnan(c[s].get(k, float("nan"))))]
        sd = floor.get(k, {}).get("sd_paired_diff", float("nan"))
        if not d:
            continue
        mean = sum(d) / len(d)
        se = sd / math.sqrt(len(d)) if sd == sd and len(d) else float("nan")
        out["measures"][k] = {"mean_diff": mean, "n": len(d), "z_vs_aa": (mean / se) if se == se and se > 0 else float("nan"),
                              "seeds_above_1sd": sum(1 for v in d if sd == sd and v > sd), "seeds_below_minus_1sd": sum(1 for v in d if sd == sd and v < -sd),
                              "relative": (mean / floor[k]["level"]) if floor.get(k, {}).get("level") not in (None, 0) and floor[k]["level"] == floor[k]["level"] else float("nan")}
    return out


def build_report(campaign_stages: str, aa_runs_dir: str) -> Dict:
    aa = _runs_of(aa_runs_dir)
    floor = aa_floor(aa)
    base = _runs_of(os.path.join(campaign_stages, "ab_baseline")) if os.path.isdir(os.path.join(campaign_stages, "ab_baseline")) else []
    rep = {"aa_pool": {"runs": len(aa), "floor": floor}, "ab_baseline_runs": len(base), "comparisons": {}}
    for st in sorted(os.listdir(campaign_stages)):
        if not (st.startswith("t1_") or st.startswith("t2_")):
            continue
        runs = _runs_of(os.path.join(campaign_stages, st))
        if not runs:
            continue
        arms = sorted({r["arm"] for r in runs})
        if st.startswith("t1_"):
            b = [r for r in runs if r["arm"] == "baseline"] or [dict(r, arm="baseline") for r in base]
            c = [r for r in runs if r["arm"] == "changed"]
            label = "baseline (shared ab_baseline) vs changed" if not [r for r in runs if r["arm"] == "baseline"] else "baseline vs changed"
        else:
            b = [r for r in runs if r["arm"] == "cut"]
            c = [r for r in runs if r["arm"] == "connected"]
            label = "cut vs connected (difference = connected minus cut)"
        if b and c:
            rep["comparisons"][st] = {"label": label, "arms": arms, "runs": len(runs), **compare(b, c, floor)}
    # T1 stages share ONE 5-run baseline run at another time. If that baseline is an unlucky draw, every T1 inherits its offset (ASS-024: action entropy and standing
    # still were >1 SD low in the shared baseline and 11 of 14 T1 comparisons showed the same sign). Two diagnostics: how unlike the pooled T1 runs the baseline is,
    # and each T1 difference with the median T1 difference removed (a robustness view, not a test).
    t1 = {k: v for k, v in rep["comparisons"].items() if k.startswith("t1_")}
    pool = [r for st2 in sorted(os.listdir(campaign_stages)) if st2.startswith("t1_") for r in _runs_of(os.path.join(campaign_stages, st2)) if r["arm"] == "changed"]
    chk, off = {}, {}
    for k in MEASURES:
        pv = [r[k] for r in pool if not math.isnan(r.get(k, float("nan")))]
        bv = [r[k] for r in base if not math.isnan(r.get(k, float("nan")))]
        if len(pv) > 2 and len(bv) > 1 and _sd(pv) == _sd(pv) and _sd(pv) > 0:
            chk[k] = {"baseline_mean": sum(bv) / len(bv), "t1_pool_mean": sum(pv) / len(pv), "t1_pool_sd": _sd(pv),
                      "z_baseline_vs_pool": (sum(bv) / len(bv) - sum(pv) / len(pv)) / (_sd(pv) / math.sqrt(len(bv)))}
        ds = sorted(c["measures"][k]["mean_diff"] for c in t1.values() if k in c["measures"])
        if ds:
            off[k] = ds[len(ds) // 2] if len(ds) % 2 else 0.5 * (ds[len(ds) // 2 - 1] + ds[len(ds) // 2])
    for c in t1.values():
        for k, m in c["measures"].items():
            sd = floor.get(k, {}).get("sd_paired_diff", float("nan"))
            if k in off and sd == sd and sd > 0:
                m["z_adjusted"] = (m["mean_diff"] - off[k]) / (sd / math.sqrt(m["n"]))
    rep["baseline_check"] = chk
    rep["t1_median_offset"] = off
    return rep


def to_markdown(rep: Dict) -> str:
    L = []
    f = rep["aa_pool"]["floor"]
    L.append(f"A/A pool: {rep['aa_pool']['runs']} runs; shared baseline runs: {rep['ab_baseline_runs']}.\n")
    L.append("| measure | level (A/A mean) | A/A SD of a paired difference | relative SD |")
    L.append("|---|---|---|---|")
    for k in MEASURES:
        if k in f:
            lv, sd = f[k]["level"], f[k]["sd_paired_diff"]
            L.append(f"| {k} | {lv:.4g} | {sd:.4g} | {(sd / lv * 100) if lv else float('nan'):.0f} % |")
    L.append("")
    bc = rep.get("baseline_check") or {}
    if bc:
        L.append("\n**The shared T1 baseline against the pooled T1 runs (z of the 5-run baseline mean against the pool; |z| > 2 means the baseline is unlike the runs it is compared with)**\n")
        L.append("| measure | baseline mean | T1 pool mean | z |")
        L.append("|---|---|---|---|")
        for k, v in bc.items():
            L.append(f"| {k} | {v['baseline_mean']:.4g} | {v['t1_pool_mean']:.4g} | {v['z_baseline_vs_pool']:+.1f} |")
    for k in ("kills", "items", "deaths", "exits", "action_entropy_bits", "unique_cells_total"):
        L.append(f"\n**{k}: mean paired difference (changed minus baseline, or connected minus cut), z against the A/A noise of a 5-seed mean, seeds beyond +-1 A/A SD (up / down); T1 rows also with the median T1 difference removed (z adj.)**\n")
        L.append("| comparison | mean diff | relative to level | z | z adj. (T1) | up / down |")
        L.append("|---|---|---|---|---|---|")
        for st, c in rep["comparisons"].items():
            m = c["measures"].get(k)
            if m:
                za = f"{m['z_adjusted']:+.1f}" if "z_adjusted" in m else ""
                L.append(f"| {st} | {m['mean_diff']:+.4g} | {m['relative'] * 100:+.0f} % | {m['z_vs_aa']:+.1f} | {za} | {m['seeds_above_1sd']} / {m['seeds_below_minus_1sd']} |")
    return "\n".join(L)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("dirs", nargs="+")
    p = sub.add_parser("report")
    p.add_argument("--campaign", required=True)
    p.add_argument("--aa", required=True)
    p.add_argument("--out")
    p.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "runs":
        for d in a.dirs:
            print(json.dumps(run_counts(d)))
        return 0
    rep = build_report(a.campaign, a.aa)
    md = to_markdown(rep)
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1, default=str)
    if a.out:
        open(a.out, "w").write(md + "\n")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
