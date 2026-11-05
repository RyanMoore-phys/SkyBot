"""tools/descriptive_counts.py (ASS-024): descriptive outcome counts of finished runs, from the logs the campaign already keeps.

Born 2026-10-30. Every T1 and T2 analysis record came back "no scorable checkpoint, no claim" (ASS-013 section 10) although the runs were intact; this tool
re-scores them from the `doom stream N: {...}` status lines. It was validated against ASS-016's AB-00 and fresh-control figures (284 / 95.5 / 528 and 339 /
94.0 / 527) before being trusted; this suite pins the rules that validation depended on.

Contracts:
    A. COUNTING: per stream the positive increments of each cumulative counter are summed; a DECREASE is a restart (the new value is the increment); streams are
       independent; the totals are the sums over streams.
    B. THE PHASE WINDOW: a rotated log can hold the previous phase's lines (AB-00's target logs do). Only lines inside [start, start + budget + margin] count, modulo
       one day (a phase may cross midnight). FALSIFIER: without the window the previous phase is counted (the first draft's error: 617 kills where ASS-016 has 284).
    C. LOG ORDER AND FORMAT: `.log.N.gz` ... `.log.1.gz` then `.log.gz` are read oldest first; plain and gzip logs both work; lines that are not status lines, or are
       cut off, are ignored.
    D. UNFINISHED AND CRASHED RUNS: an empty or half-written phase file (a run still going) gives None, not a crash; the crash flag is carried so comparisons skip it.
    E. THE COMPARISON: the A/A floor is the SD of paired differences (b minus a, same seed); a comparison pairs by seed, reports the mean difference, z against the noise
       of a 5-seed mean, and the seeds beyond +-1 A/A SD; a crashed run is left out of the pairing.
    F. THE CAMPAIGN: the two report stages exist, wait for the snapshot (the final one for the last T2 analysis), gate nothing and are required by nothing; the
       analysis flags a record with no scored seed as EMPTY in the log and in CAMPAIGN_STATUS.md.

Run: PYTHONPATH=. python tests/campaign/_descriptive_counts_smoke.py
"""
import gzip
import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import descriptive_counts as D   # noqa: E402

NAME = "descriptive-counts"
N = [0]


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def st(sid, k=0, i=0, d=0, e=0, m="MAP01"):
    return (sid, {"map": m, "kills_total": float(k), "items_total": float(i), "secrets": 0.0, "deaths": d, "exits": e})


def line(hms, sid, k=0, i=0, d=0, e=0):
    return (f"{hms} INFO developmental_ai.environments.vizdoom_env: doom stream {sid}: {{'map': 'MAP01', 'kills_total': {float(k)}, 'items_total': {float(i)}, "
            f"'kills': 0.0, 'items': 0.0, 'secrets': 0.0, 'health': 100.0, 'armor': 0.0, 'deaths': {d}, 'exits': {e}, 'rewinds': 0, 'tic': 5}}\n")


def write_log(path, lines):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt") as f:
        f.writelines(lines)


def make_run(root, name, lines_by_file, start="12:00:00", minutes=20, crash=0, phase_text=None):
    rd = os.path.join(root, name)
    os.makedirs(os.path.join(rd, "results", "target"))
    json.dump({"phase": "target", "seed": int(name.rsplit("_s", 1)[1]), "minutes": minutes, "start_hms": start, "crash": crash},
              open(os.path.join(rd, "phase_target.json"), "w"))
    if phase_text is not None:
        open(os.path.join(rd, "phase_target.json"), "w").write(phase_text)
    for fn, ls in lines_by_file.items():
        write_log(os.path.join(rd, "results", "target", fn), ls)
    return rd


def main():
    # ---- A. counting
    got = D.count_stream_increments([st(0, 1, 2, 0), st(1, 3, 0, 1), st(0, 4, 2, 0), st(0, 4, 5, 2), st(1, 3, 1, 1)])
    check(got["kills"] == 4 + 3 and got["items"] == 5 + 1 and got["deaths"] == 2 + 1, "A. increments are summed per stream and over streams: %r" % {k: got[k] for k in ("kills", "items", "deaths")})
    rs = D.count_stream_increments([st(0, 5, 5, 3), st(0, 7, 6, 3), st(0, 1, 0, 0), st(0, 2, 1, 1)])      # the stream's counters restart at the third line
    check(rs["kills"] == 7 + 2 and rs["items"] == 6 + 1 and rs["deaths"] == 3 + 1, "A. a decrease is a restart: the new value is the increment (kills 7 + 2): %r" % {k: rs[k] for k in ("kills", "items", "deaths")})
    check(got["streams_seen"] == 2 and got["status_lines"] == 5, "A. streams and lines are counted")

    # ---- B. the phase window, with a falsifier
    with tempfile.TemporaryDirectory() as t:
        prev_phase = [line("11:30:00", 0, 100, 50, 9), line("11:50:00", 0, 120, 60, 10)]        # the source phase's lines in the same log
        this_phase = [line("12:00:30", 0, 2, 1, 0), line("12:10:00", 0, 5, 3, 1), line("12:19:30", 0, 9, 4, 1)]
        rd = make_run(t, "baseline_s1", {"minecraft_skybot_run.log.gz": prev_phase + this_phase})
        r = D.run_counts(rd)
        check(r["kills"] == 9 and r["items"] == 4 and r["deaths"] == 1, "B. only the target phase counts: kills %s items %s deaths %s (not the 120 / 60 / 10 of the previous phase)" % (r["kills"], r["items"], r["deaths"]))
        unfiltered = D.count_stream_increments(D.status_lines(D.log_files(os.path.join(rd, "results", "target"))))
        check(unfiltered["kills"] == 129 and unfiltered["kills"] != r["kills"], "B. falsifier: without the window the previous phase is counted (kills %s)" % unfiltered["kills"])
        late = [line("12:40:00", 0, 500, 500, 50)]                                                   # after budget + margin
        rd2 = make_run(t, "baseline_s2", {"minecraft_skybot_run.log.gz": this_phase + late})
        check(D.run_counts(rd2)["kills"] == 9, "B. a line after the phase budget and margin is not counted")
        rd3 = make_run(t, "baseline_s3", {"minecraft_skybot_run.log.gz": [line("23:55:00", 0, 3, 0, 0), line("00:05:00", 0, 8, 2, 1), line("23:20:00", 0, 99, 99, 9)]},
                       start="23:50:00")
        r3 = D.run_counts(rd3)
        check(r3["kills"] == 8 and r3["items"] == 2, "B. a phase that crosses midnight works and the earlier evening's line is excluded (kills %s)" % r3["kills"])

        # ---- C. order and format
        rd4 = make_run(t, "baseline_s4", {"minecraft_skybot_run.log.2.gz": [line("12:00:10", 0, 1, 0, 0)],
                                          "minecraft_skybot_run.log.1.gz": [line("12:05:00", 0, 4, 0, 0)],
                                          "minecraft_skybot_run.log.gz": [line("12:12:00", 0, 6, 0, 0), "garbage line\n", "12:13:00 INFO doom stream 0: {'map': 'MAP01', 'kills_to\n"]})
        names = [os.path.basename(p) for p in D.log_files(os.path.join(rd4, "results", "target"))]
        check(names == ["minecraft_skybot_run.log.2.gz", "minecraft_skybot_run.log.1.gz", "minecraft_skybot_run.log.gz"], "C. rotated logs are read oldest first: %s" % names)
        check(D.run_counts(rd4)["kills"] == 6, "C. counts across rotated files; garbage and cut-off lines are ignored (kills 6)")
        rd5 = make_run(t, "baseline_s5", {"minecraft_skybot_run.log": [line("12:01:00", 0, 2, 0, 0), line("12:02:00", 0, 3, 0, 0)]})
        check(D.run_counts(rd5)["kills"] == 3, "C. a plain (not gzip) log works")

        # ---- D. unfinished and crashed
        rd6 = make_run(t, "baseline_s6", {}, phase_text="")
        check(D.run_counts(rd6) is None, "D. an empty phase file (a run still going) gives None")
        rd7 = make_run(t, "baseline_s7", {}, phase_text='{"phase": "target", "seed"')
        check(D.run_counts(rd7) is None, "D. a half-written phase file gives None")
        rd8 = make_run(t, "baseline_s8", {"minecraft_skybot_run.log.gz": this_phase}, crash=1)
        check(D.run_counts(rd8)["crash"] == 1, "D. the crash flag is carried")

    # ---- E. the comparison
    def run(arm, seed, **kw):
        base = {"arm": arm, "seed": seed, "crash": 0}
        for k in D.MEASURES:
            base[k] = float("nan")
        base.update(kw)
        return base

    aa = []
    for s, (a, b) in enumerate([(100, 110), (100, 90), (100, 100), (100, 120), (100, 80)], start=11):
        aa += [run("baseline_a", s, kills=a, items=10), run("baseline_b", s, kills=b, items=10)]
    fl = D.aa_floor(aa)
    diffs = [10, -10, 0, 20, -20]
    mu = sum(diffs) / 5
    sd = math.sqrt(sum((v - mu) ** 2 for v in diffs) / 4)
    check(abs(fl["kills"]["sd_paired_diff"] - sd) < 1e-9 and fl["items"]["sd_paired_diff"] == 0.0, "E. the A/A floor is the SD of the paired differences (%.3f)" % sd)
    base = [run("baseline", s, kills=100) for s in range(1, 6)]
    changed = [run("changed", s, kills=100 + 3 * sd) for s in range(1, 6)]
    cmp_ = D.compare(base, changed, fl)
    z = cmp_["measures"]["kills"]["z_vs_aa"]
    check(abs(z - 3 * math.sqrt(5)) < 1e-6 and cmp_["measures"]["kills"]["seeds_above_1sd"] == 5, "E. a +3 SD shift in every seed is z = 3 sqrt(5) against a 5-seed mean and 5 seeds above 1 SD (z %.2f)" % z)
    changed2 = [run("changed", s, kills=100 + (0.1 * sd if s % 2 else -0.1 * sd)) for s in range(1, 6)]
    z2 = D.compare(base, changed2, fl)["measures"]["kills"]
    check(abs(z2["z_vs_aa"]) < 1.0 and z2["seeds_above_1sd"] == 0 and z2["seeds_below_minus_1sd"] == 0, "E. falsifier: a small mixed-sign difference is within the noise (z %.2f)" % z2["z_vs_aa"])
    crashed = [dict(r) for r in changed]
    crashed[0]["crash"] = 1
    check(D.compare(base, crashed, fl)["seeds"] == [2, 3, 4, 5], "E. a crashed run is left out of the pairing")

    # ---- F. the campaign
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import campaign as camp   # noqa: E402
    import argparse
    with tempfile.TemporaryDirectory() as t:
        a = argparse.Namespace(root=t, code=ROOT, venv="", ab00_root=os.path.join(t, "ab00"), poll=1.0, idle=1.0)
        S = {s["id"]: s for s in camp.build_stages(camp.Cfg(a))}
    d1, d2 = S["an_descriptive"], S["an_descriptive_final"]
    check(d1["on_fail"] == "continue" and "pc_snapshot" in d1["requires"] and "descriptive_counts.py" in d1["cmd"][-1]
          and d2["on_fail"] == "continue" and "an_t2_rw7_motivation" in d2["requires"]
          and not any(k in v.get("requires", []) for v in S.values() for k in ("an_descriptive", "an_descriptive_final")),
          "F. the report stages exist, wait for the snapshot (the final one also for the last T2 analysis), gate nothing and are required by nothing")
    src = open(os.path.join(ROOT, "tools", "campaign.py")).read()
    check("EMPTY ANALYSES" in src and "EMPTY: no seed scored" in src and "empty=bool(ok and empty)" in src,
          "F. the analysis flags a record with no scored seed as EMPTY in the log and in CAMPAIGN_STATUS.md")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
