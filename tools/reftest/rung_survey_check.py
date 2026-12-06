#!/usr/bin/env python3
"""The reward-rung survey's reader (ASS-038 section 4.11; owner 2026-12-05: "yes go ahead with both, M-1b first").
Runs come from tools/reftest/rung_survey.sbatch: runs/<prefix>_<arm>_<map>_s<seed>, arm paid|base, seeds 1..3.

    python3 tools/reftest/rung_survey_check.py RUNS_ROOT dry      # 4 dry runs (seed 1, 4 segments): do they RUN
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT survey   # 12 runs: the registered reading per map
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT neutral  # the end field changes nothing (CPU, old vs new tree)
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT floordry # 1 dry floor run (base seed 4, 4 segments)
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT floor    # the A/A floor on defend_the_line (ASS-038 4.12)
    python3 tools/reftest/rung_survey_check.py RUNS_ROOT screen   # paid vs base, 5 seeds, the claim rule (ASS-038 4.13)

A run is complete when its tour passed with the expected order, seed, two streams and budget (segments x 256 decisions,
legs[0].steps = 2 x budget), and its returns.jsonl holds episodes from both streams (survey: at least 20 in all). These
scenarios have no episode timeout, so a long last life may span the budget's end: completeness is read from the tour's
own step count, not from how far the last episode reached (the defend_the_center checker's 95 % rule does not apply).
Per run, first and last tenth of episodes in file order (n = max(1, episodes // 10)) of `return` (the scenario score).
HELD-OUT EPISODES (ASS-013 section 47, found by the results audit of 4.11.2): the harness plays its held-out random
sequences through the same game file before training, so returns.jsonl begins with a few stream-0 episodes that are not
the learner's. Stream 0's episode counter restarts at 1 when training starts; every stream-0 row before that restart is
dropped (`heldout_dropped`). No restart = nothing dropped. Episode ends (`end`: died | exit | life_end) are counted when
the log carries them (ASS-038 4.12, R3 measured).

FLOOR MODE (ASS-038 4.12, registered before its runs): `base` on defend_the_line at seeds 1..5 (prefix rs; 1..3 from the
survey, 4 and 5 new) and the twins at seed + 1000 (prefix rsaa). Instrument check: base 1..3 reproduce the survey's
last-tenth values (BASE_SURVEY, to 0.0005). Per measure (score, length): paired differences twin(s + 1000) - base(s);
their SD is the A/A SD; the floor is power_plan.kofn_verdict's t-adjusted floor (floor_rule "t", df 4, family 10, as
the defend_the_center floor of 4.6). P-AA1: the A/A itself must not claim. The registered reading: the map CAN carry a
reward screen if the score floor is below the survey's mean paid - base gap on score, as this reader computes it from
the survey runs (trained episodes only: +4.46); length is descriptive.

SCREEN MODE (ASS-038 4.13, registered before its runs; owner 2026-12-06: "go ahead with the 5-seed reward screen on
defend_the_line"): `paid` seeds 1..5 (1..3 the survey's, 4 and 5 new on aa_20261206_code) against `base` seeds 1..5, the
twins as in floor mode. Instrument: base 1..3 and paid 1..3 reproduce the survey (BASE_SURVEY, PAID_SURVEY, to 0.0005) and
the recomputed score floor equals the registered 3.292 (to 0.001). New paid runs must end every episode in `died`. The
CLAIM, on last-tenth score: power_plan.kofn_verdict(paid(s) - base(s), A/A SD, alpha 0.05, family 10, floor_rule "t",
df 4) -> at least k of 5 beyond the floor and a positive mean. Length is descriptive under the same rule.

REGISTERED READING (ASS-038 4.11, written before any run), per map, on the last-tenth score:
  passes  = paid above base in 3 of 3 seeds (R1, R5)
            and paid's last tenth above its first tenth in at least 2 of 3 (R1)
            and mean(paid - base) >= 3 pooled within-arm SDs, SD = sqrt((var(paid) + var(base)) / 2) (R4)
  If both pass, the larger gap in SDs goes first (to an A/A floor wave). If neither passes: a designed pixel rung.
SIGNS: `paid_vs_base_better` positive = paid higher. Exit 0 when every run read is complete, 1 otherwise.
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys

MAPS = ("take_cover", "defend_the_line")
ARMS = ("paid", "base")
SEG = 256
MODES = {"dry": ("rsdry", 4, (1,)), "survey": ("rs", 64, (1, 2, 3))}
MIN_EPISODES = {"dry": 2, "survey": 20, "floordry": 2, "floor": 20, "neutral": 0, "screen": 20}
GAP_SD = 3.0
FLOOR_MAP = "defend_the_line"
FLOOR_SEEDS = (1, 2, 3, 4, 5)
# the survey's `base` last tenth on defend_the_line, seeds 1..3 (survey.json, 2026-12-06): the floor reader's instrument check
BASE_SURVEY = {1: (8.875, 147.208), 2: (10.478, 148.739), 3: (10.913, 158.0)}
# the survey's `paid` last tenth (trained episodes; floor.json 2026-12-06) and the registered score floor (ASS-038 4.12.1)
PAID_SURVEY = {1: (15.5, 193.85), 2: (15.25, 189.65), 3: (12.905, 170.857)}
FLOOR_REGISTERED = 3.292


def trained_rows(rows):
    """(rows without the held-out stream-0 episodes logged before training, number dropped). The held-out episodes are
    the LEADING block of stream-0 rows numbered 1..k; the next stream-0 row after that block must restart at episode 1
    (training's stream 1 may log before training's stream 0 does). No restart: nothing is dropped."""
    k = 0
    while k < len(rows) and rows[k]["stream"] == 0 and rows[k]["episode"] == k + 1:
        k += 1
    nxt = next((r for r in rows[k:] if r["stream"] == 0), None)
    if k == 0 or nxt is None or nxt["episode"] != 1:
        return rows, 0
    return rows[k:], k


def read_run(root, prefix, arm, scen, seed, segs, min_episodes):
    """The run's tenths, or raise ValueError naming what is incomplete."""
    d = os.path.join(root, f"{prefix}_{arm}_{scen}_s{seed}")
    with open(os.path.join(d, "tour", "result.json")) as f:
        res = json.load(f)
    budget = segs * SEG
    if not (res.get("pass") and res.get("order") == [f"ref_{scen}"] and res.get("seed") == seed
            and res.get("streams") == 2 and res.get("seg") == SEG and res.get("segs") == segs
            and res["legs"][0]["steps"] == 2 * budget):
        raise ValueError(f"incomplete or mismatched tour: {d}")
    rows, dropped = trained_rows([json.loads(l) for l in open(os.path.join(d, "returns.jsonl")) if l.strip()])
    if {r["stream"] for r in rows} != {0, 1} or len(rows) < min_episodes:
        raise ValueError(f"returns incomplete in {d}: {len(rows)} episodes, streams {sorted({r['stream'] for r in rows})}")
    n = max(1, len(rows) // 10)
    sc = [float(r["return"]) for r in rows]
    ln = [float(r["len"]) for r in rows]
    ends = {}
    for r in rows:
        if "end" in r:
            ends[r["end"]] = ends.get(r["end"], 0) + 1
    return {"episodes": len(rows), "heldout_dropped": dropped, "score_first": st.mean(sc[:n]), "score_last": st.mean(sc[-n:]),
            "len_first": st.mean(ln[:n]), "len_last": st.mean(ln[-n:]), "ends": ends}


def peak_mb(root, prefix, arm, scen, seed):
    try:
        line = open(os.path.join(root, f"{prefix}_{arm}_{scen}_s{seed}", "peak_rss.txt")).read()
        return round(int(line.split(":")[1]) / 1024)
    except (OSError, IndexError, ValueError):
        return None


def read_map(runs):
    """The registered reading for one map from {arm: [tenths per seed 1..3]}."""
    paid = [r["score_last"] for r in runs["paid"]]
    base = [r["score_last"] for r in runs["base"]]
    gaps = [p - b for p, b in zip(paid, base)]
    sd = ((st.variance(paid) + st.variance(base)) / 2) ** 0.5
    if sd > 0:
        gap_sd = st.mean(gaps) / sd
    else:                       # no spread at all: any positive gap is beyond 3 SDs, none is not
        gap_sd = float("inf") if st.mean(gaps) > 0 else None
    paid_above = sum(g > 0 for g in gaps)
    paid_rises = sum(r["score_last"] > r["score_first"] for r in runs["paid"])
    passes = paid_above == 3 and paid_rises >= 2 and gap_sd is not None and gap_sd >= GAP_SD
    return {"paid": paid, "base": base, "paid_vs_base_better": gaps, "mean_gap": st.mean(gaps),
            "pooled_within_arm_sd": sd, "gap_in_sd": gap_sd, "paid_above_base": paid_above,
            "paid_last_above_first": paid_rises, "passes": passes}


def floor_main(root, mode, kofn):
    """The A/A floor on defend_the_line (ASS-038 4.12)."""
    out, bad = {"mode": mode, "runs": {}}, []
    want = ([("rsaadry", "base", 4)] if mode == "floordry" else
            [("rs", "base", s) for s in FLOOR_SEEDS] + [("rsaa", "base", s + 1000) for s in FLOOR_SEEDS]
            + [("rs", "paid", s) for s in (1, 2, 3)])
    segs = 4 if mode == "floordry" else 64
    got = {}
    for prefix, arm, seed in want:
        key = f"{prefix}_{arm}_s{seed}"
        try:
            r = read_run(root, prefix, arm, FLOOR_MAP, seed, segs, MIN_EPISODES[mode])
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            bad.append(key)
            out["runs"][key] = {"error": str(e)}
            continue
        r["peak_mb"] = peak_mb(root, prefix, arm, FLOOR_MAP, seed)
        out["runs"][key] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        got[key] = r
    # R3 measured: every new run (the ones whose log carries `end`) must hand the loop deaths, and only deaths here
    new = [k for k in got if not (k.startswith("rs_") and k.endswith(("_s1", "_s2", "_s3")))]
    no_end = [k for k in new if not got[k]["ends"]]
    out["death_counter"] = {k: got[k]["ends"] for k in new}
    out["death_counter_missing"] = no_end
    out["death_counter_ok"] = bool(new) and not no_end and all(   # lint: key-ok (this check's own keys)
        got[k]["ends"].get("died", 0) == sum(got[k]["ends"].values()) for k in new)
    out["incomplete"] = bad
    if mode == "floordry" or bad:
        print(json.dumps(out, indent=1))
        return 1 if (bad or not out["death_counter_ok"]) else 0
    inst = [s for s in (1, 2, 3)
            if abs(got[f"rs_base_s{s}"]["score_last"] - BASE_SURVEY[s][0]) > 0.0005 + 1e-9
            or abs(got[f"rs_base_s{s}"]["len_last"] - BASE_SURVEY[s][1]) > 0.0005 + 1e-9]
    out["instrument_ok"] = not inst      # lint: key-ok (this check's own keys)
    out["instrument_mismatch"] = inst
    for meas, key in (("score", "score_last"), ("length", "len_last")):
        aa = [got[f"rsaa_base_s{s + 1000}"][key] - got[f"rs_base_s{s}"][key] for s in FLOOR_SEEDS]
        sd = st.stdev(aa)
        v = kofn(aa, sd, alpha=0.05, family=10, floor_rule="t", aa_df=len(aa) - 1)
        gaps = [got[f"rs_paid_s{s}"][key] - got[f"rs_base_s{s}"][key] for s in (1, 2, 3)]
        out[meas] = {"twin_vs_base_better": [round(x, 3) for x in aa], "aa_sd": round(sd, 3),
                     "floor": round(v.get("floor", 0.0), 3), "floor_sd": round(v.get("floor_sd", 0.0), 3),
                     "aa_claims": bool(v["claim"]), "aa_beyond": v.get("beyond"), "k": v.get("k"),
                     "survey_paid_vs_base_better": [round(x, 3) for x in gaps],
                     "survey_mean_gap": round(st.mean(gaps), 3),
                     "survey_gaps_beyond_floor": sum(g > v.get("floor", 0.0) for g in gaps)}
    sc = out["score"]
    out["p_aa1_no_claim"] = not sc["aa_claims"] and not out["length"]["aa_claims"]
    out["can_carry_screen"] = bool(sc["floor"] < sc["survey_mean_gap"])
    out["next"] = ("defend_the_line can carry a reward screen (owner's call)" if out["can_carry_screen"]
                   else "the score floor is not below the survey gap: defend_the_line cannot carry a reward screen")
    print(json.dumps(out, indent=1))
    return 0 if (out["instrument_ok"] and out["death_counter_ok"] and out["p_aa1_no_claim"]) else 1


def screen_main(root, kofn):
    """paid vs base on defend_the_line at 5 seeds under the claim rule (ASS-038 4.13)."""
    out, bad, got = {"mode": "screen", "runs": {}}, [], {}
    want = ([("rs", a, s) for a in ("paid", "base") for s in FLOOR_SEEDS]
            + [("rsaa", "base", s + 1000) for s in FLOOR_SEEDS])
    for prefix, arm, seed in want:
        key = f"{prefix}_{arm}_s{seed}"
        try:
            r = read_run(root, prefix, arm, FLOOR_MAP, seed, 64, MIN_EPISODES["screen"])
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            bad.append(key)
            out["runs"][key] = {"error": str(e)}
            continue
        r["peak_mb"] = peak_mb(root, prefix, arm, FLOOR_MAP, seed)
        out["runs"][key] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        got[key] = r
    out["incomplete"] = bad
    if bad:
        print(json.dumps(out, indent=1))
        return 1
    new = [f"rs_paid_s{s}" for s in (4, 5)]
    out["death_counter"] = {k: got[k]["ends"] for k in new}
    out["death_counter_ok"] = all(got[k]["ends"] and got[k]["ends"].get("died", 0) == sum(got[k]["ends"].values())
                                  for k in new)   # lint: key-ok (this check's own keys)
    inst = [f"{arm}_s{s}" for arm, ref in (("base", BASE_SURVEY), ("paid", PAID_SURVEY)) for s in (1, 2, 3)
            if abs(got[f"rs_{arm}_s{s}"]["score_last"] - ref[s][0]) > 0.0005 + 1e-9
            or abs(got[f"rs_{arm}_s{s}"]["len_last"] - ref[s][1]) > 0.0005 + 1e-9]
    for meas, key in (("score", "score_last"), ("length", "len_last")):
        aa = [got[f"rsaa_base_s{s + 1000}"][key] - got[f"rs_base_s{s}"][key] for s in FLOOR_SEEDS]
        sd = st.stdev(aa)
        d = [got[f"rs_paid_s{s}"][key] - got[f"rs_base_s{s}"][key] for s in FLOOR_SEEDS]
        v = kofn(d, sd, alpha=0.05, family=10, floor_rule="t", aa_df=len(aa) - 1)
        out[meas] = {"paid_vs_base_better": [round(x, 3) for x in d], "mean": round(st.mean(d), 3),
                     "aa_sd": round(sd, 3), "floor": round(v["floor"], 3), "k": v["k"], "beyond": v["beyond"],
                     "claim": bool(v["claim"])}
    if abs(out["score"]["floor"] - FLOOR_REGISTERED) > 0.001 + 1e-9:
        inst.append("floor")
    out["instrument_ok"] = not inst      # lint: key-ok (this check's own keys)
    out["instrument_mismatch"] = inst
    ok = out["instrument_ok"] and out["death_counter_ok"]
    out["claim"] = bool(ok and out["score"]["claim"])
    out["next"] = ("defend_the_line separates paid from base under the claim rule: reward terms can be screened on it "
                   "(owner's call)" if out["claim"] else
                   "no claim: paid does not separate from base beyond the A/A floor at 5 seeds" if ok
                   else "reading invalid: instrument or death counter failed")
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


TIMING_KEYS = ("train_s", "t")       # wall-clock fields the producers write (ladder/probe.py: train_s; returns: t)


def _same(a, b):
    """Equality with NaN equal to NaN, through lists and dicts."""
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def devices(run_dir):
    """Every `Using device:` value in the run's log (run.log.gz or run.log); the tour's own `device` field is not
    trusted (historical trees report cpu while on CUDA, CLAUDE.md section 1)."""
    import gzip
    for name, op in (("run.log.gz", gzip.open), ("run.log", open)):
        f = os.path.join(run_dir, "tour", name)
        if os.path.exists(f):
            with op(f, "rt") as h:
                return [l.rsplit("Using device:", 1)[1].strip() for l in h if "Using device:" in l]
    return []


def neutral_main(root):
    """The telemetry change is behaviour-neutral: the same seed on the CPU backend gives the same episodes and the same
    PPO updates on the old tree (rsnc0) and the new (rsnc1); only the new log carries `end`. Both runs must have used
    the CPU and finished trained episodes on both streams (the held-out episodes alone would match whatever the learner did)."""
    out = {"mode": "neutral"}
    try:
        dirs = [os.path.join(root, f"rsnc{i}_base_{FLOOR_MAP}_s1") for i in (0, 1)]
        load = lambda d, n: [json.loads(l) for l in open(os.path.join(d, n)) if l.strip()]
        r0, r1 = load(dirs[0], "returns.jsonl"), load(dirs[1], "returns.jsonl")
        p0, p1 = load(dirs[0], "probe.jsonl"), load(dirs[1], "probe.jsonl")
        strip = lambda rows, extra=(): [{k: v for k, v in r.items() if k not in TIMING_KEYS + extra} for r in rows]
        ep0, ep1 = strip(r0), strip(r1, ("end",))
        diff_ep = [i for i, (a, b) in enumerate(zip(ep0, ep1)) if not _same(a, b)]
        up0, up1 = strip(p0), strip(p1)
        diff_up = sorted({k for a, b in zip(up0, up1) for k in set(a) | set(b) if not _same(a.get(k), b.get(k))})
        t0, _ = trained_rows(r0)
        dev = [devices(d) for d in dirs]
    except (OSError, ValueError, KeyError, TypeError) as e:
        out["error"] = repr(e)
        print(json.dumps(out, indent=1))
        return 1
    out.update(episodes=[len(r0), len(r1)], updates=[len(p0), len(p1)],
               episodes_equal=len(ep0) == len(ep1) and not diff_ep, episodes_differing=diff_ep[:10],
               updates_equal=len(up0) == len(up1) and not diff_up, update_keys_differing=diff_up,
               trained_streams=sorted({r["stream"] for r in t0}), devices=dev,
               old_has_end=any("end" in r for r in r0), new_all_end=bool(r1) and all("end" in r for r in r1),
               new_ends=sorted({str(r.get("end")) for r in r1}))
    ok = (out["episodes_equal"] and out["updates_equal"] and len(p0) >= 1 and out["trained_streams"] == [0, 1]
          and all(d and set(d) == {"cpu"} for d in dev) and not out["old_has_end"] and out["new_all_end"])
    out["neutral"] = ok
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def load_kofn():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.path.dirname(here), here):
        if os.path.exists(os.path.join(d, "power_plan.py")):
            sys.path.insert(0, d)
            from power_plan import kofn_verdict
            return kofn_verdict
    raise RuntimeError("tools/power_plan.py not found")


def main(root, mode):
    if mode == "neutral":
        return neutral_main(root)
    if mode in ("floordry", "floor"):
        return floor_main(root, mode, load_kofn())
    if mode == "screen":
        return screen_main(root, load_kofn())
    prefix, segs, seeds = MODES[mode]
    out, bad = {"mode": mode, "runs": {}}, []
    readings = {m: {a: [] for a in ARMS} for m in MAPS}
    for scen in MAPS:
        for arm in ARMS:
            for seed in seeds:
                key = f"{arm}_{scen}_s{seed}"
                try:
                    r = read_run(root, prefix, arm, scen, seed, segs, MIN_EPISODES[mode])
                except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                    bad.append(key)
                    out["runs"][key] = {"error": str(e)}
                    continue
                r["peak_mb"] = peak_mb(root, prefix, arm, scen, seed)
                out["runs"][key] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
                readings[scen][arm].append(r)
    out["incomplete"] = bad
    if mode == "survey" and not bad:
        out["maps"] = {m: read_map(readings[m]) for m in MAPS}
        passing = sorted((m for m in MAPS if out["maps"][m]["passes"]), key=lambda m: -out["maps"][m]["gap_in_sd"])
        out["passing_maps"] = passing
        out["next"] = (f"A/A floor wave on {passing[0]}" if passing
                       else "neither map passes: propose a designed pixel rung")
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in MIN_EPISODES:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
