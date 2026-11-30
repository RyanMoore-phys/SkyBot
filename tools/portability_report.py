"""Reads the portability waves (tools/portability_wave.py) into one report (ASS-029 Result 4, ASS-030 Results).
Reads result.json files only; writes OUT.json and OUT.md.

ROBUST MEASURES (2026-11-05, ASS-029 Result 4, ASS-030 Result 1). The first report on `main` printed the harness's own
`mean_retention`, (start - end) / (start - learned) averaged over games. It is kept as computed, but it is not read:
  - it explodes when a game barely improved (dynamics retention 5.88 on a gain of 0.21; -83.9 on a gain of 0.30), and
    one such game sets a seed's mean;
  - `retention_by_game` included the LAST game of each tour, whose end IS its learned value, so it read exactly 1.0.
Added beside it, from the same per-game start / learned / end numbers:
  - retention only where the game's own leg improved it by at least MIN_GAIN of its start, never the last game;
    the median over games and seeds, and how many games qualified;
  - end / learned per game (how many times worse the game is at the end than right after its own leg; 1 = kept),
    the median over seeds, never the last game;
  - the TRAINING BUDGET per game: world-model frames trained per leg, and their spread across games. The v1 waves ran
    the episodic body (one world-model block per EPISODE), so short-episode games got 12 to 32 x the training of the
    others; any comparison across games has to be read against this table.
UNTRAINED LEGS (2026-11-05, ASS-029 Result 5): the `_v2` waves' legs left the held-out error EXACTLY unchanged (no block
reached the measured model). A leg whose error did not move at all is counted as untrained, apart from "not learning", and
an arm with any untrained leg is marked INVALID for P4, forgetting and transfer: those numbers then compare a model with
itself.

    python tools/portability_report.py --replicate DIR --forget DIR --out PATH_WITHOUT_EXTENSION
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import statistics


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        return {"error": f"unreadable: {e}"}


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return round(statistics.median(xs), 4) if xs else None


MIN_GAIN = 0.10          # a game's own leg must lower its error by >= 10 % of its start before its retention is scored


def robust_forgetting(ts, key="forgetting"):
    """From each tour's per-game start / learned / end (brain_portability.forgetting_summary): retention only for games
    that improved by MIN_GAIN, never the last game; end / learned per game. Medians over seeds; counts of what qualified."""
    ret, eol, n_games, n_ok = collections.defaultdict(list), collections.defaultdict(list), 0, 0
    for t in ts:
        legs = [l for l in t.get("legs", []) if "game" in l]
        last = legs[-1]["game"] if legs else None
        for g, v in ((t.get(key) or {}).get("per_game") or {}).items():
            if g == last:
                continue
            st, le, en = v.get("start"), v.get("learned"), v.get("end")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (st, le, en)) or st <= 0 or le <= 0:
                continue
            n_games += 1
            eol[g].append(en / le)
            if st - le >= MIN_GAIN * st:
                n_ok += 1
                ret[g].append((st - en) / (st - le))
    all_ret = [x for v in ret.values() for x in v]
    return {"retention_median": med(all_ret), "retention_by_game": {g: med(v) for g, v in sorted(ret.items())},
            "scored": f"{n_ok}/{n_games}", "end_over_learned_by_game": {g: med(v) for g, v in sorted(eol.items())},
            "end_over_learned_median": med([x for v in eol.values() for x in v])}


def budget(ts):
    """World-model frames trained and seconds per leg, by game (medians), and the spread of frames across games."""
    fr, sec = collections.defaultdict(list), collections.defaultdict(list)
    for t in ts:
        for l in t.get("legs", []):
            if "game" in l:
                fr[l["game"]].append(l.get("wm_frames_trained"))
                sec[l["game"]].append(l.get("seconds"))
    frames = {g: med(v) for g, v in sorted(fr.items())}
    vals = [v for v in frames.values() if v]
    return {"wm_frames_per_leg": frames, "seconds_per_leg": {g: med(v) for g, v in sorted(sec.items())},
            "frames_max_over_min": round(max(vals) / min(vals), 2) if vals else None}


def untrained(ts):
    """Legs whose held-out error before and after are exactly equal (or flagged `trained: false` by the harness)."""
    n = tot = 0
    for t in ts:
        for l in t.get("legs", []):
            cv = l.get("curve") or []
            if "game" in l and len(cv) >= 2:
                tot += 1
                if l.get("trained") is False or cv[0] == cv[-1]:
                    n += 1
    return {"untrained_legs": f"{n}/{tot}", "valid": n == 0}


def plasticity(ts):
    """GOV-024 item 5: plasticity by position in the tour (medians over seeds): after each leg, the world model's dormant
    share, effective rank of its embeddings, weight RMS and how far the leg moved its weights; and the leg's own gain
    (error after / before on its own game). Loss of plasticity reads as later positions gaining less while dormancy rises
    or rank falls. Legs recorded before the readings existed are skipped; an arm without any gives {}."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for t in ts:
        pos = 0
        for l in t.get("legs", []):
            if "game" not in l:
                continue
            after = ((l.get("plasticity") or {}).get("after") or {})
            cv = l.get("curve") or []
            if after and "error" not in after:
                for k in ("dormant_frac", "srank", "weight_rms", "rel_dist_from_anchor"):
                    if after.get(k) is not None:
                        by[pos][k].append(after[k])
            if len(cv) >= 2 and cv[0] and l.get("trained") is not False and cv[0] != cv[-1]:
                by[pos]["own_gain_ratio"].append(cv[-1] / cv[0])      # untrained legs would read as "no gain" (review, 2026-11-06)
            pos += 1
    out = {}
    for pos in sorted(by):
        row = {k: (round(med(v), 4) if v else None) for k, v in by[pos].items()}
        if len(row) > 1:
            out[pos] = row
    return out


def end_error_by_position(ts):
    """Each position's game and the median over seeds of its own held-out error at the end of its leg (P-PK-2 reads FrozenLake
    in fourth position). Positions whose game differs between seeds are not merged: {} then."""
    by = collections.defaultdict(list)
    games = {}
    for t in ts:
        pos = 0
        for l in t.get("legs", []):
            if "game" not in l:
                continue
            cv = l.get("curve") or []
            if games.setdefault(pos, l["game"]) != l["game"]:
                return {}
            if cv and l.get("trained") is not False:
                by[pos].append(cv[-1])
            pos += 1
    return {p: (games[p], round(med(v), 5)) for p, v in sorted(by.items()) if v}


def remedy_fired(ts):
    """GOV-024: a shrink_perturb arm whose remedy never fired in any leg measured nothing (review, 2026-11-06). None when no
    leg ran a cadence remedy."""
    legs = [l for t in ts for l in t.get("legs", []) if "game" in l and (l.get("pk") or {}).get("mode") == "shrink_perturb"]
    if not legs:
        return None
    ev = [l.get("pk_events") or 0 for l in legs]
    return {"legs": len(legs), "events_per_leg": ev, "fired": sum(ev) > 0}


def replicate(d):
    out = {}
    s = load(os.path.join(d, "shapes", "result.json"))
    if "P1" in s:
        out["P1"] = {k: s["P1"].get(k) for k in ("pass", "keys_compared", "n_differing")}
        out["P2"] = {z: {"pass": v.get("pass"), "entries": v.get("entries"), "files": len(v.get("files", []))} for z, v in s["P2"].items()}
    for arm in ("portable", "default"):
        rows = [load(p) for p in sorted(glob.glob(os.path.join(d, arm, "shift_*", "result.json")))]
        cross = [r for r in rows if r.get("a") != r.get("b")]
        same = [r for r in rows if r.get("a") == r.get("b")]
        bx = lambda r: (r.get("P3_bit_exact") or {})  # noqa: E731
        out[f"P3_{arm}"] = {"jobs": len(rows), "errors": [r.get("error") for r in rows if r.get("error")],
                            "cross_lossless": f"{sum(1 for r in cross if bx(r).get('n_differing') == 0)}/{len(cross)}",
                            "same_lossless": f"{sum(1 for r in same if bx(r).get('n_differing') == 0)}/{len(same)}",
                            "falsifier": f"{sum(1 for r in rows if (r.get('P3_falsifier') or {}).get('pass'))}/{len(rows)}",
                            "files_that_differ": dict(collections.Counter("|".join(sorted(bx(r).get("by_file_all") or {})) or "none" for r in rows))}
        for kind in ("tour", "tourgrow"):
            ts = [load(p) for p in sorted(glob.glob(os.path.join(d, arm, f"{kind}_s*", "result.json")))]
            o = {"seeds": len(ts), "errors": [t.get("error") for t in ts if t.get("error")],
                 "P4_pass": f"{sum(1 for t in ts if (t.get('P4') or {}).get('pass'))}/{len(ts)}",
                 "legs_not_learning": dict(collections.Counter(l["game"] for t in ts for l in t.get("legs", []) if "game" in l and not l.get("learning"))),
                 "mean_retention_recon": [round((t.get("forgetting") or {}).get("mean_retention") or float("nan"), 3) for t in ts],
                 "mean_retention_dyn": [round((t.get("forgetting_dyn") or {}).get("mean_retention") or float("nan"), 3) for t in ts],
                 "wm_frames_by_game": {g: med([l.get("wm_frames_trained") for t in ts for l in t.get("legs", []) if l.get("game") == g])
                                       for g in ("cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi")},
                 "robust_recon": robust_forgetting(ts), "robust_dyn": robust_forgetting(ts, "forgetting_dyn"), "budget": budget(ts),
                 "plasticity": plasticity(ts), **untrained(ts)}
            if kind == "tourgrow":
                p5 = [t.get("P5") or {} for t in ts]
                o["P5_pass"] = f"{sum(1 for x in p5 if x.get('pass'))}/{len(p5)}"
                o["P5_max_abs"] = [x.get("max_abs") for x in p5]
                o["widened_by_design"] = [len(((l.get("grow") or {}).get("resume_in_next_game") or {}).get("widened_by_design") or [])
                                          for t in ts for l in t.get("legs", []) if "grow" in l]
                o["unexpected_after_growth"] = [((l.get("grow") or {}).get("resume_in_next_game") or {}).get("by_file_all")
                                                for t in ts for l in t.get("legs", []) if "grow" in l]
            out[f"{kind}_{arm}"] = o
    tr = [load(p) for p in sorted(glob.glob(os.path.join(d, "portable", "transfer_*", "result.json")))]
    by = collections.defaultdict(list)
    for t in tr:
        if "P6" in t:
            by[t["held"]].append(t)
    legs6 = [{"legs": [dict(t[arm], game=t["held"]) for arm in ("toured", "fresh") if arm in t]} for v in by.values() for t in v]
    out["P6_untrained"] = untrained(legs6)
    out["P6"] = {h: {"seeds": len(v), "toured_better_auc": sum(1 for t in v if t["P6"]["toured_better"]),
                     "toured_better_at_end": sum(1 for t in v if t["toured"]["curve"][-1] < t["fresh"]["curve"][-1]),
                     "auc_ratio": med([t["P6"]["auc_toured"] / t["P6"]["auc_fresh"] for t in v]),
                     "end_ratio": med([t["toured"]["curve"][-1] / t["fresh"]["curve"][-1] for t in v]),
                     "frames_toured_fresh": [(t["toured"].get("wm_frames_trained"), t["fresh"].get("wm_frames_trained")) for t in v]}
                 for h, v in sorted(by.items())}
    return out


def forget(d):
    out = {}
    for arm_dir in sorted(glob.glob(os.path.join(d, "*"))):
        if not os.path.isdir(arm_dir):
            continue
        arm = os.path.basename(arm_dir)
        ts = [load(p) for p in sorted(glob.glob(os.path.join(arm_dir, "tour_s*", "result.json")))]
        legs = [l for t in ts for l in t.get("legs", []) if "game" in l]
        per = collections.defaultdict(list)
        for t in ts:
            for g, v in ((t.get("forgetting") or {}).get("per_game") or {}).items():
                per[g].append(v.get("retention"))
        out[arm] = {"seeds": len(ts), "errors": [t.get("error") for t in ts if t.get("error")],
                    "mean_retention_recon": [round((t.get("forgetting") or {}).get("mean_retention") or float("nan"), 3) for t in ts],
                    "mean_retention_dyn": [round((t.get("forgetting_dyn") or {}).get("mean_retention") or float("nan"), 3) for t in ts],
                    "retention_by_game": {g: med(v) for g, v in per.items()},
                    "legs_learning": f"{sum(1 for l in legs if l.get('learning'))}/{len(legs)}",
                    "seconds_per_leg": med([l.get("seconds") for l in legs]),
                    "wm_frames_per_leg": med([l.get("wm_frames_trained") for l in legs]),
                    "robust_recon": robust_forgetting(ts), "robust_dyn": robust_forgetting(ts, "forgetting_dyn"), "budget": budget(ts),
                    "plasticity": plasticity(ts), **untrained(ts)}
        out[arm]["end_error_by_position"] = end_error_by_position(ts)
        rf = remedy_fired(ts)
        if rf is not None:
            out[arm]["remedy"] = rf
            if not rf["fired"]:
                out[arm]["valid"] = False
                out[arm]["untrained_legs"] = out[arm]["untrained_legs"] + " (and the shrink_perturb remedy never fired)"
        lm = [l.get("lifelong_memory") for l in legs if l.get("lifelong_memory")]
        if lm:
            last = lm[-1]
            out[arm]["memory_last_leg"] = {k: last.get(k) for k in ("chunks", "gb", "bytes_per_frame", "raw_bytes_per_frame", "offered",
                                                                     "store_evicted", "store_rejected", "store_rejected_repeat", "mixed_rows",
                                                                     "queue_dropped", "consolidated", "latent_steps", "latent_chunks",
                                                                     "latent_retired", "latent_agreement_oldest") if k in last}
    return out


def md(rep):
    lines = ["# Portability and lifelong-memory report", "", f"Generated {rep['generated_utc']} from result.json files only.", ""]
    if rep.get("replicate"):
        bad = [k for k, v in rep["replicate"].items() if isinstance(v, dict) and v.get("valid") is False]
        lines += ["## Replication of ASS-029 on `main`", ""]
        if bad:
            lines += [f"**INVALID for P4, forgetting and transfer: untrained legs in {', '.join(bad)}** "
                      "(the held-out error did not move at all; ASS-029 Result 5).", ""]
        lines += ["```", json.dumps(rep["replicate"], indent=1, default=str), "```", ""]
    for key, heading in (("forget", "Forgetting arms (ASS-030)"), ("plasticity_wave", "Plasticity remedies (GOV-024 pk wave)")):
        if rep.get(key):
            lines += _arm_block(rep[key], heading)
    return "\n".join(lines) + "\n"


def _arm_block(arms, heading):
    lines = []
    if True:
        lines += [f"## {heading}", "", "| arm | seeds | retention (recon) | retention (dynamics) | legs learning | s / leg | memory |",
                  "|---|---|---|---|---|---|---|"]
        for arm, v in arms.items():
            m = v.get("memory_last_leg") or {}
            mem = (f"{m.get('chunks')} chunks, {m.get('bytes_per_frame')} B/frame, evicted {m.get('store_evicted')}, mixed {m.get('mixed_rows')}"
                   + (f", latent {m.get('latent_chunks')}" if "latent_chunks" in m else "")) if m else "off"
            lines.append(f"| {arm} | {v['seeds']} | {v['mean_retention_recon']} | {v['mean_retention_dyn']} | {v['legs_learning']} | "
                         f"{v['seconds_per_leg']} | {mem} |")
        lines += ["", f"### Robust forgetting measures (retention scored only where a leg improved its game by >= {MIN_GAIN:.0%}; "
                  "never the last game; medians)", "",
                  "| arm | recon retention (scored) | recon end / learned | dyn retention (scored) | dyn end / learned | frames max/min |",
                  "|---|---|---|---|---|---|"]
        for arm, v in arms.items():
            rr, rd, b = v["robust_recon"], v["robust_dyn"], v["budget"]
            lines.append(f"| {arm}{'' if v.get('valid', True) else ' **INVALID: ' + v['untrained_legs'] + ' legs untrained**'} | "
                         f"{rr['retention_median']} ({rr['scored']}) | {rr['end_over_learned_median']} | "
                         f"{rd['retention_median']} ({rd['scored']}) | {rd['end_over_learned_median']} | {b['frames_max_over_min']} |")
        pl = {arm: v.get("plasticity") for arm, v in arms.items() if v.get("plasticity")}
        if pl:
            lines += ["", "### Plasticity by position in the tour (GOV-024 item 5; medians; own gain = error after / before its own leg)", "",
                      "| arm | position | own gain | dormant share | srank | weight RMS | moved (rel.) |", "|---|---|---|---|---|---|---|"]
            for arm, rows in pl.items():
                for pos, r in rows.items():
                    lines.append(f"| {arm} | {pos} | {r.get('own_gain_ratio')} | {r.get('dormant_frac')} | {r.get('srank')} | "
                                 f"{r.get('weight_rms')} | {r.get('rel_dist_from_anchor')} |")
        ends = {arm: v.get("end_error_by_position") for arm, v in arms.items() if v.get("end_error_by_position")}
        if ends:
            lines += ["", "### End error of each game, by its position (medians over seeds)", "", "| arm | position: game -> end error |", "|---|---|"]
            for arm, e in ends.items():
                lines.append(f"| {arm} | " + "; ".join(f"{p}: {g} {x}" for p, (g, x) in sorted(e.items())) + " |")
        lines += ["", "```", json.dumps(arms, indent=1, default=str), "```"]
    return lines


def main(argv=None):
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate")
    ap.add_argument("--forget")
    ap.add_argument("--plasticity", help="GOV-024 pk wave directory (arms <remedy>_<fwd|rev>), read like the forgetting arms")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.replicate:
        rep["replicate"] = replicate(a.replicate)
    if a.forget:
        rep["forget"] = forget(a.forget)
    if a.plasticity:
        rep["plasticity_wave"] = forget(a.plasticity)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    with open(a.out + ".md", "w") as f:
        f.write(md(rep))
    print(md(rep)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
