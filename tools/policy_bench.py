#!/usr/bin/env python3
"""Per-map, in-budget reading of finished runs (RES-015 IMP-06, PF-15, PF-17). Reads kept logs only; development evidence, never a claim.

WHY THIS EXISTS. Pooled target kills are 86 to 98 % one map, phases overrun their budget and a learning-telemetry file also holds the phase before it, so `tools/descriptive_counts.py` read as a
pool mostly reports MAP32. Here every count is split by map and stops at the phase's budgeted minutes, and telemetry is limited to the phase's own rows. KILLCOUNT also credits deaths the player did
not cause (RES-015 PF-18), so `hits` and `damage`, which read 0 with firing disabled, are reported beside it in any run new enough to log them.

    policy_bench.py read --stage STAGE_DIR [--stage ...] --out report           # report.json, report.md: one stage's arms and learning curves
    policy_bench.py rescore --campaign STAGES_DIR --aa AB00_RUNS --out report   # the kept A/Bs, per map, against the A/A pool of the same map
    policy_bench.py check --stage STAGE_DIR --arm NAME[:KEY,...] [...]          # exit 1 unless each arm's run logged what its switches should produce

IMP-39 to IMP-43 (owner, 2026-11-02): runs with `evaluator_life_summary` write one `doom life:` line per finished life, and runs with the
novelty switches write `curiosity/episodic_memory:`, `curiosity/lifelong:` and `explore/drive:` lines. `read` turns them into "do lives
build on each other": distance from where a life began, places new to the run, and stuck spells, early lives against late ones.

IMP-44 to IMP-46 (owner, 2026-11-04): runs with `life_value` write `life/value:` lines (the agent's prediction of its own remaining life,
its validity on finished lives, and the pain and fear it paid), and every `doom life:` line also says how close the life came to the
map's exit, straight and on foot, and on how many decisions USE would have reached the exit switch. Both are read here, never learned.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re
import statistics
import sys
from typing import Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from descriptive_counts import COUNTERS, LINE, STAMP, _hms, _open, _sd, log_files  # noqa: E402

COUNTS = COUNTERS + ("hits_total", "damage_total")
GRADE = tuple(f"g_{k}_{w}" for k in ("dec", "fire") for w in ("none", "enemy", "aim"))
TELEMETRY = re.compile(r"policy/(split_half|acting_input): (.*)$")
NOVELTY = re.compile(r"(curiosity/episodic_memory|curiosity/lifelong|explore/drive|life/value): (.*)$")
LIFE = re.compile(r"doom life: (\{.*\})\s*$")
CELL_MINUTES = (15, 30, 45, 60)
SHORT = {"kills_total": "kills", "items_total": "items", "hits_total": "hits", "damage_total": "damage"}
FIRE = ("5", "6")
BIN_MINUTES = 15.0


def _phase(run_dir: str, phase: str) -> Optional[Dict]:
    try:
        with open(os.path.join(run_dir, f"phase_{phase}.json")) as f:
            p = json.load(f)
    except (OSError, ValueError):
        return None
    return p if p.get("start_hms") and p.get("minutes") else None


def status_rows(run_dir: str, phase: str) -> Tuple[List[Tuple[float, int, Dict]], float]:
    """(seconds since the phase began, stream, status) inside the budget, with no margin: an overrunning phase gets no credit for its overrun (PF-17)."""
    info = _phase(run_dir, phase)
    if not info:
        return [], 0.0
    s0, budget = _hms(info["start_hms"]), float(info["minutes"]) * 60.0
    out = []
    for path in log_files(os.path.join(run_dir, "results", phase)):
        with _open(path) as fh:
            for ln in fh:
                m, t = LINE.search(ln), STAMP.match(ln)
                if not (m and t):
                    continue
                dt = (int(t.group(1)) * 3600 + int(t.group(2)) * 60 + int(t.group(3)) - s0) % 86400
                if dt > budget:
                    continue
                try:
                    out.append((float(dt), int(m.group(1)), ast.literal_eval(m.group(2))))
                except (ValueError, SyntaxError):
                    continue
    out.sort(key=lambda r: r[0])
    return out, budget


def tally(rows: Iterable[Tuple[float, int, Dict]], origin_s: float = 0.0, bin_s: float = BIN_MINUTES * 60.0) -> Dict:
    """Increments per stream, a decrease being a restart (the rule of descriptive_counts). Per map, per time bin from `origin_s`, and in total."""
    prev: Dict[int, Dict[str, float]] = {}
    keys = COUNTS + GRADE
    tot = {k: 0.0 for k in keys}
    maps: Dict[str, Dict[str, float]] = {}
    bins: Dict[int, Dict[str, float]] = {}
    streams: Dict[str, set] = {}
    for dt, sid, d in rows:
        p = prev.setdefault(sid, {k: 0.0 for k in keys})
        mp = str(d.get("map"))
        streams.setdefault(mp, set()).add(sid)
        maps.setdefault(mp, {x: 0.0 for x in keys})
        for k in keys:
            v = float(d.get(k, 0.0) or 0.0)
            inc = (v - p[k]) if v >= p[k] else v
            p[k] = v
            if inc <= 0:
                continue
            tot[k] += inc
            maps[mp][k] += inc
            if dt >= origin_s:
                bins.setdefault(int((dt - origin_s) // bin_s), {x: 0.0 for x in keys})[k] += inc
    return {"total": tot, "maps": maps, "bins": {str(k): bins[k] for k in sorted(bins)}, "streams_by_map": {k: len(v) for k, v in streams.items()}}


def learning_rows(run_dir: str, phase: str) -> List[Dict]:
    """Only this phase's rows, inside its budget: a target file also holds the source segments (PF-17)."""
    info = _phase(run_dir, phase)
    if not info:
        return []
    path = os.path.join(run_dir, "results", phase, "learning.jsonl.gz")
    if not os.path.exists(path):
        path = path[:-3]
        if not os.path.exists(path):
            return []
    t0 = float(info.get("start_epoch", 0))
    t1 = t0 + float(info["minutes"]) * 60.0
    out = []
    with _open(path) as fh:
        for ln in fh:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if t0 <= float(r.get("wall_time", t0)) <= t1:
                out.append(r)
    return out


def income(rows: List[Dict]) -> List[Dict[str, float]]:
    """Per segment, over all streams, per step: what the agent earned before the two channels are mixed."""
    out = []
    for r in rows:
        mix = r.get("reward_mix") or {}
        steps = sum(float(v.get("steps_booked", 0.0) or 0.0) for v in mix.values())
        if steps <= 0:
            continue
        out.append({"wall_time": float(r.get("wall_time", 0.0)), "intrinsic": sum(float(v.get("intrinsic_after_damp", 0.0) or 0.0) for v in mix.values()) / steps,
                    "extrinsic": sum(float(v.get("extrinsic_sum", 0.0) or 0.0) for v in mix.values()) / steps})
    return out


def action_share(rows: List[Dict]) -> Dict[str, float]:
    h: Dict[str, float] = {}
    for r in rows:
        for b in (r.get("behaviour") or {}).values():
            for k, v in ((b or {}).get("action_hist") or {}).items():
                h[k] = h.get(k, 0.0) + float(v)
    n = sum(h.values()) or 1.0
    return {k: h[k] / n for k in sorted(h, key=int)}


def log_telemetry(run_dir: str, phase: str) -> Dict[str, List[Dict]]:
    """The `policy/split_half:` and `policy/acting_input:` lines of the phase's own log."""
    out: Dict[str, List[Dict]] = {"split_half": [], "acting_input": []}
    for path in log_files(os.path.join(run_dir, "results", phase)):
        with _open(path) as fh:
            for ln in fh:
                m = TELEMETRY.search(ln)
                if not m:
                    continue
                row: Dict = {}
                for part in m.group(2).split():
                    k, _, v = part.partition("=")
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
                out[m.group(1)].append(row)
    return out


def _kv(text: str) -> Dict:
    row: Dict = {}
    for part in text.split():
        k, _, v = part.partition("=")
        try:
            row[k] = float(v)
        except ValueError:
            row[k] = v
    return row


def novelty_lines(run_dir: str, phase: str) -> Dict[str, List[Dict]]:
    """IMP-39 to IMP-42 telemetry of the phase's own log."""
    out: Dict[str, List[Dict]] = {"curiosity/episodic_memory": [], "curiosity/lifelong": [], "explore/drive": [], "life/value": []}
    for path in log_files(os.path.join(run_dir, "results", phase)):
        with _open(path) as fh:
            for ln in fh:
                m = NOVELTY.search(ln)
                if m:
                    out[m.group(1)].append(_kv(m.group(2)))
    return out


def life_rows(run_dir: str, phase: str) -> List[Dict]:
    """IMP-43: each finished life inside the budget, with `t_s` = seconds since the phase began when it ended (PF-17: no overrun credit)."""
    info = _phase(run_dir, phase)
    if not info:
        return []
    s0, budget = _hms(info["start_hms"]), float(info["minutes"]) * 60.0
    out = []
    for path in log_files(os.path.join(run_dir, "results", phase)):
        with _open(path) as fh:
            for ln in fh:
                m, t = LIFE.search(ln), STAMP.match(ln)
                if not (m and t):
                    continue
                dt = (int(t.group(1)) * 3600 + int(t.group(2)) * 60 + int(t.group(3)) - s0) % 86400
                if dt > budget:
                    continue
                try:
                    row = ast.literal_eval(m.group(1))
                except (ValueError, SyntaxError):
                    continue
                row["t_s"] = float(dt)
                out.append(row)
    out.sort(key=lambda r: (r["t_s"], r.get("stream", 0), r.get("life", 0)))
    return out


def lives_summary(lives: List[Dict], minutes: float) -> Optional[Dict]:
    """Do lives build on each other? Early lives against late ones, per run; places new to the run over time; how stuck spells end."""
    if not lives:
        return None
    third = max(1, len(lives) // 3)
    early, late = lives[:third], lives[-third:]
    med = lambda rows, k: float(statistics.median([float(r[k]) for r in rows])) if rows else None  # noqa: E731
    streams = sorted({int(r.get("stream", 0)) for r in lives})
    cells_at = {}
    for mins in CELL_MINUTES:
        if mins <= minutes + 1e-9:
            per = [max([r["run_cells"] for r in lives if int(r.get("stream", 0)) == s and r["t_s"] <= mins * 60.0] or [0]) for s in streams]
            cells_at[str(mins)] = float(statistics.mean(per)) if per else 0.0
    spells = sum(int(r["stuck_spells"]) for r in lives)
    esc = [t for r in lives for t in r.get("escape_s", [])]
    return {"lives": len(lives), "life_s_median": med(lives, "life_s"), "far_median": med(lives, "far"),
            "far_early": med(early, "far"), "far_late": med(late, "far"),
            "new_cells_early": float(statistics.mean([r["new_cells"] for r in early])), "new_cells_late": float(statistics.mean([r["new_cells"] for r in late])),
            "lives_with_new_early": sum(r["new_cells"] > 0 for r in early) / len(early), "lives_with_new_late": sum(r["new_cells"] > 0 for r in late) / len(late),
            "run_cells_per_stream": cells_at, "stuck_spells_per_hour": spells / max(minutes / 60.0, 1e-9),
            "escaped_frac": (sum(int(r["escaped"]) for r in lives) / spells) if spells else None,
            "died_stuck_frac": (sum(int(r["died_stuck"]) for r in lives) / spells) if spells else None,
            "escape_s_median": float(statistics.median(esc)) if esc else None, **exit_summary(lives, early, late)}


def exit_summary(lives: List[Dict], early: List[Dict], late: List[Dict]) -> Dict:
    """IMP-46: how close lives came to the exit, in 128-unit cells. Empty when the lines carry no exit fields (older runs)."""
    walk = [float(r["exit_walk_min"]) for r in lives if r.get("exit_walk_min") is not None]
    if not walk and not any(r.get("exit_min") is not None for r in lives):
        return {}
    med = lambda rows, k: (float(statistics.median(v)) if (v := [float(r[k]) for r in rows if r.get(k) is not None]) else None)  # noqa: E731
    return {"exit_walk_start": med(lives, "exit_walk_start"), "exit_walk_best": min(walk) if walk else None,
            "exit_walk_median": med(lives, "exit_walk_min"), "exit_walk_early": med(early, "exit_walk_min"), "exit_walk_late": med(late, "exit_walk_min"),
            "exit_straight_best": min([float(r["exit_min"]) for r in lives if r.get("exit_min") is not None] or [float("nan")]),
            "lives_within_2_walk": sum(1 for w in walk if w <= 2.0) / len(lives),
            "lives_usable": sum(1 for r in lives if (r.get("exit_usable") or 0) > 0), "exit_used": sum(int(r.get("exit_used") or 0) for r in lives)}


def _median(rows: List[Dict], key: str) -> Optional[float]:
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
    return float(statistics.median(v)) if v else None


def _grade(t: Dict[str, float]) -> Dict[str, Optional[float]]:
    return {w: (t[f"g_fire_{w}"] / t[f"g_dec_{w}"]) if t.get(f"g_dec_{w}", 0.0) > 0 else None for w in ("none", "enemy", "aim")}


def read_run(run_dir: str, phase: str = "target") -> Optional[Dict]:
    rows, budget = status_rows(run_dir, phase)
    if not rows:
        return None
    learning = learning_rows(run_dir, phase)
    info = _phase(run_dir, phase) or {}
    # A policy's clock starts at its first real update, so a warmed-up arm and a fresh arm are compared at the same policy age (IMP-09).
    first = next((float(r["wall_time"]) for r in learning if ((r.get("ppo") or {}).get("n_samples") or 0) > 0), None)
    origin = max(0.0, first - float(info["start_epoch"])) if first is not None and info.get("start_epoch") else 0.0
    t = tally(rows, origin)
    inc = income(learning)
    tele = log_telemetry(run_dir, phase)
    third = max(1, len(inc) // 3)
    name = os.path.basename(run_dir.rstrip("/"))
    m = re.match(r"^(?P<arm>.+)_s(?P<seed>\d+)$", name)
    hist_last = action_share(learning[-3:])
    nov = novelty_lines(run_dir, phase)
    lives = lives_summary(life_rows(run_dir, phase), budget / 60.0)
    last_ppo = next(((r.get("ppo") or {}) for r in reversed(learning) if (r.get("ppo") or {}).get("n_samples")), {})
    return {"run": name, "arm": m.group("arm") if m else name, "seed": int(m.group("seed")) if m else None, "minutes": budget / 60.0, "crash": int(info.get("crash", 0) or 0),
            "total": {SHORT.get(k, k): t["total"][k] for k in COUNTS}, "maps": {mp: {SHORT.get(k, k): v[k] for k in COUNTS} for mp, v in t["maps"].items()},
            "streams_by_map": t["streams_by_map"], "policy_start_minute": origin / 60.0, "age_bins": {b: {SHORT.get(k, k): v[k] for k in COUNTS} for b, v in t["bins"].items()},
            "fire_given": _grade(t["total"]), "decisions_graded": {w: t["total"][f"g_dec_{w}"] for w in ("none", "enemy", "aim")},
            "income_first_third": {k: sum(i[k] for i in inc[:third]) / third for k in ("intrinsic", "extrinsic")} if inc else None,
            "income_last_third": {k: sum(i[k] for i in inc[-third:]) / third for k in ("intrinsic", "extrinsic")} if inc else None,
            "income_by_segment": [round(i["intrinsic"] + i["extrinsic"], 5) for i in inc],
            "action_share_first": action_share(learning[:3]), "action_share_last": hist_last, "fire_share_last": sum(hist_last.get(k, 0.0) for k in FIRE),
            "ppo_last": {k: last_ppo.get(k) for k in ("cond_entropy_norm", "probe_mutual_info", "probe_kl_from_first", "approx_kl", "clip_frac")},
            "split_half": {k: _median(tele["split_half"], k) for k in ("sh_mean_r", "sh_state_r", "sh_null_state_r", "critic_mc_r", "critic_mc_within_r", "critic_mc_ev", "ev_before_fit", "split_half_r")},
            "split_half_n": len(tele["split_half"]), "acting_input": {k: _median(tele["acting_input"], k) for k in ("prior_entropy_nats", "capacity_nats", "z_is_prior_argmax", "sampler_draws", "z_mass_on_chosen")},
            "acting_input_kind": next((r.get("input") for r in tele["acting_input"] if r.get("input")), None), "acting_input_n": len(tele["acting_input"]),
            "lives": lives,
            "memory": next((r.get("memory") for r in nov["curiosity/episodic_memory"] if r.get("memory")), None),
            "resets_kept": max([r.get("resets_kept", 0.0) for r in nov["curiosity/episodic_memory"]] or [0.0]),
            "lifelong": {k: _median(nov["curiosity/lifelong"], k) for k in ("alpha_mean", "alpha_at_min", "alpha_at_max", "seen")}, "lifelong_n": len(nov["curiosity/lifelong"]),
            "explore": {k: _median(nov["explore/drive"], k) for k in ("explored_frac", "eps_mean", "shadow_eps_mean", "starts", "spikes", "ppo_rows_weighted", "ppo_is_w_mean")},
            "explore_mode": next((r.get("mode") for r in nov["explore/drive"] if r.get("mode")), None),
            "explore_trigger": next((r.get("trigger") for r in nov["explore/drive"] if r.get("trigger")), None),
            "explored_any": any((r.get("explored_frac") or 0) > 0 for r in nov["explore/drive"]),
            "weighted_any": any((r.get("ppo_rows_weighted") or 0) > 0 for r in nov["explore/drive"]),
            "spikes_total": sum((r.get("spikes") or 0) for r in nov["explore/drive"]),
            **life_value_reading(nov["life/value"])}


def life_value_reading(rows: List[Dict]) -> Dict:
    """IMP-44/45: the agent's prediction of its own life. Validity is read on the LAST line (it accumulates over finished lives)."""
    last = rows[-1] if rows else {}
    return {"life_value_n": len(rows), "life_trained": last.get("trained"), "life_warm": any((r.get("warm") or 0) > 0 for r in rows),
            "life_r_last": last.get("life_r"), "death_auc_last": last.get("death_auc"), "life_scored": last.get("scored"),
            "life_logv": _median(rows, "logv_mean"), "life_loss": _median(rows, "loss"), "life_dev": _median(rows, "dev_mean"),
            "pain_total": sum((r.get("pain_sum") or 0.0) for r in rows), "fear_total": sum((r.get("fear_sum") or 0.0) for r in rows),
            "fear_probes": sum((r.get("fear_probes") or 0.0) for r in rows),
            "pain_weight": last.get("pain_weight"), "fear_weight": last.get("fear_weight"), "life_shift": last.get("shift"),
            "fear_shift": last.get("fear_shift"), "life_labelled": last.get("labelled")}


def runs_of(stage: str, phase: str = "target") -> List[Dict]:
    base = os.path.join(stage, "runs") if os.path.isdir(os.path.join(stage, "runs")) else stage
    out = []
    for d in sorted(glob.glob(os.path.join(base, "*_s[0-9]*"))):
        if os.path.isdir(d):
            r = read_run(d, phase)
            if r:
                out.append(r)
    return out


def _fmt(v, nd=1) -> str:
    return "n/a" if v is None or v != v else f"{float(v):.{nd}f}"


def stage_markdown(stage: str, runs: List[Dict]) -> str:
    L = [f"### {os.path.basename(stage.rstrip('/'))}", "", "Within the budget. Hits and damage credit only the player; kills do not (RES-015 PF-18).", "",
         "| run | min | kills | items | deaths | exits | hits | damage | income first third | last third | fire share last | P(fire: none / enemy / aim) | state r (null) | critic r |", "|" + "---|" * 14]
    for r in runs:
        t, inc0, inc1 = r["total"], r["income_first_third"] or {}, r["income_last_third"] or {}
        g = r["fire_given"]
        L.append(f"| {r['run']} | {r['minutes']:.0f} | {t['kills']:.0f} | {t['items']:.0f} | {t['deaths']:.0f} | {t['exits']:.0f} | {t['hits']:.0f} | {t['damage']:.0f} "
                 f"| {_fmt(inc0.get('intrinsic', 0.0) + inc0.get('extrinsic', 0.0), 4)} | {_fmt(inc1.get('intrinsic', 0.0) + inc1.get('extrinsic', 0.0), 4)} | {_fmt(r['fire_share_last'], 3)} "
                 f"| {_fmt(g['none'], 3)} / {_fmt(g['enemy'], 3)} / {_fmt(g['aim'], 3)} | {_fmt(r['split_half']['sh_state_r'], 2)} ({_fmt(r['split_half']['sh_null_state_r'], 2)}) | {_fmt(r['split_half']['critic_mc_r'], 2)} |")
    if any(r.get("lives") for r in runs):
        L += ["", "Lives (IMP-43, evaluator only). Early and late = the first and last third of the run's finished lives, in time order. Places are 128-unit cells; "
              "new = not visited earlier in the run by that stream. A stuck spell = 20 s of game time within 128 units of one point.", "",
              "| run | memory | lifelong alpha | explore (frac) | lives | life s | far early | far late | new places early | late | lives with new early | late | places per stream at "
              + " / ".join(f"{m}" for m in CELL_MINUTES) + " min | stuck/h | escaped | died stuck | escape s |", "|" + "---|" * 18]
        for r in runs:
            v = r.get("lives")
            if not v:
                continue
            c = v["run_cells_per_stream"]
            L.append(f"| {r['run']} | {r.get('memory') or 'n/a'} | {_fmt(r['lifelong']['alpha_mean'], 3)} | {r.get('explore_mode') or 'off'} {r.get('explore_trigger') or ''} ({_fmt(r['explore']['explored_frac'], 3)}) "
                     f"| {v['lives']} | {_fmt(v['life_s_median'])} | {_fmt(v['far_early'], 0)} | {_fmt(v['far_late'], 0)} | {_fmt(v['new_cells_early'], 2)} | {_fmt(v['new_cells_late'], 2)} "
                     f"| {_fmt(v['lives_with_new_early'], 2)} | {_fmt(v['lives_with_new_late'], 2)} | {' / '.join(_fmt(c.get(str(m)), 0) for m in CELL_MINUTES)} "
                     f"| {_fmt(v['stuck_spells_per_hour'])} | {_fmt(v['escaped_frac'], 2)} | {_fmt(v['died_stuck_frac'], 2)} | {_fmt(v['escape_s_median'])} |")
    if any(r.get("life_value_n") or (r.get("lives") or {}).get("exit_walk_start") is not None for r in runs):
        L += ["", "Life value and the exit (IMP-44 to IMP-46). r = Pearson r of predicted against true log remaining life on finished lives; AUC = "
              "how well a lower predicted life marks a death's last 32 decisions; pain and fear = what they paid in all. Exit distances are in 128-unit "
              "cells on foot (doors, lifts and teleporters open), from the evaluator; usable = lives on which USE could have reached the exit switch.", "",
              "| run | pain w | fear w | shift (pain / fear) | trained | r | AUC | pain | fear | walk at start | best walk | median walk early | late | within 2 | usable | used |",
              "|" + "---|" * 16]
        for r in runs:
            v = r.get("lives") or {}
            L.append(f"| {r['run']} | {_fmt(r.get('pain_weight'), 2)} | {_fmt(r.get('fear_weight'), 2)} | {_fmt(r.get('life_shift'), 0)} / {_fmt(r.get('fear_shift'), 0)} | {_fmt(r.get('life_trained'), 0)} "
                     f"| {_fmt(r.get('life_r_last'), 2)} | {_fmt(r.get('death_auc_last'), 2)} | {_fmt(r.get('pain_total'), 1)} | {_fmt(r.get('fear_total'), 1)} "
                     f"| {_fmt(v.get('exit_walk_start'), 1)} | {_fmt(v.get('exit_walk_best'), 1)} | {_fmt(v.get('exit_walk_early'), 1)} | {_fmt(v.get('exit_walk_late'), 1)} "
                     f"| {_fmt(v.get('lives_within_2_walk'), 3)} | {v.get('lives_usable', 'n/a')} | {v.get('exit_used', 'n/a')} |")
    arms = sorted({r["arm"] for r in runs})
    bins = sorted({int(b) for r in runs for b in r["age_bins"]})
    if bins:
        L += ["", f"Damage per {BIN_MINUTES:.0f} minutes of policy age, mean over seeds, from each run's first policy update:", "", "| arm | " + " | ".join(str(b) for b in bins) + " |", "|---|" + "---|" * len(bins)]
        for arm in arms:
            mine = [r for r in runs if r["arm"] == arm]
            cells = [statistics.mean(r["age_bins"].get(str(b), {}).get("damage", 0.0) for r in mine) for b in bins]
            L.append(f"| {arm} | " + " | ".join(f"{c:.0f}" for c in cells) + " |")
    maps = sorted({m for r in runs for m in r["maps"]})
    if len(maps) > 1:
        L += ["", "Per map, mean over seeds, kills / items / deaths / damage:", "", "| arm | " + " | ".join(maps) + " |", "|---|" + "---|" * len(maps)]
        for arm in arms:
            mine = [r for r in runs if r["arm"] == arm]
            cells = []
            for mp in maps:
                v = [r["maps"].get(mp, {}) for r in mine]
                cells.append(" / ".join(f"{statistics.mean(x.get(k, 0.0) for x in v):.0f}" for k in ("kills", "items", "deaths", "damage")))
            L.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(L)


MEASURES = ("kills", "items", "deaths")


def per_map_values(r: Dict) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for mp, v in r["maps"].items():
        for k in MEASURES:
            out[f"{mp}:{k}"] = float(v.get(k, 0.0))
    for k in MEASURES:
        out[f"no_MAP32:{k}"] = sum(float(v.get(k, 0.0)) for mp, v in r["maps"].items() if mp != "MAP32")
        out[f"pooled:{k}"] = float(r["total"].get(k, 0.0))
    return out


def aa_noise(aa: List[Dict]) -> Dict[str, Dict[str, float]]:
    a = {r["seed"]: per_map_values(r) for r in aa if r["arm"].endswith("_a") and not r["crash"]}
    b = {r["seed"]: per_map_values(r) for r in aa if r["arm"].endswith("_b") and not r["crash"]}
    seeds = sorted(set(a) & set(b))
    out = {}
    for key in sorted({k for s in seeds for k in a[s]}):
        d = [b[s].get(key, 0.0) - a[s].get(key, 0.0) for s in seeds]
        out[key] = {"pairs": len(d), "sd_paired_diff": _sd(d), "level": statistics.mean(a[s].get(key, 0.0) for s in seeds)}
    return out


def rescore(campaign: str, aa_runs: str) -> Dict:
    """Every kept T1 and T2 comparison, per map, in units of the A/A noise of that same map and measure. Descriptive, and many comparisons are read: say so wherever it is quoted."""
    noise = aa_noise(runs_of(aa_runs))
    shared = runs_of(os.path.join(campaign, "ab_baseline")) if os.path.isdir(os.path.join(campaign, "ab_baseline")) else []
    rep: Dict = {"aa_noise": noise, "comparisons": {}}
    for st in sorted(os.listdir(campaign)):
        if not (st.startswith("t1_") or st.startswith("t2_")):
            continue
        runs = runs_of(os.path.join(campaign, st))
        if st.startswith("t1_"):
            base, changed = ([r for r in runs if r["arm"] == "baseline"] or shared), [r for r in runs if r["arm"] == "changed"]
        else:
            base, changed = [r for r in runs if r["arm"] == "cut"], [r for r in runs if r["arm"] == "connected"]
        b, c = {r["seed"]: per_map_values(r) for r in base if not r["crash"]}, {r["seed"]: per_map_values(r) for r in changed if not r["crash"]}
        seeds = sorted(set(b) & set(c))
        if not seeds:
            continue
        row = {}
        for key, n in noise.items():
            d = [c[s].get(key, 0.0) - b[s].get(key, 0.0) for s in seeds]
            sd = n["sd_paired_diff"]
            row[key] = {"mean_diff": statistics.mean(d), "z_vs_aa": (statistics.mean(d) / (sd / math.sqrt(len(d)))) if sd == sd and sd > 0 else float("nan"), "n": len(d)}
        rep["comparisons"][st] = row
    keys = sorted({k for c in rep["comparisons"].values() for k in c})
    rep["z_above_2"] = {k: {"count": sum(1 for c in rep["comparisons"].values() if abs(c.get(k, {}).get("z_vs_aa", 0.0)) >= 2.0), "of": sum(1 for c in rep["comparisons"].values() if k in c)} for k in keys}
    return rep


def rescore_markdown(rep: Dict) -> str:
    L = ["### Kept A/Bs per map", "", "A/A noise and how many comparisons reach |z| >= 2 on each measure. Kills do not credit only the player, so kills columns read activity at best (RES-015 PF-18). About 1 in 20 is expected by chance.", "",
         "| measure | A/A level | SD of a paired difference | relative | |z| >= 2 |", "|---|---|---|---|---|"]
    for k in sorted(rep["aa_noise"]):
        n, z = rep["aa_noise"][k], rep["z_above_2"].get(k, {"count": 0, "of": 0})
        rel = (n["sd_paired_diff"] / n["level"] * 100.0) if n["level"] else float("nan")
        L.append(f"| {k} | {n['level']:.1f} | {n['sd_paired_diff']:.1f} | {rel:.0f} % | {z['count']} of {z['of']} |")
    hits = [(st, k, v) for st, c in rep["comparisons"].items() for k, v in c.items() if abs(v["z_vs_aa"]) >= 2.0 and not k.startswith("pooled") and ":kills" not in k]
    L += ["", "Comparisons with |z| >= 2 on items or deaths, by map:", "", "| comparison | measure | mean difference | z |", "|---|---|---|---|"]
    L += [f"| {st} | {k} | {v['mean_diff']:+.1f} | {v['z_vs_aa']:+.1f} |" for st, k, v in sorted(hits, key=lambda x: -abs(x[2]["z_vs_aa"]))]
    return "\n".join(L)


def write(prefix: str, value: Dict, markdown: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with open(prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, sort_keys=True, default=str)
    with open(prefix + ".md", "w", encoding="utf-8") as f:
        f.write(markdown + "\n")
    print(markdown)


def check(stage: str, wanted: List[str]) -> List[str]:
    """Fails a run that ended cleanly but did not do what its switches ask: a stage record alone once read `done` while its log said otherwise (CLAUDE.md, GOV-015 follow-up)."""
    runs = runs_of(stage)
    bad = []
    for spec in wanted:
        arm, _, keys = spec.partition(":")
        mine = [r for r in runs if r["arm"] == arm]
        if not mine:
            bad.append(f"{arm}: no finished run")
        for r in mine:
            if r["crash"]:
                bad.append(f"{r['run']}: crashed")
            for key in filter(None, keys.split(",")):
                if key == "telemetry" and (not r["split_half_n"] or r["split_half"]["sh_state_r"] is None or not r["acting_input_n"]):
                    bad.append(f"{r['run']}: repaired telemetry missing")
                elif key.startswith("input=") and r["acting_input_kind"] != key[6:]:
                    bad.append(f"{r['run']}: input {r['acting_input_kind']!r}, wanted {key[6:]!r}")
                elif key == "no_fire" and (r["fire_share_last"] > 0.0 or r["total"]["hits"] > 0 or r["total"]["damage"] > 0):
                    bad.append(f"{r['run']}: firing is disabled, yet fire share {r['fire_share_last']}, hits {r['total']['hits']}, damage {r['total']['damage']}")
                elif key == "grade" and not any(r["decisions_graded"].values()):
                    bad.append(f"{r['run']}: no decisions graded")
                elif key == "late_policy" and r["policy_start_minute"] < 5.0:     # an ordinary first update comes at about 4 minutes, a held-back one at about 8
                    bad.append(f"{r['run']}: the policy was never held back")
                elif key == "paid" and not (r["income_last_third"] or {}).get("extrinsic"):
                    bad.append(f"{r['run']}: no paid income")
                elif key == "life" and not (r.get("lives") or {}).get("lives"):
                    bad.append(f"{r['run']}: no `doom life:` line")
                elif key == "persist" and not (r.get("memory") == "persistent" and r.get("resets_kept", 0) > 0):
                    bad.append(f"{r['run']}: memory {r.get('memory')!r}, {r.get('resets_kept')} deaths kept, wanted a persistent memory that outlived a death")
                elif key == "lifelong" and not (r.get("lifelong_n") and (r["lifelong"].get("seen") or 0) > 0):
                    bad.append(f"{r['run']}: no lifelong novelty line")
                elif key.startswith("explore=") and not (r.get("explore_mode") == key[8:] and r.get("explored_any")):
                    bad.append(f"{r['run']}: explore {r.get('explore_mode')!r} explored {r.get('explored_any')}, wanted {key[8:]!r} that explored")
                elif key.startswith("drive=") and not (r.get("explore_mode") == key[6:] and r["explore"].get("explored_frac") is not None):
                    bad.append(f"{r['run']}: no {key[6:]!r} drive line")
                elif key.startswith("trigger=") and r.get("explore_trigger") != key[8:]:
                    bad.append(f"{r['run']}: trigger {r.get('explore_trigger')!r}, wanted {key[8:]!r}")
                elif key == "weighted" and not r.get("weighted_any"):
                    bad.append(f"{r['run']}: no PPO row carried an importance weight")
                elif key == "spiked" and not r.get("spikes_total"):   # nov_dryrun_v4 passed with 0 spikes in ~1,000 probes (ASS-013 section 18)
                    bad.append(f"{r['run']}: the surprise rule never fired")
                # IMP-44 to IMP-46. Each asks for the effect, not the line (ASS-013 section 18).
                elif key == "life_value" and not (r.get("life_value_n") and (r.get("life_trained") or 0) > 0 and r.get("life_r_last") == r.get("life_r_last")
                                                   and r.get("life_r_last") is not None):
                    bad.append(f"{r['run']}: the life value never trained or was never scored on a finished life")
                elif key == "pain" and not (r.get("life_warm") and (r.get("pain_total") or 0.0) < 0.0):
                    bad.append(f"{r['run']}: no pain was paid (warm {r.get('life_warm')}, total {r.get('pain_total')})")
                elif key == "no_pain" and (r.get("pain_total") or 0.0) != 0.0:
                    bad.append(f"{r['run']}: a measurement-only arm paid pain {r.get('pain_total')}")
                elif key == "fear" and not ((r.get("fear_probes") or 0) > 0 and (r.get("fear_total") or 0.0) < 0.0):
                    bad.append(f"{r['run']}: no imagined fear was felt ({r.get('fear_probes')} probes, total {r.get('fear_total')})")
                elif key.startswith("shift=") and (r.get("life_shift") or 0) != float(key[6:]):
                    bad.append(f"{r['run']}: shift {r.get('life_shift')}, wanted {key[6:]}")
                elif key.startswith("fear_shift=") and (r.get("fear_shift") or 0) != float(key[11:]):
                    bad.append(f"{r['run']}: fear shift {r.get('fear_shift')}, wanted {key[11:]}")
                elif key == "exit" and (r.get("lives") or {}).get("exit_walk_start") is None:
                    bad.append(f"{r['run']}: no exit distance on the life lines")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--stage", action="append", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("rescore")
    s.add_argument("--campaign", required=True)
    s.add_argument("--aa", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--stage", required=True)
    c.add_argument("--arm", action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "read":
        all_runs = {st: runs_of(st) for st in a.stage}
        write(a.out, all_runs, "\n\n".join(stage_markdown(st, rs) for st, rs in all_runs.items()))
    elif a.cmd == "rescore":
        rep = rescore(a.campaign, a.aa)
        write(a.out, rep, rescore_markdown(rep))
    else:
        bad = check(a.stage, a.arm)
        print("\n".join(bad) if bad else "all arms did what their switches ask")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
