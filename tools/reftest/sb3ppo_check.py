#!/usr/bin/env python3
"""Reader for SkyBot on the forced-visible maze with SB3's PPO settings (ASS-043 section 6.7; owner 2026-12-06: "go ahead
with SkyBot on the maze using SB3's settings"). tools/reftest/cue_wave.sbatch, FORCED_WALK=1, PPO=sb3, tree
m1_47f878f_code: M-1's forced-visible control with ONE difference, the PPO settings of tools/reftest/sb3_reference.py
(the learner that held this maze 3 of 3, ASS-043 6.6.1).

    python3 tools/reftest/sb3ppo_check.py RUNS_ROOT dry     # runs/m1sdry_vis_lat_sb3ppo_s1, 4 segments
    python3 tools/reftest/sb3ppo_check.py RUNS_ROOT score   # runs/m1s_vis_lat_sb3ppo_s{1,2,3}, 16,384 decisions

EFFECT (dry): overlay.json carries every SB3 setting (SB3 below), and the trainer's own probe rows show them acting on
every update: entropy_coef_eff 0.01, epochs_requested 4, no KL stop (target_kl 0), minibatched.
REGISTERED READING (score, ASS-043 6.7, written before any run): each seed read by forced_check.read_run(...,
visible=True) at 16,384 decisions; SkyBot HOLDS the control with SB3's settings if the last tenth is above +0.5 in at
least 2 of 3 seeds (6.1's bar).
  holds     -> the settings are the cause; a next run splits them (owner's call).
  not holds -> the settings are not enough; the hybrid network or the forced rows are next (owner's call).
Descriptive per seed: updates whose largest minibatch KL exceeds 1.0, the largest minibatch KL, the largest max_prob.
Exit 0 when the dry effect is present / every seed read; 1 otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SB3 = {"learning_rate": 0.00025, "clip_range": 0.1, "n_epochs": 4, "minibatch_size": 256, "entropy_coef": 0.01,
       "gamma": 0.99, "target_kl": 0.0, "logit_range": 0.0}
BAR = 0.5


def _f(r, k, default=0.0):
    try:
        return float(r.get(k))
    except (TypeError, ValueError):
        return default


def overlay_ok(d: Path) -> bool:
    pol = json.loads((d / "overlay.json").read_text()).get("policy") or {}
    return all(k in pol and float(pol[k]) == v for k, v in SB3.items())


def load_probe(d: Path) -> list:
    return [json.loads(l) for l in (d / "probe.jsonl").read_text().splitlines() if l.strip()]


def acting(rows: list) -> bool:
    """Every update ran with SB3's entropy and epochs, minibatched, and none stopped on KL."""
    return bool(rows) and all(abs(_f(r, "entropy_coef_eff", -1) - 0.01) < 1e-9 and _f(r, "epochs_requested") == 4.0
                              and _f(r, "minibatched") == 1.0 and _f(r, "kl_stopped") == 0.0 for r in rows)


def stats(rows: list) -> dict:
    mb = [_f(r, "approx_kl_mb_max") for r in rows]
    return {"updates": len(rows), "updates_mb_kl_above_1": sum(x > 1.0 for x in mb),
            "max_minibatch_kl": max(mb or [0.0]), "max_prob_max": max([_f(r, "max_prob") for r in rows] or [0.0]),
            "kl_stops": sum(_f(r, "kl_stopped") != 0.0 for r in rows)}


def dry(root, read):
    d = Path(root) / "m1sdry_vis_lat_sb3ppo_s1"
    out = {"mode": "dry", "run": str(d)}
    try:
        read(d, 4 * 256, 1, visible=True)
        rows = load_probe(d)
        out.update(stats(rows), overlay_ok=overlay_ok(d), settings_acting=acting(rows))
    except (OSError, ValueError, KeyError, TypeError) as e:
        out["error"] = repr(e)
        print(json.dumps(out, indent=1))
        return 1
    out["effect"] = bool(out["overlay_ok"] and out["settings_acting"])
    print(json.dumps(out, indent=1))
    return 0 if out["effect"] else 1


def score(root, read):
    out, lasts = {"mode": "score", "seeds": {}}, []
    for s in (1, 2, 3):
        d = Path(root) / f"m1s_vis_lat_sb3ppo_s{s}"
        try:
            r, _ = read(d, 16384, s, visible=True)
            rows = load_probe(d)
            if not (overlay_ok(d) and acting(rows)):
                raise ValueError("SB3 settings not in the overlay or not acting on every update")
            r.update(stats(rows))
        except (OSError, ValueError, KeyError, TypeError) as e:
            out["seeds"][s] = {"error": repr(e)}
            continue
        r["pass"] = r["last"] > BAR
        out["seeds"][s] = r
        lasts.append(r["last"])
    out["complete"] = len(lasts) == 3
    out["passing_seeds"] = sum(x > BAR for x in lasts)
    out["holds"] = bool(out["complete"] and out["passing_seeds"] >= 2)
    out["next"] = ("SkyBot holds the control with SB3's settings: the settings are the cause" if out["holds"] else
                   "SkyBot still breaks with SB3's settings: the network or the forced rows are next" if out["complete"]
                   else "incomplete")
    print(json.dumps(out, indent=1))
    return 0 if out["complete"] else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("dry", "score"):
        print(__doc__)
        sys.exit(2)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from forced_check import read_run
    sys.exit((dry if sys.argv[2] == "dry" else score)(sys.argv[1], read_run))
