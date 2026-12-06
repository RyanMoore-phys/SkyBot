#!/usr/bin/env python3
"""M-1d's reader (ASS-043 section 6.5; owner 2026-12-06: "go ahead with both, the floor wave first"). The forced-VISIBLE
control (tools/reftest/cue_wave.sbatch, FORCED_WALK=1, KLE=1, tree m1_47f878f_code) with the trust region checked after
every minibatch step (`policy.kl_check_every: 1` in the arm's overlay; the only difference from M-1's control, jobs 458
and 469, whose rollout check fired every 16 steps in practice: 32, or each 16-step epoch end).

    python3 tools/reftest/m1d_check.py RUNS_ROOT dry     # runs/m1ddry_vis_lat_kle1_s1, 4 segments: does it RUN, and act
    python3 tools/reftest/m1d_check.py RUNS_ROOT score   # runs/m1d_vis_lat_kle1_s{1,2,3}, 16,384 decisions

EFFECT (dry): overlay.json carries policy.kl_check_every == 1, every tripped update ran the whole-rollout check,
minibatched, on 512 rows (a 16-step epoch), and at least one KL stop fired at a step that is not a multiple of 16
(impossible under M-1's cadence on 512 rows; every M-1 trip was at 16, 32, 48 or 64).
REGISTERED READING (score, ASS-043 6.5, written before any run): each seed read by forced_check.read_run(...,
visible=True) at 16,384 decisions; the control PASSES if its last-tenth score is above +0.5 in at least 2 of 3 seeds
(ASS-043 6.1's bar). Descriptive, per seed: updates with whole-rollout KL above 0.3 (M-1's breaks were 0.38-4.35),
the largest minibatch KL, and how many KL stops fired off the 16-step cadence.
Exit 0 when the dry effect is present / every seed read; 1 otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

KLE = 1
BAR = 0.5
CADENCE = 16


def trip_step(row):
    v = row.get("kl_trip_update")
    try:
        return None if v in (None, "None", "") else int(float(v))
    except (TypeError, ValueError):
        return None


def _rollout_512(r):
    """The update ran the whole-rollout check, minibatched, on 512 rows: its epoch is 16 steps, so a trip under the old
    cadence (32, or each epoch end) can only land on a multiple of 16 (cold review 2026-12-06: other row counts give
    other epoch lengths, and kl_check 'minibatch' trips anywhere)."""
    try:
        return r.get("kl_check") == "rollout" and float(r.get("minibatched")) == 1.0 and float(r.get("rows")) == 512.0
    except (TypeError, ValueError):
        return False


def update_stats(probe_rows):
    tripped = [r for r in probe_rows if str(r.get("kl_stopped")) in ("1.0", "1", "True", "true")]
    trips = [trip_step(r) for r in tripped if _rollout_512(r)]
    trips = [t for t in trips if t is not None]

    def f(r, k):
        try:
            return float(r.get(k))
        except (TypeError, ValueError):
            return 0.0
    return {"updates": len(probe_rows), "kl_stops": len(trips),
            "kl_stops_not_512_rollout": sum(not _rollout_512(r) for r in tripped),
            "kl_stops_off_cadence": sum(t % CADENCE != 0 for t in trips),
            "updates_rollout_kl_above_0.3": sum(f(r, "approx_kl_rollout") > 0.3 for r in probe_rows),
            "max_minibatch_kl": max([f(r, "approx_kl_mb_max") for r in probe_rows] or [0.0])}


def load_probe(d):
    return [json.loads(l) for l in (d / "probe.jsonl").read_text().splitlines() if l.strip()]


def overlay_kle(d):
    return ((json.loads((d / "overlay.json").read_text()).get("policy") or {}).get("kl_check_every"))


def dry(root, read):
    d = Path(root) / "m1ddry_vis_lat_kle1_s1"
    out = {"mode": "dry", "run": str(d)}
    try:
        read(d, 4 * 256, 1, visible=True)
        out.update(update_stats(load_probe(d)), overlay_kl_check_every=overlay_kle(d))
    except (OSError, ValueError, KeyError, TypeError) as e:
        out["error"] = repr(e)
        print(json.dumps(out, indent=1))
        return 1
    out["effect"] = bool(out["overlay_kl_check_every"] == KLE and out["kl_stops_off_cadence"] >= 1
                         and out["kl_stops_not_512_rollout"] == 0)
    print(json.dumps(out, indent=1))
    return 0 if out["effect"] else 1


def score(root, read):
    out, lasts = {"mode": "score", "seeds": {}}, []
    for s in (1, 2, 3):
        d = Path(root) / f"m1d_vis_lat_kle1_s{s}"
        try:
            r, _ = read(d, 16384, s, visible=True)
            if overlay_kle(d) != KLE:
                raise ValueError(f"overlay lacks kl_check_every {KLE}")
            r.update(update_stats(load_probe(d)))
        except (OSError, ValueError, KeyError, TypeError) as e:
            out["seeds"][s] = {"error": repr(e)}
            continue
        r["pass"] = r["last"] > BAR
        out["seeds"][s] = r
        lasts.append(r["last"])
    out["complete"] = len(lasts) == 3
    out["passing_seeds"] = sum(x > BAR for x in lasts)
    out["control_passes"] = bool(out["complete"] and out["passing_seeds"] >= 2)
    out["next"] = ("the visible control holds: the hidden-cue memory screen may follow (owner's call)"
                   if out["control_passes"] else
                   "the visible control still fails: the KL check's cadence is not the fix" if out["complete"]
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
