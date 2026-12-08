#!/usr/bin/env python3
"""D0's reader (GOV-035 stage D0; ASS-044, registered before any run; owner 2026-12-06: "keep building D0").

    python3 tools/devworld/d0_check.py RUNS_ROOT dry     # runs/d0dry_watch_s1 (4 segments): the probe runs end to end
    python3 tools/devworld/d0_check.py RUNS_ROOT score   # runs/d0_watch_s{1,2,3} (16,384 decisions): the reading

Each run directory holds voe_probe.json (the kept, trained brain) and voe_probe_untrained.json (the same architecture
and seed, never trained), from tools/devworld/voe_probe.py.

VALID (both modes): both probes read all PAIRS (100) held-out pairs; the trained probe restored the world model; and the
INSTRUMENT holds. The pairs are the same until their onset, so the trained model's pre-onset gap (all events, mean) is
within PRE_TOL = 0.02 nats of 0.
DRY EFFECT: the run is valid (the watch world, the kept brain and both probes work end to end).
REGISTERED READING (score): the world model EXPECTS PHYSICS if, in at least 2 of 3 seeds:
- the trained VoE rate (share of pairs more surprising when impossible, all events) is at least RATE_BAR = 0.70; AND
- it exceeds the same seed's untrained rate by at least LIFT_BAR = 0.20.
DESCRIPTIVE: per event, trained and untrained VoE rates and mean gaps, and the pixel-change baseline's rate (how much
low-level motion alone would explain).
Exit 0 when every run read is valid, 1 otherwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PAIRS = 100
PRE_TOL = 0.02
RATE_BAR = 0.70
LIFT_BAR = 0.20


def read_run(d: Path) -> dict:
    tr = json.loads((d / "voe_probe.json").read_text())
    un = json.loads((d / "voe_probe_untrained.json").read_text())
    if tr.get("pairs") != PAIRS or un.get("pairs") != PAIRS:
        raise ValueError(f"pairs {tr.get('pairs')} / {un.get('pairs')}, want {PAIRS}")
    if "world_model" not in (tr.get("restored") or []):
        raise ValueError("the trained probe did not restore the world model")
    pre = tr["summary"]["all"].get("pre_onset_gap")
    if pre is None or abs(pre) > PRE_TOL:
        raise ValueError(f"instrument: pre-onset gap {pre} outside +-{PRE_TOL}")
    events = {ev: {"trained_rate": v["voe_rate"], "untrained_rate": un["summary"][ev]["voe_rate"],
                   "trained_gap": v["mean_gap"], "untrained_gap": un["summary"][ev]["mean_gap"],
                   "pixel_rate": v["pixel_voe_rate"]}
              for ev, v in tr["summary"].items()}
    a = events["all"]
    return {"trained_rate": a["trained_rate"], "untrained_rate": a["untrained_rate"],
            "lift": round(a["trained_rate"] - a["untrained_rate"], 3), "pre_onset_gap": pre, "events": events}


def dry(root) -> int:
    d = Path(root) / "d0dry_watch_s1"
    try:
        r = read_run(d)
        out = {"mode": "dry", "run": str(d), "effect": True, **r}
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        out = {"mode": "dry", "run": str(d), "effect": False, "error": repr(e)}
    print(json.dumps(out, indent=1))
    return 0 if out["effect"] else 1


def score(root) -> int:
    out, ok = {"mode": "score", "seeds": {}}, True
    passing = 0
    for s in (1, 2, 3):
        d = Path(root) / f"d0_watch_s{s}"
        try:
            r = read_run(d)
            r["pass"] = bool(r["trained_rate"] >= RATE_BAR and r["lift"] >= LIFT_BAR)
            passing += r["pass"]
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            r = {"error": repr(e)}
            ok = False
        out["seeds"][s] = r
    out.update(complete=ok, passing_seeds=passing, expects_physics=bool(ok and passing >= 2))
    out["next"] = ("D0 met at screen level: claim at 5 seeds, then D1 when S0 holds (owner's call)" if out["expects_physics"]
                   else "D0 not met: the world model does not separate impossible from possible events" if ok else "incomplete")
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("dry", "score"):
        print(__doc__)
        sys.exit(2)
    sys.exit((dry if sys.argv[2] == "dry" else score)(sys.argv[1]))
