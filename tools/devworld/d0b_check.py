#!/usr/bin/env python3
"""D0b reader (ASS-045; owner 2026-12-15: "Okay follow you recommended 1-5 in order", step 4): is D0's surprise at
impossible events physics, or only surprise at the never-seen?

    python3 tools/devworld/d0b_check.py RUNS_ROOT [--prefix d0] [--seeds 1 2 3]

Reads each kept D0 brain's probes on the two control clip sets (tools/devworld/d0_watch.sbatch MODE=probe):
  voe_probe_d0b.json            trained brain; possible slot = NOVEL clip, impossible slot = impossible clip
  voe_probe_untrained_d0b.json  the same architecture and seed, untrained
  voe_probe_d0baa.json          trained brain; the same NOVEL clip in both slots (A/A: the probe's own noise)
A pair's gap is impossible minus novel surprise over the window from the onset (voe_probe.pair_gap). Per seed:
  P = trained physics rate (share of the 60 triplets with gap > 0), U = untrained rate, A = trained A/A rate.
VALID only if every probe read 60 pairs on its own clip set and each trained probe restored the world model.
REGISTERED READING (ASS-045 section 3, written before any probe):
  a seed EXPECTS PHYSICS if P >= 0.70 AND P - U >= 0.20 AND P - A >= 0.20;
  a seed shows NOVELTY ONLY if P <= 0.60.
  EXPECTS PHYSICS BEYOND NOVELTY: at least 2 of 3 seeds expect physics. NOVELTY EXPLAINS D0: at least 2 of 3 novelty
  only. Otherwise INCONCLUSIVE.
DESCRIPTIVE: per event P, U, A and mean gaps.
Prints JSON; exit 0 when complete, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAIRS, BAR, LIFT, NOVELTY_MAX = 60, 0.70, 0.20, 0.60
EPS = 1e-9   # rates are counts / n: a real difference is at least 1/60, so EPS only absorbs float rounding at a margin (0.85 - 0.65 < 0.20 in floats; CodeRabbit on PR #4, ASS-013 section 51)
FILES = {"P": ("voe_probe_d0b.json", "d0b_clips", False), "U": ("voe_probe_untrained_d0b.json", "d0b_clips", True),
         "A": ("voe_probe_d0baa.json", "d0baa_clips", False)}


def read_probe(path: Path, clips_tag: str, untrained: bool) -> dict:
    r = json.loads(path.read_text())
    if int(r.get("pairs", 0)) != PAIRS or bool(r.get("untrained")) != untrained:
        raise ValueError(f"{path}: {r.get('pairs')} pairs, untrained={r.get('untrained')}")
    if clips_tag not in str(r.get("clips") or ""):
        raise ValueError(f"{path}: probed clip set {r.get('clips')!r}, expected a {clips_tag} set")
    if not untrained and "world_model" not in (r.get("restored") or []):
        raise ValueError(f"{path}: world model not restored")
    return r["summary"]


def seed_read(d: Path) -> dict:
    s = {k: read_probe(d / f, tag, u) for k, (f, tag, u) in FILES.items()}
    P, U, A = (s[k]["all"]["voe_rate"] for k in "PUA")
    events = sorted(e for e in s["P"] if e != "all")
    return {"P": P, "U": U, "A": A, "physics": bool(P >= BAR - EPS and P - U >= LIFT - EPS and P - A >= LIFT - EPS),
            "novelty_only": bool(P <= NOVELTY_MAX + EPS),
            "events": {e: {k: s[k][e]["voe_rate"] for k in "PUA"} | {"gap": s["P"][e]["mean_gap"],
                                                                    "aa_gap": s["A"][e]["mean_gap"]} for e in events}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--prefix", default="d0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    try:
        seeds = {s: seed_read(a.root / f"{a.prefix}_watch_s{s}") for s in a.seeds}
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"complete": False, "error": str(e)}))
        return 1
    phys = sum(v["physics"] for v in seeds.values())
    nov = sum(v["novelty_only"] for v in seeds.values())
    verdict = ("EXPECTS PHYSICS BEYOND NOVELTY" if phys >= 2 else "NOVELTY EXPLAINS D0" if nov >= 2 else "INCONCLUSIVE")
    print(json.dumps({"complete": True, "seeds": seeds, "physics_seeds": phys, "novelty_seeds": nov, "verdict": verdict},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
