"""Reader for the WM2 reference bench (ASS-046 sections 3-4; GOV-037 P1). Applies the registered rules, nothing else.

    python3 tools/devworld/wm_bench_check.py RUNS_ROOT [--prefix wmb] [--out FILE]

For each design (pixel, latent, slots, slotlat) and seed: reads RUNS_ROOT/<prefix>_<design>_s<seed>/bench.json; the
FINAL readout (the highest step, which must equal the run's `steps` and the run must be `done`) against the step-0
readout (the untrained reference U). Writes a JSON verdict and prints it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
EPS = 1e-9   # rates are counts / n: a real difference is at least 1/60, so EPS only absorbs float rounding at a margin (0.85 - 0.65 < 0.20 in floats; CodeRabbit on PR #4, ASS-013 section 51)

DESIGNS = ("pixel", "latent", "slots", "slotlat")
PREFERENCE = ("slotlat", "slots", "latent")


def seed_verdict(rec: dict) -> dict:
    rs = sorted(rec.get("readouts", []), key=lambda r: r["step"])
    if not rec.get("done") or not rs or rs[-1]["step"] != rec.get("steps") or rs[0]["step"] != 0:
        return {"valid": False, "why": "incomplete run"}
    u, f = rs[0], rs[-1]
    P, U = f["d0b_primary"], u["d0b_primary"]
    hid, hid0, vis = f["probe"]["hidden"] or {}, u["probe"]["hidden"] or {}, f["probe"]["visible"] or {}
    raw = u.get("probe_pixels") or {}
    checks = {"I-1 raw pixels read the visible colour >= 0.90": (raw.get("visible") or {}).get("colour_acc", 0) >= 0.90,
              "I-1b raw pixels do not read the hidden colour (<= 0.40)": (raw.get("hidden") or {}).get("colour_acc", 1) <= 0.40}
    if rec["model"] == "latent":
        spread = [t.get("emb_std") for t in rec.get("train_log", []) if "emb_std" in t]
        checks["I-2 embedding spread > 0.1"] = bool(spread) and spread[-1] > 0.1
    if rec["model"] in ("slots", "slotlat"):
        checks["I-3 slots in use >= 2"] = f.get("slots_in_use", 0) >= 2
    valid = all(checks.values())
    physics = P["all"] >= 0.70 - EPS and P["permanence"] >= 0.70 - EPS and P["all"] - U["all"] >= 0.20 - EPS
    holding = (hid.get("colour_acc", 0) >= 0.60 - EPS and hid.get("colour_acc", 0) >= hid0.get("colour_acc", 0) + 0.20 - EPS
               and hid.get("speed_r2", -9) >= 0.30 and hid.get("speed_r2", -9) >= hid0.get("speed_r2", -9) + 0.20)
    step100 = next((r for r in rs if r["step"] == 100), None)
    return {"valid": valid, "checks": checks, "physics": bool(physics), "holding": bool(holding),
            "P": P, "U": U, "hidden": hid, "hidden_step0": hid0, "visible": vis,
            "P_step100": step100["d0b_primary"] if step100 else None, "final_step": f["step"]}


def design_verdict(seeds: dict) -> dict:
    valid = {s: v for s, v in seeds.items() if v["valid"]}
    n = len(valid)
    phys = sum(v["physics"] for v in valid.values())
    hold = sum(v["holding"] for v in valid.values())
    perm = [v["P"]["permanence"] for v in valid.values()]
    return {"valid_seeds": n, "physics_seeds": phys, "holding_seeds": hold,
            "passes": n >= 2 and phys >= 2, "holds": n >= 2 and hold >= 2,
            "mean_P_permanence": round(sum(perm) / len(perm), 3) if perm else None}


def decide(designs: dict) -> dict:
    """ASS-046 section 4's decision rule."""
    passing = [d for d in DESIGNS if designs.get(d, {}).get("passes")]
    cand = [d for d in PREFERENCE if d in passing]
    if not cand:
        note = "pixel passes alone: read step 100 (ASS-046 rule 5)" if "pixel" in passing else "none passes: P1b"
        return {"build": None, "passing": passing, "note": note}
    pick = cand[0]
    for d in cand[1:]:
        if designs[d]["mean_P_permanence"] >= designs[pick]["mean_P_permanence"] + 0.10:
            pick = d
    note = "pixel passes too: compare at step 100 (ASS-046 rule 5)" if "pixel" in passing else ""
    return {"build": pick, "passing": passing, "note": note}


def read(root: str, prefix: str) -> dict:
    out = {"designs": {}, "seeds": {}}
    for d in DESIGNS:
        seeds = {}
        for path in sorted(glob.glob(os.path.join(root, f"{prefix}_{d}_s*", "bench.json"))):
            m = re.search(rf"{prefix}_{d}_s(\d+)/bench.json$", path)
            if not m:
                continue
            with open(path) as fh:
                seeds[int(m.group(1))] = seed_verdict(json.load(fh))
        out["seeds"][d] = seeds
        out["designs"][d] = design_verdict(seeds)
    out["decision"] = decide(out["designs"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="wmb")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = read(a.root, a.prefix)
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
