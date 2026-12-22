"""Re-read saved WM2 bench models with the gap-size permanence rule (ASS-046 section 8.2; owner 2026-12-16: "Fix measure,
re-read").

Why: in the D0b permanence pairs the impossible clip and its novel twin are pixel-identical inside the read window
(ASS-046 8.1), so the share of pairs with gap > 0 counts near-ties. Here permanence must be CONSISTENT (>= 15 of 20
gaps > 0) AND LARGE (mean gap >= 0.10 x the model's own surprise on the novel twin there).

For each run folder (bench.json + model.pt): rebuild the design, load the final weights, read the D0b novel set; rebuild
the UNTRAINED model of the same seed (train() seeds torch before build()) and read it the same way.

    python tools/devworld/wm_bench_reread.py RUNS_ROOT --prefix wmbs --novel D0B.npz --out reread.json [--cpu]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_bench as W  # noqa: E402

PERM_MIN_POSITIVE, PERM_PAIRS, PERM_REL = 15, 20, 0.10
SHARE_BAR, OVER_UNTRAINED = 0.70, 0.20
RUN_NAME = re.compile(r"[a-z0-9]+_s\d+")   # <design>_s<seed>, nothing after (ASS-013 section 51)
EPS = 1e-9   # rates are counts / n: a real difference is at least 1/60, so EPS only absorbs float rounding at a margin (0.85 - 0.65 < 0.20 in floats; CodeRabbit on PR #4, ASS-013 section 51)


def window_means(s, onset):
    return np.array([float(s[i, int(o):min(int(o) + W.WINDOW, s.shape[1])].mean()) for i, o in enumerate(onset)])


def permanence_gap(s_nov, s_imp, onset, events):
    """Gap-size permanence over the permanence pairs. Exact ties are NOT counted as > 0."""
    idx = np.array([i for i, e in enumerate(events) if str(e) == "permanence"])
    nov, imp = window_means(s_nov[idx], onset[idx]), window_means(s_imp[idx], onset[idx])
    gap = imp - nov
    scale = float(np.mean(nov))
    rel = float(np.mean(gap) / scale) if scale > 0 else 0.0
    positive = int((gap > 0).sum())
    return {"pairs": int(len(idx)), "positive": positive, "mean_gap": round(float(np.mean(gap)), 6),
            "scale": round(scale, 6), "rel": round(rel, 4),
            "passes": bool(len(idx) == PERM_PAIRS and positive >= PERM_MIN_POSITIVE and rel >= PERM_REL)}


def read_model(model, nv, dev, seed):
    import torch
    torch.manual_seed(seed)
    s_nov = W.infer(model, nv["novel_possible"], dev)["primary"]
    torch.manual_seed(seed)
    s_imp = W.infer(model, nv["novel_impossible"], dev)["primary"]
    torch.manual_seed(seed)
    s_self = W.infer(model, nv["novel_possible"], dev)["primary"]
    shares = W.voe_rates(s_nov, s_imp, nv["novel_onset"], nv["novel_event"])
    perm = permanence_gap(s_nov, s_imp, nv["novel_onset"], nv["novel_event"])
    aa = permanence_gap(s_nov, s_self, nv["novel_onset"], nv["novel_event"])      # the twin against itself: all ties
    return {"shares": shares, "perm": perm, "aa_positive": aa["positive"], "aa_mean_gap": aa["mean_gap"]}


def seed_verdict(trained, untrained):
    sg = lambda r: (r["shares"]["support"] + r["shares"]["gravity"]) / 2
    checks = {
        "permanence passes (>= 15 of 20 gaps > 0 and rel >= 0.10)": trained["perm"]["passes"],
        "support >= 0.70": trained["shares"]["support"] >= SHARE_BAR - EPS,
        "gravity >= 0.70": trained["shares"]["gravity"] >= SHARE_BAR - EPS,
        "untrained does not pass permanence": not untrained["perm"]["passes"],
        "support/gravity over untrained by >= 0.20": sg(trained) - sg(untrained) >= OVER_UNTRAINED - EPS,
    }
    return {"physics": all(checks.values()), "checks": checks}


def reread_run(run, nv, dev):
    import torch
    with open(os.path.join(run, "bench.json")) as fh:
        rec = json.load(fh)
    if not rec.get("done") or not os.path.exists(os.path.join(run, "model.pt")):
        return {"valid": False, "why": "no final model"}
    seed = int(rec["seed"])
    torch.manual_seed(seed)
    untrained_model = W.build(rec["model"], target=rec.get("target", "colour")).to(dev)
    model = W.build(rec["model"], target=rec.get("target", "colour")).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    tr, un = read_model(model, nv, dev, seed), read_model(untrained_model, nv, dev, seed)
    final = rec["readouts"][-1]["d0b_primary"]
    inst = {"A/A gives no positive gap": tr["aa_positive"] == 0 and un["aa_positive"] == 0,
            "support/gravity shares match the run's final readout within 0.05":
                abs(tr["shares"]["support"] - final["support"]) <= 0.05
                and abs(tr["shares"]["gravity"] - final["gravity"]) <= 0.05}
    out = {"valid": all(inst.values()), "instrument": inst, "model": rec["model"], "seed": seed,
           "trained": tr, "untrained": un, "run_final_shares": final}
    if out["valid"]:
        out.update(seed_verdict(tr, un))
    return out


def design_verdicts(seeds):
    designs = {}
    for name, ss in seeds.items():
        valid = [v for v in ss.values() if v.get("valid")]
        phys = [v for v in valid if v.get("physics")]
        designs[name] = {"valid_seeds": len(valid), "physics_seeds": len(phys),
                         "passes": len(valid) >= 2 and len(phys) >= 2,
                         "mean_perm_rel": round(float(np.mean([v["trained"]["perm"]["rel"] for v in valid])), 4)
                         if valid else None}
    passing = [d for d in ("slotlat", "slots", "latent", "pixel") if designs.get(d, {}).get("passes")]
    return designs, passing


def main() -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_root")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--novel", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: refuse to overwrite")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    b = np.load(a.novel)
    nv = {"novel_possible": b["probe_possible"], "novel_impossible": b["probe_impossible"],
          "novel_event": b["probe_event"], "novel_onset": b["probe_onset"]}
    seeds = {}
    for run in sorted(glob.glob(os.path.join(a.runs_root, f"{a.prefix}_*_s[0-9]*"))):
        base = os.path.basename(run)[len(a.prefix) + 1:]
        if not RUN_NAME.fullmatch(base):               # kept folders (_requeued_, _oom_, _interrupted_...): not runs
            continue
        name, s = base.rsplit("_s", 1)
        r = reread_run(run, nv, dev)
        seeds.setdefault(name, {})[s] = r
        print(json.dumps({"run": os.path.basename(run), "valid": r.get("valid"), "physics": r.get("physics"),
                          "perm": r.get("trained", {}).get("perm")}), flush=True)
    designs, passing = design_verdicts(seeds)
    res = {"rule": "ASS-046 8.2", "prefix": a.prefix, "seeds": seeds, "designs": designs, "passing": passing,
           "build_candidate": passing[0] if passing else None}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"designs": designs, "passing": passing}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
