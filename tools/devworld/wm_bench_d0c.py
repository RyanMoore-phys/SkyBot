"""D0c: solidity against a never-watched possible twin (ASS-046 9.7; owner 2026-12-17: "Yes please do this, follow your
recommended").

D0's plain solidity rate cannot be read: the UNTRAINED model already scores 1.00 (ASS-046 9.6). D0c re-scores saved
bench models on a probe-only set whose "possible" slot holds the solidity NOVEL clip (the wall is a hinged flap the ball
swings open: possible, never watched) and whose "impossible" slot holds the impossible clip (the ball passes through the
solid wall). No training; the same window as every bench readout (W.WINDOW frames from the onset).

Per run (bench.json + model.pt): the trained model and the UNTRAINED model of the same seed (train() seeds torch
before build()), each read on the set; an A/A (the novel clip against itself) must give no positive gap.
Seed rule P-D0c: share of the 20 pairs with impossible > novel >= 0.70 AND >= 0.20 over the untrained model.

    python tools/devworld/wm_bench_d0c.py RUNS_ROOT --prefixes wmb,wmbs,wmbk16,wmbc --model slots --clips D0C.npz \
        --out d0c.json [--cpu]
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
from wm_bench_reread import window_means  # noqa: E402

SHARE_BAR, OVER_UNTRAINED = 0.70, 0.20
EPS = 1e-9   # rates are counts / n: a real difference is at least 1/60, so EPS only absorbs float rounding at a margin (0.85 - 0.65 < 0.20 in floats; CodeRabbit on PR #4, ASS-013 section 51)


def read(model, cl, dev, seed):
    import torch
    out = {}
    for key, frames in (("nov", cl["possible"]), ("imp", cl["impossible"]), ("self", cl["possible"])):
        torch.manual_seed(seed)
        out[key] = window_means(W.infer(model, frames, dev)["primary"], cl["onset"])
    gap, aa = out["imp"] - out["nov"], out["self"] - out["nov"]
    scale = float(np.mean(out["nov"]))
    return {"pairs": int(len(gap)), "n_pos": int((gap > 0).sum()), "share": round(float(np.mean(gap > 0)), 3), "mean_gap": round(float(np.mean(gap)), 6),
            "scale": round(scale, 6), "rel": round(float(np.mean(gap) / scale), 4) if scale > 0 else 0.0,
            "aa_positive": int((aa > 0).sum())}


def passes_rule(tr: dict, un: dict) -> bool:
    """P-D0c on COUNTS (the share is rounded for the record; CodeRabbit, PR #4 2nd review): n_pos / n >= 0.70 and
    (n_pos - n_pos untrained) / n >= 0.20, by integer cross-multiplication."""
    n = tr["pairs"]
    return bool(100 * tr["n_pos"] >= round(100 * SHARE_BAR) * n
                and 100 * (tr["n_pos"] - un["n_pos"]) >= round(100 * OVER_UNTRAINED) * n)


def score_run(run, cl, dev):
    import torch
    with open(os.path.join(run, "bench.json")) as fh:
        rec = json.load(fh)
    if not rec.get("done") or not os.path.exists(os.path.join(run, "model.pt")):
        return {"valid": False, "why": "no final model"}
    seed, tgt = int(rec["seed"]), rec.get("target", "colour")
    torch.manual_seed(seed)
    untrained = W.build(rec["model"], target=tgt).to(dev)
    model = W.build(rec["model"], target=tgt).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location=dev))
    tr, un = read(model, cl, dev, seed), read(untrained, cl, dev, seed)
    plain = {k: rec["readouts"][i]["voe_primary"].get("solidity") for k, i in (("untrained", 0), ("trained", -1))}
    valid = tr["aa_positive"] == 0 and un["aa_positive"] == 0
    out = {"valid": valid, "model": rec["model"], "seed": seed, "target": tgt, "trained": tr, "untrained": un,
           "plain_d0_solidity": plain}
    if valid:
        out["passes"] = passes_rule(tr, un)
    return out


def main() -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_root")
    ap.add_argument("--prefixes", required=True)
    ap.add_argument("--model", default="slots")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: refuse to overwrite")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    z = np.load(a.clips)
    assert set(map(str, z["probe_event"])) == {"solidity"}, set(z["probe_event"])
    cl = {"possible": z["probe_possible"], "impossible": z["probe_impossible"], "onset": z["probe_onset"]}
    res = {"rule": "ASS-046 9.7 P-D0c", "clips": os.path.basename(a.clips), "waves": {}}
    for pfx in a.prefixes.split(","):
        for run in sorted(r for r in glob.glob(os.path.join(a.runs_root, f"{pfx}_{a.model}_s*"))
                          if re.fullmatch(r"\d+", os.path.basename(r).rsplit("_s", 1)[1])):   # seeds >= 10 too; no kept folders
            r = score_run(run, cl, dev)
            res["waves"].setdefault(pfx, {})[os.path.basename(run).rsplit("_s", 1)[1]] = r
            print(json.dumps({"run": os.path.basename(run), "valid": r.get("valid"), "passes": r.get("passes"),
                              "share": r.get("trained", {}).get("share"),
                              "untrained": r.get("untrained", {}).get("share")}), flush=True)
    for pfx, ss in res["waves"].items():
        v = [r for r in ss.values() if r.get("valid")]
        res.setdefault("summary", {})[pfx] = {"valid": len(v), "passing": sum(bool(r.get("passes")) for r in v)}
    c = res.get("summary", {}).get("wmbc", {})
    res["verdict_P_D0c"] = bool(c.get("valid", 0) >= 2 and c.get("passing", 0) >= 2)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({"summary": res.get("summary"), "verdict_P_D0c": res["verdict_P_D0c"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
