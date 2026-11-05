"""Reads the portability waves (tools/portability_wave.py) into one report (ASS-029 Result 4, ASS-030 Results).
Reads result.json files only; writes OUT.json and OUT.md.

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
                                       for g in ("cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi")}}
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
                    "wm_frames_per_leg": med([l.get("wm_frames_trained") for l in legs])}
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
        lines += ["## Replication of ASS-029 on `main`", "", "```", json.dumps(rep["replicate"], indent=1, default=str), "```", ""]
    if rep.get("forget"):
        lines += ["## Forgetting arms (ASS-030)", "", "| arm | seeds | retention (recon) | retention (dynamics) | legs learning | s / leg | memory |",
                  "|---|---|---|---|---|---|---|"]
        for arm, v in rep["forget"].items():
            m = v.get("memory_last_leg") or {}
            mem = (f"{m.get('chunks')} chunks, {m.get('bytes_per_frame')} B/frame, evicted {m.get('store_evicted')}, mixed {m.get('mixed_rows')}"
                   + (f", latent {m.get('latent_chunks')}" if "latent_chunks" in m else "")) if m else "off"
            lines.append(f"| {arm} | {v['seeds']} | {v['mean_retention_recon']} | {v['mean_retention_dyn']} | {v['legs_learning']} | "
                         f"{v['seconds_per_leg']} | {mem} |")
        lines += ["", "```", json.dumps(rep["forget"], indent=1, default=str), "```"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate")
    ap.add_argument("--forget")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if a.replicate:
        rep["replicate"] = replicate(a.replicate)
    if a.forget:
        rep["forget"] = forget(a.forget)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    with open(a.out + ".md", "w") as f:
        f.write(md(rep))
    print(md(rep)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
