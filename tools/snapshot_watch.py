#!/usr/bin/env python3
"""Blocks C and D of GOV-027 section 4 for every daily snapshot the continuous run pushes to the CPU node (owner, 2026-11-09:
"Build all four node2 blocks and queue them"). Run by tools/node_queue.py as a `watch` item; evaluation only.

    python tools/snapshot_watch.py --snapshots DIR --out DIR --frames NAME=FILE.npz ... [--until-day 7]
                                   [--games cartpole,frozenlake] [--seeds 1] [--segs 2] [--attempts 2] [--settle 600]

Each call scores every part that is due, rewrites OUT/series.{md,json}, and exits:
  0  every day up to --until-day has arrived, and every part of every day is final or given up (the watch is complete)
  3  something is still to come (a day, a frame set, a retry)
PARTS of a day: one battery per frame set (OUT/C/day_NN_<set>.json, tools/snapshot_battery.py, anchored to day 1 and to the day
before) and one transfer leg per game and seed (OUT/D/day_NN/<game>_s<seed>/, tools/snapshot_transfer.py), against a fresh brain
of the SAME size, run once per size, game and seed (OUT/D/fresh_<size>/<game>_s<seed>/).
RULES (review of 2026-11-09, GOV-027 section 7.2):
  - a part that fails is retried at later calls, at most --attempts times (`<part>.attempts`), then given up: a failing part can
    never stop the parts or days after it, and the watch completes only once every part has had all its attempts;
  - a frame set whose file is not there yet leaves its parts pending (rc 3), never silently skipped;
  - a day is read only once its three files (world_model.pt, its architecture record, scale.json) have kept the same size and
    modification time for --settle seconds of THIS watcher's clock (rsync copies the source's mtimes, so file age proves nothing);
  - a day whose world_model.pt changes after it was scored (a re-push) has its results set aside (`*.stale_<time>`) and is
    scored again.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEED = ("logs/checkpoints/world_model.pt", "logs/checkpoints/world_model_arch.json", "scale.json")


def stamp(d):
    parts = []
    for f in NEED:
        st = os.stat(os.path.join(d, f))
        parts.append(f"{st.st_size}:{st.st_mtime_ns}")
    return "|".join(parts)


def final(path):
    try:
        return "seconds" in json.load(open(path))
    except (OSError, ValueError):
        return False


def attempts(path):
    try:
        return int(open(path + ".attempts").read().strip() or 0)
    except (OSError, ValueError):
        return 0


def settled_part(path, tries):
    """Final, or given up after all its attempts."""
    return final(path) or attempts(path) >= tries


def call(cmd, log):
    with open(log, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {' '.join(cmd)}\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)


def attempt(cmd, log, done_path, tries):
    """Run one part unless it is final or has used its attempts; True when it is final afterwards."""
    if settled_part(done_path, tries):
        return final(done_path)
    call(cmd, log)
    if not final(done_path):
        # a part can fail before it makes its own directory (found by contract E, 2026-11-09: the watcher crashed here)
        os.makedirs(os.path.dirname(done_path) or ".", exist_ok=True)
        n = attempts(done_path) + 1        # read BEFORE opening for write: "w" empties the file (contract E caught this)
        with open(done_path + ".attempts", "w") as f:
            f.write(str(n))
    return final(done_path)


def size_key(scale_path):
    try:
        dims = json.load(open(scale_path)).get("dims", {})
        return "x".join(str(dims.get(k)) for k in ("det", "stoch", "classes", "encoder"))
    except (OSError, ValueError, AttributeError):
        return "unknown"


def ready_days(snapshots, out, settle, clock=time.time):
    """Days whose files have been stable for `settle` seconds of this watcher's clock; a changed day is invalidated."""
    path = os.path.join(out, "stamps.json")
    try:
        led = json.load(open(path))
    except (OSError, ValueError):
        led = {}
    ready = []
    for d in sorted(glob.glob(os.path.join(snapshots, "day_[0-9][0-9]"))):
        if not all(os.path.isfile(os.path.join(d, f)) for f in NEED):
            continue
        day = int(re.search(r"day_(\d+)$", d).group(1))
        key, st = f"{day:02d}", stamp(d)
        rec = led.get(key)
        if rec is None or rec["stamp"] != st:
            if rec is not None and rec.get("scored"):
                invalidate(out, day)
            led[key] = {"stamp": st, "first_seen": clock(), "scored": False}
            continue
        if clock() - rec["first_seen"] >= settle:
            rec["scored"] = True
            ready.append((day, d))
    with open(path + ".tmp", "w") as f:
        json.dump(led, f, indent=1)
    os.replace(path + ".tmp", path)
    return ready


def invalidate(out, day):
    tag = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    for p in glob.glob(os.path.join(out, "C", f"day_{day:02d}_*")) + [os.path.join(out, "D", f"day_{day:02d}")]:
        if os.path.exists(p) and ".stale_" not in p:
            os.replace(p, f"{p}.stale_{tag}")


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def series(out, frames, games, seeds):
    rows = {}
    for p in sorted(glob.glob(os.path.join(out, "C", "day_*_*.json"))):
        m = re.search(r"day_(\d+)_(.+)\.json$", os.path.basename(p))
        if not m or m.group(2) not in frames:
            continue
        try:
            c = json.load(open(p))
        except (OSError, ValueError):
            continue
        r = rows.setdefault(int(m.group(1)), {"day": int(m.group(1)), "sets": {}, "gym": {}})
        if isinstance(c.get("rel_dist_anchor"), float):
            r["rel_dist_anchor"] = c["rel_dist_anchor"]
        if isinstance(c.get("rel_dist_prev"), float):
            r["rel_dist_prev"] = c["rel_dist_prev"]
        s = c.get("sets", {}).get(m.group(2), {})
        r["sets"][m.group(2)] = {"recon": g(s, "loss", "no_proprio", "reconstruction"),
                                 "recon_proprio": g(s, "loss", "with_proprio", "reconstruction"),
                                 "ol_rel_copy": g(s, "calibration", "C1_rel_copy"), "sampled_mse": g(s, "calibration", "C2_sampled_mse"),
                                 "dispersion": g(s, "calibration", "C4_dispersion"), "z_info": g(s, "calibration", "z_info"),
                                 "dormant": g(s, "plasticity", "dormant_frac"), "srank": g(s, "plasticity", "srank")}
    for p in sorted(glob.glob(os.path.join(out, "D", "day_[0-9][0-9]"))):
        day = int(re.search(r"day_(\d+)$", p).group(1))
        r = rows.setdefault(day, {"day": day, "sets": {}, "gym": {}})
        for game in games:
            snap, fresh = [], []
            for s in seeds:
                try:
                    x = json.load(open(os.path.join(p, f"{game}_s{s}", "result.json")))
                    f = json.load(open(os.path.join(out, "D", f"fresh_{x.get('size_key', 'unknown')}", f"{game}_s{s}", "result.json")))
                    snap.append(x)
                    fresh.append(f)
                except (OSError, ValueError):
                    pass
            if snap:
                mean = lambda xs: sum(xs) / len(xs)          # noqa: E731
                v = {"first_snap": mean([x["first"] for x in snap]), "end_snap": mean([x["end"] for x in snap]),
                     "first_fresh": mean([x["first"] for x in fresh]), "end_fresh": mean([x["end"] for x in fresh]), "seeds": len(snap)}
                v["end_over_fresh"] = v["end_snap"] / max(v["end_fresh"], 1e-12)
                r["gym"][game] = v
    rows = [rows[k] for k in sorted(rows)]
    f = lambda x: "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))   # noqa: E731
    L = ["# Daily snapshot battery (GOV-027 section 4, blocks C and D)", "",
         "Evaluation only, on the CPU node. Fixed frames: the same windows every day. Gym: one leg from pixels at the brain's size; "
         "`end/fresh` < 1 = the day's world model ends the leg better than a fresh brain of the same size.", ""]
    for name in frames:
        L += [f"## Frames: {name}", "", "| day | recon | recon (body senses) | open-loop / copy | sampled MSE | dispersion | z-info | dormant | rank | moved since day 1 | since the day before |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            s = r["sets"].get(name, {})
            L.append(f"| {r['day']} | {f(s.get('recon'))} | {f(s.get('recon_proprio'))} | {f(s.get('ol_rel_copy'))} | {f(s.get('sampled_mse'))} | "
                     f"{f(s.get('dispersion'))} | {f(s.get('z_info'))} | {f(s.get('dormant'))} | {f(s.get('srank'))} | "
                     f"{f(r.get('rel_dist_anchor'))} | {f(r.get('rel_dist_prev'))} |")
        L.append("")
    L += ["## Gym transfer", "", "| day | game | first (snapshot / fresh) | end (snapshot / fresh) | end / fresh |", "|---|---|---|---|---|"]
    for r in rows:
        for game, v in r["gym"].items():
            L.append(f"| {r['day']} | {game} | {f(v['first_snap'])} / {f(v['first_fresh'])} | {f(v['end_snap'])} / {f(v['end_fresh'])} | "
                     f"{f(v['end_over_fresh'])} |")
    with open(os.path.join(out, "series.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    with open(os.path.join(out, "series.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    return rows


def main(argv=None, clock=time.time):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", action="append", default=[], help="NAME=FILE.npz (repeatable; a file not there yet stays pending)")
    ap.add_argument("--until-day", type=int, default=7)
    ap.add_argument("--games", default="cartpole,frozenlake")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--segs", type=int, default=2)
    ap.add_argument("--settle", type=float, default=600.0)
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--py", default=sys.executable)
    a = ap.parse_args(argv)
    frames = dict(x.split("=", 1) for x in a.frames)
    games = [x for x in a.games.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    for sub in ("C", "D", "logs"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    have = ready_days(a.snapshots, a.out, a.settle, clock)
    by_day = dict(have)
    open_parts = 0
    for day, d in have:
        log = os.path.join(a.out, "logs", f"day_{day:02d}.log")
        for name, path in frames.items():
            cj = os.path.join(a.out, "C", f"day_{day:02d}_{name}.json")
            if not os.path.isfile(path):
                open_parts += not settled_part(cj, a.attempts)
                continue
            cmd = [a.py, os.path.join(ROOT, "tools/snapshot_battery.py"), "--snapshot", d, "--out", cj, "--frames", f"{name}={path}"]
            first = min(by_day)
            if first != day:
                cmd += ["--anchor", by_day[first]]
            if day - 1 in by_day:
                cmd += ["--prev", by_day[day - 1]]
            attempt(cmd, log, cj, a.attempts)
            open_parts += not settled_part(cj, a.attempts)
        sk = size_key(os.path.join(d, "scale.json"))
        for game in games:
            for s in seeds:
                for sub, snap in ((f"fresh_{sk}", None), (f"day_{day:02d}", d)):
                    o = os.path.join(a.out, "D", sub, f"{game}_s{s}")
                    cmd = [a.py, os.path.join(ROOT, "tools/snapshot_transfer.py"), "--game", game, "--seed", str(s), "--out", o,
                           "--segs", str(a.segs), "--scale", os.path.join(d, "scale.json"), "--size-key", sk]
                    if snap:
                        cmd += ["--snapshot", snap]
                    attempt(cmd, log, os.path.join(o, "result.json"), a.attempts)
                    open_parts += not settled_part(os.path.join(o, "result.json"), a.attempts)
    series(a.out, list(frames), games, seeds)
    all_days = all(dd in by_day for dd in range(1, a.until_day + 1))
    return 0 if (all_days and open_parts == 0) else 3


if __name__ == "__main__":
    sys.exit(main())
