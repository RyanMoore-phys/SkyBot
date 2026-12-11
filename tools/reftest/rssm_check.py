#!/usr/bin/env python3
"""Reader for the latent-only diagnostic (ASS-043 section 8; owner 2026-12-08: "go ahead with the one-switch diagnostic
after the python check"). Same maze, tree, budget and `replace` feed as section 7; ONE difference: `policy.arch: rssm`
(the policy reads the world model's latent alone, no CNN of its own). Run checks are forced_check.read_run's; this adds the
switch's EFFECT counter: every PPO record in probe.jsonl must name the arch the arm asked for.

  dry      1,024 decisions: vis and hid `rssm` arms, seed 1. Exit 0 when complete, arch effective, outcomes reachable.
  visible  `vis_lat_fpreplace_rssm` seed 1: last tenth above +0.5 (exit 1 otherwise: interpretation stops).
  screen   `hid_lat_fpreplace_rssm` seeds 1-3 against section 7.2's `hid_lat_fpreplace` (hybrid) of the same seed.
           A seed is favourable when rssm > +0.3 AND rssm - hybrid > section 7.2's twin spread (largest |twin - off|).

    python3 rssm_check.py <runs root> {dry|visible|screen} --prefix m1rs [--ref-prefix m1fx]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forced_check import read_run

HID, VIS = "hid_lat_fpreplace_rssm", "vis_lat_fpreplace_rssm"


def arch_of(directory: Path, want: str) -> int:
    rows = [json.loads(line) for line in (directory / "probe.jsonl").read_text().splitlines() if line.strip()]
    if not rows or any(r.get("arch") != want for r in rows):
        raise ValueError(f"arch not {want!r} in every PPO record: {directory}")
    return len(rows)


def run(root: Path, prefix: str, arm: str, seed: int, budget: int, arch: str):
    directory = root / f"{prefix}_{arm}_s{seed}"
    n = arch_of(directory, arch)
    tenths, outcomes = read_run(directory, budget, seed, replace=True, visible=arm.startswith("vis"))
    return tenths, outcomes, n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("dry", "visible", "screen"))
    p.add_argument("--prefix", required=True)
    p.add_argument("--ref-prefix", default="m1fx")
    a = p.parse_args(argv)
    if a.phase == "dry":
        out = {}
        for arm in (VIS, HID):
            t, r, n = run(a.root, a.prefix, arm, 1, 1024, "rssm")
            if set(r) != {-1, 1}:
                raise ValueError(f"unreachable dry outcome in {arm}")
            out[arm] = {"last": t["last"], "ppo_records": n}
        print(json.dumps({"phase": "dry", "arch_effective": True, "results": out}, indent=2))
        return 0
    if a.phase == "visible":
        t, _, n = run(a.root, a.prefix, VIS, 1, 16384, "rssm")
        print(json.dumps({"phase": "visible", "last": t["last"], "first": t.get("first"), "ppo_records": n}))
        return int(t["last"] <= 0.5)
    results, spread = {}, 0.0
    for seed in (1, 2, 3):
        t, _, _ = run(a.root, a.prefix, HID, seed, 16384, "rssm")
        hy, _ = read_run(a.root / f"{a.ref_prefix}_hid_lat_fpreplace_s{seed}", 16384, seed, replace=True)
        base, _ = read_run(a.root / f"{a.ref_prefix}_hid_lat_s{seed}", 16384, seed)
        twin, _ = read_run(a.root / f"{a.ref_prefix}_hid_lat_aa_s{seed + 1000}", 16384, seed + 1000)
        spread = max(spread, abs(twin["last"] - base["last"]))
        results[seed] = {"rssm": t["last"], "hybrid": hy["last"]}
    wins = sum(r["rssm"] > 0.3 and round(r["rssm"] - r["hybrid"], 3) > round(spread, 3) for r in results.values())
    print(json.dumps({"phase": "screen", "results": results, "spread": round(spread, 3), "favourable_seeds": wins},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
