#!/usr/bin/env python3
"""Reader for GOV-036 L2 (owner 2026-12-10: "Follow through with the L0-L4 plan"): does SkyBot with a working memory
(`policy.memory: lstm`, arch `hybrid`, forced walk, feed off) learn the hidden forced maze at 65,536 decisions per stream?
Run checks are forced_check.read_run's; this adds the switch's EFFECT counter: every PPO record in probe.jsonl must name
`memory` `lstm` with at least one chunk.

  visible  `vis_lat_lstm` seed 1: last tenth above +0.5 (exit 1 otherwise: the screen does not run).
  screen   `hid_lat_lstm` seeds 1-3. A seed is favourable when its last tenth is above +0.5 (the reference's bar, ASS-043
           9.1; every memory-less arm so far sits at chance). 2 or 3 of 3 favourable: L2 passes (exit 0 either way).

    python3 l2_check.py <runs root> {visible|screen} --prefix l2 [--budget 65536]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forced_check import read_run

HID, VIS = "hid_lat_lstm", "vis_lat_lstm"
BAR = 0.5


def memory_of(directory: Path) -> int:
    rows = [json.loads(line) for line in (directory / "probe.jsonl").read_text().splitlines() if line.strip()]
    if not rows or any(r.get("memory") != "lstm" or float(r.get("mem_chunks", 0)) < 1 for r in rows):
        raise ValueError(f"memory not lstm (with chunks) in every PPO record: {directory}")
    return len(rows)


def run(root: Path, prefix: str, arm: str, seed: int, budget: int):
    directory = root / f"{prefix}_{arm}_s{seed}"
    n = memory_of(directory)
    tenths, _ = read_run(directory, budget, seed, visible=arm.startswith("vis"))
    return tenths, n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("visible", "screen"))
    p.add_argument("--prefix", required=True)
    p.add_argument("--budget", type=int, default=65536)
    a = p.parse_args(argv)
    if a.phase == "visible":
        t, n = run(a.root, a.prefix, VIS, 1, a.budget)
        print(json.dumps({"phase": "visible", "last": t["last"], "first": t.get("first"), "ppo_records": n}))
        return int(t["last"] <= BAR)
    res = {}
    for seed in (1, 2, 3):
        t, n = run(a.root, a.prefix, HID, seed, a.budget)
        res[seed] = {"last": t["last"], "first": t.get("first"), "ppo_records": n}
    wins = sum(r["last"] > BAR for r in res.values())
    print(json.dumps({"phase": "screen", "results": res, "favourable_seeds": wins,
                      "verdict": "PASS" if wins >= 2 else "FAIL"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
