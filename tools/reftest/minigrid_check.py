#!/usr/bin/env python3
"""GOV-036 L5a reader: does the reference PPO with a memory learn MiniGrid Memory S7 where the same learner without one
cannot? (owner 2026-12-15: "Okay follow you recommended 1-5 in order", step 3; reference first, GOV-034 rule.)

    python3 tools/reftest/minigrid_check.py RUNS_ROOT --prefix mg --steps N

Runs (tools/reftest/ppo_minigrid.sbatch): <prefix>_lstm_s{1,2,3} and <prefix>_none_s{1,2,3}. An episode SUCCEEDS when
its return is above 0 (MiniGrid pays 1 - 0.9 * steps/max_steps for reaching the matching object, 0 otherwise). Per run
the episodes are cut into tenths in file order; the score is the success rate of the last tenth.
COMPLETE: every run's summary.json names its memory and reached N steps, with at least 100 episodes.
REGISTERED READING (GOV-036 L5a, written before the full runs):
  VALID only if every `none` run's last-tenth success is at most 0.65: a memory-less agent picks the right object about
    half the time, so a higher rate means the cue leaks to the choice and the env does not test memory.
  LEARNS: the `lstm` last-tenth success is at least 0.90 in at least 2 of 3 seeds. Then SkyBot runs this rung beside it.
  DOES NOT LEARN (valid, 0-1 of 3): the rung is beyond the reference at this budget; SkyBot does not run it yet (owner).
DESCRIPTIVE: per run the tenths, the first tenth at or above 0.90 and the step it ends at.
Prints JSON; exit 0 when complete, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

VALID_MAX, LEARN_BAR, MIN_EPISODES = 0.65, 0.90, 100


def read_run(d: Path, memory: str, steps: int) -> dict:
    s = json.loads((d / "summary.json").read_text())
    # ppo_ref's memory-less path writes no "memory" key (kept byte-identical to R0); absent = none (found by the dry run)
    if s.get("memory", "none") != memory or int(s.get("steps", 0)) < steps:
        raise ValueError(f"incomplete or wrong memory: {d} {s.get('memory', 'none')} {s.get('steps')}")
    with open(d / "episodes.csv", newline="") as f:
        rows = [(int(r["timesteps"]), float(r["return"])) for r in csv.DictReader(f)]
    if len(rows) < MIN_EPISODES:
        raise ValueError(f"too few episodes: {d} {len(rows)}")
    n = len(rows)
    cuts = [round(i * n / 10) for i in range(11)]
    rates, ends = [], []
    for a, b in zip(cuts, cuts[1:]):
        part = rows[a:b]
        rates.append(sum(r > 0 for _, r in part) / len(part))
        ends.append(part[-1][0])
    # decisions on the unrounded rates; rounding is for display only (18,000 of 20,001 rounds to 0.9 but is below it;
    # CodeRabbit on PR #4, ASS-013 section 51)
    first = next((i for i, v in enumerate(rates) if v >= LEARN_BAR), None)
    return {"episodes": n, "tenths": [round(v, 4) for v in rates], "last": rates[-1], "first_learned_tenth": first,
            "learned_by_step": ends[first] if first is not None else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--prefix", default="mg")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    out = {"lstm": {}, "none": {}}
    try:
        for mem in out:
            for s in a.seeds:
                out[mem][s] = read_run(a.root / f"{a.prefix}_{mem}_s{s}", mem, a.steps)
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"complete": False, "error": str(e)}))
        return 1
    valid = all(r["last"] <= VALID_MAX for r in out["none"].values())
    learned = sum(r["last"] >= LEARN_BAR for r in out["lstm"].values())
    out.update(complete=True, valid=valid, lstm_learned=learned, n=len(a.seeds),
               verdict=("INVALID" if not valid else "LEARNS" if learned >= 2 else "DOES NOT LEARN"))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
