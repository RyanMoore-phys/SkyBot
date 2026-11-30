#!/usr/bin/env python3
"""GOV-030 Phase 1, AF-05: one brain up the ladder of worlds, moving on only when the current world is LEARNED.

The ladder (default): L0 dot, walls, push, hazard, then L1 door, chaser, gift. `stuck` and `static` are not rungs: they are
truth worlds for the Phase 2 instruments (helplessness, the noisy TV). Each rung: train in chunks of --every steps, score with
the graduation instrument (tools/graduation.py, held-out episodes) after each chunk, move on when it passes. A rung that does
not pass within --budget steps HOLDS the run: it stops there and says so (a stop with a record, never a silent retry loop;
CLAUDE.md 4.1). After every pass, every earlier rung is re-scored (retention, ASS-034 L-3). A rung that passes before any
training records 0 steps: that is transfer, and the number this whole ladder exists to grow (ASS-034 L-2).

This first form carries the WORLD MODEL only (offline, from random-play recordings, CPU or GPU). Carrying the whole brain
through the real trainer is AF-05b, on the portability harness, after this one has run.

    python3 tools/curriculum.py --out curriculum.json [--worlds dot,walls,...] [--steps-per-record 3000] [--every 150]
        [--budget 1500] [--seed 0] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LADDER = ("dot", "walls", "push", "hazard", "door", "chaser", "gift")


def run(worlds: List[str], train_fn: Callable[[str, int], None], score_fn: Callable[[str], Dict], every: int, budget: int,
        log=print) -> Dict:
    """The rung logic, free of torch so its contracts are fast. train_fn(world, steps); score_fn(world) -> a graduation reading."""
    out: Dict = {"worlds": list(worlds), "every": every, "budget": budget, "stages": [], "status": "running"}
    for i, w in enumerate(worlds):
        used, reading = 0, score_fn(w)
        curve = [{"step": 0, **reading}]
        if reading.get("unmeasurable"):
            # training cannot make an unmeasurable reading passable: stop here and say why (ASS-034 Result 1)
            log(f"rung {i + 1} {w}: HELD, unmeasurable: {reading.get('why_not')}")
            out["stages"].append({"world": w, "steps_to_graduate": None, "graduated": False, "held": True,
                                  "unmeasurable": True, "curve": curve})
            out["status"] = f"held at {w} (unmeasurable)"
            return out
        while not reading["graduated"] and used < budget:
            step = min(every, budget - used)
            train_fn(w, step)
            used += step
            reading = score_fn(w)
            curve.append({"step": used, **reading})
        stage = {"world": w, "steps_to_graduate": used if reading["graduated"] else None, "graduated": reading["graduated"],
                 "curve": curve}
        log(f"rung {i + 1} {w}: {'passed after ' + str(used) + ' steps' if reading['graduated'] else 'HELD at the budget ' + str(budget)}")
        if not reading["graduated"]:
            stage["held"] = True
            out["stages"].append(stage)
            out["status"] = f"held at {w}"
            return out
        stage["retention"] = {p: score_fn(p) for p in worlds[:i]}
        out["stages"].append(stage)
    out["status"] = "complete"
    return out


def report(paths: List[str]) -> str:
    """One table per seed run: steps to pass each rung (None = held), and which earlier rungs still pass after it."""
    L = ["| seed | status | " + " | ".join(LADDER) + " | earlier rungs still passing after the last pass |", "|---" * (len(LADDER) + 3) + "|"]
    for p in sorted(paths):
        r = json.load(open(p))
        steps = {st["world"]: st["steps_to_graduate"] for st in r["stages"]}
        passed = [st for st in r["stages"] if st.get("graduated")]
        last = passed[-1] if passed else {}            # retention is read after the last PASSED rung (ASS-034 Result 1)
        kept = [w for w, v in (last.get("retention") or {}).items() if v.get("graduated")]
        lost = [w for w, v in (last.get("retention") or {}).items() if not v.get("graduated")]
        L.append(f"| {r.get('seed')} | {r['status']} | " + " | ".join(str(steps.get(w, "-")) for w in LADDER)
                 + f" | kept {kept}, lost {lost} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["report"]:
        import glob
        rp = argparse.ArgumentParser(prog="curriculum.py report")
        rp.add_argument("--glob", required=True)
        rp.add_argument("--out", required=True)
        ra = rp.parse_args(argv[1:])
        paths = glob.glob(ra.glob)
        if not paths:
            print(f"REPORT FAIL: nothing matches {ra.glob}")
            return 1
        txt = report(paths)
        open(ra.out, "w").write(txt)
        print(txt)
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", default=",".join(LADDER))
    ap.add_argument("--steps-per-record", type=int, default=3000)
    ap.add_argument("--every", type=int, default=150)
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    import torch
    from tools import graduation as G
    from tools import rssm_size_experiment as X
    dev = torch.device(a.device)
    worlds = [w for w in a.worlds.split(",") if w]
    data = {w: G.record(w, a.steps_per_record, seed=a.seed + 101 * i, size=a.size) for i, w in enumerate(worlds)}
    for w, d in data.items():                             # one window length per world, used by training and scoring alike
        d["seq"] = G.pick_seq(d["ep"])
        print(f"{w}: {int(d['ep'].max()) + 1} lives, window {d['seq']}", flush=True)
    m, _, _ = X.build("tiny", a.size, dev, seed=a.seed)
    calls = {"n": 0}

    def train_fn(w, steps):
        calls["n"] += 1
        G.train(m, data[w]["obs"], data[w]["act"], data[w]["ep"], steps, dev, seq=data[w]["seq"], seed=a.seed + calls["n"])

    def score_fn(w):
        return G.score(m, data[w]["obs"], data[w]["act"], data[w]["ep"], dev, seq=data[w]["seq"], seed=a.seed)

    rep = run(worlds, train_fn, score_fn, a.every, a.budget, log=lambda s: print(s, flush=True))
    rep.update(seed=a.seed, device=a.device, size=a.size, steps_per_record=a.steps_per_record)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    print("curriculum:", rep["status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
