"""ASS-043. Validate a forced tour from its actual RSSM inputs and native terminal steps."""
import argparse
import json
from pathlib import Path

from cue_check import tenths
from forced_walk import allowed_slots


def read_run(directory, budget, seed, replace=False, visible=False, wait=0):
    """wait (GOV-036 L5b): the maze's forced waits; a trial is then L = wait + 6 steps (wait=0: the original 6)."""
    L = wait + 6
    result = json.loads((directory / "tour/result.json").read_text())
    leg, = result["legs"]
    if not (result["pass"] and result["seed"] == seed and result["streams"] == 2
            and result["order"] == ["ref_cue"] and result["seg"] * result["segs"] == budget
            and leg["steps"] == 2 * budget):
        raise ValueError(f"incomplete tour: {directory}")
    fp = leg.get("feed_probs") or {}
    if replace and (fp.get("mode") != "replace" or fp.get("observe_fed", 0) <= 0
                    or fp.get("observe_fallback", 0) > 0.05 * fp["observe_fed"]):
        raise ValueError("replace did not feed probabilities consistently")
    if not replace and fp.get("mode") in ("add", "replace"):
        raise ValueError("control used feed_probs")
    audit = json.loads((directory / "forced_actions.json").read_text())
    if audit["variant"] != ("forced_visible" if visible else "forced"):
        raise ValueError("unexpected maze variant")
    if int(audit.get("wait", 0)) != wait:
        raise ValueError(f"unexpected maze wait {audit.get('wait', 0)} (expected {wait})")
    counts = audit["counts"]
    per_phase = [[0] * L for _ in range(2)]
    per_stream = [0, 0]
    phases = set()
    by_colour = {}
    for key, count in counts.items():
        stream, cue, phase, slot = key.split("/")
        e, t = int(stream), int(phase)
        if (e not in (0, 1) or cue not in ("red", "blue") or not 0 <= t < L or int(slot) not in allowed_slots(t, wait)
                or count <= 0):
            raise ValueError(f"invalid action count: {key}={count}")
        per_phase[e][t] += count
        per_stream[e] += count
        phases.add((e, cue, t))
        by_colour.setdefault((e, cue), [0] * L)[t] += count
    expected = [budget // L + int(t < budget % L) for t in range(L)]
    if per_phase != [expected, expected]:
        raise ValueError(f"incomplete phase coverage {per_phase}")
    for values in by_colour.values():
        excess = [v - values[L - 1] for v in values]
        if excess not in ([0] * L, [int(t < budget % L) for t in range(L)]):
            raise ValueError("cue changed within a forced trial")
    if per_stream != [budget, budget] or len(phases) != 4 * L:
        raise ValueError(f"incomplete RSSM audit: {per_stream}, {len(phases)} phases")
    rows = [json.loads(line) for line in (directory / "forced_returns.jsonl").read_text().splitlines()]
    for e in (0, 1):
        actual = [r["steps"] for r in rows if r["stream"] == e]
        if actual != list(range(L, budget + 1, L)):
            raise ValueError(f"missing or duplicated terminal steps on stream {e}")
    if any(r["stream"] not in (0, 1) or r["len"] != L or abs(r["return"]) != 1 for r in rows):
        raise ValueError("non-binary outcome or unexpected trial length")
    return tenths(rows), [r["return"] for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("dry", "visible", "screen", "confirm", "memory"))
    parser.add_argument("--prefix", required=True)
    a = parser.parse_args()
    def run(arm, seed, budget):
        return read_run(a.root / f"{a.prefix}_{arm}_s{seed}", budget, seed, arm.endswith("fpreplace"), visible=arm == "vis_lat")
    if a.phase == "visible":
        result, _ = run("vis_lat", 1, 16384)
        print(json.dumps(result))
        return int(result["last"] <= 0.5)
    if a.phase == "memory":
        import numpy as np
        from cue_hprobe import cv_acc, floor
        readings = {}
        for seed in (1, 2, 3):
            directory = a.root / f"{a.prefix}_hid_lat_fpreplace_s{seed}"
            run("hid_lat_fpreplace", seed, 16384)
            trained, untrained = [json.loads((directory / filename).read_text())
                                  for filename in ("hprobe.json", "hprobe_untrained.json")]
            for probe, fresh in ((trained, False), (untrained, True)):
                if not (probe["untrained"] is fresh and probe["instrument_ok"] and probe["at_junction"] == 400
                        and probe["episodes"] == 400 and (fresh or "world_model" in probe["restored"])):
                    raise ValueError("failed fixed-walk instrument")
            with np.load(directory / "live_junction.npz") as data:
                x, y = data["h"], data["y"]
                if len(y) != 400 or len(x) != 400 or len(set(y)) != 2:
                    raise ValueError("incomplete live junction sample")
                # Rows alternate primary/scout. They share cue draws, so keep one observation per trial.
                x, y = x[::2], y[::2]
                if len(set(y)) != 2:
                    raise ValueError("primary stream did not observe both colours")
                readings[seed] = {"primary_trials": len(y), "live_h": cv_acc(x, y), "live_floor": floor(x, y),
                                  "fixed": trained["junction"], "untrained": untrained["junction"]}
        print(json.dumps(readings, indent=2))
        return 0
    budget = 1024 if a.phase == "dry" else 16384
    results = {}
    seeds = range(1, 6) if a.phase == "confirm" else (1, 2, 3)
    for seed in ((1,) if a.phase == "dry" else seeds):
        base, rb = run("hid_lat", seed, budget)
        twin, rt = run("hid_lat_aa", seed + 1000, budget)
        rep, rr = run("hid_lat_fpreplace", seed, budget)
        if rb == rt or (a.phase == "dry" and any(set(x) != {-1, 1} for x in (rb, rt, rr))):
            raise ValueError("identical control/twin or unreachable dry outcome")
        results[seed] = {"base": base["last"], "twin": twin["last"], "replace": rep["last"]}
    if a.phase == "confirm":
        import statistics
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from power_plan import kofn_verdict
        sd = statistics.stdev(r["twin"] - r["base"] for r in results.values())
        verdict = kofn_verdict([r["replace"] - r["base"] for r in results.values()], sd,
                              alpha=0.05, family=10, floor_rule="t", aa_df=4)
        print(json.dumps({"results": results, "verdict": verdict}, indent=2))
        return 0
    floor = max(abs(r["twin"] - r["base"]) for r in results.values())
    wins = sum(r["replace"] > 0.3 and round(r["replace"] - r["base"], 3) > round(floor, 3) for r in results.values())
    print(json.dumps({"phase": a.phase, "results": results, "spread": floor,
                      "favourable_seeds": wins if a.phase == "screen" else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
