"""ASS-038 4.8. Decide on the longer-budget A/A, then estimate its five-pair floor."""
import argparse
import json
import math
from pathlib import Path
import statistics

from dtc_aa_check import SCEN, SEEDS, load_kofn, tenths


def verify_run(root, prefix, arm, seed, budget):
    directory = root / f"{prefix}_{arm}_{SCEN}_s{seed}"
    result = json.loads((directory / "tour/result.json").read_text())
    if not (result["pass"] and result["order"] == [f"ref_{SCEN}"] and result["seed"] == seed
            and result["streams"] == 2 and result["seg"] * result["segs"] == budget
            and result["legs"][0]["steps"] == 2 * budget):
        raise ValueError(f"incomplete or mismatched tour {directory}")
    path = directory / "returns.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if {r["stream"] for r in rows} != {0, 1}:
        raise ValueError(f"unexpected stream set in {directory}")
    for stream in (0, 1):
        reached = max(r["steps"] for r in rows if r["stream"] == stream)
        if not 0.95 * budget <= reached <= budget + 1:
            raise ValueError(f"incomplete returns for {directory}, stream {stream}")
    return tenths(path)


def decision(report):
    improved = {}
    for key in ("len_last", "score_last"):
        early, late = [report[str(b)][key]["gap_in_sd"] for b in (16384, 32768)]
        if early is None or late is None or not all(map(math.isfinite, (early, late))):
            raise ValueError(f"undefined standardized gap for {key}")
        improved[key] = late > early and late > 0
    return improved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sizing-report", type=Path)
    args = parser.parse_args()
    if args.sizing_report:
        report = json.loads(args.sizing_report.read_text())
        for prefix, budget in (("dtc", 16384), ("dtc32k", 32768)):
            for arm in ("paid", "base"):
                for seed in (1, 2, 3):
                    run = verify_run(args.root, prefix, arm, seed, budget)
                    for key in ("len_last", "score_last"):
                        if run[key] != report[str(budget)][key][arm][seed - 1]:
                            raise ValueError(f"score mismatch {arm} {seed} at {budget}")
        improved = decision(report)
        print(json.dumps({"improved": improved, "measure_floor": any(improved.values())}, indent=2))
        return
    base = [verify_run(args.root, "dtc32k", "base", s, 32768) for s in SEEDS]
    twins = [verify_run(args.root, "dtc32k", "base", s+1000, 32768) for s in SEEDS]
    measures = {}
    for key in ("len_last", "score_last"):
        diffs = [t[key] - b[key] for t, b in zip(twins, base)]
        sd = statistics.stdev(diffs)
        measures[key] = {"twin_vs_base_better": diffs, "sd": sd,
                         "aa": load_kofn()(diffs, sd, alpha=0.05, family=10, floor_rule="t", aa_df=4)}
    print(json.dumps(measures, indent=2))


if __name__ == "__main__":
    main()
