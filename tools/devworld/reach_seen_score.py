"""Reads the see-it-and-reach test (GOV-038 3.9): a life that sees the ball beside the same life with a glass ball.

A brain that cannot see the ball and goes to the one best spot ends 0.147 m away on average (20,000 targets of `reach_world`). A blind arm that
SWEEPS and stops where it feels a touch would end at 0.054 m; the planner cannot do that, because what it feels never enters what it imagines
(`wm2.scene_token` off, pinned by the job). The glass life is the check: were it near too, no seed passes. For the same reason `touched_at_all`
and `touch_seen` are no evidence of seeing by themselves.

    python tools/devworld/reach_seen_score.py OUT_DIR --seeds 2 3 4 [--from 80]
"""
import argparse
import json
import re
import sys

import numpy as np

BAR, LEAD, NEED, STUDY = 0.10, 0.05, 20, (70_000, 90_000)          # metres; metres nearer than the glass life; exams read; reader lessons


def life(d: str, start: int) -> dict:
    rows = [json.loads(x) for x in open(d + "/returns.jsonl")]
    late = [x for i, x in enumerate(rows) if x["told"] and i >= start]
    line = re.search(r'body planner: ([^\\"]*)', open(d + "/out/result.json").read())
    n = {k: float(v) for k, v in re.findall(r"(\w+) (-?[\d.]+)", line[1] if line else "")}
    f = np.array([x["final"] for x in late])
    return {"told": len(f), "mean_m": float(f.mean()) if len(f) else None, "median_m": float(np.median(f)) if len(f) else None,
            "within_0.10": int((f <= 0.10).sum()), "ends_touching": int(sum(x["touching"] for x in late)),
            "touched_at_all": int(sum(x["touches"] > 0 for x in late)), "episodes": len(rows), "minutes": (rows[-1]["t"] - rows[0]["t"]) / 60,
            "asked": n.get("told", 0), "learned": n.get("learned", 0), "touched": n.get("touched", 0), "touch_seen": n.get("touch_seen"),
            "reader_unseen_rad": n.get("reader_unseen_rad")}


def judge(seen: dict, glass: dict) -> dict:
    ok = all(x["told"] >= NEED and x["asked"] > 0 and x["touched"] > 0 and STUDY[0] <= x["learned"] <= STUDY[1] for x in (seen, glass))
    return {"seen": seen, "glass": glass, "valid": ok,
            "passes": bool(ok and seen["mean_m"] <= BAR and glass["mean_m"] - seen["mean_m"] >= LEAD)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--from", dest="start", type=int, default=80)
    a = ap.parse_args()
    out = {s: judge(*(life(f"{a.out}/{k}_s{s}", a.start) for k in ("seen", "glass"))) for s in a.seeds}
    out["valid"] = all(out[s]["valid"] for s in a.seeds)
    out["met"] = out["valid"] and sum(out[s]["passes"] for s in a.seeds) >= 2
    json.dump(out, open(a.out + "/score.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
