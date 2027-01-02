"""The lawful lamp of the rich play world: too little study, or stuck? (GOV-038 3.24)

The brains of 3.22 lived 10,240 decisions in the rich play world and neither draw its lamps nor foresee the lawful one. A copy of each goes on studying the moments it lived
there, and only those (study_on.py --newest); no new moment comes in. Asked of every snapshot, on babbling it never lived:
  now       how much of a lit lamp's colour it draws while it looks at it;      ahead    the same 4 moments on, with no picture (play_goals.knows_lamps)
1 = all of it, 0 = no better than always saying that lamp's mean colour; far below 0 = it draws a dark lamp. The noisy lamp is beside it: nobody can foresee that one.

    rich_study.py ask LIFE --seed 5 --at SNAP... --out FILE      LIFE = .../life_s5/4_play
    rich_study.py score DIR --seeds 5 6 7
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
EPISODES, FORESEES, DRAWS, LEAK, FULL = 240, 0.5, 0.5, 0.3, 20000      # half of it; the noisy lamp foreseen by more than this: the exam gives it away


def verdict(rows, dry=False):
    """rows: the snapshots' answers in order, the first is the brain as it lived."""
    first, last = rows[0], rows[-1]
    if (last["lesson"] - first["lesson"] < FULL and not dry) or max(r["ahead"]["noisy"] for r in rows) > LEAK:
        return "void"
    if first["ahead"]["lawful"] >= FORESEES:
        return "knew it already"
    return "too little study" if last["ahead"]["lawful"] >= FORESEES else "sees it, does not foresee it" if last["now"]["lawful"] >= DRAWS else "does not see it"


def common(each):
    n = {v: list(each.values()).count(v) for v in set(each.values()) - {"void"}}
    top = max(n, key=n.get) if n else None
    return top if top and n[top] >= 2 else "no common answer"


def chances(life):
    """From the life's own log: moments the hand spent at each kind of lamp."""
    with open(os.path.join(life, "returns.jsonl")) as f:
        d = [json.loads(x) for x in f]
    return {z: sum(x["zones"][z] for x in d if x.get("zones")) for z in ("lawful", "noisy", "between")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ask", "score"))
    ap.add_argument("path")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--at", nargs="+", default=[])
    ap.add_argument("--seeds", nargs="+", default=["5", "6", "7"])
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "score":
        got = {s: json.load(open(os.path.join(a.path, f"s{s}", "lamps.json"))) for s in a.seeds if os.path.exists(os.path.join(a.path, f"s{s}", "lamps.json"))}
        if any(r["dry"] for r in got.values()) and not a.dry:
            raise SystemExit("RICH_STUDY a practice record is no result")
        each = {s: r["says"] for s, r in got.items()}
        out = {"answer": common(each), "each": each, "complete": len(got) >= 3, "first_last": {s: [r["rows"][0], r["rows"][-1]] for s, r in got.items()}, "chances": {s: r["chances"] for s, r in got.items()}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("RICH_STUDY " + json.dumps(out))
        return 0 if out["complete"] or a.dry else 1
    import torch
    import play_goals as G
    import play_life as PL
    import reach_seen_probe as P
    from tools.devworld.reach_body import world_of
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, _ = P.load(a.path, dev)
    kw = world_of("rich", a.seed)
    side = kw.pop("lawful_side")
    test, mask, rows = G.babble(8 if a.dry else EPISODES, PL.TEST + 5000 + a.seed, side, **kw), G.lamp_mask(side), []
    for f in a.at:
        d = torch.load(f, map_location=dev, weights_only=False)
        wm.load_state_dict(d["wm"])
        wm.rssm.open_eye = bool(d.get("open_eye", wm.rssm.open_eye))
        rows.append({"lesson": int(d["lesson"]), **{n: {k: round(v, 4) for k, v in G.knows_lamps(wm, test, mask, dev, ahead=s).items()} for n, s in (("now", 0), ("ahead", 4))}})
    rows.sort(key=lambda r: r["lesson"])
    lit = {z: int((test["zone"] == z).sum()) for z in ("lawful", "noisy")}
    out = {"life": a.path, "dry": a.dry, "says": verdict(rows, a.dry), "rows": rows, "asked_moments": lit, "chances": chances(a.path)}
    json.dump(out, open(a.out, "w"), indent=1)
    print("LAMPS " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
