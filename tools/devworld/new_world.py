"""Does experience help in a world it has never seen? (GOV-038 3.10.3, 3.12). Evaluator only: nothing here reaches a brain.

`exam`  one brain, 40 fresh balls in one changed world, told only "touch", nothing learned meanwhile.
`score` every brain's exams in one changed world: before any study there, and after 2,560 and 5,120 decisions there. Three ways to have grown up: `raised` in the
        unchanged reach world, `newborn` (nothing), `elsewhere` (as long a life in an unrelated world, rail_world.py). A change is `helped` when in every seed the
        raised brain is nearer, over the two exams after study, than both others: nearer than the newborn alone would only say that any experience helps.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/new_world.py exam LIFE_DIR --change ball --seed 5 --out FILE
    python tools/devworld/new_world.py score RUNS --seeds 5 6 7
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
CHANGES = {"none": {}, "ball": {"ball_rgb": [0.1, 0.25, 0.9]}, "table": {"table_rgb": [0.35, 0.42, 0.5]}, "arm": {"forearm": 0.26}}
WAYS, AGES = ("raised", "newborn", "elsewhere"), (0, 2560, 5120)
BALLS = 40                                                       # in a counted exam
BAR = 0.10                                                       # metres (3.9.2)


def judge(got: dict) -> dict:
    """got[change][way][seed] = [metres at 0, 2,560 and 5,120 decisions in the changed world] (a newborn has no exam at 0: None)."""
    out = {}
    for c, ways in got.items():
        seeds = sorted(set.intersection(*(set(ways.get(w, {})) for w in WAYS)))
        after = {w: [float(np.mean(ways[w][s][1:])) for s in seeds] for w in WAYS} if seeds else {}
        ok = len(seeds) >= 3 and all(len(ways[w][s]) == 3 for w in WAYS for s in seeds)
        out[c] = {"seeds": seeds, "valid": ok, "after": {w: np.round(v, 4).tolist() for w, v in after.items()}, "first": {w: [ways[w][s][0] for s in seeds] for w in WAYS} if seeds else {},
                  "helped": bool(ok and all(r < min(n, e) for r, n, e in zip(*(after[w] for w in WAYS)))),
                  "any_life_helps": bool(ok and all(max(r, e) < n for r, n, e in zip(*(after[w] for w in WAYS)))),
                  "reached_at": {w: [next((a for a, m in zip(AGES, ways[w][s]) if m is not None and m <= BAR), None) for s in seeds] for w in WAYS} if seeds else {}}
    v = [x for x in out.values()]
    return {"changes": out, "valid": bool(len(v) == 3 and all(x["valid"] for x in v)), "passes": bool(len(v) == 3 and all(x["valid"] for x in v) and sum(x["helped"] for x in v) >= 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("exam", "score"))
    ap.add_argument("path")
    ap.add_argument("--change", choices=tuple(CHANGES), default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "score":
        got = {}
        for c in ("ball", "table", "arm"):
            for w in WAYS:
                for s in a.seeds:
                    f = [f"{a.path}/{w}_{c}_s{s}/exam_{k}.json" for k in range(3)]
                    if all(os.path.exists(x) for x in f[1:]) and (w == "newborn" or os.path.exists(f[0])):
                        exams = [json.load(open(x)) if os.path.exists(x) else None for x in f]
                        short = [x for x, e in zip(f, exams) if e is not None and e.get("of") != BALLS]
                        if short:                                 # a dry exam (8 balls, 3 movements) shows that the lines run, and never decides
                            raise SystemExit(f"not a counted exam of {BALLS} balls: {short}")
                        got.setdefault(c, {}).setdefault(w, {})[s] = [None if e is None else e["final_m"] for e in exams]
        import sight as S
        look = lambda c, w, s, f="sight.json": S.told(f"{a.path}/{w}_{c}_s{s}", f)

        def after(c, s):                                         # a raised brain is lost only when it sees neither the world it knew nor the changed one: the first alone is forgetting, told
            old, now = look(c, "raised", s, "sight_old.json"), look(c, "raised", s)
            return None if old is None or now is None else now if old["blind"] else old

        arm = lambda c, w, s: (look(c, w, s, "sight_0.json"), after(c, s)) if w == "raised" else (None, look(c, w, s), "born")
        seen = {c: S.guard({s: {w: arm(c, w, s) for w in WAYS} for s in a.seeds}) for c in got}
        keep = lambda drop: judge({c: {w: {s: v for s, v in y.items() if s not in drop(c)} for w, y in x.items()} for c, x in got.items()})
        out = {**keep(lambda c: seen[c]["void"]), "sight": seen,
               "sight_aside": keep(lambda c: {*seen[c]["void"], *seen[c]["born_blind"]}),      # the same question among brains that all see
               "sees": {c: {w: {s: [(look(c, w, s, f) or {}).get("seen") for f in ("sight_old.json", "sight.json")] for s in a.seeds} for w in WAYS} for c in got}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("NEW_WORLD " + json.dumps(out))
        return 0
    import torch
    import reach_seen_probe as P
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, p = P.load(a.path, dev)
    r = P.exam(wm, a.path, p.skin, dev, 5000 + a.seed, balls=8 if a.dry else BALLS, moments=3 if a.dry else 50, world=CHANGES[a.change])
    r = {"life": a.path, "change": a.change, "seed": a.seed, "lived": int(p.lived), **r}
    json.dump(r, open(a.out, "w"), indent=1)
    print("EXAM " + json.dumps({k: v for k, v in r.items() if k != "each"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
