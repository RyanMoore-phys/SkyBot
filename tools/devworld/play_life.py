"""SkyBot's own loop, living in the play world: does it aim at what it can learn, and does that teach it more? (ASS-047 5.3; GOV-038 3.11)

`read` one finished life (evaluator only; nothing here reaches the brain):
  aims        where the hand is in the postures it chose as goals after its birth and the drive's first copies (`body_planner.goals`)
  hand        where the hand really was in that time (the return log)
  foreseen    how much of each lamp's colour its WM2 foresees 4 moments ahead, on random movements it never lived (play_goals.knows_lamps)
`score` the lives of three ways of choosing: progress, random, level (the same pay with every place's mean made equal: its luck stays where it was). The bars are in the documents, frozen before the lives.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/play_life.py read LIFE_DIR --toys lamps --seed 11 --out FILE
    python tools/devworld/play_life.py score RUNS --seeds 11 12 13
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
WAYS = ("progress", "random", "level")
FROM = 4000                                                      # decisions: 2,000 of birth, then two copies of the drive (WMProgress.lag) for the pay to begin
TEST, EPISODES = 960_000, 60
LEAD = 0.10                                                      # of its goals, on average over `level`


def aims_of(aims, zone, since: int = FROM) -> dict:
    """Share of its chosen goals in each zone, and how many of them the pay chose. aims: (when, posture as cos and sin, chosen by the pay)."""
    import reach_world as R
    late = [a for a in aims if a[0] >= since]
    where = []
    for _, f, _ in late:
        q1, q2 = np.arctan2(f[2], f[0]), np.arctan2(f[3], f[1])
        where.append(zone((-R.L1 * np.sin(q1) - R.L2 * np.sin(q1 + q2), R.L1 * np.cos(q1) + R.L2 * np.cos(q1 + q2))))
    return {"n": len(late), "by_pay": sum(bool(a[2]) for a in late), **{z: round(where.count(z) / max(1, len(where)), 4) for z in ("lawful", "noisy", "between")}}


def read(life: str, toys: str, seed: int, dev) -> dict:
    import play_goals as G
    import play_world as W
    import reach_seen_probe as P
    from tools.devworld.reach_body import world_of
    kw = world_of(toys, seed)
    side = kw.pop("lawful_side")
    wm, p = P.load(life, dev)
    d = torch.load(os.path.join(life, "out", "brain", "logs", "checkpoints", "body_planner.pt"), map_location="cpu", weights_only=False)
    w = W.PlayWorld(seed=0, lawful_side=side, render=False, **kw)
    rows = [json.loads(x) for x in open(os.path.join(life, "returns.jsonl"))]
    late = [r["zones"] for r in rows if r["episode"] * 100 >= FROM]             # two streams, 50 moments an episode
    total = sum(sum(z.values()) for z in late)
    test = G.babble(EPISODES, TEST + seed, side, **kw)
    return {"decisions": int(d["lived"]), "lessons": int(d["count"]["learned"]) // p.learn_steps, "aims": aims_of(d["aims"], w.zone),
            "hand": {z: round(sum(x[z] for x in late) / max(1, total), 4) for z in W.ZONES},
            "foreseen": {k: round(v, 4) for k, v in G.knows_lamps(wm, test, G.lamp_mask(side), dev).items()}}


def judge(lives: dict) -> dict:
    """lives[way][seed]: `steers` = aims at the lawful lamp above both controls in every seed, by LEAD on average over `level`; `pays_off` = foresees it better than after both, in every seed."""
    seeds = sorted(set.intersection(*(set(lives[w]) for w in WAYS)))
    ok = len(seeds) >= 3 and all(lives[w][s]["decisions"] == 10240 for w in WAYS for s in seeds) and all(lives[w][s]["aims"]["by_pay"] > 0 for w in ("progress",) for s in seeds)
    at = lambda what, w, s: lives[w][s][what]["lawful"]
    wins = {what: [bool(at(what, "progress", s) > max(at(what, "random", s), at(what, "level", s))) for s in seeds] for what in ("aims", "foreseen")}
    lead = float(np.mean([at("aims", "progress", s) - at("aims", "level", s) for s in seeds])) if seeds else 0.0
    return {"seeds": seeds, "valid": bool(ok), "steers": bool(ok and all(wins["aims"]) and lead >= LEAD), "lead_over_level": round(lead, 4), "pays_off": bool(ok and all(wins["foreseen"])), "wins": wins,
            "table": {what: {w: [at(what, w, s) for s in seeds] for w in WAYS} for what in ("aims", "hand", "foreseen")},
            "noisy_aims": {w: [lives[w][s]["aims"]["noisy"] for s in seeds] for w in WAYS}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("read", "score"))
    ap.add_argument("path")
    ap.add_argument("--toys", choices=("lamps", "rich"), default="lamps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "score":
        lives = {w: {s: json.load(open(f)) for s in a.seeds if os.path.exists(f := f"{a.path}/{w}_s{s}/play.json")} for w in WAYS}
        import sight as S
        seen = S.guard({s: {w: (None, S.told(f"{a.path}/{w}_s{s}"), "born", "must see") for w in WAYS} for s in a.seeds})
        out = {**judge({w: {s: v for s, v in x.items() if s not in seen["void"]} for w, x in lives.items()}), "sight": seen}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("PLAY " + json.dumps(out))
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"life": a.path, "toys": a.toys, "seed": a.seed, **read(a.path, a.toys, a.seed, dev)}
    json.dump(out, open(a.out, "w"), indent=1)
    print("LIFE " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
