"""The young touch reader (GOV-038 3.9.15; `body_planner.touch_young`). Two questions, asked of kept see-it-and-reach brains; nothing in them changed.

  proof LIFE   Would the comparison a life can make pick the better reader? On an OLD kept brain (3.9.14): its stuck reader against newborn ones on what a life
               has for it: about 20 balls of 47 moments, or 31 if it is counted from a quarter of the young one's age, each ball read by the young one as
               old as it would be then. 1,000 draws from 400 fresh balls. How often does the young one win? WM2 stands still here; in a life it does not.
  read LIFE    A life lived with the switch and `touch_elder`: the reader it acts with against its FIRST one, which went on learning the same clips to the
               end as if it had never been replaced. The same 120 balls, the same WM2. A life with no takeover, or without the switch: the one reader it has.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/reach_seen_young.py proof|read LIFE_DIR --out FILE [--seed 30] [--dry]
    ... reach_seen_young.py score OUT_DIR --seeds 5 6 7 8         reads young_s<k>/young.json and plain_s<k>/young.json
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_seen_few as F  # noqa: E402
import reach_seen_probe as P  # noqa: E402

LESSONS, WINS, STEPS = 5120, 0.8, 49                  # a young reader's age when compared; share of draws it must win; moments a ball after its first
WINDOWS = {"half": (0.5, 20), "quarter": (0.25, 31)}  # from which share of its age; balls a life meets by then (64 decisions for 128 lessons, 50 a ball, 1 in 5 an exam)
AGES = tuple(LESSONS * k // 8 for k in range(2, 9))
GAIN, WORSE, NEED = F.GAP, -F.GAP, 3                  # m nearer than the first reader; m further; brains of four


def wins(old, young, hit, share, balls, draws=1000, seed=0, proof=20):
    """Scores [balls, moments]; `young` one such table for every age in AGES. The share of draws of a life's evidence in which the young reader tells
    touches better. Too few touches: as in a life, more balls, read at its full age."""
    from developmental_ai.policy.body_planner import rank_score
    rng, won, age = np.random.default_rng(seed), [], np.asarray(AGES) / LESSONS
    for _ in range(draws):
        j, n = rng.permutation(len(hit)), balls
        while n < len(hit) and hit[j[:n]].sum() < proof:
            n += 1
        at = np.minimum(share + (1 - share) * (np.arange(n) + 0.5) / balls, 1.0)
        k = [int(np.flatnonzero(age <= a + 1e-9)[-1]) for a in at]
        h = hit[j[:n]].ravel()
        won.append(rank_score(np.concatenate([young[a][b] for a, b in zip(k, j)]), h) > rank_score(old[j[:n]].ravel(), h))
    return round(float(np.mean(won)), 3)


def _steps(n):
    P.STEPS = n


def paired(first, acting):
    d = np.asarray(first, float) - np.asarray(acting, float)
    g, e = float(d.mean()), 2 * float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"gain_m": round(g, 4), "two_se": round(e, 4), "gains": bool(g >= GAIN and g > e), "worse": bool(g <= WORSE and -g > e)}


def proof(a, dev):
    from reach_seen_rest import rest
    from developmental_ai.policy.body_planner import SlotReader, rank_score
    wm, p = P.load(a.life, dev)
    fresh, eps, stops, n = (64, 4, tuple(k // 160 for k in AGES), 2) if a.dry else (400, None, AGES, F.READERS)
    _steps(STEPS)
    _, (cz, cb) = F.own_life(wm, a.life, dev, eps)
    with mp.get_context("spawn").Pool(P.WORLDS, initializer=_steps, initargs=(STEPS,)) as pool:
        new = P.watch(wm, pool, a.life, fresh, 7000 + a.seed, False, dev)
        got = pool.map(rest, [(wm.rssm.D, cz, cb, p.touch, stops, k, None) for k in range(n)])
    hit = new["touch"].numpy().astype(bool)
    say = lambda net: P.told(net, new["slots"], dev)[:, 0].numpy().reshape(hit.shape)
    old, each = say(p.skin), []
    for g in got:
        y = []
        for sd in g:
            net = SlotReader(wm.rssm.D, 1).to(dev)
            net.load_state_dict(sd)
            y.append(say(net.eval()))
        each.append({"touch_seen_by_age": [round(rank_score(x.ravel(), hit.ravel()), 4) for x in y],
                     **{w: wins(old, y, hit, *WINDOWS[w], draws=20 if a.dry else 1000, proof=1 if a.dry else 20) for w in WINDOWS}})
    won = {w: round(float(np.mean([e[w] for e in each])), 3) for w in WINDOWS}
    return {"old_touch_seen": round(rank_score(old.ravel(), hit.ravel()), 4), "touches": int(hit.sum()), "moments": int(hit.size),
            "balls_touched": int(hit.any(1).sum()), "readers": each, "wins": won, "picks_it": {w: v >= WINS for w, v in won.items()}}


def read(a, dev):
    from developmental_ai.policy.body_planner import SlotReader
    wm, p = P.load(a.life, dev)
    w, runs, balls, moments = p.kept.get("raising"), F.READERS, 8 if a.dry else 40, 3 if a.dry else F.MOMENTS
    if w and any(t["took"] for t in w["trials"]) and not w["elder"]:
        raise ValueError("a young reader took over and the first one was not kept: lived without body_planner.touch_elder, nothing to compare")
    go = lambda net: [P.exam(wm, a.life, net, dev, 3000 + a.seed + r, balls=balls, moments=moments) for r in range(runs)]
    exams = go(p.skin)
    acting = [x for e in exams for x in e["each"]]
    out = {"raised": w is not None, "trials": w["trials"] if w else [], "final_m": round(float(np.mean(acting)), 4),
           "within_0.10": sum(x <= F.BAR for x in acting), "of": len(acting), "touched": int(p.touched), "lessons": p.count["learned"] // p.learn_steps}
    if w and w["elder"]:
        first = SlotReader(wm.rssm.D, 1).to(dev)
        first.load_state_dict(w["elder"]["net"])
        f = [x for e in go(first.eval()) for x in e["each"]]
        out.update(first_m=round(float(np.mean(f)), 4), first_within=sum(x <= F.BAR for x in f), **paired(f, acting), first_each=f)
    elif w:                                                       # never replaced: the first reader is the one that acts
        out.update(first_m=out["final_m"], first_within=out["within_0.10"], gain_m=0.0, two_se=0.0, gains=False, worse=False)
    return dict(out, each=acting, raw=[e["raw"] for e in exams])     # ball by ball, unrounded


def judge(young: dict, plain: dict) -> dict:
    """3.9.15: does it help (inside each brain); does SkyBot reach; and, only told, the lives lived without it."""
    y, z = list(young.values()), list(plain.values())
    ok = len(y) >= 4 and all(x["raised"] and x["of"] == 120 and x["trials"] and x["lessons"] > 17_500 for x in y)
    m = lambda xs: round(float(np.mean([x["final_m"] for x in xs])), 4) if xs else None
    reach = lambda xs: sum(x["final_m"] <= F.BAR for x in xs)
    return {"valid": ok, "helps": bool(ok and sum(x["gains"] for x in y) >= NEED and not any(x["worse"] for x in y)), "reaches": bool(ok and reach(y) >= NEED),
            "gains": {s: [x["gain_m"], x["two_se"], x["gains"]] for s, x in young.items()}, "took": {s: [t["took"] for t in x["trials"]] for s, x in young.items()},
            "with": [m(y), reach(y), len(y)], "without": [m(z), reach(z), len(z)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("proof", "read", "score"))
    ap.add_argument("life")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=30)
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--dry", action="store_true", help="a few balls, to see that every line runs; never a result")
    a = ap.parse_args()
    if a.what == "score":
        get = lambda k: {s: json.load(open(f)) for s in a.seeds if os.path.exists(f := f"{a.life}/{k}_s{s}/young.json")}
        out = judge(get("young"), get("plain"))
        json.dump(out, open(a.life + "/score.json", "w"), indent=1)
        print("YOUNG " + json.dumps(out))
        return 0
    dev, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)
    out = {"life": a.life, "seed": a.seed, **(proof if a.what == "proof" else read)(a, dev), "seconds": round(time.time() - t0)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(a.what.upper() + " " + json.dumps({k: v for k, v in out.items() if not k.endswith("each")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
