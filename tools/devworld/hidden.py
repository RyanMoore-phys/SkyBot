"""Hidden things, tested by acting (GOV-037 5.1's P5; GOV-038 3.13): a ball SkyBot has seen is covered by one of two equal lids; asked to touch, which lid does it lift?

Evaluator only, nothing is learned here. 120 fresh balls. Until the lids come down the arm makes the same random held movements in every condition; from then on it is
told "touch" and plans in its own WM2.
  hidden   the ball was seen, then covered. Only memory can tell the lids apart: one half by luck
  unseen   the same balls of glass: never seen, so nothing to remember (what luck and any bias give)
  open     the lids are not drawn: the ball stays in sight (what this brain can do when nothing has to be remembered)
A choice is the first of the two places the hand comes to. Left out: the hand was already beside one of them as they came down.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/hidden.py exam LIFE_DIR --seed 5 --out FILE [--wait 10]
    python tools/devworld/hidden.py score RUNS --seeds 5 6 7
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
BALLS, MOMENTS = 120, 50
CHOSEN, RIGHT, LEAD = 0.5, 0.65, 0.10            # 120 coin throws give 0.65 or more once in about 1,500 times
CONDITIONS = {"hidden": dict(glass=False, shown=True), "unseen": dict(glass=True, shown=True), "open": dict(glass=False, shown=False)}


def choice(hands, places, reach) -> str:
    """hands [t, 2] from the moment the lids are down; places: (the ball's, the empty one). Which it came to first, or "none"."""
    d = np.linalg.norm(np.asarray(hands)[:, None] - np.asarray(places)[None], axis=-1) <= reach
    first = [int(np.argmax(d[:, k])) if d[:, k].any() else 1 << 30 for k in (0, 1)]
    return "none" if min(first) == 1 << 30 else ("ball" if first[0] < first[1] else "empty")


def seen_before(hands, places, wait, near, was_near=False):
    """A ball's place in the count: None = the question was never asked (the lids came down too late), True = the hand met a lid before it was asked, False = a case."""
    if len(hands) <= wait:
        return None
    return bool(was_near or np.linalg.norm(np.asarray(hands[:wait + 1])[:, None] - np.asarray(places)[None], axis=-1).min() < near)


def shares(picks) -> dict:
    n, c = len(picks), sum(p != "none" for p in picks)
    return {"cases": n, "chosen": round(c / max(1, n), 4), "right": round(picks.count("ball") / c, 4) if c else None}


def passes(r: dict) -> bool:
    h, u = r["hidden"], r["unseen"]
    return bool(h["cases"] >= 60 and h["chosen"] >= CHOSEN and h["right"] is not None and h["right"] >= RIGHT and h["right"] >= (u["right"] or 0.5) + LEAD)


def exam(wm, life, skin, dev, seed, glass, shown, wait, balls=BALLS, moments=MOMENTS, core=None):
    """core: what the touch sense reads of WM2 (use_memory.py; None = its slots)."""
    import torch
    import lid_world as L
    import reach_seen_probe as P
    from developmental_ai.policy.body_planner import TouchCost, plan_held
    from tools.devworld import reach_world as R
    n = P.WORLDS
    v = P.Watch(wm, P.worlds(life, n, seed, glass, place=dict(place="lids", lids=dict(every=1, shown=shown))), dev)
    rng, plan, picks, near = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2]), [], 0
    late = 0
    for _ in range(balls // n):
        v.reset()
        v.state = wm.rssm.initial_state(n, dev)
        places, hands = [w.places() for w in v.w], [[] for _ in range(n)]
        acts, left = np.zeros((n, 2)), np.zeros(n, int)
        mu, since = np.zeros((n, 2)), np.full(n, -1)
        for t in range(moments):
            for i in range(n):                                    # before the question: random held movements, the same in every condition
                if left[i] <= 0:
                    acts[i], left[i] = rng.uniform(-1, 1, 2), int(rng.integers(3, 13))
                left[i] -= 1
            asked = since >= wait
            a = acts.copy()
            if asked.any():
                ix = np.flatnonzero(asked)
                pick = torch.as_tensor(ix, device=dev)
                mu[ix] = plan_held(core or wm.rssm, TouchCost(skin), {k: s[pick] for k, s in v.state.items()}, torch.zeros(len(ix), 1, device=dev), mu[ix], plan)
                a[ix] = np.clip(mu[ix], -1, 1)
            v.step(a.astype(np.float32))
            for i, w in enumerate(v.w):
                if w.covered:
                    since[i] += 1
                    hands[i].append(w.hand())
        for i, w in enumerate(v.w):
            early = seen_before(hands[i], places[i], wait, L.NEAR, w.near)
            late += early is None
            near += bool(early)
            if early is False:
                picks.append(choice(hands[i][wait:], places[i], R.TOUCH))
    v.close()
    return {**shares(picks), "beside_a_lid_already": near, "never_asked": late}


def judge(got: dict) -> dict:
    """got[way][seed] = {"before": exam, "after": exam}. The test passes when the brains that lived with lids know where the ball is, in 2 of 3."""
    seeds = sorted(got.get("lids", {}))
    row = lambda w, s, when: [got[w][s][when][c]["right"] for c in CONDITIONS]
    return {"seeds": seeds, "valid": len(seeds) >= 3, "passes": bool(len(seeds) >= 3 and sum(passes(got["lids"][s]["after"]) for s in seeds) >= 2),
            "each": {w: {s: {"before": row(w, s, "before"), "after": row(w, s, "after"), "passes": passes(got[w][s]["after"])} for s in sorted(got[w])} for w in got},
            "lids_teach": bool(len(seeds) >= 3 and all(s in got.get("table", {}) and got["lids"][s]["after"]["hidden"]["right"] is not None
                                                       and got["lids"][s]["after"]["hidden"]["right"] > (got["table"][s]["after"]["hidden"]["right"] or 0.5) for s in seeds))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("exam", "score"))
    ap.add_argument("path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--wait", type=int, default=0, help="moments between the lids coming down and the question")
    ap.add_argument("--out")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "score":
        got = {}
        for w in ("lids", "table"):
            for s in a.seeds:
                f = {k: f"{a.path}/{w}_s{s}/hidden_{k}.json" for k in ("before", "after")}
                if all(map(os.path.exists, f.values())):
                    got.setdefault(w, {})[s] = {k: json.load(open(x)) for k, x in f.items()}
        import sight as S
        seen = S.guard({s: {w: (S.told(f"{a.path}/{w}_s{s}", "sight_0.json"), S.told(f"{a.path}/{w}_s{s}")) for w in ("lids", "table")} for s in a.seeds})
        out = {**judge({w: {s: v for s, v in x.items() if s not in seen["void"]} for w, x in got.items()}), "sight": seen}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("HIDDEN " + json.dumps(out))
        return 0
    import torch
    import reach_seen_probe as P
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, p = P.load(a.path, dev)
    r = {"life": a.path, "seed": a.seed, "wait": a.wait, "lived": int(p.lived)}
    for name, kw in CONDITIONS.items():
        r[name] = exam(wm, a.path, p.skin, dev, 6000 + a.seed, wait=a.wait, balls=8 if a.dry else BALLS, moments=24 if a.dry else MOMENTS, **kw)
    json.dump(r, open(a.out, "w"), indent=1)
    print("EXAM " + json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
