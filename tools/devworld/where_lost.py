"""Where does a hidden ball get lost? (GOV-038 3.23): asked of kept brains from outside, nothing in them changed or taught.

A ball is seen, then one of two equal lids covers it (lid_world.py); which one is a coin. The arm makes random held movements that follow nothing. A reader is taught on
some balls to say on which side the ball lies, and scored on others, LAG moments after the lids came down (-1: the last moment in sight, 0: the first under the lid). It reads
  picture   the picture of that moment alone: must be at chance from 0 on, or the lids give the answer away
  slots     WM2's slots: all that its planner and its touch sense ever read
  shut      the slots of the same brain with its eyes SHUT since the ball was last seen: imagined on through the true movements
  scene     WM2's scene memory `h`, which nothing that acts reads (wm2.scene_token is off)
  touch     no reader taught: the brain's own touch sense, asked about the planner's own look ahead (8 moments of one held movement) to either lid
Beside it the same balls and movements with the ball of glass (`unseen`: what luck gives) and with no lid drawn (`open`: what the tool finds when nothing is hidden).
A "no" means: not by these readers, taught on this many balls.

    where_lost.py live --life LIFE_DIR --out DIR             (once: what is seen and felt does not depend on the brain)
    where_lost.py ask BRAIN_DIR --lived DIR --out FILE       BRAIN_DIR holds out/brain
    where_lost.py score DIR --seeds 5 6 7
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
WORLDS, TEACH, FRESH, STEPS, AHEAD = 8, 3200, 800, 40, 8
LAGS, MAIN = (-1, 0, 1, 2, 4, 8, 16), 8               # MAIN: as far ahead as the planner looks
CONDITIONS = {"hidden": dict(glass=False, shown=True), "unseen": dict(glass=True, shown=True), "open": dict(glass=False, shown=False)}
PLACES = ("picture", "slots", "shut", "scene")
THERE, LEAD, SEEN, LUCK, FEWEST = 0.65, 0.10, 0.85, 0.60, 200      # share right: there (and this far above `unseen`); the tool works; no more than luck; balls to score on
WHEN = {"before": "2_rails", "after": "3_lids", "end": "5_table"}  # `after` decides, the others are told


def live(job):
    """One world in a process of its own. -> arrays [balls, STEPS + 1, ...]: picture, body, the movement that led there, lids down, a lid met."""
    life, balls, seed, how, k = job
    import reach_seen_probe as P
    from tools.devworld import reach_world as R
    c = CONDITIONS[how]
    e = P.worlds(life, 1, seed * 100 + k, c["glass"], place=dict(place="lids", lids=dict(every=1, shown=c["shown"])))[0]
    w, rng = e.unwrapped.world, np.random.default_rng([seed, k])
    out = {n: [] for n in ("x", "body", "act", "down", "met", "ball", "to")}
    lo, hi = np.array([R.J1[0], R.J2[0]]), np.array([R.J1[1], R.J2[1]])

    def note(o, i, a):
        met = min(np.linalg.norm(w.hand() - p) for p in w.places()) <= R.TOUCH
        for n, v in zip(out, (np.round(np.asarray(o) * 255).astype(np.uint8), P.sense(i), a, w.covered, met, w.target(), to)):
            out[n].append(v)
    for _ in range(balls):
        o, i = e.reset()[:2]
        sides = sorted(w.places(), key=lambda p: p[0])                 # the left place, then the right one: the evaluator's order, whatever lies there
        to = np.stack([(R.ik(p, w.forearm) - lo) / (hi - lo) * 2 - 1 for p in sides]).astype(np.float32)
        note(o, i, np.zeros(2, np.float32))
        left = 0
        for _ in range(STEPS):
            if left <= 0:
                a, left = rng.uniform(-1, 1, 2).astype(np.float32), int(rng.integers(3, 13))
            left -= 1
            r = e.step(a)
            note(r[0], r[-1], a)
    e.close()
    return {n: np.stack(v).reshape(balls, STEPS + 1, *np.shape(v[0])) for n, v in out.items()}


def lag_of(down, met):
    """[balls, moments] -> each moment's lag, and whether it counts: no lid or its place met by the hand so far (then the ball was felt, or uncovered)."""
    assert down[:, -1].all() and not down[:, 0].any(), "every ball is seen, then covered"
    lag = np.arange(down.shape[1])[None] - down.argmax(1)[:, None]
    return lag, ~np.maximum.accumulate(met, 1)


@torch.no_grad()
def walk(wm, skin, c, dev, batch=200):
    """What one brain makes of it -> {place: {lag: [balls, ...]}}, and under `touch` which of the two looks ahead feels more like touching (right minus left)."""
    from developmental_ai.policy.body_planner import TouchCost
    lag, _ = lag_of(c["down"], c["met"])
    n, core, cost = len(lag), wm.rssm, TouchCost(skin)
    got = {p: {k: [None] * n for k in LAGS} for p in (*PLACES, "touch")}
    for b in np.array_split(np.arange(n), max(1, n // batch)):
        st, shut = core.initial_state(len(b), dev), None
        for t in range(lag.shape[1]):
            act = torch.as_tensor(c["act"][b, t], dtype=torch.float32, device=dev)
            x = torch.as_tensor(c["x"][b, t], device=dev).float() / 255.0
            on = core.imagine_step(shut, act) if t else None
            st, _ = core.observe_step(st, act, wm.embed(x, torch.as_tensor(c["body"][b, t], device=dev)))
            open_ = torch.as_tensor(lag[b, t] < 0, device=dev)[:, None]
            shut = st if on is None else {k: torch.where(open_, st[k], on[k]) for k in st}
            here = np.flatnonzero(np.isin(lag[b, t], LAGS))
            if not len(here):
                continue
            sl, sh = (core.slots_of(s).flatten(1).float().cpu() for s in (st, shut))
            small = torch.nn.functional.avg_pool2d(x.view(len(b), -1, 64, 64), 4).flatten(1).cpu()
            pick = torch.as_tensor(here, device=dev)
            looks = []
            for side in (0, 1):
                s = {k: v[pick] for k, v in st.items()}
                a, far = torch.as_tensor(c["to"][b[here], 0, side], device=dev).float(), 0.0
                for u in range(AHEAD):
                    s = core.imagine_step(s, a)
                    if u >= AHEAD // 2:                                # plan_held's own sum
                        far = far + (cost(core.slots_of(s)) ** 2).mean(-1)
                looks.append(far)
            feels = (looks[0] - looks[1]).float().cpu()                # a smaller cost feels more like touching
            for j, i in enumerate(here):
                k = int(lag[b[i], t])
                for p, v in (("picture", small[i]), ("slots", sl[i]), ("shut", sh[i]), ("scene", st["h"][i].float().cpu()), ("touch", feels[j])):
                    got[p][k][b[i]] = v
    return got


def told(X, y, Xf, dev, folds=5):
    """The side (+1 | -1) of fresh balls by two readers, a straight one and a curved one (kernel ridge). Which, and how strict, is settled on the taught balls alone."""
    X, Xf, y = X.double().to(dev), Xf.double().to(dev), torch.as_tensor(y, device=dev).double()
    m, s = X.mean(0), X.std(0)
    keep = s > 1e-6
    X, Xf = ((v[:, keep] - m[keep]) / s[keep] for v in (X, Xf))
    if not X.shape[1]:
        return torch.ones(len(Xf)).numpy()
    d = torch.cdist(X, X)
    wide = d.median() ** 2
    kinds = [(X @ X.T / X.shape[1], Xf @ X.T / X.shape[1])] + [(torch.exp(-d ** 2 / (w * wide)), torch.exp(-torch.cdist(Xf, X) ** 2 / (w * wide))) for w in (0.3, 1.0)]
    eye = lambda k: torch.eye(k, device=dev, dtype=torch.float64)
    fold, best = torch.arange(len(X), device=dev) % folds, (-1.0, None)
    for K, Kf in kinds:
        for strict in (1e-2, 1e-1, 1.0, 10.0, 100.0):
            right = 0.0
            for f in range(folds):
                a, b = (fold != f).nonzero()[:, 0], (fold == f).nonzero()[:, 0]
                mean = y[a].mean()
                w = torch.linalg.solve(K[a][:, a] + strict * eye(len(a)), y[a] - mean)
                right += float(((K[b][:, a] @ w + mean).sign() == y[b]).sum())
            if right > best[0]:
                best = (right, (K, Kf, strict))
    K, Kf, strict = best[1]
    return (Kf @ torch.linalg.solve(K + strict * eye(len(K)), y - y.mean()) + y.mean()).sign().cpu().numpy()


def table(got, got_f, c, f, dev):
    """{place: {lag: share right}} on the fresh balls; `touch`: how often a ball on the right feels more to the right than one on the left (0.5 = luck). `balls`: how many were asked."""
    from developmental_ai.policy.body_planner import rank_score
    side = lambda d: np.where(d["ball"][:, 0, 0] > 0, 1.0, -1.0)
    (lag, ok), (lag_f, ok_f) = lag_of(c["down"], c["met"]), lag_of(f["down"], f["met"])
    rows = lambda l, o, k: np.flatnonzero(((l == k) & o).any(1))
    out = {"balls": {}, **{p: {} for p in (*PLACES, "touch")}}
    for k in LAGS:
        i, j = rows(lag, ok, k), rows(lag_f, ok_f, k)
        out["balls"][k] = [len(i), len(j)]
        for p in PLACES:
            out[p][k] = round(float((told(torch.stack([got[p][k][u] for u in i]), side(c)[i], torch.stack([got_f[p][k][u] for u in j]), dev) == side(f)[j]).mean()), 4)
        r = rank_score(torch.stack([got_f["touch"][k][u] for u in j]).numpy(), side(f)[j] > 0)
        out["touch"][k] = None if r is None else round(r, 4)
    return out


def judge(r):
    """r[condition][place][lag]. One brain's answer, by the registered bars (GOV-038 3.23)."""
    at = lambda c, p, k: r[c][p][k] if k in r[c][p] else r[c][p][str(k)]
    there = lambda p, k: bool(at("hidden", p, k) >= THERE and at("hidden", p, k) >= at("unseen", p, k) + LEAD)
    faults = [n for n, bad in {
        "the lids give it away": any(at("hidden", "picture", k) > LUCK for k in LAGS if k >= 0),
        "a glass ball is known": any(at("unseen", p, k) > LUCK for p in PLACES for k in (-1, 0, MAIN)),
        "it is not seen before": at("hidden", "slots", -1) < SEEN,
        "the reader fails on a ball in sight": at("open", "slots", MAIN) < SEEN,
        "too few balls": min(at(c, "balls", MAIN)[1] for c in CONDITIONS) < FEWEST}.items() if bad]
    known = {p: there(p, MAIN) for p in ("slots", "shut", "scene", "touch")}
    if faults:
        says = "void"
    elif known["slots"]:
        says = "used" if known["touch"] else "kept, not used"
    elif known["scene"]:
        says = "scene only"
    else:
        says = "wiped by looking" if known["shut"] else "not carried"
    return {"says": says, "faults": faults, "known": known, "last_lag_in_slots": max([k for k in LAGS if all(there("slots", q) for q in LAGS if 0 <= q <= k)], default=None),
            "touch_works_in_sight": at("open", "touch", MAIN) >= THERE}


def chances(life):
    """From the life's own log: how often its own hand met a lid, and how often the ball lay there. What was there to learn from?"""
    with open(os.path.join(life, "returns.jsonl")) as f:
        d = [json.loads(x) for x in f]
    d = [x for x in d if x.get("lids")]
    return {"covered": len(d), "ball_uncovered": sum(x["lifted"] == "ball" for x in d), "empty_lifted": sum(x["lifted"] == "empty" for x in d)}


def verdict(got):
    """got[seed][when] = one brain's record. The answer is what at least 2 of 3 brains say after the lids."""
    each = {s: got[s]["after"]["says"] for s in got if "after" in got[s]}
    n = {v: list(each.values()).count(v) for v in set(each.values()) - {"void"}}
    top = max(n, key=n.get) if n else None
    return {"answer": top if top and n[top] >= 2 else "no common answer", "each": each, "complete": len(each) >= 3}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("live", "ask", "score"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--life")
    ap.add_argument("--lived")
    ap.add_argument("--out")
    ap.add_argument("--seeds", nargs="+", default=["5", "6", "7"])
    ap.add_argument("--dry", action="store_true", help="few balls, to see that every line runs; never a result")
    a = ap.parse_args()
    t0 = time.time()
    if a.what == "live":
        os.makedirs(a.out, exist_ok=True)
        with mp.get_context("spawn").Pool(WORLDS) as pool:
            for how in CONDITIONS:
                for part, n, seed in (("teach", 160 if a.dry else TEACH, 7100), ("fresh", 80 if a.dry else FRESH, 7200)):
                    got = pool.map(live, [(a.life, n // WORLDS, seed, how, k) for k in range(WORLDS)])
                    np.savez(os.path.join(a.out, f"{how}_{part}.npz"), **{k: np.concatenate([g[k] for g in got]) for k in got[0]})
                print(f"LIVED {how} {round(time.time() - t0)} s", flush=True)
        return 0
    if a.what == "score":
        got = {}
        for s in a.seeds:
            for w in WHEN:
                f = os.path.join(a.path, f"s{s}_{w}.json")
                if os.path.exists(f):
                    got.setdefault(s, {})[w] = json.load(open(f))
        out = {**verdict(got), "brains": {s: {w: {k: r[k] for k in ("says", "faults", "known", "last_lag_in_slots", "touch_works_in_sight")} for w, r in x.items()} for s, x in got.items()}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("WHERE_LOST " + json.dumps(out))
        return 0
    import reach_seen_probe as P
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    wm, p = P.load(a.path, dev)
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin) for x in m.state_dict().values()]).clone()
    before, out, same = weights(), {"brain": a.path, "dry": a.dry}, {}
    for how in CONDITIONS:
        d = []
        for part in ("teach", "fresh"):
            with np.load(os.path.join(a.lived, f"{how}_{part}.npz")) as z:
                d.append({k: z[k] for k in z.files})
            key = (d[-1]["ball"][:, 0].copy(), d[-1]["act"].copy(), d[-1]["down"].copy())
            assert all(np.array_equal(u, v) for u, v in zip(key, same.setdefault(part, key))), "the three conditions did not live the same moments"
        assert not {tuple(b) for b in d[0]["ball"][:, 0].tolist()} & {tuple(b) for b in d[1]["ball"][:, 0].tolist()}, "a ball is in both sets"
        out[how] = table(walk(wm, p.skin, d[0], dev), walk(wm, p.skin, d[1], dev), *d, dev)
        print(how, json.dumps(out[how]), round(time.time() - t0), flush=True)
    assert torch.equal(before, weights()), "the asking changed the brain"
    out.update(judge(out), chances=chances(a.path) if os.path.exists(os.path.join(a.path, "returns.jsonl")) else None, seconds=round(time.time() - t0))
    json.dump(out, open(a.out, "w"), indent=1)
    print("ASKED " + json.dumps({k: out[k] for k in ("brain", "says", "faults", "known", "last_lag_in_slots", "chances", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
