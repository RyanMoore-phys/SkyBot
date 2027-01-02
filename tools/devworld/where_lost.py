"""Where does a hidden ball get lost? (GOV-038 3.23): asked of kept brains from outside, nothing in them changed or taught.

A ball is seen, then one of two equal lids covers it (lid_world.py); which one is a coin. The arm makes random held movements that follow nothing. A reader is taught on
some balls to say on which side the ball lies, and scored on others, LAG moments after the lids came down (-1: the last moment in sight, 0: the first under the lid). It reads
  picture     the picture of that moment alone, and body the 50 body numbers WM2 reads: both must be at chance from 0 on, or the lids give the answer away
  slots       WM2's slots: all that its planner and its touch sense ever read
  shut        the slots of the same brain with its eyes SHUT since the ball was last seen: imagined on through the true movements
  scene       WM2's scene memory `h`, which nothing that acts reads (wm2.scene_token is off)
  ahead       the slots at the end of the planner's look ahead (8 moments of one held movement, here the one to the left place)
No reader is taught for these: the brain's own touch sense compares the two looks ahead, to the left and to the right place, as the planner would:
  touch       from what it holds with its eyes open;      touch_shut      from `shut`: the same touch sense, the same ball, only the lids were not looked at
Beside it the same balls and movements with the ball of glass (`unseen`: what luck gives) and with no lid drawn (`open`: what the tool finds when nothing is hidden).
Read at AIM (2), when half of the hands are not yet at a lid (they get there after 3 moments in the middle), and at LONG (8): how long it lasts.
A "no" means: not by these readers, taught on this many balls.

    where_lost.py live --life LIFE_DIR --out DIR             (once: what is seen and felt does not depend on the brain)
    where_lost.py ask BRAIN_DIR --lived DIR --out FILE       BRAIN_DIR holds out/brain; --newborn: the same brain before its first lesson
    where_lost.py score DIR --seeds 5 6 7
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
WORLDS, BATCH, TEACH, FRESH, STEPS, AHEAD, READS = 8, 100, 3200, 800, 40, 8, 50      # READS: WM2 reads the first 50 body numbers of 5,170; the rest would fill the memory
RARE = 0.002                                                     # of the moments under a lid may differ by more than the card's usual rounding
LAGS, AIM, LONG = (-1, 0, 1, 2, 4, 8, 16), 2, 8
STUDY = 1000                                          # lessons of the slot-by-slot reader
CONDITIONS = {"hidden": dict(glass=False, shown=True), "unseen": dict(glass=True, shown=True), "open": dict(glass=False, shown=False)}
PLACES, FEELS = ("picture", "body", "slots", "shut", "scene", "ahead"), ("touch", "touch_shut")
THERE, LEAD, PARTLY, SEEN, LUCK, FEWEST = 0.65, 0.10, 0.05, 0.85, 0.60, 200      # share right: there (and this far above `unseen`); a little above it; the tool works; no more than luck; balls to score on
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
        for n, v in zip(out, (np.round(np.asarray(o) * 255).astype(np.uint8), P.sense(i)[:READS], a, w.covered, met, w.target(), to)):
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
    """What one brain makes of it -> {place: {lag: [balls, ...]}}, and under FEELS which of the two looks ahead feels more like touching (above 0: the right one)."""
    from developmental_ai.policy.body_planner import TouchCost
    lag, _ = lag_of(c["down"], c["met"])
    n, core, cost = len(lag), wm.rssm, TouchCost(skin)
    got = {p: {k: [None] * n for k in LAGS} for p in (*PLACES, *FEELS)}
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
            feels = []
            for state in (st, shut):
                looks = []
                for side in (0, 1):
                    q = {k: v[pick] for k, v in state.items()}
                    a, far = torch.as_tensor(c["to"][b[here], 0, side], device=dev).float(), 0.0
                    for u in range(AHEAD):
                        q = core.imagine_step(q, a)
                        if u >= AHEAD // 2:                            # plan_held's own sum
                            far = far + (cost(core.slots_of(q)) ** 2).mean(-1)
                    if state is st and side == 0:
                        ahead = core.slots_of(q).flatten(1).float().cpu()
                    looks.append(far)
                feels.append((looks[0] - looks[1]).float().cpu())      # right minus left, turned round: a smaller cost feels more like touching
            for j, i in enumerate(here):
                k = int(lag[b[i], t])
                for p, v in (("picture", small[i]), ("body", torch.as_tensor(c["body"][b[i], t, :READS])), ("slots", sl[i]), ("shut", sh[i]), ("scene", st["h"][i].float().cpu()), ("ahead", ahead[j]), ("touch", feels[0][j]), ("touch_shut", feels[1][j])):
                    got[p][k][b[i]] = v.clone()
    return got


def told(X, y, Xf, dev, folds=5, slots=0):
    """The side (+1 | -1) of fresh balls by a straight and a curved reader (kernel ridge) and, for `slots` of this width, one of the touch sense's own make, which does not
    care in WHICH slot the ball is. Which one, and how strict, is settled on the taught balls alone."""
    plain = (X, Xf)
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
    fold, best = torch.arange(len(X), device=dev) % folds, (-1.0, None, 0.0)
    for K, Kf in kinds:
        for strict in (1e-2, 1e-1, 1.0, 10.0, 100.0):
            right, first = 0.0, 0.0
            for f in range(folds):
                a, b = (fold != f).nonzero()[:, 0], (fold == f).nonzero()[:, 0]
                mean = y[a].mean()
                w = torch.linalg.solve(K[a][:, a] + strict * eye(len(a)), y[a] - mean)
                right += float(((K[b][:, a] @ w + mean).sign() == y[b]).sum())
                first = first if f else right
            if right > best[0]:
                best = (right, (K, Kf, strict), first)
    if slots:
        import reach_seen_probe as P
        from developmental_ai.policy.body_planner import SlotReader
        Z, Zf = (v.float().view(len(v), 1, -1, slots) for v in plain)
        yes, out = (y > 0).float().cpu()[:, None], (fold == 0).cpu()
        say = lambda a, b, c: P.told(P.teach(lambda: SlotReader(slots, 1), a, b, dev, touch=True, steps=STUDY), c, dev)[:, 0].sign()
        if float((say(Z[~out], yes[~out], Z[out]) == y.float().cpu()[out]).sum()) > best[2]:      # on the same fifth of the taught balls
            return say(Z, yes, Zf).numpy()
    K, Kf, strict = best[1]
    return (Kf @ torch.linalg.solve(K + strict * eye(len(K)), y - y.mean()) + y.mean()).sign().cpu().numpy()


def table(got, got_f, c, f, dev, width):
    """{place: {lag: share right}} on the fresh balls. FEELS: the share of balls whose own side feels more like touching than the other (what the planner goes by); `touch_rank` compares
    balls with each other instead (0.5 = luck) and so does not see a liking for one side. `balls`: [taught, scored]."""
    from developmental_ai.policy.body_planner import rank_score
    side = lambda d: np.where(d["ball"][:, 0, 0] > 0, 1.0, -1.0)
    (lag, ok), (lag_f, ok_f) = lag_of(c["down"], c["met"]), lag_of(f["down"], f["met"])
    rows = lambda l, o, k: np.flatnonzero(((l == k) & o).any(1))
    out = {"balls": {}, **{p: {} for p in (*PLACES, *FEELS, "touch_rank")}}
    for k in LAGS:
        i, j = rows(lag, ok, k), rows(lag_f, ok_f, k)
        out["balls"][k] = [len(i), len(j)]
        for p in PLACES:
            says = told(torch.stack([got[p][k][u] for u in i]), side(c)[i], torch.stack([got_f[p][k][u] for u in j]), dev, slots=width if p in ("slots", "shut", "ahead") else 0)
            out[p][k] = round(float((says == side(f)[j]).mean()), 4)
        for p in FEELS:
            out[p][k] = round(float((np.where(torch.stack([got_f[p][k][u] for u in j]).numpy() > 0, 1.0, -1.0) == side(f)[j]).mean()), 4)
        r = rank_score(torch.stack([got_f["touch"][k][u] for u in j]).numpy(), side(f)[j] > 0)
        out["touch_rank"][k] = None if r is None else round(r, 4)
    return out


def judge(r):
    """r[condition][place][lag]. One brain's answer, by the registered bars (GOV-038 3.23 and 3.23.1)."""
    at = lambda c, p, k: r[c][p][k] if k in r[c][p] else r[c][p][str(k)]
    def level(p, k):
        h, u = at("hidden", p, k), at("unseen", p, k)
        return "yes" if h >= THERE and h >= u + LEAD else "partly" if h >= 0.5 + PARTLY and h >= u + PARTLY else "no"
    faults = [n for n, bad in {
        "the lids give it away": any(at("hidden", p, k) > LUCK for p in ("picture", "body") for k in LAGS if k >= 0),
        "a glass ball is known": any(at("unseen", p, k) > LUCK for p in (*PLACES, *FEELS) for k in (-1, 0, AIM, LONG)),
        "it is not seen before": at("hidden", "slots", -1) < SEEN,
        "the reader fails on a ball in sight": at("open", "slots", LONG) < SEEN,
        "the touch sense fails on a ball in sight": at("open", "touch", AIM) < THERE,
        "too few balls": min(at(c, "balls", LONG)[1] for c in CONDITIONS) < FEWEST}.items() if bad]
    aim = {p: level(p, AIM) for p in ("slots", "shut", "scene", "ahead", *FEELS)}
    late = {p: level(p, LONG) for p in ("slots", "shut", "scene")}
    yes = lambda p: aim[p] == "yes"
    says = ("void" if faults else "aims right" if yes("touch") else "looking spoils it" if yes("touch_shut") else "the touch sense does not take it up" if yes("ahead")
            else "lost in the look ahead" if yes("slots") else "already lost")
    return {"says": says, "faults": faults, "at_2": aim, "at_8": late,
            "scene_knows_more": bool(late["scene"] == "yes" and at("hidden", "scene", LONG) >= at("hidden", "slots", LONG) + LEAD),
            "likes_one_side": bool(at("hidden", "touch_rank", AIM) is not None and at("hidden", "touch_rank", AIM) >= THERE and not yes("touch"))}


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
    more = sum(bool(got[s]["after"]["scene_knows_more"]) for s in each if each[s] != "void")
    return {"answer": top if top and n[top] >= 2 else "no common answer", "scene_knows_more": more >= 2, "each": each, "complete": len(each) >= 3}


def same_from_the_lid_on(folder, part):
    """With the lids down nothing SkyBot gets may differ between a ball and a glass ball: then whatever is known later is memory. The card rounds: equal pictures come out up to 2 steps
    apart, and now and then a body number worked out from them jumps (0.0022 once in 12,000 moments between two runs of the very same life; GOV-038 3.23.2). A leak would be there in many
    moments, so it is refused when more than RARE of them differ by more than 0.001. And the readers are asked as well: `picture` and `body` alone must be at chance, or the brain is void."""
    h, u = ({k: np.load(os.path.join(folder, f"{how}_{part}_{k}.npy"), mmap_mode="r") for k in ("x", "body", "down", "met")} for how in ("hidden", "unseen"))
    lag, ok = lag_of(h["down"], h["met"])
    most, far = 0, []
    for b in range(len(lag)):
        t = np.flatnonzero((lag[b] >= 0) & ok[b])
        if len(t):
            most = max(most, int(np.abs(h["x"][b][t].astype(int) - u["x"][b][t]).max()))
            far.append(np.abs(h["body"][b][t] - u["body"][b][t]).max(1))
    far = np.concatenate(far)
    assert most <= 2, f"the picture tells a ball from a glass ball ({most} steps)"
    assert (far > 1e-3).mean() <= RARE, f"the body tells a ball from a glass ball in {int((far > 1e-3).sum())} of {len(far)} moments"
    return {"moments": len(far), "apart": int((far > 1e-3).sum()), "most": round(float(far.max()), 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("live", "ask", "score"))
    ap.add_argument("path", nargs="?")
    ap.add_argument("--life")
    ap.add_argument("--lived")
    ap.add_argument("--out")
    ap.add_argument("--seeds", nargs="+", default=["5", "6", "7"])
    ap.add_argument("--teach", type=int, default=TEACH, help="balls to teach on")
    ap.add_argument("--fresh", type=int, default=FRESH, help="balls to score on")
    ap.add_argument("--first", type=int, default=7100, help="the balls' own numbers: another one gives other balls and movements")
    ap.add_argument("--parts", nargs="+", default=[f"{h}_{p}" for h in CONDITIONS for p in ("teach", "fresh")], help="only these")
    ap.add_argument("--newborn", action="store_true", help="the same make of brain before its first lesson: what the design alone gives")
    ap.add_argument("--dry", action="store_true", help="few balls, to see that every line runs; never a result")
    a = ap.parse_args()
    t0 = time.time()
    if a.what == "live":
        os.makedirs(a.out, exist_ok=True)
        size = 10 if a.dry else BATCH
        with ProcessPoolExecutor(WORLDS, mp_context=mp.get_context("spawn")) as pool:      # not a Pool: that one waits for ever when a worker is killed
            for how in CONDITIONS:
                for part, n, seed in (("teach", 160 if a.dry else a.teach, a.first), ("fresh", 80 if a.dry else a.fresh, a.first + 100)):
                    if f"{how}_{part}" not in a.parts:
                        continue
                    files = {}
                    for k, g in enumerate(pool.map(live, [(a.life, size, seed, how, k) for k in range(n // size)])):
                        for key, v in g.items():
                            if key not in files:
                                files[key] = np.lib.format.open_memmap(os.path.join(a.out, f"{how}_{part}_{key}.npy"), "w+", v.dtype, (n, *v.shape[1:]))
                            files[key][k * size:(k + 1) * size] = v
                    [v.flush() for v in files.values()]
                print(f"LIVED {how} {round(time.time() - t0)} s", flush=True)
        print("the same from the lid on:", {p: same_from_the_lid_on(a.out, p) for p in ("teach", "fresh") if {f"hidden_{p}", f"unseen_{p}"} <= set(a.parts)}, "moments", flush=True)
        return 0
    if a.what == "score":
        got = {}
        for s in a.seeds:
            for w in WHEN:
                f = os.path.join(a.path, f"s{s}_{w}.json")
                if os.path.exists(f):
                    got.setdefault(s, {})[w] = json.load(open(f))
        kinds = {(r["dry"], r["tree"]) for x in got.values() for r in x.values()}
        if len(kinds) != 1 or (next(iter(kinds))[0] and not a.dry):
            raise SystemExit(f"WHERE_LOST these records are not of one kind, or practice: {sorted(map(str, kinds))}")
        out = {**verdict(got), "brains": {s: {w: {k: r[k] for k in ("says", "faults", "at_2", "at_8", "scene_knows_more", "likes_one_side")} for w, r in x.items()} for s, x in got.items()}}
        json.dump(out, open(os.path.join(a.path, "score.json"), "w"), indent=1)
        print("WHERE_LOST " + json.dumps(out))
        return 0
    import reach_seen_probe as P
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    wm, p = P.load(a.path, dev)
    assert wm.proprio_dim == READS, f"this brain reads {wm.proprio_dim} body numbers"
    if a.newborn:
        from developmental_ai.world_model.wm2 import WM2WorldModel
        kw = {k: v for k, v in json.load(open(os.path.join(a.path, "out", "brain", "logs", "checkpoints", "world_model_arch.json"))).items() if k != "kind"}
        torch.manual_seed(0)
        wm = WM2WorldModel(**{**kw, "record": False}).to(dev).eval()
    weights = lambda: torch.cat([x.flatten().float().cpu() for m in (wm, p.skin) for x in m.state_dict().values()]).clone()
    before, out, same = weights(), {"brain": a.path, "newborn": a.newborn, "dry": a.dry, "tree": os.path.basename(os.getcwd())}, {}
    for how in CONDITIONS:
        d = []
        for part in ("teach", "fresh"):
            d.append({k: np.load(os.path.join(a.lived, f"{how}_{part}_{k}.npy"), mmap_mode="r") for k in ("x", "body", "act", "down", "met", "ball", "to")})
            key = (d[-1]["ball"][:, 0].copy(), d[-1]["act"].copy(), d[-1]["down"].copy())
            assert all(np.array_equal(u, v) for u, v in zip(key, same.setdefault(part, key))), "the three conditions did not live the same moments"
        assert not {tuple(b) for b in d[0]["ball"][:, 0].tolist()} & {tuple(b) for b in d[1]["ball"][:, 0].tolist()}, "a ball is in both sets"
        out[how] = table(walk(wm, p.skin, d[0], dev), walk(wm, p.skin, d[1], dev), *d, dev, wm.rssm.D)
        print(how, json.dumps(out[how]), round(time.time() - t0), flush=True)
    assert torch.equal(before, weights()), "the asking changed the brain"
    out.update(judge(out), chances=chances(a.path) if os.path.exists(os.path.join(a.path, "returns.jsonl")) else None, seconds=round(time.time() - t0))
    json.dump(out, open(a.out, "w"), indent=1)
    print("ASKED " + json.dumps({k: out[k] for k in ("brain", "newborn", "says", "faults", "at_2", "at_8", "scene_knows_more", "likes_one_side", "chances", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
