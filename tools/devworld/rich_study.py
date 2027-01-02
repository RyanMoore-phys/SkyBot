"""The lawful lamp of the rich play world: too little study, or stuck? (GOV-038 3.24)

The brains of 3.22 lived 10,240 decisions in the rich play world and neither draw its lamps nor foresee the lawful one. A copy of each goes on studying the moments it lived
there, and only those (study_on.py --newest); no new moment comes in. Asked of every snapshot, on babbling it never lived:
  now       how much of a lit lamp's colour it draws while it looks at it;      ahead    the same 4 moments on, with no picture (play_goals.knows_lamps)
1 = all of it, 0 = no better than always saying that lamp's mean colour; far below 0 = it draws a dark lamp. The noisy lamp is beside it: nobody can foresee that one.

    rich_study.py ask LIFE --seed 5 --at SNAP... --out FILE      LIFE = .../life_s5/4_play
    rich_study.py score DIR --seeds 5 6 7
    rich_study.py lived LIFE --seed 5 --at SNAP... --out FILE      the same two questions on the very moments it studied, beside the fresh ones (GOV-038 3.24.2): does it
                                                              not even draw what it studied (a rare thing has no say), or only what it did not (too few moments)?
    rich_study.py why DIR --seeds 5 6 7
    rich_study.py stay LIFE --seed 5 --out FILE      LIFE = .../life_s5 with 4_play, 5_play, 6_play, 7_play: the same brain after each stay in that room (GOV-038 3.24.4)
    rich_study.py stayed DIR --seeds 5 6 7
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
EPISODES, FORESEES, DRAWS, LEAK, FULL, NEWEST = 240, 0.5, 0.5, 0.3, 20000, 5120      # half of it; the noisy lamp foreseen by more than this: the exam gives it away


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


LEARNED = 0.8


def burning(F, mask) -> np.ndarray:
    """Which lamp burns in each picture [..., 64, 64, 3]: a lamp that is off is grey, one that is on never is. Read from the picture, as the joints are a split second ahead of the lamps."""
    out = np.full(F.shape[:-3], "between", object)
    for z, m in mask.items():
        out[np.ptp(F[..., np.kron(m, np.ones((2, 2), bool)), :].astype(float).mean(-2), axis=-1) > 40] = z
    return out


def lived(streams, mask) -> dict:
    """The whole episodes a life kept, in the form of the exam's babbling. A moment's movement is the one made at it, as in a lesson."""
    import reach_world as W
    F, A = [], []
    for x in streams:
        ends = np.flatnonzero(np.asarray(x["dones"]).ravel() > 0.5)
        for a, b in zip(np.r_[0, ends[:-1] + 1], ends + 1):
            if b - a == W.T:
                F.append(np.asarray(x["observations"][a:b]).reshape(W.T, 3, W.SIZE, W.SIZE).transpose(0, 2, 3, 1)), A.append(np.asarray(x["actions"][a:b], np.float32))
    F = np.stack(F)
    return {"F": F, "A": np.stack(A), "zone": burning(F, mask)}


def why(row) -> str:
    """row: the last snapshot, {lived, fresh: {now: {lawful}}}."""
    own, new = row["lived"]["now"]["lawful"], row["fresh"]["now"]["lawful"]
    return "no say" if own < DRAWS else "too few moments" if own >= LEARNED and new < DRAWS else "between"


STAYS = ("4_play", "5_play", "6_play", "7_play")


def learned(rows) -> str:
    """rows: one a stay, in order, each {now, ahead: {lawful, noisy}, aims, aims_at_random}."""
    if max(r["ahead"]["noisy"] for r in rows) > LEAK or rows[0]["ahead"]["lawful"] >= FORESEES:
        return "void"
    return "learned" if rows[-1]["ahead"]["lawful"] >= FORESEES else "sees it, does not foresee it" if rows[-1]["now"]["lawful"] >= DRAWS else "not learned"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ask", "score", "lived", "why", "stay", "stayed"))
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
    if a.what == "stayed":
        got = {s: json.load(open(os.path.join(a.path, f"life_s{s}", "stay.json"))) for s in a.seeds}
        if any(r["dry"] for r in got.values()) and not a.dry:
            raise SystemExit("RICH_STAY a practice record is no result")
        each = {s: r["says"] for s, r in got.items()}
        steers = {s: r["rows"][-1]["aims"].get("lawful", 0) > r["rows"][-1]["aims_at_random"].get("lawful", 0) for s, r in got.items()}
        out = {"answer": common(each), "each": each, "aims_at_the_lamp_more_than_at_random": steers, "rows": {s: r["rows"] for s, r in got.items()}}
        json.dump(out, open(os.path.join(a.path, "stayed.json"), "w"), indent=1)
        print("RICH_STAY " + json.dumps(out))
        return 0
    if a.what == "why":
        got = {s: json.load(open(os.path.join(a.path, f"s{s}", "lived.json"))) for s in a.seeds}
        out = {"answer": common({s: r["says"] for s, r in got.items()}), "each": {s: r["says"] for s, r in got.items()}, "last": {s: r["rows"][-1] for s, r in got.items()}}
        json.dump(out, open(os.path.join(a.path, "why.json"), "w"), indent=1)
        print("RICH_WHY " + json.dumps(out))
        return 0
    import torch
    import play_goals as G
    import play_life as PL
    import reach_seen_probe as P
    from tools.devworld.reach_body import world_of
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, _ = P.load(a.path if a.what != "stay" else os.path.join(a.path, STAYS[0]), dev)
    kw = world_of("rich", a.seed)
    side = kw.pop("lawful_side")
    if a.what == "stay":
        test, mask, rows = G.babble(8 if a.dry else EPISODES, PL.TEST + 5000 + a.seed, side, **kw), G.lamp_mask(side), []
        zone = G.W.PlayWorld(seed=0, lawful_side=side, render=False, **kw).zone
        for i, n in enumerate(STAYS):
            life = os.path.join(a.path, n)
            wm, _ = P.load(life, dev)
            d = torch.load(os.path.join(life, "out/brain/logs/checkpoints/body_planner.pt"), map_location="cpu", weights_only=False)
            before = int(d["lived"]) - sum(512 * int(x["segs"]) for x in json.load(open(os.path.join(life, "out/result.json")))["legs"])      # its decisions before this stay
            came = torch.load(os.path.join(a.path, ("3_lids", *STAYS)[i], "out/brain/logs/checkpoints/body_planner.pt"), map_location="cpu", weights_only=False)["Y"].numpy()
            felt = came[np.random.default_rng(1).integers(len(came), size=4000)]      # goals picked at random from the postures it came with (one_brain.read)
            rows.append({"stay": n, **{m: {k: round(v, 4) for k, v in G.knows_lamps(wm, test, mask, dev, ahead=s).items()} for m, s in (("now", 0), ("ahead", 4))}, "chances": chances(life),
                         "aims": PL.aims_of(d["aims"], zone, since=before), "aims_at_random": PL.aims_of([(before, f.tolist(), False) for f in felt], zone, since=before)})
            print("STAY", json.dumps(rows[-1]), flush=True)
        out = {"life": a.path, "dry": a.dry, "says": learned(rows), "rows": rows}
        json.dump(out, open(a.out, "w"), indent=1)
        print("STAYED " + json.dumps(out))
        return 0
    if a.what == "lived":
        import study_on as O
        mask, rows = G.lamp_mask(side), []
        sets = {"lived": lived([O.newest(x, NEWEST) for x in O.kept(a.path)], mask), "fresh": G.babble(8 if a.dry else EPISODES, PL.TEST + 5000 + a.seed, side, **kw)}
        for f in a.at:
            d = torch.load(f, map_location=dev, weights_only=False)
            wm.load_state_dict(d["wm"])
            wm.rssm.open_eye = bool(d.get("open_eye", wm.rssm.open_eye))
            rows.append({"lesson": int(d["lesson"]), **{w: {n: {k: round(v, 4) for k, v in G.knows_lamps(wm, x, mask, dev, ahead=s).items()} for n, s in (("now", 0), ("ahead", 4))} for w, x in sets.items()}})
        rows.sort(key=lambda r: r["lesson"])
        out = {"life": a.path, "dry": a.dry, "says": why(rows[-1]), "rows": rows, "moments": {w: {z: int((x["zone"] == z).sum()) for z in ("lawful", "noisy", "between")} for w, x in sets.items()},
               "same_as_the_room_says": round(float((burning(sets["fresh"]["F"], mask) == sets["fresh"]["zone"]).mean()), 4), "chances": chances(a.path)}
        json.dump(out, open(a.out, "w"), indent=1)
        print("LIVED " + json.dumps(out))
        return 0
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
