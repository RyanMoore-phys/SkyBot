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
from pathlib import Path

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
ENOUGH, RISING = 1800, 0.25                              # moments at the lawful lamp in all: twice those seed 5 learned by heart (3.24.3); foreseen by seed 5 at the end for 6 and 7 to follow


def learned(rows, fell=None) -> str:
    """rows: one a stay, in order, each {now, ahead: {lawful, noisy}, chances, ..}. fell: what broke in the brain on the way, or None (`broke`)."""
    if fell is not None or not all(np.isfinite(r[w][z]) for r in rows for w, z in (("now", "lawful"), ("ahead", "lawful"), ("ahead", "noisy"))):
        return "void"
    if max(r["ahead"]["noisy"] for r in rows) > LEAK or rows[0]["ahead"]["lawful"] >= FORESEES:
        return "void"
    if rows[-1]["ahead"]["lawful"] >= FORESEES:
        return "learned"
    if rows[-1]["now"]["lawful"] >= DRAWS:
        return "sees it, does not foresee it"
    return "not learned" if sum(r["chances"]["lawful"] for r in rows) >= ENOUGH else "still too few moments"


def broke(logs):
    """The lessons of every stay, in order, the first as the brain came -> what went wrong in the later ones, or None. A collapse by the rule of the five worlds (one_brain.fell)."""
    import one_brain as OB
    for i in range(1, len(logs)):
        at = OB.fell(logs[i]["push"], logs[i - 1]["push"])[0]
        if at is not None:
            return f"collapsed in {STAYS[i]} at lesson {at}"
        if not all(np.isfinite(logs[i][k]).all() for k in ("total", "reconstruction", "kl", "horizon")):
            return f"a lesson that is no number in {STAYS[i]}"
    return None


def steers(own, luck) -> bool:
    """Do its goals lie at the lawful lamp more than goals picked at random, by more than two standard errors?"""
    p, n = luck["lawful"], max(1, own["n"])
    return bool(own["lawful"] - p > 2 * np.sqrt(max(p * (1 - p), 1e-4) * (1 / n + 1 / max(1, luck["n"]))))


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
        aims = {s: {"than_as_it_came_to_the_stay": steers(r["rows"][-1]["aims"], r["rows"][-1]["aims_at_random"]), "than_before_the_room": steers(r["rows"][-1]["aims"], r["rows"][-1]["aims_before_the_room"])} for s, r in got.items()}
        out = {"answer": common(each), "each": each, "fell": {s: r["fell"] for s, r in got.items()}, "others_follow": bool("5" in got and each["5"] != "void" and got["5"]["rows"][-1]["ahead"]["lawful"] >= RISING), "aims_at_the_lamp_more": aims, "late": {s: r["late"] for s, r in got.items()}, "rows": {s: r["rows"] for s, r in got.items()}}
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
        import one_brain as OB
        logs, random_of = [], lambda w: torch.load(os.path.join(a.path, w, "out/brain/logs/checkpoints/body_planner.pt"), map_location="cpu", weights_only=False)["Y"].numpy()
        asked = lambda wm: {m: {k: round(v, 4) for k, v in G.knows_lamps(wm, test, mask, dev, ahead=s).items()} for m, s in (("now", 0), ("ahead", 4))}
        for i, n in enumerate(STAYS):
            life = os.path.join(a.path, n)
            wm, _ = P.load(life, dev)
            made = json.load(open(os.path.join(life, "out/brain/logs/checkpoints/world_model_arch.json")))
            OB.require(all(made.get(k) == v for k, v in OB.MADE.items()), f"{n}: without the opened eye or the cure")
            share = json.load(open(os.path.join(life, "out/result.json")))["legs"][0]["replay_mix"]["new_share"]
            OB.require(share >= OB.NEW, f"{n}: only {share} of its lessons were new")
            with np.load(os.path.join(life, "lessons.npz")) as log:
                logs.append({k: log[k] for k in ("push", "total", "reconstruction", "kl", "horizon")})
            d = torch.load(os.path.join(life, "out/brain/logs/checkpoints/body_planner.pt"), map_location="cpu", weights_only=False)
            before = int(d["lived"]) - sum(512 * int(x["segs"]) for x in json.load(open(os.path.join(life, "out/result.json")))["legs"])      # its decisions before this stay
            luck = {}
            for name, w in (("aims_at_random", ("3_lids", *STAYS)[i]), ("aims_before_the_room", "3_lids")):      # goals picked at random from the postures it came to this stay with (one_brain.read), and to the room
                came = random_of(w)
                luck[name] = PL.aims_of([(before, f.tolist(), False) for f in came[np.random.default_rng(1).integers(len(came), size=4000)]], zone, since=before)
            rows.append({"stay": n, **asked(wm), "chances": chances(life), "new_share": share, "aims": PL.aims_of(d["aims"], zone, since=before), **luck})
            print("STAY", json.dumps(rows[-1]), flush=True)
        late = []                                                  # told: the same questions of the last stay's own snapshots. One reading near a bar may wobble
        for f in sorted(Path(a.path, STAYS[-1], "snaps").glob("snap_*.pt"), key=lambda f: int(f.stem.split("_")[1]))[-4:]:
            x = torch.load(f, map_location=dev, weights_only=False)
            wm.load_state_dict(x["wm"])
            late.append({"lesson": int(x["lesson"]), **asked(wm)})
        fell = broke(logs)
        out = {"life": a.path, "dry": a.dry, "says": learned(rows, fell), "fell": fell, "rows": rows, "late": late}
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
