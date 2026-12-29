"""SkyBot's own loop, living in the play world: does it aim at what it can learn, and does that teach it more? (ASS-047 5.3; GOV-038 3.11)

`read` one finished life (evaluator only; nothing here reaches the brain):
  aims        where the hand is in the postures it chose as goals after its birth and the drive's first copies (`body_planner.goals`)
  hand        where the hand really was in that time (the return log)
  foreseen    how much of each lamp's colour its WM2 foresees 4 moments ahead, on random movements it never lived (play_goals.knows_lamps)
`score` the lives of two ways of choosing: progress, random. The bars are in the documents, frozen before the lives.

    MUJOCO_GL=egl PYTHONPATH=.:tools python tools/devworld/play_life.py read LIFE_DIR --toys lamps --seed 11 --out FILE
    python tools/devworld/play_life.py ceiling RUNS --toys rich      # after the `random` lives: exit 3 when the world is too easy to tell anything
    python tools/devworld/play_life.py score RUNS --seeds 11 12 13
"""
from fractions import Fraction
from pathlib import Path
import argparse
import math
import zipfile
import yaml
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."), os.path.dirname(os.path.abspath(__file__))]
WAYS = ("progress", "random")                                    # no `level` lives since GOV-038 3.15: on kept records its pay chose 0 to 1.5 % of the goals, so they were `random` lives
FROM = 4000                                                      # decisions: 2,000 of birth, then two copies of the drive (WMProgress.lag) for the pay to begin
TEST, EPISODES = 960_000, 60
LEAD = Fraction(1, 10)                                           # of its goals, on average over `random`
EASY = 0.90                                                      # a random life that foresees this much leaves nothing to show


def aims_of(aims, zone, since: int = FROM) -> dict:
    """Share of its chosen goals in each zone, and how many of them the pay chose. aims: (when, posture as cos and sin, chosen by the pay)."""
    import reach_world as R
    late = [a for a in aims if a[0] >= since]
    where = []
    for _, f, _ in late:
        q1, q2 = np.arctan2(f[2], f[0]), np.arctan2(f[3], f[1])
        where.append(zone((-R.L1 * np.sin(q1) - R.L2 * np.sin(q1 + q2), R.L1 * np.cos(q1) + R.L2 * np.cos(q1 + q2))))
    return {"n": len(late), "lawful_count": where.count("lawful"), "dark_count": where.count("between"), "by_pay": sum(bool(a[2]) for a in late), **{z: where.count(z) / max(1, len(where)) for z in ("lawful", "noisy", "between")}}


def identity(folder):
    cfg = yaml.safe_load((Path(folder) / "games/reach_seen.yaml").read_text())
    return {"way": cfg["primary"]["body_planner"]["goals"], "seed": cfg["game"]["world_seed"], "toys": cfg["game"]["toys"]}


def hand_of(rows):
    # One-based, complete episodes only. Two synchronous streams of 50 decisions each.
    late = [r["zones"] for r in rows if (r["episode"] - 1) * 100 >= FROM]
    total = sum(sum(z.values()) for z in late)
    return {"n": total, **{z: sum(x[z] for x in late) / max(1, total) for z in ("lawful", "noisy", "between")}}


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
    test = G.babble(EPISODES, TEST + seed, side, **kw)
    return {"decisions": int(d["lived"]), "lessons": int(d["count"]["learned"]) // p.learn_steps, "aims": aims_of(d["aims"], w.zone),
            "hand": hand_of(rows),
            "foreseen": G.knows_lamps(wm, test, G.lamp_mask(side), dev)}


def upset(folder: str):
    """Why this life must not decide anything (GOV-038 3.10.6), or None. Its WM2 collapsed, or its lessons were not all written down, so nobody can tell. Blindness to the lamps is told
    and voids nothing: a brain knows the lawful lamp from the feel of its hand without looking at it."""
    import lesson_watch as L
    f, done = os.path.join(folder, "lessons.npz"), os.path.join(folder, "play.json")
    push = None
    if os.path.exists(f):
        with np.load(f) as log:
            if int(log.get("resume", 0)):
                return "resumed study instead of a whole life"
            push = log["push"]
    at = None if push is None else L.collapsed(push)
    if at is not None:
        return f"collapsed at lesson {at}"
    if not os.path.exists(done):
        return "the life did not end"
    had = json.load(open(done))["lessons"]
    if push is None or not had or len(push) != had:
        return f"{0 if push is None else len(push)} of its {had} lessons were written down"
    return None


def quiet_of(aims):
    return aims["lawful_count"] + aims["dark_count"]


def checked(folder, way, seed, toys):
    """(one life's summary, None) or (None or it, why it must not decide anything). The one check of `ceiling` and `score` (ASS-049): the settings it lived by AND what its summary says it is."""
    try:
        why = upset(str(folder))
        if why:
            return None, why
        x = json.loads((Path(folder) / "play.json").read_text())
        expected = dict(way=way, seed=int(seed), toys=toys)
        if identity(folder) != expected or any(x.get(k) != v for k, v in expected.items()):
            return None, "wrong seed, arm or world"
        return x, problem(x, way)
    except BAD_RECORD as exc:
        return None, f"unreadable record ({exc})"


def problem(x, way):
    a = x["aims"]
    n, count, paid, dark = a["n"], a["lawful_count"], a["by_pay"], a["dark_count"]
    if x["decisions"] != 10240 or not all(type(i) is int for i in (n, count, paid, dark)) or not (min(count, dark) >= 0 and count + dark <= n and 0 <= paid <= n and n):
        return "invalid budget or goal counts"
    if (paid > 0) != (way != "random"):
        return f"unexpected paid choices ({paid} of {n})"
    if not math.isfinite(x["foreseen"]["lawful"]):
        return "invalid prediction"


def judge(lives, toys="lamps"):
    seeds = sorted(set.intersection(*(set(lives[w]) for w in WAYS)))
    issues = {f"{w}_s{s}": why for w in WAYS for s in seeds if (why := problem(lives[w][s], w))}
    def at(what, w, s):
        part = lives[w][s]["aims" if what == "quiet" else what]
        if what == "quiet":                                       # of its goals away from the flicker. A drive that only shuns what is uncertain likes the dark as well as the lawful lamp
            return Fraction(part["lawful_count"], quiet_of(part)) if quiet_of(part) else None
        return Fraction(part["lawful_count"], max(1, part["n"])) if what == "aims" else part["lawful"]

    more = lambda a, b: a is not None and b is not None and a > b
    wins = {k: [more(at(k, "progress", s), at(k, "random", s)) for s in seeds] for k in ("aims", "quiet", "foreseen")}
    lead = sum(at("aims", "progress", s) - at("aims", "random", s) for s in seeds) / len(seeds) if seeds else Fraction()
    ceiling = [s for s in seeds if toys == "rich" and at("foreseen", "random", s) >= EASY]
    empty = [f"random_s{s}" for s in seeds if not quiet_of(lives["random"][s]["aims"])]      # the control for a drive that only shuns the flicker saw nothing. A drive that never leaves the flicker is no gap in the evidence: it loses
    ok = seeds == ["11", "12", "13"] and not issues and not ceiling and not empty
    steers = ok and all(wins["aims"]) and all(wins["quiet"]) and lead >= LEAD
    pays = ok and all(wins["foreseen"])
    return {"version": 3, "toys": toys, "seeds": seeds, "issues": issues, "ceiling": ceiling, "no_quiet_goals": empty, "quiet_goals": {w: [quiet_of(lives[w][s]["aims"]) for s in seeds] for w in WAYS}, "valid": ok,
            "steers": steers, "lead_over_random": float(lead), "pays_off": pays, "wins": wins,
            "table": {k: {w: [None if at(k, w, s) is None else float(at(k, w, s)) for s in seeds] for w in WAYS} for k in ("aims", "quiet", "hand", "foreseen")},
            "noisy_aims": {w: [lives[w][s]["aims"]["noisy"] for s in seeds] for w in WAYS}}


def save(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False))
    tmp.replace(path)


BAD_RECORD = (KeyError, TypeError, ValueError, OSError, EOFError, zipfile.BadZipFile, yaml.YAMLError)


def archived(folder):
    try:
        return upset(folder) or "whole"
    except BAD_RECORD as exc:
        return f"unreadable archive ({exc})"


def sight_of(folder):
    import sight
    try:
        value = (sight.told(folder) or {}).get("seen")
        return value if value is not None and math.isfinite(value) else None
    except BAD_RECORD:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("read", "ceiling", "score"))
    ap.add_argument("path")
    ap.add_argument("--toys", choices=("lamps", "rich"), default="lamps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", default=[])
    ap.add_argument("--out")
    ap.add_argument("--settings", type=json.loads, help="what the life was lived under, as JSON; lives are compared only under the same")
    a = ap.parse_args()
    if a.what == "ceiling":                                       # asked before the `progress` lives are lived: they could not count
        got = {}
        for s in ("11", "12", "13"):
            x, why = checked(f"{a.path}/random_s{s}", "random", s, a.toys)
            if not why and not quiet_of(x["aims"]):
                why = "no goal away from the flicker: the score could decide nothing"
            if why:
                print("CEILING cannot be asked", s, why)
                return 2
            got[s] = x["foreseen"]["lawful"]
        easy = [s for s, v in got.items() if v >= EASY]
        print("CEILING", json.dumps({"random_foresees": got, "too_easy": easy}))
        return 3 if easy else 0
    if a.what == "score":
        if sorted(a.seeds) != ["11", "12", "13"]:
            ap.error("expected seeds 11 12 13 exactly once")
        lives = {w: {} for w in WAYS}
        import glob
        at = {(w, s): f"{a.path}/{w}_s{s}" for w in WAYS for s in a.seeds}
        void = {}
        for (w, s), folder in at.items():
            x, why = checked(folder, w, s, a.toys)
            if x is not None:
                lives[w][s] = x
            if why:
                void.setdefault(s, []).append(f"{w}: {why}")
        how = sorted({json.dumps(x.get("settings"), sort_keys=True) for v in lives.values() for x in v.values()})
        out = {**judge({w: {s: v for s, v in x.items() if s not in void} for w, x in lives.items()}, a.toys), "void": void, "settings": [json.loads(h) for h in how],
               "lamps_seen": {w: {s: sight_of(at[w, s]) for s in a.seeds} for w in WAYS},
               "chosen_by_pay": {w: {s: f"{x['aims']['by_pay']} of {x['aims'].get('n')}" for s, x in lives[w].items()} for w in WAYS},
               "set_aside": {os.path.basename(f): archived(f) for w, s in at for f in sorted(glob.glob(at[w, s] + "_requeued_*"))}}      # lives of these seeds that were lived again
        if len(how) != 1 or how[0] == "null":                    # lives lived under different settings, or nobody knows under which, are not compared
            out.update(valid=False, steers=False, pays_off=False)
        passed = out["steers"] and (a.toys == "lamps" or out["pays_off"])
        out["disposition"] = "inconclusive" if not out["valid"] else "pass" if passed else "fail"
        save(Path(a.path) / "score.json", out)
        print("PLAY " + json.dumps(out))
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    who = identity(a.path)
    if who["toys"] != a.toys or who["seed"] != a.seed or who["way"] not in WAYS:
        ap.error("requested life differs from game config")
    out = {"life": a.path, **who, "settings": a.settings, **read(a.path, a.toys, a.seed, dev)}
    save(a.out, out)
    print("LIFE " + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
