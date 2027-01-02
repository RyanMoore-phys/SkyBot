"""One brain, five worlds in a row, never reset (GOV-038 3.22). Does it collapse, does it go on seeing, and what does it keep?

The worlds: `table` (the ball), `rails` (two discs on rails: nothing of the table), `lids` (the ball gets covered), `play` (the rich lamps), `table` again. The brain lives 10,240
decisions in each. How it learns is the SAME in all five; only the world changes, and nobody tells it.

`game`   writes one world's game file, `games/reach_seen.yaml` (the readers look for a game of that name)
`door`   marks, in the memory a brain takes into its next world, where the last world broke off. Without it some clips would show it a jump from one world into the other as if it had happened
`lived`  is a stretch whole? By its own record, not by brain_portability's exit code: that also says "fail" when the drawing error did not fall, and would throw away a collapsed brain and one with nothing left to gain
`read`   asks a finished stretch of life what the brain can do now, always in the first table world: reaching; the two lids; the lamps. Nothing is learned by being asked
`score`  the whole life. The bars are in GOV-038 3.22, written down before it ran. Evaluator only: nothing here reaches the brain.

    python tools/devworld/one_brain.py game --world lids --seed 5 --log L/returns.jsonl --out L/games/reach_seen.yaml
    MUJOCO_GL=egl PYTHONPATH=.:tools:tools/devworld python tools/devworld/one_brain.py read LIFE --stretch 3 [--dry]
    python tools/devworld/one_brain.py score LIFE --seed 5 [--dry]
    python tools/devworld/one_brain.py door LIFE/3_lids/out/brain        python tools/devworld/one_brain.py lived LIFE/3_lids --stretch 3 [--dry]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, ".."), HERE]
WORLDS = ("table", "rails", "lids", "play", "table")
NAMES = tuple(f"{i}_{w}" for i, w in enumerate(WORLDS, 1))
LIVED, SHORT, SHORT_M = 10240, 1024, 2560                        # decisions in one world; in a dry one; in a dry one with a small memory, which it must fill (3.26.1)
ADDS = {"table": {}, "rails": {"place": "rails"}, "lids": {"place": "lids"}, "play": {"toys": "rich"}}
SEES, REACH, FARTHER, LONG = 0.5, 0.10, 0.02, 1000                # of the ball drawn; metres; metres farther than after the first world; lessons a hard push may last before it is a collapse
OUT = 30000                                                     # moments a stream the usual memory of this test holds: a whole life
NEW = 0.35                                                       # of its lessons about the world it lives in. Without MEM-1 at most 0.31, 0.19, 0.14, 0.11 in worlds 2 to 5; with it about 0.55, 0.50, 0.47, 0.46
MADE = {"calm_sort": True, "part_limit": 5.0, "trusted_parts": True, "open_eye": True}


def stay(dry, memory):
    return LIVED if not dry else SHORT if memory >= OUT else SHORT_M


def require(ok, why):
    if not ok:
        raise SystemExit(f"ONE_BRAIN {why}")


def game(world, seed, log, dry=False, change="none"):
    """reach_seen.yaml with this world, and with one way of learning for all of them: the touch reader, and goals chosen by learning progress."""
    import yaml
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "..", "configs", "games", "body", "reach_seen.yaml")))
    cfg["game"].update(return_log=log, world_seed=int(seed), **ADDS[world])
    if change != "none":
        from new_world import CHANGES
        require(world == "table", "only the table world is changed")
        cfg["game"]["world"] = dict(CHANGES[change])
    if world != "rails":
        cfg["game"]["ball"] = "seen"
    cfg["primary"]["curiosity"] = {"wm_progress": {"enabled": True, "lag": 40 if dry else 500}}
    cfg["primary"]["body_planner"].update(goals="progress", birth=400 if dry else 2000)
    return cfg


def rises(push, before):
    """Every sudden rise of a stretch's pushes, by GOV-039 8.22's rule (20 lessons in a row above 5 times the middle of the 300 before them), the stretch before it in view.
    -> [{"at": lesson, "for": lessons until the middle of 300 is back under 5 times what it was, or None = not before the stretch ended, "left": lessons the stretch still had}]"""
    from lesson_watch import collapsed
    old = np.asarray(before, float)[-300:]
    y = np.nan_to_num(np.concatenate((old, np.asarray(push, float))), nan=1e30, posinf=1e30)
    middles = np.median(np.lib.stride_tricks.sliding_window_view(y, 300), 1)
    out, i = [], 0
    while len(y) - i > 320 and (at := collapsed(y[i:])) is not None:
        at += i
        was = middles[max(0, at - 300)]
        back = np.flatnonzero(middles[at:] <= 5 * was)
        out.append({"at": at - len(old), "for": int(back[0]) if len(back) else None, "left": len(y) - at})
        if not len(back):
            break
        i = at + int(back[0])                                     # from here on 300 quiet lessons lie ahead: they are the next rise's "before"
    return out


def fell(push, before):
    """(the lesson a collapse began or None, all rises). A collapse is a rise that lasts LONG lessons, or to the end of the stretch, or 20 lessons whose push is no number."""
    from lesson_watch import collapsed
    got = rises(push, before)
    broken = collapsed(np.where(np.isfinite(np.asarray(push, float)), 1.0, np.nan))      # only the numbers that are none
    long = next((r["at"] for r in got if r["for"] is None or r["for"] >= LONG), None)
    at = [x for x in (broken, long) if x is not None]
    return (min(at) if at else None), got


def judge(x):
    """x: fell [5], whole, table_seen [5], reach_m [5] -> the verdict of GOV-038 3.22."""
    calm = x["whole"] and all(f is None for f in x["fell"])
    num = lambda v: v is not None and math.isfinite(v)
    able = lambda i: num(x["table_seen"][i]) and x["table_seen"][i] >= SEES and num(x["reach_m"][i]) and x["reach_m"][i] <= REACH
    first, last = able(0), able(-1)
    kept = first and last and x["reach_m"][-1] <= x["reach_m"][0] + FARTHER + 1e-12
    verdict = "collapsed" if not calm else "holds" if kept else "forgets" if first else "late: able only after the first world" if last else "never able: nothing could be kept"
    return {"verdict": verdict, "calm": bool(calm), "able_after_the_first_world": bool(first), "able_at_the_end": bool(last), "kept": bool(kept)}


def door(brain):
    """In the memory a brain takes along: the last moment of every stream is where it was cut off. No clip may run over it (`restarts`, the replay's own mark)."""
    streams = sorted(Path(brain).glob("logs/checkpoints/replay_buffer/stream_*"))
    require(len(streams) == 2, f"{brain}: {len(streams)} streams of memory, not 2")
    for s in streams:
        r, n = np.load(s / "restarts.npy"), json.load(open(s / "manifest.json"))["n"]
        require(len(r) == n and n > 0, f"{s}: a memory of {len(r)} moments that says {n}")
        r[-1] = True
        np.save(s / "restarts.npy", r)


def lived(stretch, k, dry, memory=OUT):
    """Did this stretch run to its end? Whatever became of the brain in it: that is for the score."""
    import torch
    res = json.load(open(Path(stretch) / "out/result.json"))
    require("error" not in res and len(res.get("legs", ())) == 1, f"{stretch}: the life broke off: {res.get('error')}")
    p = torch.load(Path(stretch) / "out/brain/logs/checkpoints/body_planner.pt", map_location="cpu", weights_only=False)
    require(int(p["lived"]) == k * stay(dry, memory), f"{stretch}: {p['lived']} decisions lived in all, not {k * stay(dry, memory)}")


def finished(life, segs):
    """Did a stretch of a new-worlds life run to its end? A brain that already knows such a world has nothing left to draw better: that is no failure (GOV-038 3.27.2)."""
    res = json.load(open(Path(life) / "out/result.json"))
    legs = res.get("legs", ())
    require("error" not in res and len(legs) == 1 and legs[0]["finite"] and legs[0]["trained"] and int(legs[0]["steps"]) == 512 * segs, f"{life}: the life broke off: {res.get('error')}, {[(x.get('steps'), x.get('finite')) for x in legs]}")


def read(life, k, dry, memory=OUT):
    import torch
    import hidden as H
    import play_goals as G
    import play_life as PL
    import play_world as W
    import reach_seen_probe as P
    from tools.devworld.reach_body import world_of
    here, table = os.path.join(life, NAMES[k - 1]), os.path.join(life, NAMES[0])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wm, p = P.load(here, dev)
    seed = int(os.path.basename(os.path.abspath(life)).split("_s")[-1])
    d = torch.load(os.path.join(here, "out", "brain", "logs", "checkpoints", "body_planner.pt"), map_location="cpu", weights_only=False)
    out = {"life": here, "stretch": k, "world": WORLDS[k - 1], "dry": dry, "lived": int(p.lived), "lessons": int(p.count["learned"]) // p.learn_steps, "touched": int(p.touched)}
    out["reach"] = P.exam(wm, table, p.skin, dev, 30, balls=8 if dry else 120, moments=3 if dry else 50)
    if k in (2, 3, 5):                                            # before the lids, after them, and at the end
        out["hidden"] = {n: H.exam(wm, table, p.skin, dev, 6000 + seed, wait=0, balls=8 if dry else H.BALLS, moments=24 if dry else H.MOMENTS, **kw) for n, kw in H.CONDITIONS.items()}
    if k in (3, 4, 5):                                            # before the lamps, after them, and at the end
        kw = world_of("rich", seed)
        side = kw.pop("lawful_side")
        out["lamps"] = G.knows_lamps(wm, G.babble(4 if dry else PL.EPISODES, PL.TEST + seed, side, **kw), G.lamp_mask(side), dev)
        if k == 4:
            zone = W.PlayWorld(seed=0, lawful_side=side, render=False, **kw).zone
            start = (k - 1) * stay(dry, memory)
            out["aims"] = PL.aims_of(d["aims"], zone, since=start)
            y = torch.load(os.path.join(life, NAMES[2], "out", "brain", "logs", "checkpoints", "body_planner.pt"), map_location="cpu", weights_only=False)["Y"].numpy()      # goals picked at random from the postures it came with
            y = y[np.random.default_rng(1).integers(len(y), size=4000)]
            out["aims_at_random"] = PL.aims_of([(start, f.tolist(), False) for f in y], zone, since=start)
    return out


def outlasts(x):
    """GOV-038 3.26: after EVERY later world, can it still do what it could after the first one? By the same bars as `judge`. x: as there."""
    num = lambda v: v is not None and math.isfinite(v)
    able = [num(s) and s >= SEES and num(r) and r <= REACH for s, r in zip(x["table_seen"], x["reach_m"])]
    kept = [able[0] and able[i] and x["reach_m"][i] <= x["reach_m"][0] + FARTHER + 1e-12 for i in range(1, 5)]
    return {"kept_after": dict(zip(NAMES[1:], map(bool, kept))), "outlasts": bool(x["whole"] and all(f is None for f in x["fell"]) and all(kept))}


def score(life, seed, dry, memory=OUT):
    import hidden as H
    from learning_checks import longest, worst
    each, got, pushes, whole = stay(dry, memory), [], [], True
    for k, n in enumerate(NAMES, 1):
        d = Path(life) / n
        r = json.load(open(d / "read.json"))
        require(r["stretch"] == k and Path(r["life"]).resolve() == d.resolve() and r["dry"] is dry, f"{n}: another stretch's record")
        require(r["lived"] == k * each, f"{n}: {r['lived']} decisions lived, not {k * each}: not one unbroken life")
        made = json.load(open(d / "out/brain/logs/checkpoints/world_model_arch.json"))
        require(all(made.get(a) == b for a, b in MADE.items()), f"{n}: without the opened eye or the cure")
        mix = json.load(open(d / "out/result.json"))["legs"][0]["replay_mix"]      # what its lessons were made of: the memory and the share of new moments must have worked
        r["lessons_from_this_world"], r["moments_it_can_study"] = mix["new_share"], mix["usable"]["all_usable"]
        require(k == 1 or mix["new_share"] >= NEW, f"{n}: only {mix['new_share']} of its lessons were about the world it lived in")
        older = mix["usable"]["all_usable"] - mix["usable"]["new_usable"]
        require(k == 1 or memory < OUT or older >= .95 * got[-1]["moments_it_can_study"], f"{n}: it lost the memory of the worlds before")
        require(k == 1 or memory >= OUT or (mix["usable"]["all_usable"] <= 2 * memory and older == 0), f"{n}: its memory was to hold {memory} moments a stream, and {older} older ones are still in it")
        with np.load(d / "lessons.npz") as log:
            log = {x: log[x] for x in log.files}
        require(not int(log["resume"]) and not float(log["cap"]), f"{n}: not a whole stretch")
        before = got[-1]["lessons"] if got else 0
        require(len(log["push"]) == r["lessons"] - before, f"{n}: {len(log['push'])} lessons written down, {r['lessons'] - before} studied")
        pushes.append(log["push"])
        whole &= all(np.isfinite(log[x]).all() for x in ("total", "reconstruction", "kl", "horizon"))
        r["hardest_push"], r["longest_hold"] = float(np.nan_to_num(log["push"], nan=1e30, posinf=1e30).max()), longest(log)
        r["drawing_worst"], r["at"] = worst(log["reconstruction"]) if len(log["push"]) > 400 else (None, None)
        r["drawing_error"] = [round(float(np.mean(v)), 6) for v in np.array_split(log["reconstruction"], 20)]      # how fast it gets used to a world: told
        for name in ("sight", "sight_table"):
            s = json.load(open(d / f"{name}.json"))
            require(Path(s["life"]).resolve() == d.resolve(), f"{n}: another brain's sight")
            r[name] = s["seen"]
        got.append(r)
    cut = [fell(p, pushes[i - 1] if i else ()) for i, p in enumerate(pushes)]
    x = {"fell": [c[0] for c in cut], "rises": [c[1] for c in cut], "push_level": [float(np.median(p[-1000:])) for p in pushes], "whole": bool(whole), "table_seen": [r["sight_table"] for r in got], "reach_m": [r["reach"]["final_m"] for r in got]}
    asked = lambda what, f: [f(r[what]) if what in r else None for r in got]
    return {"seed": seed, "dry": dry, "memory": memory, **judge(x), **outlasts(x), **x, "own_world_seen": [r["sight"] for r in got],
            "lids_right": asked("hidden", lambda h: {c: h[c]["right"] for c in h}), "lids_passed": asked("hidden", H.passes), "lamp_foreseen": asked("lamps", lambda v: v["lawful"]),
            "aims": got[3]["aims"], "aims_at_random": got[3]["aims_at_random"], "lived_twice": sorted(f.name for f in Path(life).glob("*_requeued_*")), "stretches": [{k: v for k, v in r.items() if k not in ("reach", "hidden", "lamps")} for r in got]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("game", "door", "lived", "finished", "read", "score"))
    ap.add_argument("life", nargs="?")
    ap.add_argument("--world", choices=tuple(ADDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stretch", type=int, choices=range(1, 6))
    ap.add_argument("--log")
    ap.add_argument("--out")
    ap.add_argument("--memory", type=int, default=OUT, help="moments a stream the memory held (GOV-038 3.26)")
    ap.add_argument("--segs", type=int, help="finished: 512 decisions each")
    ap.add_argument("--change", default="none", help="one thing of the table world changed (new_world.py; GOV-038 3.27)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.what == "game":
        import yaml
        Path(a.out).write_text(yaml.safe_dump(game(a.world, a.seed, a.log, a.dry, a.change), sort_keys=False))
        return 0
    if a.what == "door":
        door(a.life)
        return 0
    if a.what == "finished":
        finished(a.life, a.segs)
        return 0
    if a.what == "lived":
        lived(a.life, a.stretch, a.dry, a.memory)
        return 0
    if a.what == "read":
        out, to = read(a.life, a.stretch, a.dry, a.memory), os.path.join(a.life, NAMES[a.stretch - 1], "read.json")
    else:
        out, to = score(a.life, a.seed, a.dry, a.memory), os.path.join(a.life, "score.json")
    with open(to + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(to + ".tmp", to)
    print(a.what.upper() + " " + json.dumps({k: v for k, v in out.items() if k not in ("reach", "stretches")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
