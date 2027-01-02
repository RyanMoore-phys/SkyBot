"""one_brain.py (GOV-038 3.22): one brain in five worlds. The same way of learning in each, the verdicts, and the faults that must stop a score."""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "devworld")]
import one_brain as O  # noqa: E402

# A: only the world differs
games = {w: O.game(w, 5, "x") for w in O.ADDS}
assert all(g["primary"] == games["table"]["primary"] for g in games.values())
strip = lambda g: {k: v for k, v in g["game"].items() if k not in ("place", "toys", "ball")}
assert all(strip(g) == strip(games["table"]) for g in games.values()) and len({json.dumps(g["game"], sort_keys=True) for g in games.values()}) == 4
assert games["table"]["primary"]["body_planner"] == {"enabled": True, "touch": 6, "goals": "progress", "birth": 2000} and games["rails"]["game"].get("ball", "seen") == "seen"
from tools.devworld.reach_body import ReachBody  # noqa: E402
if sys.platform == "darwin" or os.environ.get("MUJOCO_GL"):
    for w, g in games.items():                                     # every world can really be built from its own file, and gives the same body sense and picture
        env = ReachBody(dict(g["game"], return_log=None), seed=5)
        obs, info = env.reset()
        out = env.step(np.zeros(2, np.float32))
        assert np.asarray(obs).shape == np.asarray(out[0]).shape and type(env.world).__name__ == dict(table="ReachWorld", rails="RailWorld", lids="LidWorld", play="PlayWorld")[w], w
        env.close()
print("A  the way of learning is the same in all worlds, each world is built from its own file")

# B: a rise that passes, and a collapse, anywhere in a stretch and at its door
rng = np.random.default_rng(0)
calm = lambda m=3.0, n=2000: np.exp(rng.normal(np.log(m), .3, n))
before = calm()


def at(a, b, high=100.0, n=6000, base=3.0):
    p = calm(base, n); p[a:b] = high
    return p


assert O.fell(calm(), before) == (None, []) and O.fell(calm(), ()) == (None, []) and O.fell(calm(9.0), before)[0] is None      # 3 times as hard in a new world is no rise
for a, b in ((5, 80), (160, 330), (200, 340), (290, 330), (5, 400), (1200, 1260)):      # the review's cases: at the door, over lesson 300, inside
    fell, got = O.fell(at(a, b), before)
    assert fell is None and len(got) == 1 and abs(got[0]["at"] - a) <= 1 and b - a - 150 <= got[0]["for"] <= b - a + 1, (a, b, got)
for a, b in ((0, 6000), (5, 5000), (5, 6000), (1200, 2500), (5970, 6000)):              # long, or never over
    fell, got = O.fell(at(a, b), before)
    assert fell is not None and abs(fell - a) <= 1, (a, b, fell, got)
assert O.fell(at(0, 6000, 24.0), before)[0] == 0                   # 8 times as hard from the first lesson on: seen only with the stretch before in view
two = at(1000, 1100); two[3000:3100] = 200
assert [round(r["at"], -1) for r in O.fell(two, before)[1]] == [1000, 3000] and O.fell(two, before)[0] is None
x = calm(); x[700:] = np.nan
assert O.fell(x, before)[0] == 700
x = calm(); x[700:730] = np.inf
assert O.fell(x, before)[0] == 700                                 # 30 lessons without a number are a collapse, however short
birth = np.r_[np.full(250, 900.0), calm()]
assert O.fell(birth, ()) == (None, [])                             # a newborn's hard first lessons
print("B  a rise that passes and one that stays are told apart, at the door of a world and inside it")

# C: the verdicts
ok = {"fell": [None] * 5, "whole": True, "table_seen": [.8, .1, .7, .6, .8], "reach_m": [.06, .2, .07, .09, .08]}
say = lambda **k: O.judge({**ok, **k})["verdict"]
assert say() == "holds"                                            # blind to the ball among the rails, and back again
assert say(reach_m=[.06, 0, 0, 0, .0801]) == "forgets" and say(reach_m=[.09, 0, 0, 0, .1001]) == "forgets" and say(table_seen=[.8, 0, 0, 0, .49]) == "forgets"
assert say(table_seen=[.8, 0, 0, 0, float("nan")]) == "forgets" and say(reach_m=[.15, 0, 0, 0, .08]).startswith("late") and say(reach_m=[.15, 0, 0, 0, .12]).startswith("never")
assert say(fell=[None, None, 9, None, None]) == say(whole=False) == "collapsed"
print("C  holds, forgets, late, never, collapsed")


# D: a whole made-up life, and what must stop the score
def life(d, spoil=lambda n, files: None):
    lessons = held = 0
    for k, n in enumerate(O.NAMES, 1):
        p = d / n
        (p / "out/brain/logs/checkpoints").mkdir(parents=True)
        lessons += 2000
        exam = {"cases": 110, "chosen": .9, "right": .6}
        read = {"life": str(p), "stretch": k, "world": O.WORLDS[k - 1], "dry": False, "lived": 10240 * k, "lessons": lessons, "touched": 9, "reach": {"final_m": .06}}
        if k in (2, 3, 5):
            read["hidden"] = {c: exam for c in ("hidden", "unseen", "open")}
        if k in (3, 4, 5):
            read["lamps"] = {"lawful": .5}
        if k == 4:
            read.update(aims={"lawful": .3}, aims_at_random={"lawful": .1})
        part = np.stack([calm(1.0)] * 2, 1).astype(np.float32)
        files = {"read": read, "arch": dict(O.MADE), "mix": {"new_share": .44, "usable": {"all_usable": held + 3900, "new_usable": 3900}},
                 "log": dict(push=calm(), total=calm(), reconstruction=calm(), kl=calm(), horizon=calm(), resume=0, cap=0, part_push=part, part_held=np.array([1, 2]), part_names=["eye", "heads"]),
                 "sight": {"life": str(p), "seen": .8}}
        held += 3900
        spoil(n, files)
        (p / "read.json").write_text(json.dumps(files["read"]))
        (p / "out/brain/logs/checkpoints/world_model_arch.json").write_text(json.dumps(files["arch"]))
        (p / "out/result.json").write_text(json.dumps({"legs": [{"replay_mix": files["mix"]}]}))
        (p / "sight.json").write_text(json.dumps(files["sight"])), (p / "sight_table.json").write_text(json.dumps(files["sight"]))
        np.savez_compressed(p / "lessons.npz", **files["log"])


def scored(spoil=lambda n, f: None):
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "life_s5"
        life(d, spoil)
        try:
            return O.score(str(d), 5, False)
        except SystemExit as e:
            return str(e)


got = scored()
assert got["verdict"] == "holds" and got["lids_right"][0] is None and got["lids_right"][1]["hidden"] == .6 and got["lids_passed"] == [None, False, False, None, False] and got["lamp_foreseen"] == [None, None, .5, .5, .5]
assert len(got["stretches"]) == 5 and len(got["stretches"][0]["drawing_error"]) == 20
json.dumps(got, allow_nan=False)


def bent(name, **change):
    def spoil(n, files):
        if n == name:
            for where, new in change.items():
                files[where].update(new)
    return spoil


for name, change, word in (("3_lids", {"read": {"lived": 10240}}, "unbroken"), ("2_rails", {"arch": {"open_eye": False}}, "opened eye"), ("2_rails", {"arch": {"part_limit": 0}}, "the cure"),
                           ("3_lids", {"mix": {"new_share": .09}}, "of its lessons"), ("4_play", {"mix": {"usable": {"all_usable": 7800, "new_usable": 3900}}}, "lost the memory"),
                           ("5_table", {"log": {"push": calm(3.0, 1999)}}, "lessons written down"), ("5_table", {"sight": {"life": "/elsewhere"}}, "sight"), ("2_rails", {"read": {"dry": True}}, "another stretch"),
                           ("1_table", {"log": {"resume": 7}}, "whole stretch")):
    out = scored(bent(name, **change))
    assert isinstance(out, str) and word in out, (name, change, out)
bad = calm(); bad[1000:] = np.inf
assert scored(bent("4_play", log={"push": bad}))["verdict"] == "collapsed"
bad = calm(); bad[700] = np.nan
assert scored(bent("4_play", log={"kl": bad}))["verdict"] == "collapsed"
print("D  a whole life is scored; a broken chain, a wrong eye, a forgotten memory or missing lessons stop it")


# E: the memory at the door, with the real replay: no clip runs from one world into the next
from developmental_ai.world_model.replay_buffer import ReplayBuffer  # noqa: E402
with tempfile.TemporaryDirectory() as t:
    def lay(where, marked):
        for s in (0, 1):
            b = ReplayBuffer(capacity=400, obs_dim=4, action_dim=2)
            for i in range(110):                                   # two whole episodes and a fifth of a third one
                b.add(np.full(4, 1.0), np.zeros(2), 0.0, i % 50 == 49)
            b.save(os.path.join(where, "logs/checkpoints/replay_buffer", f"stream_{s}"))
        if marked:
            O.door(where)
        b = ReplayBuffer(capacity=400, obs_dim=4, action_dim=2)
        b.load(os.path.join(where, "logs/checkpoints/replay_buffer", "stream_1"))
        for i in range(100):
            b.add(np.full(4, 2.0), np.zeros(2), 0.0, i % 50 == 49)
        starts = np.concatenate(b._scan_valid_starts(32))
        new = b._scan_recent_starts(32, 150)
        clips = [np.asarray(b.observations[i:i + 32])[:, 0] for i in np.r_[starts, new]]
        return sum(len(set(c.tolist())) > 1 for c in clips), sum(set(c.tolist()) == {clips[-1][0]} for c in clips)
    false, _ = lay(os.path.join(t, "a"), False)
    none, kept = lay(os.path.join(t, "b"), True)
    assert false > 0 and none == 0 and kept > 0, (false, none, kept)
print(f"E  unmarked, {false} clips ran from one world into the next; marked, none")

# F: a stretch is whole by its record, not by the exit code
import torch  # noqa: E402
with tempfile.TemporaryDirectory() as t:
    p = Path(t); (p / "out/brain/logs/checkpoints").mkdir(parents=True)
    torch.save({"lived": 20480}, p / "out/brain/logs/checkpoints/body_planner.pt")

    def whole(res, k=2):
        (p / "out/result.json").write_text(json.dumps(res))
        try:
            O.lived(p, k, False)
            return True
        except SystemExit:
            return False
    assert whole({"pass": False, "legs": [{"finite": False}]}) and not whole({"pass": True, "legs": [{}]}, 3) and not whole({"pass": False, "error": "boom"}) and not whole({"pass": False, "error": "boom", "legs": [{}]})
print("F  a collapsed stretch goes on to the score; one that broke off does not")

# G: a life longer than its memory (GOV-038 3.26)
last = lambda **k: O.outlasts({**ok, "table_seen": [.8] * 5, "reach_m": [.06, .07, .08, .05, .08], **k})
assert last()["outlasts"] and all(last()["kept_after"].values())
for k in (dict(table_seen=[.8, .4, .8, .8, .8]), dict(reach_m=[.06, .07, .08, .081, .06]), dict(reach_m=[.06, .07, float("nan"), .06, .06]), dict(fell=[None, 9, None, None, None]), dict(whole=False), dict(table_seen=[.4] + [.8] * 4)):
    assert not last(**k)["outlasts"], k                            # lost in the middle and learned again is lost: `judge` would say "holds"
assert last(reach_m=[.06, .07, .08, .081, .06])["kept_after"] == {"2_rails": True, "3_lids": True, "4_play": False, "5_table": True}


# the count that decides it, on the real memory: two streams, a world longer than the ring, so that the ring turns more than once
import types  # noqa: E402

import brain_portability as BP  # noqa: E402
from developmental_ai.world_model.replay_buffer import MultiStreamReplayBuffer  # noqa: E402
def told(cap, per, rows=700):
    rb = MultiStreamReplayBuffer(2, 2 * cap, 1, 1)
    rb.set_seam_margin(0), rb.set_tail_guard(True)
    add = lambda what, n: [rb.add(np.full(1, what, np.float32), np.zeros(1), 0.0, i % 50 == 49, stream=s) for i in range(n) for s in (0, 1)]
    add(1.0, rows)
    mix = BP.ReplayMix(types.SimpleNamespace(replay_buffer=rb))
    add(2.0, per)
    for _ in range(40):
        rb.sample_sequences(4, 32)
    got = mix.close()
    s = rb.streams[0]
    true = [int(np.asarray(s.observations)[i, 0]) == 2 for i in range(s.size)]
    assert [mix._is_new(0, i) for i in range(s.size)] == true and got["usable"]["new_rows"] == 2 * sum(true), (cap, per)
    return got["usable"]["all_usable"] - got["usable"]["new_usable"], got["new_share"]
assert told(1000, 1700)[0] == 0 and told(1000, 1700)[1] == 1.0 and told(1000, 2300)[0] == 0      # the old count called 300 and 700 of these 1,000 new
assert told(1000, 600)[0] > 0 and told(5000, 600)[0] > 0 and told(5000, 600)[1] < 1


def small(older, memory=3000):
    def spoil(n, files):
        files["mix"] = {"new_share": .9, "usable": {"all_usable": 1900 + older * (n != "1_table"), "new_usable": 1900}}
    with tempfile.TemporaryDirectory() as t:
        life(Path(t) / "life_s5", spoil)
        try:
            return O.score(str(Path(t) / "life_s5"), 5, False, memory)
        except SystemExit as e:
            return str(e)


got = small(0)
assert got["memory"] == 3000 and got["outlasts"] and got["verdict"] == "holds" and "older ones are still in it" in small(7) and "lost the memory" in small(0, O.OUT)
assert O.game("table", 5, "x", change="ball")["game"]["world"] == {"ball_rgb": [0.1, 0.25, 0.9]} and "world" not in O.game("table", 5, "x")["game"]
try:
    O.game("rails", 5, "x", change="ball")
    raise AssertionError("a change was put into another world")
except SystemExit:
    print("G  a life that outlives its memory: every later world is asked; a memory that kept too much, or too little, stops the score")
with tempfile.TemporaryDirectory() as t:
    (Path(t) / "out").mkdir()
    leg = {"steps": 2560, "finite": True, "trained": True}
    def ended(**kw):
        (Path(t) / "out/result.json").write_text(json.dumps({"pass": False, "legs": [{**leg, **kw.pop("leg", {})}], **kw}))
        try:
            O.finished(t, 5)
            return True
        except SystemExit:
            return False
    assert ended() and not any((ended(error="x"), ended(legs=[]), ended(leg={"steps": 2048}), ended(leg={"finite": False}), ended(leg={"trained": False})))
print("H  a stretch that ran to its end counts, though nothing was drawn better in it; one cut short, broken or unstudied does not (GOV-038 3.27.2)")
assert O.stay(True, 1000) == 2560 and "SEGS=5 STUDY=16 NEW=768" in Path("tools/devworld/one_brain.sbatch").read_text()      # the practice lives what its own check expects: 512 decisions a segment
print("[one_brain_smoke] ALL PASS")
