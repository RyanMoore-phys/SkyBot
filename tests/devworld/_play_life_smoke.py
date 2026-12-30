"""play_life.py's score (ASS-047 5.3, GOV-038 3.10.6): a collapse voids a seed in every way of choosing; blindness to the lamps is told and voids nothing."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools", "devworld")]
import lesson_watch as L  # noqa: E402

rng = np.random.default_rng(0)
calm = np.exp(rng.normal(np.log(5), 0.4, 2000))                    # a life's pushes: middle 5, single hard ones now and then
calm[rng.integers(300, 2000, 30)] *= 12
up = calm.copy(); up[1200:1240] = 400.0
broken = calm.copy(); broken[1500:] = np.nan
short = calm.copy(); short[1200:1219] = 400.0                      # 19 in a row, not 20
last = calm.copy(); last[-20:] = 400.0
assert L.collapsed(calm) is None and L.collapsed(short) is None and L.collapsed(up) == 1200 and L.collapsed(broken) == 1500 and L.collapsed(last) == 1980
assert L.collapsed(np.r_[np.full(299, 900.0), calm]) is None      # a newborn's hard first lessons are not a collapse
flat = np.full(1000, 1.0)
for at, x, want in ((600, 4.9, None), (600, 5.1, 600)):           # the registered 5 times
    g = flat.copy(); g[at:at + 20] = x
    assert L.collapsed(g) == want, (x, L.collapsed(g))
g = np.r_[np.full(160, 1.0), np.full(140, 10.0), np.full(20, 30.0), np.full(300, 10.0)]
assert L.collapsed(g) == 300 and L.collapsed(np.r_[1.0, g[:-1]] * 1.0) == 300      # 160 of the 300 before are calm, so their middle is 1
g[:160] = 10.0; g[:140] = 1.0
assert L.collapsed(g) is None                                     # 140 of 300: the middle is 10; with only the 250 before it, this tells 300 from fewer
for at in (0, 20, 100, 149):
    g = calm.copy(); g[at:] = np.nan
    assert L.collapsed(g) == at, (at, L.collapsed(g))
print("A  a collapse is 20 lessons in a row far above the 300 before; single hard pushes and a newborn's start are not; broken numbers are")


def score(change=lambda d: None, toys="lamps"):
    with tempfile.TemporaryDirectory() as d:
        for w, x in (("progress", 0.8), ("random", 0.3)):
            for s in (11, 12, 13):
                f = f"{d}/{w}_s{s}"; os.makedirs(f + "/games")
                with open(f + "/games/reach_seen.yaml", "w") as cfg:
                    json.dump({"game": {"world_seed": s, "toys": toys}, "primary": {"body_planner": {"goals": w}}}, cfg)
                json.dump({"way": w, "seed": s, "toys": toys, "settings": {"limit": 100}, "decisions": 10240, "lessons": 2000, "aims": {"n": 200, "lawful_count": round(x * 200), "dark_count": 20, "by_pay": 0 if w == "random" else 9, "lawful": x, "noisy": 0.1}, "hand": {"lawful": x}, "foreseen": {"lawful": x}}, open(f + "/play.json", "w"))
                json.dump({"seen": 0.01, "blind": True}, open(f + "/sight.json", "w"))
                np.savez(f + "/lessons.npz", push=calm)
        change(d)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "devworld", "play_life.py"), "score", d, "--toys", toys, "--seeds", "11", "12", "13"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT + ":" + os.path.join(ROOT, "tools")})
        assert r.returncode == 0, r.stderr[-800:]
        result = json.load(open(d + "/score.json"))
        gate = subprocess.run([sys.executable, os.path.join(ROOT, "tools/devworld/gates.py"), "steers", d + "/score.json"], capture_output=True)
        assert gate.returncode == (0 if toys == "lamps" and result["steers"] else 1), gate.stderr
        return result


a = score()
assert a["valid"] and a["steers"] and a["void"] == {} and a["lamps_seen"]["progress"]["11"] == 0.01, a      # all six blind: before the amendment this test had no seed left
print("B  six lives blind to the lamps are scored, and their sight is told")
b = score(lambda d: np.savez(d + "/random_s12/lessons.npz", push=up))
assert list(b["void"]) == ["12"] and b["seeds"] == ["11", "13"] and not b["valid"] and not b["steers"], b
print("C  one collapsed life takes its seed out of every way of choosing, and two seeds decide nothing")
c = score(lambda d: os.remove(d + "/random_s11/lessons.npz"))
e = score(lambda d: np.savez(d + "/random_s11/lessons.npz", push=calm[:1500]))
h = score(lambda d: (np.savez(d + "/random_s11/lessons.npz", push=broken), os.remove(d + "/random_s11/play.json")))
assert not c["valid"] and "0 of its 2000" in c["void"]["11"][0] and not e["valid"] and "1500 of its 2000" in e["void"]["11"][0] and "collapsed at lesson 1500" in h["void"]["11"][0], (c, e, h)
print("D  a life whose lessons were not all written down decides nothing, and one that broke is told as what it was")


def other(d):
    f = d + "/random_s12/play.json"; x = json.load(open(f)); x["settings"] = {"limit": 2}; json.dump(x, open(f, "w"))


def aside(d):
    f = d + "/progress_s13_requeued_1_r0"; os.makedirs(f)
    json.dump({"lessons": 2000}, open(f + "/play.json", "w")); np.savez(f + "/lessons.npz", push=up)


m, r = score(other), score(aside)
assert not m["valid"] and not m["steers"] and len(m["settings"]) == 2 and r["valid"] and r["set_aside"] == {"progress_s13_requeued_1_r0": "collapsed at lesson 1200"} and a["set_aside"] == {}, (m, r)
assert a["chosen_by_pay"]["progress"]["11"] == "9 of 200"
print("E  lives lived under different settings are not compared; a life that was lived again is told, and how often the pay chose")
# ASS-048. A 0.30 vs 0.20 lead was rejected, a dormant level arm and a copied seed passed.
import play_life as P  # noqa: E402


def edit(d, name, **updates):
    f = f"{d}/{name}/play.json"
    x = json.load(open(f))
    for key, value in updates.items():
        if isinstance(value, dict):
            x[key].update(value)
        else:
            x[key] = value
    json.dump(x, open(f, "w"))


for change in ({"seed": 11}, {"way": "random"}, {"toys": "rich"}, {"aims": {"by_pay": 0}}, {"aims": {"dark_count": 41}}, {"aims": {"dark_count": -1}}):
    bad = score(lambda d: edit(d, "progress_s13", **change))
    assert "13" in bad["void"] and not bad["valid"], bad
assert not score(lambda d: os.replace(d + "/progress_s11/games/reach_seen.yaml", d + "/random_s11/games/reach_seen.yaml"))["valid"]
print("F  copied records, mismatched configs and an inactive control close the gate")


def boundary(d, extra=0):
    for seed in (11, 12, 13):
        for w, count in zip(P.WAYS, (30, 20)):
            scale = seed - 10
            k = count * scale + (extra if seed == 13 and w == "progress" else 0)
            edit(d, f"{w}_s{seed}", aims=dict(n=100 * scale, lawful_count=k, dark_count=0 if w == "progress" else 1, lawful=k / (100 * scale)))


assert score(boundary)["steers"] and not score(lambda d: boundary(d, -1))["steers"] and score(lambda d: boundary(d, 1))["steers"]
for value in (0.89999, 0.9, 0.95):
    rich = score(lambda d: edit(d, "random_s11", foreseen={"lawful": value}), "rich")
    assert rich["valid"] == (value < .9) and rich["ceiling"] == ([] if value < .9 else ["11"])
    assert rich["wins"]["aims"] == [True] * 3 and not rich["pays_off"]
    assert rich["disposition"] == ("fail" if value < .9 else "inconclusive")
assert score(toys="rich")["disposition"] == "pass"
assert score(lambda d: edit(d, "progress_s11", foreseen={"lawful": .300001}))["pays_off"]
assert not score(lambda d: edit(d, "progress_s11", foreseen={"lawful": .3}))["pays_off"]
print("G  exact lead, unrounded predictions and mixed rich ceiling")
rows = [dict(episode=e, stream=i, zones=dict(lawful=50 if e == 41 else 0, noisy=50 if e == 40 else 0, between=0))
        for i in range(2) for e in (40, 41)]
assert P.hand_of(rows) == dict(n=100, lawful=1, noisy=0, between=0)
print("H  hand occupancy begins after episode 40 in both streams")
def interrupted(d):
    aside(d)
    with open(d + "/progress_s13_requeued_1_r0/lessons.npz", "wb") as f:
        f.write(b"broken")
    with open(d + "/progress_s11/sight.json", "w") as f:
        json.dump({"seen": float("nan")}, f)


diag = score(interrupted)
assert diag["valid"] and diag["lamps_seen"]["progress"]["11"] is None
assert "unreadable" in diag["set_aside"]["progress_s13_requeued_1_r0"]
print("I  interrupted archives and nonfinite sight stay descriptive")
even = score(lambda d: [edit(d, f"{w}_s{s}", aims=dict(n=240, lawful_count=k, dark_count=5 * k)) for s in (11, 12, 13) for w, k in (("progress", 40), ("random", 10))])
assert even["valid"] and even["wins"]["aims"] == [True] * 3 and even["lead_over_random"] >= 0.1 and even["wins"]["quiet"] == [False] * 3 and not even["steers"], even
more = score(lambda d: [edit(d, f"{w}_s{s}", aims=dict(n=240, lawful_count=k, dark_count=50)) for s in (11, 12, 13) for w, k in (("progress", 40), ("random", 10))])
assert more["steers"] and more["wins"]["quiet"] == [True] * 3     # falsifier: the same lawful goals, with the dark not chosen more
print("J  more lawful goals do not count when the dark places gained as much: that drive only shuns the flicker")


def ceiling(value, change=lambda d: None):
    with tempfile.TemporaryDirectory() as d:
        for s in (11, 12, 13):
            f = f"{d}/random_s{s}"; os.makedirs(f + "/games")
            json.dump({"game": {"world_seed": s, "toys": "rich"}, "primary": {"body_planner": {"goals": "random"}}}, open(f + "/games/reach_seen.yaml", "w"))
            json.dump({"way": "random", "seed": s, "toys": "rich", "decisions": 10240, "lessons": 2000, "aims": {"n": 200, "lawful_count": 60, "dark_count": 60, "by_pay": 0}, "foreseen": {"lawful": value if s == 12 else 0.5}}, open(f + "/play.json", "w"))
            np.savez(f + "/lessons.npz", push=calm)
        change(d)
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "devworld", "play_life.py"), "ceiling", d, "--toys", "rich"], capture_output=True, env={**os.environ, "PYTHONPATH": ROOT + ":" + os.path.join(ROOT, "tools")}).returncode


assert [ceiling(0.89999), ceiling(0.9), ceiling(0.5, lambda d: np.savez(d + "/random_s13/lessons.npz", push=up)), ceiling(0.5, lambda d: os.remove(d + "/random_s11/play.json"))] == [0, 3, 2, 2]
print("K  the progress lives are lived only when no random life already foresees 0.9, and never after a random life that broke")
def label(**k):
    def change(d):
        for s in (11, 12, 13):
            f = f"{d}/random_s{s}/play.json"
            x = json.load(open(f))
            json.dump({**x, **k}, open(f, "w"))
    return change


assert [ceiling(0.95, label(**k)) for k in ({}, dict(toys="lamps"), dict(way="progress"), dict(seed=99))] == [3, 2, 2, 2]
print("L  a summary of another world, arm or seed is no ceiling (ASS-049): it would have cancelled the other lives")
for law, dark, ok in ((0, 0, False), (0, 1, True), (1, 0, True)):    # random's goals away from the flicker
    r = score(lambda d: [edit(d, f"{w}_s{s}", aims=dict(n=100, lawful_count=a, dark_count=b)) for s in (11, 12, 13) for w, a, b in (("progress", 20, 0), ("random", law, dark))], "rich")
    assert r["valid"] == ok and r["steers"] == (law == 0 and ok) and r["quiet_goals"]["random"] == [law + dark] * 3, r
    assert (r["disposition"] == "inconclusive") == (not ok) and (r["table"]["quiet"]["random"][0] is None) == (not ok)
r = score(lambda d: [edit(d, f"{w}_s{s}", aims=dict(n=200, lawful_count=a, dark_count=b)) for s in (11, 12, 13) for w, a, b in (("progress", 0, 0), ("random", 60, 60))], "rich")
assert r["valid"] and not r["steers"] and r["disposition"] == "fail" and r["wins"]["quiet"] == [False] * 3      # a drive that chases nothing but the flicker is the failure looked for


def loud(d):
    x = json.load(open(f"{d}/random_s12/play.json"))
    json.dump({**x, "aims": dict(n=200, lawful_count=0, dark_count=0, by_pay=0)}, open(f"{d}/random_s12/play.json", "w"))


assert ceiling(0.5, loud) == 2                                   # its score could decide nothing: the other lives are not lived
print("M  no goal away from the flicker is no control, not a share of nothing (ASS-049); equal shares are no win")
print("[play_life] ALL PASS")
