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


def score(change=lambda d: None):
    with tempfile.TemporaryDirectory() as d:
        for w, x in (("progress", 0.8), ("random", 0.3), ("level", 0.4)):
            for s in (11, 12, 13):
                f = f"{d}/{w}_s{s}"; os.makedirs(f)
                json.dump({"settings": {"limit": 100}, "decisions": 10240, "lessons": 2000, "aims": {"n": 200, "by_pay": 9, "lawful": x, "noisy": 0.1}, "hand": {"lawful": x}, "foreseen": {"lawful": x}}, open(f + "/play.json", "w"))
                json.dump({"seen": 0.01, "blind": True}, open(f + "/sight.json", "w"))
                np.savez(f + "/lessons.npz", push=calm)
        change(d)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "devworld", "play_life.py"), "score", d, "--seeds", "11", "12", "13"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT + ":" + os.path.join(ROOT, "tools")})
        assert r.returncode == 0, r.stderr[-800:]
        return json.load(open(d + "/score.json"))


a = score()
assert a["valid"] and a["steers"] and a["void"] == {} and a["lamps_seen"]["progress"]["11"] == 0.01, a      # all nine blind: before the amendment this test had no seed left
print("B  nine lives blind to the lamps are scored, and their sight is told")
b = score(lambda d: np.savez(d + "/random_s12/lessons.npz", push=up))
assert list(b["void"]) == ["12"] and b["seeds"] == ["11", "13"] and not b["valid"] and not b["steers"], b
print("C  one collapsed life takes its seed out of every way of choosing, and two seeds decide nothing")
c = score(lambda d: os.remove(d + "/level_s11/lessons.npz"))
e = score(lambda d: np.savez(d + "/level_s11/lessons.npz", push=calm[:1500]))
h = score(lambda d: (np.savez(d + "/level_s11/lessons.npz", push=broken), os.remove(d + "/level_s11/play.json")))
assert not c["valid"] and "0 of its 2000" in c["void"]["11"][0] and not e["valid"] and "1500 of its 2000" in e["void"]["11"][0] and "collapsed at lesson 1500" in h["void"]["11"][0], (c, e, h)
print("D  a life whose lessons were not all written down decides nothing, and one that broke is told as what it was")


def other(d):
    f = d + "/level_s12/play.json"; x = json.load(open(f)); x["settings"] = {"limit": 2}; json.dump(x, open(f, "w"))


def aside(d):
    f = d + "/progress_s13_requeued_1_r0"; os.makedirs(f)
    json.dump({"lessons": 2000}, open(f + "/play.json", "w")); np.savez(f + "/lessons.npz", push=up)


m, r = score(other), score(aside)
assert not m["valid"] and not m["steers"] and len(m["settings"]) == 2 and r["valid"] and r["set_aside"] == {"progress_s13_requeued_1_r0": "collapsed at lesson 1200"} and a["set_aside"] == {}, (m, r)
assert a["chosen_by_pay"]["level"]["11"] == "9 of 200"
print("E  lives lived under different settings are not compared; a life that was lived again is told, and how often the pay chose")
print("[play_life] ALL PASS")
