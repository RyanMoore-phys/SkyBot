"""Contracts of the sight guard (GOV-038 3.10.5; tools/devworld/sight.py).

  A  the number: 1 for a brain that draws the thing, 0 for one that draws the same picture either way, half for half; what else is wrong with a drawing does not count.
  B  in every world the pair differs by the small thing and by nothing else, all its life; FALSIFIER: the pair with nothing taken out does not differ at all.
  C  the rule: never asked, came in blind, lost its sight = the seed is void in every arm; a newborn that does not see is told, and voids only where the test needs sight.
  D  the scores of tests 3 to 6 give no verdict on lives that were not asked, and leave a void seed out of every arm.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "tools", "tools/devworld"]
import sight as S  # noqa: E402

SEES, BLIND = {"seen": 0.6, "blind": False}, {"seen": 0.01, "blind": True}


def score(tool, files, *more):
    """The tool's own `score`, as the queue runs it, on made-up lives."""
    with tempfile.TemporaryDirectory() as td:
        for f, x in files.items():
            os.makedirs(os.path.dirname(os.path.join(td, f)), exist_ok=True)
            json.dump(x, open(os.path.join(td, f), "w"))
        r = subprocess.run([sys.executable, f"tools/devworld/{tool}.py", "score", td, "--seeds", "1", "2", "3", *more], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ".:tools"})
        assert r.returncode == 0, r.stderr[-600:]
        return json.load(open(os.path.join(td, "score.json")))


def main() -> int:
    rng = np.random.default_rng(0)
    bare = rng.random((1, 3, 32, 32))
    seen = bare.copy()
    seen[0, :, 10:13, 10:13] += 0.4
    junk = rng.random(bare.shape)
    at = lambda a, b: (lambda x: x[0] / x[1])(S.share(a, b, seen, bare))
    assert abs(at(seen, bare) - 1) < 1e-9 and at(junk, junk) == 0 and abs(at(junk + (seen - bare) / 2, junk) - 0.5) < 1e-9
    assert S.blind(float("nan")) and S.blind(0.24) and not S.blind(0.26)
    print("[A] 1 sees all of it, 0 is blind, and other faults do not count: PASS")

    from lid_world import LidWorld
    from play_world import PlayWorld
    from rail_world import RailWorld
    from reach_world import ReachWorld
    for name, make in (("ball", lambda: ReachWorld(seed=3)), ("ball", lambda: LidWorld(seed=3, every=1)), ("lamps", lambda: PlayWorld(seed=3)), ("lamps", lambda: PlayWorld(seed=3, toys="rich")), ("discs", lambda: RailWorld(seed=3))):
        a, b, c = make(), make(), make()
        assert S.without(b) == name
        moved, most, r = 0, 0, np.random.default_rng(1)
        for t in range(40):
            if t % 20 == 0:
                x, y, z = (w.reset(seed=5 + t)[0].astype(int) for w in (a, b, c))
            else:
                act = r.uniform(-1, 1, 2)
                x, y, z = (w.step(act)[0].astype(int) for w in (a, b, c))
            assert np.abs(x - z).max() <= 2, "two equal worlds differ"
            d = np.abs(x - y).max(-1) > 40
            moved, most = moved + bool(d.any()), max(most, d.mean())
            assert np.array_equal(a.data.qpos[:2], b.data.qpos[:2])
        assert moved >= 10 and most < 0.25, (name, moved, most)
        [w.close() for w in (a, b, c)]
    print("[B] each world's pair differs by its small thing alone: PASS")

    g = S.guard({"1": {"x": (SEES, SEES), "y": (None, BLIND, "born")}, "2": {"x": (SEES, BLIND)}, "3": {"x": (BLIND, BLIND)}, "4": {"x": (None, SEES)}, "5": {"x": (None, BLIND, "born", "must see")}, "6": {"x": (None, None, "born")}})
    assert set(g["void"]) == {"2", "3", "4", "5", "6"} and g["born_blind"] == {"1": ["y"], "5": ["x"]}, g
    print("[C] who is void and who is only told: PASS")

    life = lambda v: {"decisions": 10240, "aims": {"by_pay": 5, "lawful": v, "noisy": 0.1}, "hand": {"lawful": v}, "foreseen": {"lawful": v}}
    play = {f"{w}_s{s}/play.json": life(v) for w, v in (("progress", 0.9), ("random", 0.3), ("level", 0.3)) for s in "123"}
    ask = {f"{w}_s{s}/sight.json": SEES for w in ("progress", "random", "level") for s in "123"}
    ok, unasked, lost = score("play_life", {**play, **ask}), score("play_life", play), score("play_life", {**play, **ask, "random_s2/sight.json": BLIND})
    assert ok["steers"] and not unasked["valid"] and not lost["valid"] and lost["seeds"] == ["1", "3"], (ok, unasked, lost)
    nw = {f"{w}_{c}_s{s}/exam_{k}.json": {"final_m": m} for w, m in (("raised", 0.05), ("newborn", 0.2), ("elsewhere", 0.2)) for c in ("ball", "table", "arm") for s in "123" for k in range(3)}
    ask = {f"{w}_{c}_s{s}/{f}.json": SEES for w in ("raised", "newborn", "elsewhere") for c in ("ball", "table", "arm") for s in "123" for f in ("sight", "sight_0", "sight_old")}
    ok, lost = score("new_world", {**nw, **ask}), score("new_world", {**nw, **ask, "raised_ball_s2/sight_old.json": BLIND, "raised_ball_s2/sight.json": BLIND, "raised_table_s1/sight_old.json": BLIND, "newborn_arm_s1/sight.json": BLIND})
    assert ok["passes"] and lost["changes"]["ball"]["seeds"] == ["1", "3"] and not lost["valid"] and lost["changes"]["arm"]["valid"] and lost["sight"]["arm"]["born_blind"] == {"1": ["newborn"]}, lost
    assert lost["changes"]["table"]["valid"] and not lost["sight_aside"]["changes"]["arm"]["valid"] and ok["sight_aside"]["passes"], lost
    assert not score("new_world", nw)["valid"], "new worlds never asked"
    exam = {k: {"cases": 90, "chosen": 0.9, "right": r} for k, r in (("hidden", 0.9), ("unseen", 0.5), ("open", 1.0))}
    hid = {f"{w}_s{s}/hidden_{k}.json": exam for w in ("lids", "table") for s in "123" for k in ("before", "after")}
    ask = {f"{w}_s{s}/{f}.json": SEES for w in ("lids", "table") for s in "123" for f in ("sight", "sight_0")}
    ok, lost = score("hidden", {**hid, **ask}), score("hidden", {**hid, **ask, "table_s3/sight_0.json": BLIND})
    assert ok["passes"] and not lost["valid"] and lost["seeds"] == ["1", "2"], (ok, lost)
    assert not score("hidden", hid)["valid"], "hidden never asked"
    print("[D] no verdict without the question, and a void seed leaves every arm: PASS")
    print("[sight] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
