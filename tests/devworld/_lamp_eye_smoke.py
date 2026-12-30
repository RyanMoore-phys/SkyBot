"""GOV-039 8.29 and GOV-038 3.20.4: the readers of the lamp room with the opened eye, and of `stay_self` taught to a brain that already sees.
A: five whole brains pass; any one bar missed in any one brain, in either of its studies, fails. B: a missing or foreign record is never a pass, and never hides a miss. C: the control decides nothing.
D: `stay_after` keeps its three bars and refuses halves that did not meet in one brain. E: a brain born with --open-eye says so, and its later study inherits it."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "tools", "devworld")]
import learning_checks as C  # noqa: E402

CALM = np.ones(20000, np.float32)
UPSET = CALM.copy()
UPSET[9000:9030] = 1e6


def brain(root, name, eye=True, push=None, seen=None, link=.9, quiet=0.0, step=3e-4, clip=100.0, seed=None, nan=None, way="right", more=(), record=True):
    d, push, seen = Path(root) / name, push or {}, seen or {}
    d.mkdir(parents=True)
    for part, word in (("birth", "study"), ("right", "learn")):
        g = push.get(part, CALM)
        series = {k: CALM.copy() for k in ("total", "reconstruction", "kl", "horizon", "moved")}
        if nan == part:
            series["total"][5] = np.nan
        words = [word, "--seed", seed or name[-1], "--moments", "20000", "--steps", "20000", "--out", str(d / f"{part}.pt"), *more]
        words += ["--session", "1"] if part == "birth" else ["--way", way, "--wm", str(d / "birth.pt"), "--delay", "100"]
        how = {"argv": ["w", "--log", "x", "--", *words], "grad_clip": clip, "model": {"open_eye": eye, "record": record}}
        np.savez(d / f"{part}.npz", push=g, step_size=np.full(len(g), step, np.float32), resume=0, cap=0, last_round=False, how=json.dumps(how), **series)
        (d / f"{part}_sees.json").write_text(json.dumps({"brain": str(d / f"{part}.pt"), "cases": 40, "lamp_seen": seen.get(part, .98)}))
    m = {"cases": 144, "lamp_foreseen": 0.0}
    (d / "foresee.json").write_text(json.dumps({"right_memory": {**m, "lamp_foreseen": link}, "quiet_memory": {**m, "lamp_foreseen": quiet}, "wrong_memory": m, "link": round(link - quiet, 4)}))


def five(change=None, leave=(), control=None, **k):
    with tempfile.TemporaryDirectory() as t:
        for name in C.EYES:
            if name not in leave:
                brain(t, name, **(k if name == change else {}))
        if control is not None:
            brain(t, "usual_s5", **{"eye": False, **control})
        return C.lamp_eye(Path(t))


good = five(control={})
assert good["verdict"] == "passes" and good["advance"] and good["open"] and good["control"]["calm"]
for k in (dict(push={"birth": UPSET}), dict(push={"right": UPSET}), dict(seen={"right": .79}), dict(seen={"right": float("nan")}), dict(seen={"right": float("inf")}), dict(nan="birth"), dict(nan="right")):
    for name in ("eyeB_s5", "eye_s6"):
        got = five(name, **k)
        assert got["verdict"] == "fails" and not got["advance"] and got["missed"] == [name], (name, k, got["verdict"], got["wrong"])
assert five("eye_s7", link=.49)["verdict"] == "fails" and five("eye_s7", link=float("nan"))["verdict"] == "fails" and five("eye_s7", link=float("inf"))["verdict"] == "fails"
assert five("eye_s7", link=.7, quiet=.2)["advance"]                # exactly on the bar: 0.7 - 0.2 is a hair under 0.5 in the machine
assert five("eyeA_s5", link=0.0)["advance"]                        # 8.22's step 4 asks the link of seeds 6 and 7
assert five("eye_s6", seen={"birth": .1})["advance"]               # sight is asked at the end; after the birth it is told
print("A every bar, in every brain, in both studies PASS")
got = five(leave=("eye_s7",))
assert got["verdict"].startswith("inconclusive") and not got["advance"] and not got["open"]
got = five("eyeA_s5", leave=("eye_s7",), push={"right": UPSET})
assert got["verdict"] == "fails" and not got["complete"] and not got["advance"]
for k in (dict(eye=False), dict(step=1e-4), dict(clip=2.0), dict(seed="6"), dict(way="ordinary"), dict(more=("--batch", "8")), dict(record=False), dict(push={"birth": CALM[:400]})):
    got = five("eyeA_s5", **k)
    assert "eyeA_s5" in got["wrong"] and not got["advance"], k
print("B missing or foreign: never a pass, never hides a miss PASS")
assert five(control={"push": {"birth": UPSET}})["advance"] and "missing" in five(control={"eye": True})["control"] and five(control={"eye": True})["advance"]
print("C the control decides nothing PASS")

N = 400


def after(plain=None, first=None, **k):
    with tempfile.TemporaryDirectory() as t:
        x, end = np.ones(N, np.float32), {"seen": .9, "divided": .3, **{a: b for a, b in k.items() if a in ("seen", "divided")}}
        for d, w, new, ends in (("stay_card/w0", 0.0, True, None), ("stay_long/w0", 0.0, False, {"seen": .94, "divided": -.01}), ("stay_after/w0.01", k.get("w", .01), False, end)):
            p = Path(t) / d
            p.mkdir(parents=True)
            g = k["push"] if "push" in k and "after" in d else k["early"] if "early" in k and "card" in d else x
            np.savez(p / "lessons.npz", push=g, total=x, reconstruction=x, kl=x, stay_self=w, open_eye=True, newborn=new, seed=31 if new else k.get("seed", 32) if "after" in d else 32, life="L")
            for at, v in ((N, {"seen": .82, "divided": -.09}), (2 * N, ends)):
                if v:
                    v = {**v, **(plain or {})} if at == N and "long" in d else v
                    (p / f"snap_{at}.slots.json").write_text(json.dumps([{"brain": str(p / f"snap_{at}.pt"), "lesson": at, "seen_arm": .4, "alone": .1, "needs": .7, "apart_last": 1., "moments": 150, "stretch": 25, **v}]))
        return C.stay_after(Path(t) / "stay_after", N)


torn = np.ones(N, np.float32)
torn[350:380] = 9
assert after()["advance"] and after(seen=.845)["advance"]
holed = np.ones(N, np.float32)
holed[:5] = np.nan
assert after(seen=.84)["advance"]                                  # exactly 0.1 below the control
for k in (dict(seen=.83), dict(divided=.09), dict(push=torn), dict(early=torn), dict(early=holed)):
    assert after(**k)["advance"] is False, k
for k in (dict(w=.1), dict(seed=33), dict(plain={"seen": .5})):
    try:
        after(**k)
    except ValueError:
        continue
    raise AssertionError(k)
print("D see first, then share: three bars, one brain PASS")

import torch  # noqa: E402

import look_back as K  # noqa: E402
import open_questions as Q  # noqa: E402

rng = np.random.default_rng(0)
c = {"observations": rng.integers(0, 255, (80, 3 * 64 * 64), np.uint8), "actions": rng.random((80, 2), np.float32), "feel": rng.random((80, 6), np.float32)}
with tempfile.TemporaryDirectory() as t:
    for eye in (True, False):
        wm = Q.study(c, 1, 0, "cpu", batch=2, log=lambda *a, **k: None, open_eye=eye)
        torch.save({"init": wm.init_kwargs, "state": wm.state_dict()}, f"{t}/b.pt")
        again = K.brain(f"{t}/b.pt", "cpu", gap_token=True, record=False)[0]
        assert wm.rssm.open_eye is eye and again.rssm.open_eye is eye and again.init_kwargs["open_eye"] is eye
print("E born with it, and it stays PASS")
print("[lamp_eye_smoke] ALL PASS")
