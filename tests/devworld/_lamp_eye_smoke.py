"""GOV-039 8.29 and GOV-038 3.20.4: the readers of the lamp room with the opened eye, and of `stay_self` taught to a brain that already sees.
A: five whole brains pass; any one bar missed in any one brain, in either of its studies, fails. B: a missing or foreign record is never a pass, and never hides a miss. C: the control decides nothing.
F: `lamp_slow` (8.30) asks the same bars, the new link, and that the step changed at the very lesson. D: `stay_after` keeps its three bars and refuses halves that did not meet in one brain. E: a brain born with --open-eye says so, and its later study inherits it."""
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


def brain(root, name, eye=True, push=None, seen=None, link=.9, quiet=0.0, step=3e-4, clip=100.0, seed=None, nan=None, way="right", more=(), record=True, before=None):
    d, push, seen = Path(root) / name, push or {}, seen or {}
    d.mkdir(parents=True)
    for part, word in (("birth", "study"), ("right", "learn")):
        g = push.get(part, CALM)
        series = {k: CALM.copy() for k in ("total", "reconstruction", "kl", "horizon", "moved")}
        if nan == part:
            series["total"][5] = np.nan
        if isinstance(step, dict) and part == "birth":
            series["moved"][10000:] = .25                          # what a smaller step does
        words = [word, "--seed", seed or name[-1], "--moments", "20000", "--steps", "20000", "--out", str(d / f"{part}.pt"), *more]
        words += ["--session", "1"] if part == "birth" else ["--way", way, "--wm", str(d / "birth.pt"), "--delay", "100"]
        how = {"argv": ["w", "--log", "x", "--", *words], "grad_clip": clip, "model": {"open_eye": eye, "record": record}}
        np.savez(d / f"{part}.npz", push=g, step_size=np.broadcast_to(np.asarray(step[part] if isinstance(step, dict) else step, np.float32), len(g)), resume=0, cap=0, last_round=False, how=json.dumps(how), **series)
        (d / f"{part}_sees.json").write_text(json.dumps({"brain": str(d / f"{part}.pt"), "cases": 40, "lamp_seen": seen.get(part, .98)}))
    m = {"cases": 144, "lamp_foreseen": 0.0}
    (d / "foresee.json").write_text(json.dumps({"right_memory": {**m, "lamp_foreseen": link}, "quiet_memory": {**m, "lamp_foreseen": quiet}, "wrong_memory": m, "link": round(link - quiet, 4)}))
    if before is not None:
        (d / "foresee_birth.json").write_text(json.dumps({"right_memory": {**m, "lamp_foreseen": before}, "quiet_memory": m, "wrong_memory": m, "link": before}))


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

AFTER = {"birth": np.where(np.arange(20000) < 10000, 3e-4, 1e-4), "right": 1e-4}


def slowed(change=None, leave=(), **each):
    with tempfile.TemporaryDirectory() as t:
        for name in C.SLOW:
            if name not in leave:
                brain(t, name, **{"step": AFTER, "before": 0.0, **(change or {}).get(name, {})})
        return C.lamp_slow(Path(t))


got = slowed()
assert got["verdict"] == "passes" and got["advance"] and got["calm_births"] == 5 and got["brains"]["slow_s6"]["link_before"] == 0
assert got["brains"]["slow_s6"]["moved"] == [1.0, .25] and got["brains"]["slow_s6"]["fell"] == []
late = CALM.copy()
late[15000:15030] = 1e6
for g, words in ((dict(birth=UPSET), ["birth, before the change"]), (dict(birth=late), ["birth, after the change"]), (dict(birth=late, right=UPSET), ["birth, after the change", "right"])):
    assert slowed({"slowA_s5": dict(push=g)})["brains"]["slowA_s5"]["fell"] == words, words
got = slowed({"slow_s6": dict(push={"birth": late}, before=None)})
assert got["verdict"] == "fails" and got["missed"] == ["slow_s6"] and not got["complete"], "a record that decides nothing hid a collapse"
for k in (dict(push={"birth": UPSET}), dict(push={"right": UPSET}), dict(seen={"right": .79}), dict(nan="birth")):
    for name in ("slowB_s5", "slow_s7"):
        got = slowed({name: k})
        assert got["verdict"] == "fails" and got["missed"] == [name], (name, k, got)
assert slowed({"slow_s6": dict(link=.49)})["missed"] == ["slow_s6"]
assert slowed({"slowA_s5": dict(link=0.0)})["advance"], "one of seed 5's three may miss the link"
got = slowed({"slowA_s5": dict(link=0.0), "slowC_s5": dict(link=.4)})
assert got["verdict"] == "fails" and got["missed"] == ["slowA_s5", "slowC_s5"], "slowed, it no longer learns what is new"
early = {**AFTER, "birth": np.where(np.arange(20000) < 9999, 3e-4, 1e-4)}
for k in (dict(step=3e-4), dict(step=1e-4), dict(step=early), dict(step={**AFTER, "right": 3e-4}), dict(eye=False), dict(before=None)):
    got = slowed({"slowA_s5": k})
    assert "slowA_s5" in got["wrong"] and not got["advance"], k
assert slowed(leave=("slow_s7",))["verdict"].startswith("inconclusive")
print("F usual while young, smaller after: the bars, the new link, and the very lesson of the change PASS")


def cured(change=None, leave=(), **k):
    """Five brains whose two studies say calm_sort, part_limit 5 and trusted_parts; `part`: what the limit wrote down (None = nothing was ever held)."""
    with tempfile.TemporaryDirectory() as t:
        for name in C.CURED:
            if name in leave:
                continue
            own = {**(k if name == change else {})}
            model, held, drawn, at = {"calm_sort": True, "part_limit": 5.0, "trusted_parts": True, **own.pop("model", {})}, own.pop("held", 40), own.pop("drawn", 1.0), own.pop("at", "birth")
            brain(t, name, eye=False, **own)
            for part in ("birth", "right"):
                f = Path(t) / name / f"{part}.npz"
                with np.load(f) as log:
                    z = dict(log)
                how = json.loads(str(z["how"]))
                how["model"].update(model), how.update(adam=[{"eps": 1e-8}])
                p = np.ones((20000, 11), np.float32)
                p[5000:5040, 10] = 9.0
                if part == at:
                    z["reconstruction"][7000:7030] = drawn
                np.savez(f, **{**z, "how": json.dumps(how), "shortened": 0, "part_push": p, "part_held": np.array([0] * 10 + [held]), "part_names": [f"p{i}" for i in range(10)] + ["heads"]})
        return C.lamp_safe(Path(t))


def once(f, told):
    """The same count over the same written pushes is worked out once: the pushes are alike in nearly every case here, and one count takes a second."""
    known = {}

    def g(x, *a, **k):
        key = (told(x).tobytes(), a, tuple(sorted(k.items())))
        if key not in known:
            known[key] = f(x, *a, **k)
        return known[key]
    return g


C.held_by_trust, C.longest = once(C.held_by_trust, lambda x: x), once(C.longest, lambda log: log["part_push"])
ten = CALM.copy()
ten[9000:9010] = 11.0
got = cured()
assert got["verdict"] == "passes" and got["advance"] and got["brains"]["safe_s6"]["right"]["longest_hold"] == [40, "heads"] and got["unlinked"] == []
assert cured("safe_s6", push={"birth": ten})["advance"], "a newborn's lessons all push hard: that is told, not judged"
assert cured("safe_s7", link=.1)["advance"] and cured("safe_s7", drawn=4.0)["advance"]
for k in (dict(push={"right": ten}), dict(drawn=6.0), dict(drawn=6.0, at="right"), dict(nan="birth"), dict(nan="right"), dict(seen={"birth": .79}), dict(seen={"right": .79}), dict(seen={"right": float("nan")})):
    for name in ("safeB_s5", "safe_s7"):
        got = cured(name, **k)
        assert got["verdict"] == "fails" and got["missed"] == [name] and not got["advance"], (name, k, got["verdict"], got["wrong"])
for k in (dict(model={"trusted_parts": False}), dict(model={"calm_sort": False}), dict(model={"part_give": 1.1}), dict(model={"part_limit": 4.0}), dict(held=90), dict(step=1e-4)):
    got = cured("safeA_s5", **k)
    assert "safeA_s5" in got["wrong"] and not got["advance"] and got["verdict"].startswith("inconclusive"), (k, got)
assert cured(leave=("safe_s7",))["verdict"].startswith("inconclusive")
print("G born with the cure for the collapse: drawing, numbers, sight, harm and links; another cure or a miscounted hold is refused PASS")
print("[lamp_eye_smoke] ALL PASS")
