"""GOV-038 3.20.1: the picker of the strength of `stay_self`. A: the smallest that divides and sees. B: blind, torn or upset is never picked, nor strength 0. C: a missing, foreign or broken record is refused.
D (3.20.3): the same three brains studied on: the same bars at the end, a collapse in either half counts, and a brain that did not begin where the first study ended is refused."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "devworld")]
from learning_checks import stay_long, stay_pick  # noqa: E402

N = 400


def trial(root, w, divided=.2, seen=.8, push=None, own=None, **asked):
    d = Path(root) / f"w{w}"
    d.mkdir(exist_ok=True)
    x = np.ones(N, np.float32)
    np.savez(d / "lessons.npz", push=x if push is None else push, total=x, reconstruction=x, kl=x, stay_self=w if own is None else own, open_eye=True, newborn=True, seed=31, life="L")
    r = {"brain": str(d / f"snap_{N}.pt"), "lesson": N, "seen": seen, "seen_arm": .5, "alone": .3, "divided": divided, "needs": .6, "apart_last": .3, "moments": 150, "stretch": 25, **asked}
    (d / f"snap_{N}.slots.json").write_text(json.dumps([r]))


def four(change=None, **k):
    with tempfile.TemporaryDirectory() as t:
        for w, v in ((0, -.01), (.01, .02), (.1, .2), (1, .3)):
            trial(t, w, **{"divided": v, **(k if w == change else {})})
        return stay_pick(Path(t), N)


assert four()["pick"] == .1 and four(.01, divided=.1)["pick"] == .01
print("A the smallest that divides and sees PASS")
upset = np.ones(N, np.float32)
upset[350:380] = 9
for k in (dict(seen=.45), dict(seen=.69), dict(divided=.09), dict(push=upset)):
    assert four(.1, **k)["pick"] == 1, k
assert four(0, divided=.5)["pick"] == .1                           # the untouched one is never the pick
with tempfile.TemporaryDirectory() as t:
    [trial(t, w, divided=0.0) for w in (0, .01, .1, 1)]
    none = stay_pick(Path(t), N)
    assert none["pick"] is None and none["advance"] is False
print("B blind, undivided or upset is not picked; none is told as none PASS")
bad = [dict(divided=float("nan")), dict(own=1), dict(lesson=300), dict(brain="elsewhere/snap_400.pt"), dict(moments=75), dict(push=np.ones(N - 1, np.float32))]
for k in bad:
    try:
        four(.1, **k)
    except (ValueError, KeyError):
        continue
    raise AssertionError(k)
print("C a foreign, short or broken record is refused PASS")


def on(change=None, begins=None, early=None, foreign=False, **k):
    with tempfile.TemporaryDirectory() as t:
        card, more = Path(t) / "stay_card", Path(t) / "stay_long"
        card.mkdir(), more.mkdir()
        for w, v in ((0, -.01), (.01, .02), (.1, .2)):
            trial(card, w, divided=0.0, seen=.1, **({"push": early} if w == change and early is not None else {}))
            mine = {"divided": v, **(k if w == change else {})}
            trial(more, w, **mine)
            d = more / f"w{w}"
            with np.load(d / "lessons.npz") as z:
                np.savez(d / "l2.npz", **{**z, "newborn": k.get("newborn", False) if w == change else False})
            os.replace(d / "l2.npz", d / "lessons.npz")
            end = json.loads((d / f"snap_{N}.slots.json").read_text())
            end[0]["lesson"] = 2 * N
            end[0]["brain"] = str(d / f"snap_{2 * N}.pt") if not (foreign and w == change) else f"/another/stay_long/w{w}/snap_{2 * N}.pt"
            (d / f"snap_{2 * N}.slots.json").write_text(json.dumps(end))
            start = json.loads((card / f"w{w}" / f"snap_{N}.slots.json").read_text())
            start[0]["brain"] = str(d / f"snap_{N}.pt")
            start[0]["seen"] = begins if begins is not None and w == change else start[0]["seen"]
            (d / f"snap_{N}.slots.json").write_text(json.dumps(start))
        return stay_long(more, N)


assert on()["pick"] == .1 and on(.01, divided=.1)["pick"] == .01
for k in (dict(seen=.45), dict(seen=.69), dict(divided=.09), dict(push=upset), dict(early=upset), dict(early=np.r_[np.full(30, np.nan, np.float32), np.ones(N - 30, np.float32)])):
    assert on(.1, **k)["pick"] is None, k
for k in (dict(begins=.6), dict(newborn=True), dict(own=1), dict(foreign=True)):
    try:
        on(.1, **k)
    except ValueError:
        continue
    raise AssertionError(k)
print("D studied on: the same bars, both halves watched, another brain refused PASS")
print("[stay_pick_smoke] ALL PASS")
