"""Contracts of the button-and-lamps room (GOV-039 5.1, tools/devworld/lamp_room.py).

  A  the law: every press, and nothing else, lights the lawful lamp exactly `delay` moments later, at all four delays. FALSIFIER: the same
     check on the random lamp and on the decoy fails.
  B  the two lamps cannot be told apart by how often, how long or in what rhythm they light; the random one tells nothing of the press.
  C  the decoy comes before most presses, not all, and is also pushed alone; it lights nothing.
  C2 presses come when their clock says, whatever the lamps do: also while a lamp is still due.
  D  the button is a thing: it sinks under the stick and springs back; a resting arm never touches it; with no sticks, a hand moved onto it
     presses it and the law holds; no layout makes a place or a colour mean "cause".
  E  (--render) both lamps look the same when lit; the press, the decoy and the lamps are all seen, in every layout.
  F  a life goes into the diary exactly, and the truth is not in it.
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path[:0] = [".", "tools/devworld"]
import lamp_room as L  # noqa: E402
import reach_world as R  # noqa: E402


def life(seed, delay, moments, **k):
    room, on = L.LampRoom(seed, delay, render=False, **k), {n: [] for n in ("button", "decoy", "lawful", "random")}
    lit = {"lawful": 0, "random": 0}
    for _ in range(moments):
        info = room.step(L.REST)[-1]["truth"]
        for b in info["begins"]:
            on[b].append(info["t"])
        for x in info["lit"]:
            lit[x] += 1
    return {k: np.array(v) for k, v in on.items()}, lit, room


def obeys(cause, effect, delay, end):
    """Each cause has its effect exactly `delay` later, and each effect its cause."""
    due = {c + delay for c in cause.tolist() if c + delay <= end}
    return len(due) > 0 and due == set(effect.tolist())


def main() -> int:
    n = {16: 12000, 100: 16000, 600: 40000, 2400: 60000}
    lives = {d: life(3, d, n[d]) for d in L.DELAYS}
    for d, (on, _, _) in lives.items():
        assert obeys(on["button"], on["lawful"], d, n[d]), (d, on["button"][:4], on["lawful"][:4])
        assert not obeys(on["button"], on["random"], d, n[d]) and not obeys(on["decoy"], on["lawful"], d, n[d]), "the falsifier"
    print("[A] every press and nothing else lights the lamp, " + ", ".join(f"{d}: {len(o['button'])} presses" for d, (o, _, _) in lives.items())
          + "; falsifiers: the random lamp and the decoy do not obey: PASS")

    law, rnd, near, base = [], [], 0, 0
    for s in range(6):
        on, lit, _ = life(s, 16, 12000)
        law.append(np.diff(on["lawful"])), rnd.append(np.diff(on["random"]))
        assert abs(lit["lawful"] / max(1, len(on["lawful"])) - L.LIT) < 0.2 and abs(lit["random"] / max(1, len(on["random"])) - L.LIT) < 0.2
        gap = lambda t: np.min(np.abs(on["random"][:, None] - (t + 16)[None]), 1)  # noqa: E731,B023
        near += (gap(on["button"]) <= 5).sum()
        base += np.mean([(gap(on["button"] + k) <= 5).sum() for k in (300, 700, 1100, -400)])
    a, b = np.concatenate(law), np.concatenate(rnd)
    assert abs(a.mean() - b.mean()) < 0.12 * b.mean() and abs(a.std() - b.std()) < 0.25 * b.std(), (a.mean(), b.mean(), a.std(), b.std())
    assert abs(near - base) < 4 * np.sqrt(base + 1), (near, base)
    print(f"[B] between lightings {a.mean():.0f} +- {a.std():.0f} moments (lawful) and {b.mean():.0f} +- {b.std():.0f} (random); the random one falls near the "
          f"lawful moment {near} times, {base:.0f} by chance: PASS")

    lead = []
    for s in range(6):
        on = life(s, 100, 16000)[0]
        before = [any(0 < p - q <= 21 for q in on["decoy"]) for p in on["button"]]
        lead.append((np.sum(before), len(before), len(on["decoy"])))
    f, p, q = np.sum(lead, 0)
    assert 0.6 < f / p < 0.95 and q > f + 5, (f, p, q)
    print(f"[C] the decoy comes before {f} of {p} presses, and {q - f} times alone: PASS")

    on = life(4, 600, 40000)[0]
    owed = [np.sum((on["button"] < p) & (on["button"] + 600 > p)) for p in on["button"]]
    assert np.mean(np.array(owed) > 0) > 0.3, owed
    print(f"[C2] {np.sum(np.array(owed) > 0)} of {len(owed)} presses came while the lamp of an earlier one was still due: PASS")

    room = L.LampRoom(1, 100, render=False)
    deep = []
    for _ in range(1500):
        room.step(L.REST)
        deep.append(-room.data.qpos[room.adr["button"]])
    deep = np.array(deep)
    assert deep.max() > 0.015 and np.median(deep) < 0.002 and deep[-1] < 0.03, (deep.max(), np.median(deep))
    for lay in range(8):
        on, _, room = life(0, 16, 300, layout=lay, sticks=False)
        assert not len(on["button"]) and not len(on["decoy"]) and not len(on["lawful"]), "a resting arm pressed"
        side = 1 if lay & 1 else -1
        got = {}
        for name, s in (("button", side), ("decoy", -side)):
            q = R.ik((s * L.BUTTON_XY[0], L.BUTTON_XY[1]))
            lo, hi = np.array([R.J1[0], R.J2[0]]), np.array([R.J1[1], R.J2[1]])
            room.reset(0)
            seen = []
            for k in range(90):
                seen += [(b, room.t) for b in room.step(2 * (q - lo) / (hi - lo) - 1 if k < 40 else L.REST)[-1]["truth"]["begins"] if b != "random"]
            got[name] = seen
        press = [t for b, t in got["button"] if b == "button"]
        assert press and [t for b, t in got["button"] if b == "lawful"][:1] == [press[0] + 16], (lay, got)
        assert any(b == "decoy" for b, _ in got["decoy"]) and not (any(b == "lawful" for b, _ in got["decoy"]) and
                                                                   not any(b == "button" for b, _ in got["decoy"])), (lay, got)
    x = [L._xml(k) for k in range(8)]
    assert len(set(x)) == 8
    print(f"[D] the button sinks {1000 * deep.max():.0f} mm under the stick and springs back; a resting arm touches nothing; a hand on it lights the lamp "
          f"16 moments later, in all 8 layouts: PASS")

    if "--render" in sys.argv:
        out = sys.argv[sys.argv.index("--render") + 1] if len(sys.argv) > sys.argv.index("--render") + 1 else None
        strip = []
        for lay in range(8):
            room = L.LampRoom(0, 16, layout=lay)
            pics, kinds = [], []
            for _ in range(700):
                o, _, _, _, info = room.step(L.REST)
                pics.append(o.astype(np.int16)), kinds.append(tuple(info["truth"]["lit"]) + tuple(info["truth"]["begins"]))
            quiet = next(p for p, k in zip(pics, kinds) if not k)
            show = {n: next((p for p, k in zip(pics, kinds) if n in k), None) for n in ("lawful", "random", "button", "decoy")}
            assert all(v is not None for v in show.values()), (lay, [k for k, v in show.items() if v is None])
            size = {n: int((np.abs(p - quiet).max(-1) > 40).sum()) for n, p in show.items()}
            assert min(size.values()) >= 12, (lay, size)
            peak = {n: show[n].reshape(-1, 3)[np.abs(show[n] - quiet).max(-1).reshape(-1) > 60].mean(0) for n in ("lawful", "random")}
            assert np.abs(peak["lawful"] - peak["random"]).max() < 25, (lay, peak)
            strip.append(np.concatenate([quiet, show["button"], show["decoy"], show["lawful"], show["random"]], 1))
            room.close()
        if out:
            from PIL import Image
            im = np.concatenate(strip[:3], 0).astype(np.uint8)
            Image.fromarray(im).resize((im.shape[1] * 4, im.shape[0] * 4), 0).save(out)
        print(f"[E] press, decoy and lamps change {size} pixels; the lamps lit look the same (within {np.abs(peak['lawful'] - peak['random']).max():.0f} of 255): PASS")
    else:
        print("[E] skipped: no --render")

    from developmental_ai.world_model.diary import Diary
    tmp = tempfile.mkdtemp(prefix="lamp_")
    try:
        room, d = L.LampRoom(2, 16, render="--render" in sys.argv), Diary(tmp, "brain-lamp", 1, min_free_gb=0)
        given, keep = [], d.observe

        def tap(e, o, *a, **k):
            given.append(np.array(o).reshape(-1))
            return keep(e, o, *a, **k)
        d.observe = tap
        with open(os.path.join(tmp, "truth"), "w") as f:
            L.live(room, 700, d, f, 2)
        d.close()
        c, again = d.clip(1, 0, 0, 700), L.LampRoom(2, 16, render="--render" in sys.argv)
        o, _ = again.reset(2)
        for t in range(700):
            assert np.array_equal(c["observations"][t], given[t]) and np.array_equal(c["feel"][t], again.feel())
            # lived again: the same life; the card itself may draw a few pixels 1 of 255 apart (measured 2026-12-23)
            assert np.abs(given[t].astype(int) - np.transpose(o, (2, 0, 1)).reshape(-1)).max() <= 1
            o = again.step(L.REST)[0]
        assert d.count["lost"] == 0 and set(c) == {"observations", "actions", "t", "feel", "felt", "surprise", "done", "restart"}
        rows = [json.loads(x) for x in open(os.path.join(tmp, "truth"))]
        assert any("lawful" in r["begins"] for r in rows)
        print("[F] 700 moments in the diary exactly as they were seen, and the same life when lived again from the same seed; what really happened is in its own file only: PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[lamp_room] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
