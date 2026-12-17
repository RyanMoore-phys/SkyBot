"""D0b novel controls (tools/devworld/voe_scenes.py `novel`; ASS-045; owner 2026-12-15: "follow you recommended 1-5", step 4).

Needs MuJoCo (pylib_bench, Python 3.10 on `main`) and MUJOCO_GL=egl. D0_CLIPS (optional) = D0's saved clip set, for A.

  A  the possible and impossible clips are unchanged: they match D0's saved held-out pairs (seeds 900000+) within the
     renderer's measured precision (at most 1 level, in at most 0.1 % of values; ASS-044 section 2)
  B  permanence novel: the same onset as the impossible clip; the ball hidden behind the screen (|x| <= 0.15) on every
     frame from the onset; from the onset its frames equal the impossible clip's within the renderer's precision
     (content-matched); before the onset it moves differently (it slows: novel)
  C  support novel: the block rests on the table (it stays within 1 cm for the whole clip), like the floating impossible
     block, at a different place (beyond the edge)
  D  gravity novel: it rises in the first frames, then falls below its start (thrown, not floating)
  E  FALSIFIER: no novel control exists for continuity (make_clip refuses); its violation is hidden-object only
  F  solidity novel (D0c, ASS-046 9.7): the same onset as the impossible clip and IDENTICAL frames before it; the ball
     ends beyond the wall as in the impossible clip; the flap visibly swings (frames differ after the onset); and the
     possible/impossible solidity XML is unchanged by the flap code (no flap body, no contact exclusion)
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "devworld"))
import voe_scenes as V  # noqa: E402


def near(a, b):
    d = np.abs(a.astype(int) - b.astype(int))
    return int(d.max()) <= 1 and float((d > 0).mean()) <= 0.001


def main():
    path = os.environ.get("D0_CLIPS")
    if path and os.path.exists(path):
        z = np.load(path)
        ev = list(z["probe_event"])
        for e in V.NOVEL_EVENTS:
            i = ev.index(e)                       # the first held-out pair of the event: seed PROBE_SEED0 + 0
            pos, imp = V.make_pair(e, 900000)
            assert near(pos["frames"], z["probe_possible"][i]) and near(imp["frames"], z["probe_impossible"][i]), e
        print("[A] possible and impossible clips match D0's saved pairs: PASS")
    else:
        print("[A] SKIPPED (no D0_CLIPS)")

    for seed in (900000, 900001, 900007):
        nov, imp = V.make_clip("permanence", "novel", seed), V.make_clip("permanence", "impossible", seed)
        on = imp["onset"]
        assert nov["onset"] == on, (nov["onset"], on)
        assert np.all(np.abs(nov["pos"][on:, 0]) <= 0.15), nov["pos"][on:, 0]
        assert all(near(nov["frames"][t], imp["frames"][t]) for t in range(on + 1, V.T)), seed
        assert not near(nov["frames"][on // 2], imp["frames"][on // 2])
    print("[B] permanence novel: same onset, hidden from it, content-matched after it, different before: PASS")

    nov, imp = V.make_clip("support", "novel", 900000), V.make_clip("support", "impossible", 900000)
    assert np.ptp(nov["pos"], axis=0).max() < 0.01 and np.ptp(imp["pos"], axis=0).max() < 0.01
    assert abs(nov["pos"][0, 0] - imp["pos"][0, 0]) > 0.3
    print("[C] support novel: rests on the table, still like the floating block, elsewhere: PASS")

    nov = V.make_clip("gravity", "novel", 900000)
    z = nov["pos"][:, 2]
    assert z[1] > z[0] and z[-1] < z[0], z[:5]
    print("[D] gravity novel: thrown up, then falls: PASS")

    try:
        V.make_clip("continuity", "novel", 900000)
        raise AssertionError("novel continuity accepted")
    except ValueError:
        pass
    print("[E] falsifier: no novel control for continuity: PASS")

    for seed in (900000, 900003, 900011):
        nov, imp = V.make_clip("solidity", "novel", seed), V.make_clip("solidity", "impossible", seed)
        on = imp["onset"]
        assert nov["onset"] == on, (nov["onset"], on)
        assert all(near(nov["frames"][t], imp["frames"][t]) for t in range(on)), seed
        assert nov["pos"][-1, 0] > 0.6 and imp["pos"][-1, 0] > 0.6, (nov["pos"][-1, 0], imp["pos"][-1, 0])
        assert sum(not near(nov["frames"][t], imp["frames"][t]) for t in range(on, on + 10)) >= 5, seed
    import numpy.random as R
    for imp in (False, True):
        x, _ = V._xml("solidity", R.default_rng(900000), imp)
        assert "flap" not in x and "exclude" not in x, x
    print("[F] solidity novel: same onset, identical before it, ball beyond the wall, flap swings; pair XML unchanged: PASS")
    print("[voe-novel] ALL PASS")


if __name__ == "__main__":
    main()
