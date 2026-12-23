"""LB-1's live check (GOV-039 5, 8.1): the WORLD writes down what it showed, what was done and the true posture; SkyBot's diary, written by
its own loop, must say the same, moment by moment.

    DIARY_ROOT=<empty folder> python tools/devworld/diary_live.py tour --order reach_imagine --seed 1 --out DIR     (the harness's settings by PORT_*)
"""
import os
import runpy
import sys

import numpy as np

sys.path[:0] = [".", "tools"]
from developmental_ai.world_model.diary import Diary  # noqa: E402
from tools.devworld.reach_body import ReachBody  # noqa: E402

LOG = {}


def tap():
    reset, advance = ReachBody._engine_reset, ReachBody._engine_advance

    def say(w, a):
        LOG.setdefault(w.stream_index, []).append((a, np.array(w._frame).copy(), w.world.data.qpos[:2].copy()))

    def r(self, seed):
        reset(self, seed)
        say(self, None)

    def s(self, slot):
        out = advance(self, slot)
        say(self, self._a.copy())
        return out
    ReachBody._engine_reset, ReachBody._engine_advance = r, s


def compare(d, session=1) -> bool:
    good = True
    for e, log in sorted(LOG.items()):
        spans = d.spans()[(session, e)]
        end = spans[0][1]
        c, at, shown_only, moved = d.clip(session, e, 0, end), -1, 0, 0
        feel, first = [], []
        for t in range(end):
            j = at + 1
            while j < len(log) and not np.array_equal(np.transpose(log[j][1], (2, 0, 1)).reshape(-1), c["observations"][t]):
                j += 1
            if j == len(log):
                print(f"LB1 stream {e} moment {t}: a picture the world did not show, or not in this order")
                return False
            shown_only, at = shown_only + j - at - 1, j
            nxt = log[at + 1][0] if at + 1 < len(log) else None
            moved += nxt is None or np.allclose(nxt, c["actions"][t], atol=1e-6)
            q = log[at][2]
            feel.append(bool(c["felt"][t]) and np.allclose(c["feel"][t][:4], np.concatenate([np.cos(q), np.sin(q)]), atol=1e-4))
            first.append(log[at][0] is None)
        feel, first = np.array(feel), np.array(first)
        ok = len(spans) == 1 and moved == end and feel.all()
        good &= ok
        print(f"LB1 stream {e}: {end} moments in {len(spans)} stretch(es), pictures exact and in order; movements right {moved}; body right {feel.sum()} "
              f"(wrong at a life's first moment {(~feel & first).sum()}, elsewhere {(~feel & ~first).sum()}); shown but not lived {shown_only} "
              f"(the harness's own visits and last frames); {'PASS' if ok else 'FAIL'}", flush=True)
    return good


if __name__ == "__main__":
    tap()
    root = os.environ["DIARY_ROOT"]
    sys.argv = ["tools/brain_portability.py"] + sys.argv[1:]
    try:
        runpy.run_path("tools/brain_portability.py", run_name="__main__")
    except SystemExit:
        pass
    brains = os.listdir(root)
    assert len(brains) == 1, brains
    sys.exit(0 if compare(Diary(root, brains[0], 2, write=False)) else 1)
