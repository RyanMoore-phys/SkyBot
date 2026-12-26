"""Contracts of infra/whole_save.py (GOV-040 B1; `loop.whole_save`, default off). The real loop's pause and kills: tools/ready_gate.py g1 g2 g3.

  A  a sealed save is a copy of its own, with every file on the list; the newest whole one is woken from, and a save is never written over.
  B  FALSIFIERS: one changed byte, a missing file, an added file, a torn list: each is seen; the one before it is taken; the damaged one is not deleted.
  C  killed while sealing: the half-made folder has no name, is never woken from, and is cleared by the next seal.
  D  every save damaged: refused, and the working copy is not touched. No save at all: a newborn.
  E  `keep` newest good ones stay, damaged ones stay too. The random numbers go on where they stopped.
"""
import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from developmental_ai.infra import whole_save as W  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        ck, saves = os.path.join(d, "checkpoints"), os.path.join(d, "saves")
        assert W.wake(saves, ck) is None and not os.path.exists(ck)

        def live(x):
            os.makedirs(os.path.join(ck, "replay"), exist_ok=True)
            for f in ("world_model.pt", "replay/obs.npy", "junk.tmp"):
                open(os.path.join(ck, f), "w").write(f"{f} {x}")
            return W.seal(ck, saves, W.next_name(saves), keep=2)
        now = lambda: open(os.path.join(ck, "world_model.pt")).read()
        a, b = live(1), live(2)
        assert a != b and W.faults(a) == [] == W.faults(b) and W.newest_whole(saves) == (b, []) and not os.path.exists(os.path.join(b, "junk.tmp"))
        open(os.path.join(ck, "world_model.pt"), "w").write("torn by a kill")
        assert W.wake(saves, ck) == b and now() == "world_model.pt 2" and not os.path.exists(os.path.join(ck, W.LIST))
        try:
            W.seal(ck, saves, os.path.basename(b))
            raise AssertionError("a save was written over")
        except FileExistsError:
            pass
        print("[A] sealed, woken from, never written over: PASS")

        f, lst = os.path.join(b, "replay/obs.npy"), os.path.join(b, W.LIST)
        was, was_list = open(f).read(), open(lst).read()
        for name, harm in (("a changed byte", lambda: open(f, "w").write(was[:-1] + "3")), ("a missing file", lambda: os.remove(f)),
                           ("an added file", lambda: open(os.path.join(b, "more"), "w").write("x")), ("a torn list", lambda: open(lst, "w").write(was_list[:40]))):
            harm()
            got, bad = W.newest_whole(saves)
            assert got == a and len(bad) == 1 and os.path.isdir(b), name
            open(f, "w").write(was), open(lst, "w").write(was_list)
            if os.path.exists(os.path.join(b, "more")):
                os.remove(os.path.join(b, "more"))
            assert W.newest_whole(saves) == (b, []), name
        print("[B] four kinds of damage seen, the save before it taken, nothing deleted: PASS")

        os.makedirs(os.path.join(saves, ".new_save_00000003"))
        open(os.path.join(saves, ".new_save_00000003", "world_model.pt"), "w").write("half")
        assert W.newest_whole(saves)[0] == b
        c = live(3)
        assert os.path.basename(c) == "save_00000003" and not [x for x in os.listdir(saves) if x.startswith(".new_")] and W._named(saves) == ["save_00000002", "save_00000003"]
        print("[C] a half-made save has no name and is cleared: PASS")

        for s in (b, c):
            open(os.path.join(s, "world_model.pt"), "a").write("!")
        before = now()
        try:
            W.wake(saves, ck)
            raise AssertionError("woke from a damaged save")
        except RuntimeError:
            assert now() == before
        print("[D] nothing whole: refused, nothing touched: PASS")

        for x in (4, 5, 6):
            live(x)
        assert W._named(saves) == ["save_00000002", "save_00000003", "save_00000005", "save_00000006"]
        draw = lambda: (random.random(), float(np.random.random()), float(torch.rand(1)))
        r = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": []}
        first = draw()
        assert draw() != first
        W.set_random(r)
        assert draw() == first
        print("[E] two good ones and both damaged ones stay; the random numbers go on: PASS")
    print("[whole-save] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
