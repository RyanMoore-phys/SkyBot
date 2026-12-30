"""Contracts of infra/whole_save.py (GOV-040 B1; `loop.whole_save`, default off). The real loop's pause and kills: tools/ready_gate.py g1 g2 g3.

  A  a sealed save is a copy of its own, with every file on the list; the newest whole one is woken from, and a save is never written over.
  B  FALSIFIERS: one changed byte, a missing file, an added file, a torn list: each is seen; the one before it is taken; the damaged one is not deleted.
  C  killed while sealing: the half-made folder has no name, is never woken from, and is cleared by the next seal.
  D  every save damaged: refused, and the working copy is not touched. No save at all: a newborn.
  F  a file the drive cannot give back, or a list that names nothing, is damage too: the save before it is taken. Weights kept without their record outlive the waking.
  G  the planner's settings are compared under the names they are asked by; one younger than the save counts as its default.
  H  woken and saved again before its first decision: the planner and the random numbers that still wait are saved, not lost.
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
        synced, real = [], W._sync
        W._sync = lambda p: (synced.append(os.path.abspath(p)), real(p))[1]

        def live(x):
            os.makedirs(os.path.join(ck, "replay"), exist_ok=True)
            for f in ("world_model.pt", "replay/obs.npy", "junk.tmp"):
                open(os.path.join(ck, f), "w").write(f"{f} {x}")
            return W.seal(ck, saves, W.next_name(saves), keep=2)
        now = lambda: open(os.path.join(ck, "world_model.pt")).read()
        a = live(1)
        assert os.path.abspath(d) in synced, "the folder that holds saves/ was not written through"
        W._sync = real
        b = live(2)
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
        good = [os.path.join(saves, x) for x in ("save_00000005", "save_00000006")]
        read = W._print

        def bad_spot(p):
            if p.startswith(good[1]) and p.endswith("obs.npy"):
                raise OSError(5, "Input/output error")
            return read(p)
        W._print = bad_spot
        got, bad = W.newest_whole(saves)
        W._print = read
        assert got == good[0] and "cannot be read" in bad[0], (got, bad)
        lst = os.path.join(good[1], W.LIST)
        was = open(lst).read()
        for harm in ('{"files": null}', '{"files": {}}', "[]"):
            open(lst, "w").write(harm)
            assert W.newest_whole(saves)[0] == good[0], harm
        open(lst, "w").write(was)
        for x in (1, 2):
            open(os.path.join(ck, W.LONE), "w").write(f"newer {x}")
            told, sync = [], W._sync
            W._sync = lambda p: (told.append(os.path.basename(p)), sync(p))[1]
            assert W.wake(saves, ck) == good[1] and not os.path.exists(os.path.join(ck, W.LONE))
            W._sync = sync
            assert W.LONE in told, "the rescued weights themselves were not written through to the drive"
        kept = os.path.join(d, "rescued")
        assert [open(os.path.join(kept, f)).read() for f in sorted(os.listdir(kept))] == ["newer 1", "newer 2"]
        print("[F] a spot that cannot be read and an empty list are damage; weights without their record are kept through a waking: PASS")

        from developmental_ai.policy.body_planner import BodyPlanner
        make = lambda **k: BodyPlanner(2, 1, "cpu", **dict(dict(birth=5, horizon=8), **k))
        W.same_settings(make(), make())
        for other in (dict(horizon=4), dict(candidates=64), dict(iters=2), dict(memory=512), dict(birth=6), dict(touch=4, feel=4)):
            try:
                W.same_settings(make(), make(**other))
            except ValueError as e:
                assert next(iter(other)) in str(e)
            else:
                raise AssertionError(f"another planner woke without a word: {other}")
        older = make()
        del older.settings["touch_elder"]
        W.same_settings(older, make())
        del older.settings                                        # a save from before the settings were written down still wakes, and is still asked what it can be asked
        W.same_settings(older, make())
        try:
            W.same_settings(older, make(birth=6))
            raise AssertionError("an old planner woke as another")
        except ValueError as e:
            assert "birth" in str(e)
        print("[G] every setting of the planner is compared; a younger setting counts as its default: PASS")
        from types import SimpleNamespace as NS
        wm = NS(state_dict=dict, optimizer=NS(state_dict=dict), updates=3)
        waits = NS(world_model=wm, _reward_fingerprint=lambda: ("same", None), _whole_planner="the planner", _whole_random={"python": "as it stopped"})
        assert W.rest_of(waits)["planner"] == "the planner" and W.rest_of(waits)["random"] == {"python": "as it stopped"}
        lives = NS(world_model=wm, _reward_fingerprint=lambda: ("same", None), _planner="its own")
        assert W.rest_of(lives)["planner"] == "its own" and W.rest_of(lives)["random"]["python"] == random.getstate()
        print("[H] woken and saved before its first decision: nothing that waits is lost: PASS")
        print("[E] two good ones and both damaged ones stay; the random numbers go on: PASS")
    print("[whole-save] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
