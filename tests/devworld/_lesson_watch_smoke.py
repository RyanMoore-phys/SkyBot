"""Contracts of the lesson recorder (GOV-039 8.18; tools/devworld/lesson_watch.py).

  A  it changes nothing: a study with the recorder ends in the very weights it ends in without, and draws the same luck. FALSIFIER: with a smaller step it does not.
  B  its switches do what they say: the limit bites, the step size fades to a tenth, `stop` stops.
  D  a study kept partway and gone on with ends in the very same weights; FALSIFIER: without its Adam it does not. The cap holds every later lesson to its size.
  C  an upset is found where it is, once, with its size; a calm study and a slowly falling one have none. FALSIFIER: a single bad lesson is no upset.
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path[:0] = [".", "tools/devworld"]
import lesson_watch as L  # noqa: E402
from developmental_ai.world_model.wm2 import WM2WorldModel  # noqa: E402


def study(n=12, **kw):
    """(weights, one number of luck after it, the recorder's rows)"""
    torch.manual_seed(3), np.random.seed(3)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, num_slots=2, deterministic_size=16, hidden_dim=16, part_limit=kw.pop("part_limit", 0.0), trusted_parts=kw.pop("trusted", False), part_give=kw.pop("give", 0.0))
    held, bad = kw.pop("held", None), kw.pop("bad", ())
    rng, rows, undo = np.random.default_rng(0), [], None
    with tempfile.TemporaryDirectory() as td:
        if kw.pop("on", True):
            rows, save, undo = L.watch(os.path.join(td, "w.npz"), steps=n, **kw)
        try:
            for i in range(n):
                spoil = [wm.rssm.enc[0].weight.register_hook(lambda g: g * float("nan"))] if i in bad else []
                wm.train_step(torch.as_tensor(rng.random((2, 6, 3 * 64 * 64)), dtype=torch.float32), torch.as_tensor(rng.random((2, 6, 2)), dtype=torch.float32),
                              torch.zeros(2, 6), torch.ones(2, 6))
                [h.remove() for h in spoil]
        except L.Stop:
            pass
        finally:
            if undo:
                save(), undo()
                if held is not None:
                    with np.load(os.path.join(td, "w.npz")) as saved:
                        held.update({k: saved[k] for k in saved.files})
                if kw.get("cap") == .2:
                    with np.load(os.path.join(td, "w.npz")) as saved:
                        assert saved["cap"] == .2 and 0 < saved["shortened"] <= n - 50
                if kw.get("start") and n == 12:
                    with np.load(os.path.join(td, "w.npz")) as saved:
                        assert int(saved["resume"]) == 5 and str(saved["parent"]) == os.path.abspath(kw["start"])
                        assert np.isfinite(saved["push"]).all() and np.isnan(saved["total"][:5]).all()
                assert len(np.load(os.path.join(td, "w.npz"))["kl"]) == len(rows)
    return torch.cat([p.detach().flatten() for p in wm.parameters()]), np.random.rand(), rows


def main() -> int:
    torch.set_num_threads(2)
    plain, luck, _ = study(on=False)
    seen, luck2, rows = study()
    assert torch.equal(plain, seen) and luck == luck2 and len(rows) == 12, "the recorder changed the study"
    assert not torch.equal(plain, study(lr=1e-4)[0]), "a smaller step would not be noticed"
    print("[A] the recorder changes nothing, to the last bit: PASS")
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, num_slots=2, deterministic_size=16, hidden_dim=16)
    with tempfile.TemporaryDirectory() as td:
        got, _, undo = L.watch(os.path.join(td, "w.npz"))
        m, each = wm.train_step(torch.rand(2, 6, 3 * 64 * 64), torch.rand(2, 6, 2), torch.zeros(2, 6), torch.ones(2, 6), return_per_sample=True)     # as the main loop asks
        undo()
    assert len(each) == 2 and got[0][0] == m["total"], "the main loop's lesson is not handed through"
    push = np.array(rows)[:, 4]
    assert not torch.equal(plain, study(clip=float(push.min()) / 10)[0]), "the limit does not bite"
    r = np.array(study(fade=True)[2])
    assert abs(r[0, 5] - 3e-4) < 1e-9 and 3e-5 < r[-1, 5] < 6e-5 and (np.diff(r[:, 5]) < 0).all(), r[:, 5]
    assert len(study(stop=5)[2]) == 5
    usual, slowed = study(), study(slow=(8, 1e-4))                # GOV-039 8.30: the very same study up to lesson 8, a third of the step from there on
    a, b = np.array(usual[2]), np.array(slowed[2])
    assert np.allclose(b[:, 5], [3e-4] * 8 + [1e-4] * 4) and np.array_equal(a[:9, :5], b[:9, :5]), "the lessons before the change must not differ"
    assert not np.array_equal(a[9:, :5], b[9:, :5]) and not torch.equal(usual[0], slowed[0]), "the smaller step did not reach WM2"
    print("[B] limit, fade and stop do what they say: PASS")
    import look_back as B
    must = ["learn", "--moments", "9", "--truth", "t", "--delay", "4", "--out", "o"]
    assert [B.asked(must + x).steps for x in (["--steps", "12"], ["--steps=12"], ["--step=12"], ["--seed", "3"])] == [12, 12, 12, 20000]
    with tempfile.TemporaryDirectory() as td:                     # a faded study that is taken up again goes on fading from where it began, not from the faded step
        through = np.array(study(fade=True, snap=5, into=td)[2])
        kept = os.path.join(td, "snap_5.pt")
        again = np.array(study(fade=True, start=kept)[2])
        assert np.allclose(again[5:, 5], through[5:, 5], rtol=1e-6), (again[:, 5], through[:, 5])
        old = torch.load(kept, weights_only=False)
        del old["full_lr"]
        torch.save(old, kept)
        try:
            study(fade=True, start=kept)
            raise AssertionError("a study of unknown step size was faded on")
        except ValueError as e:
            assert "--lr" in str(e)
    rng = np.random.default_rng(0)
    calm = 5e-5 * np.linspace(3, 1, 8000) * rng.uniform(0.5, 1.5, 8000)
    assert L.upsets(calm) == []
    one = calm.copy()
    one[4100] *= 50
    assert L.upsets(one) == [], "one bad lesson was called an upset"
    bad = calm.copy()
    bad[5000:6000] *= 12
    (at, size), = L.upsets(bad)
    assert at == 5000 and 9 < size < 15, (at, size)
    print("[C] an upset is found where it is, and one bad lesson is none: PASS")
    with tempfile.TemporaryDirectory() as td:
        study(snap=5, into=td)
        f = os.path.join(td, "snap_5.pt")
        again, luck3, rows = study(start=f)
        assert torch.equal(plain, again) and luck3 == luck and np.isnan(rows[4][0]) and not np.isnan(rows[5][0]), "gone on with, it is another study"
        s = torch.load(f, weights_only=False)
        history = s.pop("push_history")
        torch.save(s, f)
        parent = os.path.join(td, "lessons.npz")
        np.savez(parent, push=history[:-1])
        with np.testing.assert_raises_regex(ValueError, "incomplete parent"):
            L.watch(os.path.join(td, "w.npz"), start=f)
        np.savez(parent, push=history)
        assert torch.equal(plain, study(start=f)[0])
        s["adam"]["state"] = {}
        torch.save(s, f)
        assert not torch.equal(plain, study(start=f)[0]), "a lost Adam would not be noticed"
    free, held = (np.array(study(n=70, cap=c)[2])[:, 6] for c in (1e9, 0.2))
    assert np.allclose(free[:50], held[:50]) and held[50] <= 0.21 * np.median(free[:50]) < free[50], (free[48:53], held[48:53])
    print("[D] kept partway, gone on with, the same to the last bit; the cap holds: PASS")
    # ASS-048. The first rise was only 234 lessons after the restart, too early for a trimmed log.
    prefix = np.ones(15500)
    for rise in (15734, 16787, None):
        g = np.ones(17000)
        if rise is not None:
            g[rise:rise+20] = 6
        assert L.collapsed(np.r_[prefix, g[15500:]]) == rise
    from learning_checks import held_by_hand
    got, whole = {}, study(n=130, part_limit=1.5)
    again = study(n=130, part_limit=1.5, held=got)                # GOV-039 8.33: the recorder tells what the limit did, and changes nothing
    alone = study(n=130, part_limit=1.5, on=False)
    assert torch.equal(alone[0], again[0]) and torch.equal(whole[0], again[0]) and alone[1] == again[1]
    assert got["part_push"].shape == (130, len(got["part_names"])) and np.allclose(np.sqrt(np.square(got["part_push"].astype(float)).sum(1)), got["push"], rtol=1e-4)
    assert got["part_held"].sum() > 0 and (abs(got["part_held"] - held_by_hand(got["part_push"], 1.5)) <= 1).all(), (got["part_held"], held_by_hand(got["part_push"], 1.5))
    assert __import__("json").loads(str(got["how"]))["model"]["part_limit"] == 1.5 and not torch.equal(again[0], study(n=130, on=False)[0])
    hurt = {}
    study(n=130, part_limit=1.5, held=hurt, bad=(20, 105, 110, 111))      # lessons WM2 refused: written down as no number, and in nobody's count
    assert np.flatnonzero(np.isnan(hurt["part_push"]).all(1)).tolist() == [20, 105, 110, 111] and (abs(hurt["part_held"] - held_by_hand(hurt["part_push"], 1.5)) <= 1).all() and hurt["part_held"].sum() > 0, (hurt["part_held"], held_by_hand(hurt["part_push"], 1.5))
    from learning_checks import held_by_trust
    trust = {}
    study(n=160, part_limit=1.05, trusted=True, held=trust, bad=(20, 110))       # GOV-039 8.36: WM2's own count, worked out again from the written pushes alone
    a, b = held_by_trust(trust["part_push"], 1.05), held_by_hand(trust["part_push"], 1.05)
    assert trust["part_held"].sum() > 0 and (abs(trust["part_held"] - a) <= 1).all() and not (abs(trust["part_held"] - b) <= 1).all(), (trust["part_held"], a, b)      # FALSIFIER: the old rule counts otherwise
    give = {}
    study(n=200, part_limit=1.05, trusted=True, give=1.02, held=give, bad=(20, 110))            # GOV-039 8.38: the way out, counted again the same way
    a, b = held_by_trust(give["part_push"], 1.05, give=1.02), held_by_trust(give["part_push"], 1.05)
    assert give["part_held"].sum() > 0 and (abs(give["part_held"] - a) <= 1).all() and not (abs(give["part_held"] - b) <= 1).all(), (give["part_held"], a, b)
    none = {}
    study(n=3, held=none)
    assert "part_push" not in none and __import__("json").loads(str(none["how"]))["model"]["part_limit"] == 0.0
    with tempfile.TemporaryDirectory() as td:                     # taken up again with the parts' pushes: the same study, held where it was held
        study(n=130, part_limit=1.5, snap=110, into=td)
        late = {}
        assert torch.equal(again[0], study(n=130, part_limit=1.5, start=os.path.join(td, "snap_110.pt"), held=late)[0]) and late["part_held"].sum() > 0 and late["part_push"].shape == (130, len(got["part_names"])) and np.isnan(late["part_push"][:110]).all()
    print("[F] the limit for each part: its effect is written down, checked by hand, and goes on where a kept study stopped: PASS")
    print("[E] replay onset retains the parent median and original index: PASS")
    print("[lesson_watch] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
