"""No part of the brain is pushed more than N times its own usual push (world_model.wm2.part_limit, default off; GOV-039 8.33).

  A  off: the study as before, to the bit, and nothing more in Adam's memory; on, with nothing to hold: the same weights to the bit.
  B  on: a part pushed far too hard is held to N times the middle of its own last 100 pushes, the others are left alone. FALSIFIER: without it that lesson goes through whole.
  C  the limit on the whole brain does not see such a lesson; the push that is TOLD is the push before any limit, so a collapse cannot hide behind it.
  D  no latch: a part whose pushes really have grown is free again after half a window. FALSIFIER: a memory of what was let through stays shut (almost) for good.
  E  a newborn is not held before it has 100 pushes to go by; a part whose middle is nought is never held; a push that is no number is refused, and not remembered.
  F  the memory is saved, woken and copied with Adam's; a brain saved without it wakes and starts a new one; a brain saved with it wakes with the switch off.
  G  every weight of every kind of WM2 belongs to one part; a limit of 1 or less is refused.
  I  in a real run: the copy that studies carries it, the whole save wakes it, and a brain that had it wakes with the switch off.
  K  `part_give` (GOV-039 8.38): the trusted limit lets go of a push that stays high, hardly moves for a burst however hard, is saved and woken with its brain. FALSIFIERS: without it the
     same push is held for ever; by the first rule one burst opens the limit wide.
  H  with `lean`, and on the card with the recorded walk, it holds the same.
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path[:0] = [".", os.path.dirname(os.path.abspath(__file__))]
from developmental_ai.world_model.wm2 import PART_NAMES, WM2WorldModel, part_of  # noqa: E402

torch.set_num_threads(2)
EYE, W = PART_NAMES.index("eye"), WM2WorldModel.PART_WINDOW


def small(dev="cpu", **k):
    torch.manual_seed(3), np.random.seed(3)
    return WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, num_slots=2, deterministic_size=16, hidden_dim=16, **k).to(dev)


def lesson(wm, seed=0, B=2, T=6):
    g, dev = torch.Generator().manual_seed(seed), next(wm.parameters()).device
    return wm.train_step(torch.rand(B, T, 3 * 64 * 64, generator=g).to(dev), torch.rand(B, T, 2, generator=g).to(dev), torch.zeros(B, T, device=dev), torch.ones(B, T, device=dev))


def weights(wm):
    return torch.cat([p.detach().flatten().cpu() for p in wm.parameters()])


def memory(wm):
    return wm.optimizer.state[wm.rssm.init].get("part_pushes")


def fill(wm, row):
    """As if the last 100 lessons had pushed like this."""
    wm.optimizer.state[wm.rssm.init]["part_pushes"] = row.expand(W, -1).clone()


def louder(wm, part, by):
    """From now on every push on this part is `by` times as hard (0 = switched off again)."""
    return [p.register_hook(lambda g: g * by) for k, p in wm.named_parameters() if part_of(k) == part]


def pushed(wm):
    """{part: how hard what Adam is given pushes}"""
    got = {}
    h = wm.optimizer.register_step_pre_hook(lambda *_: got.update({q: float(torch.stack([p.grad.norm() for k, p in wm.named_parameters() if part_of(k) == q and p.grad is not None]).norm())
                                                                  for q in {part_of(k) for k, p in wm.named_parameters() if p.grad is not None}}))
    return got, h


def woken(kept, memory=True, **k):
    """A new brain with the kept weights and momentum (its own copy: torch hands the saved tensors over as they are); `memory`: with the parts' pushes too."""
    wm, (mind, adam) = small(**k), copy.deepcopy(kept)
    if not memory:
        [v.pop("part_pushes", None) for v in adam["state"].values()]
    wm.load_state_dict(mind), wm.optimizer.load_state_dict(adam)
    return wm


def main() -> int:
    plain, off, idle = small(), small(part_limit=0.0), small(part_limit=1e6)
    told = [[(lesson(m, s)["total"], m.last_step_stats["grad_norm"]) for s in range(4)] for m in (plain, off)]
    assert told[0] == told[1] and torch.equal(weights(plain), weights(off)) and memory(off) is None and off.lines() == [] and "grad_norm_let_through" not in off.last_step_stats
    assert plain.state_dict().keys() == idle.state_dict().keys()
    [lesson(idle, s) for s in range(4)]
    fill(idle, memory(idle)[-1]), lesson(idle, 4), lesson(plain, 4)
    assert torch.equal(weights(plain), weights(idle)) and idle.last_step_stats["grad_norm"] == plain.last_step_stats["grad_norm"] and sum(idle.parts_held().values()) == 0
    print("[A] off, or with nothing to hold: the study as before, to the bit: PASS")

    def one(limit, by):
        wm = small(part_limit=limit)
        lesson(wm)
        usual = memory(copy.deepcopy(wm)) if limit else None
        if limit:
            twin = copy.deepcopy(wm)
            lesson(twin, 1)
            fill(wm, twin.last_part_push)                         # usual = exactly what this lesson pushes when nothing is wrong
            usual = twin.last_part_push
        hooks = louder(wm, "eye", by)
        got, h = pushed(wm)
        lesson(wm, 1)
        [x.remove() for x in hooks + [h]]
        return wm, got, usual

    wm, got, usual = one(5.0, 40.0)
    _, free, _ = one(0.0, 40.0)
    assert abs(got["eye"] / (5 * float(usual[EYE])) - 1) < 1e-3 and wm.parts_held() == {**dict.fromkeys(PART_NAMES, 0), "eye": 1}, (got["eye"], usual[EYE], wm.parts_held())
    assert all(abs(got[k] - free[k]) <= 1e-6 * free[k] for k in got if k != "eye") and abs(free["eye"] / (40 * float(usual[EYE])) - 1) < 1e-3
    assert abs(float(wm.last_part_push[EYE]) / free["eye"] - 1) < 1e-4 and torch.equal(memory(wm)[-1], wm.last_part_push) and "eye=1" in wm.lines()[0]
    print("[B] the eye is held to 5 times its middle, the others untouched; without the limit it goes through 40 times as hard: PASS")

    whole = float(torch.stack([torch.tensor(v) for v in free.values()]).norm())
    assert whole < 100 and abs(wm.last_step_stats["grad_norm"] / whole - 1) < 1e-4 and wm.last_step_stats["grad_norm_let_through"] < wm.last_step_stats["grad_norm"], (whole, wm.last_step_stats)
    print("[C] the whole brain's limit of 100 lets it through; what is told is the push before any limit: PASS")

    def reopens(what_was=True, n=90):
        """After how many lessons of a push 40 times as hard the part is no longer held (n = never yet)."""
        wm = small(part_limit=5.0)
        lesson(wm)
        row = torch.full((len(PART_NAMES),), 1.0)
        fill(wm, row)
        for i in range(n):
            for p in wm.parameters():
                p.grad = None
            wm.rssm.enc[0].weight.grad = torch.zeros_like(wm.rssm.enc[0].weight)
            wm.rssm.enc[0].weight.grad[0, 0, 0, 0] = 40.0
            _, push, short = wm._hold_parts()
            if not bool(short[EYE]):
                return i
            wm._remember_parts(push if what_was else torch.where(short, float(wm.rssm.enc[0].weight.grad.norm()), push), short)
        return n
    assert 49 <= reopens() <= 51 and reopens(what_was=False) == 90, (reopens(), reopens(False))
    print(f"[D] a push that stays 40 times as hard is free after {reopens()} lessons; remembering what was let through, it is not after 90: PASS")

    wm = small(part_limit=1.5)
    hooks = louder(wm, "eye", 40.0)
    for s in range(3):
        lesson(wm, s)
    assert sum(wm.parts_held().values()) == 0 and int((memory(wm)[:, 0] >= 0).sum()) == 3
    fill(wm, torch.zeros(len(PART_NAMES))), lesson(wm, 3)
    assert sum(wm.parts_held().values()) == 0, "a middle of nought shuts a part"
    row = wm.last_part_push.clone()
    fill(wm, row)
    [h.remove() for h in hooks]
    was, seen, n = weights(wm), memory(wm).clone(), wm.updates
    for bad in (float("nan"), float("inf"), 1e30):                # 1e30: a number, but its square is none
        hooks = louder(wm, "eye", bad)
        lesson(wm, 4)
        [h.remove() for h in hooks]
        assert not np.isfinite(wm.last_step_stats["grad_norm"]) and torch.equal(was, weights(wm)) and torch.equal(seen, memory(wm)), bad
    assert wm.nonfinite_steps == 3 and wm.updates == n and sum(wm.parts_held().values()) == 0
    lesson(wm, 4)
    assert wm.updates == n + 1 and torch.isfinite(weights(wm)).all()
    big = small(part_limit=5.0)
    lesson(big), fill(big, big.last_part_push.clone())
    hooks = louder(big, "eye", 1e17)
    lesson(big, 1)
    assert np.isfinite(big.last_step_stats["grad_norm"]) and big.parts_held()["eye"] == 1 and torch.isfinite(weights(big)).all(), "a very large push is held, as long as it is a number"
    print("[E] a newborn and a silent part are not held; a push that is no number is refused and not remembered: PASS")

    a = small(part_limit=5.0)
    [lesson(a, s) for s in range(3)]
    fill(a, a.last_part_push / 20)                                # so that every part is held from here on
    kept = copy.deepcopy((a.state_dict(), a.optimizer.state_dict()))
    b, twin, lost = woken(kept, part_limit=5.0), copy.deepcopy(a), woken(kept, False, part_limit=5.0)
    for m in (a, b, twin, lost):
        lesson(m, 9)
    assert torch.equal(weights(a), weights(b)) and torch.equal(weights(a), weights(twin)) and torch.equal(memory(a), memory(b)) and not torch.equal(weights(a), weights(lost))
    assert int((memory(lost)[:, 0] >= 0).sum()) == 1, "a brain saved without the memory begins a new one"
    o, p = woken(kept), woken(kept, False)
    lesson(o, 9), lesson(p, 9)
    assert torch.equal(weights(o), weights(p)), "with the switch off the memory must do nothing"
    fill(a, torch.ones(len(PART_NAMES)))
    a.optimizer.state[a.rssm.init]["part_pushes"] = torch.ones(7, 3)      # another division into parts, one day
    lesson(a, 10)
    assert memory(a).shape == (W, len(PART_NAMES))
    print("[F] saved, woken and copied with Adam's memory; without it a new one; harmless with the switch off: PASS")

    every = small(gap_token=True, scene_token=True, inverse_weight=0.1, proprio_dim=4, open_eye=True, stay_self=0.1, part_limit=5.0)
    assert {part_of(k) for k, _ in every.named_parameters()} == set(PART_NAMES) and type(every)(**every.init_kwargs).part_limit == 5.0
    for bad in (1.0, 0.5, -1.0, True, float("inf"), float("nan")):
        try:
            small(part_limit=bad)
            raise SystemExit(f"a limit of {bad} was taken")
        except ValueError:
            pass
    print("[G] every weight has its part; a limit that holds the usual lesson is refused: PASS")

    def lead(by, n, **k):
        """The eye pushed `by` times its usual for n lessons, then once as usual, straight at the limit. -> (lessons it was held for, its limit after them, WM2)"""
        wm, count = small(part_limit=5.0, **k), 0
        lesson(wm), fill(wm, torch.ones(len(PART_NAMES)))
        for i in range(n):
            wm.optimizer.zero_grad(set_to_none=True)
            w = wm.rssm.enc[0].weight
            w.grad = torch.zeros_like(w)
            w.grad.flatten()[0] = by
            _, push, short = wm._hold_parts()
            wm._remember_parts(push, short)
            count += int(short[EYE])
        return count, 5 * float(memory(wm)[:, EYE].median()), wm
    trust, give = dict(trusted_parts=True), dict(trusted_parts=True, part_give=1.1)
    stays = {k: lead(13.0, 1500, **v)[0] for k, v in dict(trust=trust, give=give, raw={}).items()}
    assert stays["trust"] == 1500 and 400 < stays["give"] < 700 and stays["raw"] < 60, stays          # 13 = 2.6 times the limit, as in 8.36.1
    burst = {k: lead(1e9, 60, **v)[1] for k, v in dict(trust=trust, give=give, raw={}).items()}
    assert burst["trust"] == 5 and burst["give"] <= 6.06 and burst["raw"] > 1e8, burst
    long = lead(1e9, 1300, **give)
    assert long[0] == 1300 and long[1] < 5 * 1.1 ** 27, "a burst as long as the longest on record may loosen the limit about tenfold, not more"
    x, y = lead(13.0, 200, **give)[2], None
    y = woken((x.state_dict(), x.optimizer.state_dict()), part_limit=5.0, **give)
    lesson(x, 5), lesson(y, 5)
    assert torch.equal(weights(x), weights(y)) and torch.equal(memory(x), memory(y)) and type(x)(**x.init_kwargs).part_give == 1.1 and "part_give" not in small(part_limit=5.0, **trust).init_kwargs
    a, b = small(part_limit=5.0, **trust), small(part_limit=5.0, trusted_parts=True, part_give=0.0)
    for m in (a, b):
        lesson(m), fill(m, m.last_part_push / 20), lesson(m, 1), lesson(m, 2)
    assert torch.equal(weights(a), weights(b)) and torch.equal(memory(a), memory(b)) and sum(a.parts_held().values()) > 0
    for bad in (dict(part_limit=5.0, part_give=1.1), dict(part_limit=5.0, trusted_parts=True, part_give=1.0), dict(part_limit=5.0, trusted_parts=True, part_give=5.0), dict(part_limit=5.0, trusted_parts=True, part_give=float("nan")), dict(part_limit=5.0, trusted_parts=True, part_give=-1.1)):
        try:
            small(**bad)
            raise SystemExit(f"{bad} was taken")
        except ValueError:
            pass
    print(f"[K] a push that stays 2.6 times the limit is let through after {stays['give']} lessons (never without); 60 endless pushes move the limit from 5 to {burst['give']:.2f}: PASS")

    sys.path[:0] = ["tests/loop", "tools"]
    import tempfile

    import _whole_default_smoke as life                           # a real game, SkyBot studying in the background, the whole save as every run has it
    with tempfile.TemporaryDirectory() as home:
        way = {"wm2": {"lean": True, "part_limit": 5.0}}
        ai = life.build(home, world_model=way)
        ai.run(total_timesteps=256, verbose=0, log_interval=10 ** 9)
        ai._save_checkpoint()
        want, line = memory(ai._wm_train).clone(), ai._wm_train.lines()[0]
        assert int((want[:, 0] >= 0).sum()) == min(W, int(ai._wm_train.updates)) > 0 and f"woke {ai._wm_train.updates}," in line, (want[:, 0], line)
        ai.close()
        ai = life.build(home, world_model=way)
        assert torch.equal(memory(ai.world_model), want)
        ai._ensure_wm_trainer()
        assert torch.equal(memory(ai._wm_train), want)
        woke = int(ai._wm_train.updates)
        life.study(ai), ai._wm_at_rest()
        since = int(ai._wm_train.updates) - woke
        assert 0 < since < int(ai._wm_train.updates) and f"woke {since}," in ai._wm_train.lines()[0], "the lessons told are those the count of held ones covers"
        ai.close()
        ai = life.build(home, world_model={"wm2": {"lean": True}})
        assert int(ai.world_model.updates) > 0                    # woken, not newborn
        life.study(ai), ai._wm_at_rest()
        ai.close()
    print("[I] in a real run the memory lives in the copy that studies, wakes with the whole save, and does not stop a brain from waking without the switch: PASS")

    card = torch.cuda.is_available()
    got = []
    for k in (dict(), dict(lean=True)) + ((dict(record=True), dict(record=True, lean=True)) if card else ()):
        wm = small("cuda" if card else "cpu", part_limit=5.0, **k)
        lesson(wm), fill(wm, (wm.last_part_push / 20).clamp(min=1e-6))      # a newborn's "told" was not pushed at all in its first lesson: without a middle it would rightly not be held (job 1619)
        most = 5 * memory(wm)[0].cpu()
        hooks = louder(wm, "eye", 3.0)
        given, h = pushed(wm)
        lesson(wm, 1)
        [x.remove() for x in hooks + [h]]
        got.append((wm.last_part_push.cpu(), wm.parts_held(), given))
        assert wm.parts_held()["eye"] == 1 and given and all(v <= 1.001 * float(most[PART_NAMES.index(p)]) for p, v in given.items()), (k, given, most)      # what Adam is given, not only what is told
        assert given["eye"] < 0.5 * float(wm.last_part_push[EYE]), "nothing was shortened: this comparison could not fail"
    assert all(torch.allclose(x[0], got[0][0], rtol=2e-3) and x[1] == got[0][1] and all(abs(x[2][p] / v - 1) < 2e-3 for p, v in got[0][2].items() if v) for x in got), got
    print("[H] `lean`" + (" and the recorded walk are" if card else " is") + " held the same: PASS" + ("" if card else " (the recorded walk skipped: no CUDA)"))
    print("[part_limit] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
