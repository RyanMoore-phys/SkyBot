"""GOV-039 8.35. Falsifiers for the five replay instruments."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ["tools/devworld", "tests/world_model"]
import drift as d
import _part_limit_smoke as p


def burst(trust):
    wm = p.small(part_limit=5, trusted_parts=trust)
    p.lesson(wm)
    p.fill(wm, torch.ones(len(p.PART_NAMES)))
    for i in range(120):
        wm.optimizer.zero_grad(set_to_none=True)
        w = wm.rssm.enc[0].weight
        w.grad = torch.zeros_like(w)
        w.grad.flatten()[0] = 40 if i < 119 else 2
        _, raw, short = wm._hold_parts()
        wm._remember_parts(raw, short)
        if trust and i < 119:
            assert w.grad.norm() == 5 and raw[p.EYE] == 40
        if i == 60:
            assert p.memory(wm)[-1, p.EYE] == (1 if trust else 40)
            assert p.memory(wm)[-1, p.PART_NAMES.index("sort")] == 0
            kept = wm.state_dict(), wm.optimizer.state_dict()
            wm = p.woken(kept, part_limit=5, trusted_parts=trust)
    assert p.memory(wm)[-1, p.EYE] == 2
    return wm.parts_held()["eye"]


def main():
    assert burst(True) == 58 and burst(False) == 0
    norms = np.ones((220, 11), np.float32)
    norms[100:, 0] = 40
    assert sum(d.frozen_counts(norms)) == 120
    print("[A] sustained burst, old limit reopens, trusted holds through restart and recovers")
    fixed = torch.rand(4, 8, 12288), torch.rand(4, 8, 2), None
    wm = p.small()
    p.lesson(wm)
    state = torch.get_rng_state()
    score, _ = d.probe(wm, fixed)
    assert wm.training and torch.equal(state, torch.get_rng_state())
    before = d.checkpoint(wm)
    p.lesson(wm, 2)
    expected = p.weights(wm)
    d.restore(wm, before)
    d.experiment(wm, fixed, "monitor")
    p.lesson(wm, 2)
    assert torch.equal(expected, p.weights(wm))
    print("[B] passive monitor preserves next update")
    state = wm.optimizer.state[wm.rssm.init]
    v, t = state["exp_avg_sq"].clone(), state["step"].clone()
    assert d.clear_moment(wm) > 0 and d.clear_moment(wm) == 0
    assert torch.equal(v, state["exp_avg_sq"]) and torch.equal(t, state["step"])
    print("[C] only the first moment clears")
    wm = p.small()
    count = d.bound_slots(wm.rssm, .01)
    _, length = d.probe(wm, fixed)
    assert float(length.max()) < .01001 and count[0] == 0
    p.lesson(wm, B=4, T=32)
    assert count[0] > 0
    print("[D] bounded corrections, evaluation excluded")
    for arm in ("moment", "undo"):
        wm = p.small()
        p.lesson(wm)
        original = wm.train_step

        def damage(*args, **kwargs):
            loss = original(*args, **kwargs)
            with torch.no_grad():
                for param in wm.parameters():
                    param.zero_()
            return loss

        wm.train_step = damage
        # A zero decoder on random noise need not be worse. Make the attempted
        # decoder unambiguously bad through a parameter restored by state_dict.
        draw = wm._drawn
        wm._drawn = lambda x: draw(x) + (10 if wm.rssm.init.count_nonzero() == 0 else 0)
        weights, saved = p.weights(wm), d.checkpoint(wm)
        entry, _, rows = d.experiment(wm, fixed, arm)
        p.lesson(wm, 2)
        assert rows[0][3] > 0 and rows[0][4][0, 0] > 2 * entry[0, 0]
        if arm == "undo":
            assert torch.equal(weights, p.weights(wm)) and wm.updates == saved[2]
            assert np.array_equal(rows[0][5], entry)
            for k, state in wm.optimizer.state_dict()["state"].items():
                for key, x in state.items():
                    assert torch.equal(x, saved[1]["state"][k][key])
        else:
            assert not torch.equal(weights, p.weights(wm)) and d.clear_moment(wm) == 0
    print("[E] corruption triggers recovery, Adam and weights restored only in undo")
    try:
        d.check(Path("."), dict(case="A", arm="undo", first=19000), "C", "undo")
    except ValueError:
        pass
    else:
        raise AssertionError("wrong start passed")
    data = dict(case="C", first=15500, entry=np.ones((2, 2)), limit=10.,
                attempt=np.ones((4, 2, 2)), kept=np.ones((4, 2, 2)), effect=np.zeros(4), push=np.ones(4))
    assert d.provenance(data, "moment", data) == 4
    data["attempt"][2, 0, 0] = 2
    data["effect"][2] = 1
    assert d.provenance(data, "undo", data) == 3
    with np.testing.assert_raises(ValueError):
        d.provenance(dict(data, kept=data["attempt"]), "undo", data)
    with np.testing.assert_raises(ValueError):
        d.provenance(data, "slots", dict(data, limit=11))
    with np.testing.assert_raises(ValueError):
        d.provenance(data, "slots", dict(data, entry=np.zeros((2, 2))))
    data["kept"] = data["attempt"]
    assert d.provenance(data, "moment", data) == 3
    with np.testing.assert_raises(ValueError):
        d.provenance(dict(data, effect=np.ones(4)), "moment", data)
    print("[F] reference identity, exact trigger and retained scores")
    print("[drift] ALL PASS")


if __name__ == "__main__":
    main()
