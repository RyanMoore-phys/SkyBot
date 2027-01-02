"""Contracts of "what would let SkyBot use what it remembers?" (GOV-038 3.28; use_memory.py).

  A  every row stands at its own moment: what was imagined u moments on is taught with what the hand felt THEN, through the movements really made. FALSIFIER: labels one moment off.
  B  a touch sense that reads the scene memory learns what only the scene memory holds; one that reads the slots alone stays at chance. FALSIFIER: the same with the memory emptied.
  C  a life's own balls come back whole, each movement beside the moment it led to, and the world without a ball is left out.
  E  what the hand feels is never in what the touch sense is taught with. FALSIFIER: `told=True`, the first form, where it is.
  F  a touch sense handed another ball's memory gets exactly that, for every imagined movement.
  D  every answer has its case; two brains decide nothing; a ball in sight that is no longer found fails an arm; practice is refused.
"""
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

sys.path[:0] = [".", "tools", "tools/devworld"]
import use_memory as U  # noqa: E402

K, D, HH = 2, 4, 8


class Core:
    """Its slots say which moment it is and what movements led there; its scene memory says the same, doubled."""
    K, D, deterministic_size = K, D, HH

    def initial_state(self, n, dev):
        return {"h": torch.zeros(n, HH), "z": torch.zeros(n, K * D)}

    def imagine_step(self, st, a):
        z = st["z"].clone()
        z[:, 0] += 1
        z[:, 1] += a[:, 0]
        return {"z": z, "h": torch.cat([2 * z[:, :2], st["h"][:, 2:]], 1)}

    def observe_step(self, st, a, e):
        q = self.imagine_step(st, a)
        q["h"][:, 2] = e[:, 6]                      # as WM2's: the scene memory is told the body's numbers
        q["h"][:, 3] = e[:, 5]
        return q, {}

    def slots_of(self, st):
        return st["z"].view(-1, K, D)


def main() -> int:
    rng, n, T = np.random.default_rng(0), 6, 24
    act, felt = rng.integers(-4, 5, (n, T, 2)) / 4, rng.random((n, T)) < 0.3
    act[:, 0] = 0
    body = np.zeros((n, T, 8), np.float32)
    body[..., 6], body[..., 5] = felt, 7
    wm, c = types.SimpleNamespace(rssm=Core(), embed=lambda x, b: b), {"x": np.zeros((n, T, 3), np.uint8), "body": body, "act": act}
    got = U.rows(wm, c, 6, "cpu", batch=3)
    where = {(t + 1, round(float(act[b, :t + 1, 0].sum()), 2)): felt[b, t] for b in range(n) for t in range(T)}
    many = [k for k in where if sum(k == (t + 1, round(float(act[b, :t + 1, 0].sum()), 2)) for b in range(n) for t in range(T)) == 1]
    for kind, (z, y) in got.items():
        key = [(int(r[0, 0]), round(float(r[0, 1]), 2)) for r in z]
        pairs = [(where[k], bool(v)) for k, v in zip(key, y) if k in many]
        assert len(pairs) > 50 and all(a == b for a, b in pairs), kind
        off = [(where.get((k[0] - 1, k[1])), bool(v)) for k, v in zip(key, y) if (k[0] - 1, k[1]) in many]
        assert any(a != b for a, b in off) and torch.equal(z[:, K, :2], 2 * z[:, 0, :2])
    starts = len(range(U.SETTLE, T - U.AHEAD, U.EVERY))
    assert len(got["seen"][1]) == n * (T - U.SETTLE) and len(got["ahead"][1]) == n * starts * (U.AHEAD - U.FIRST + 1)
    print(f"[A] {len(got['ahead'][1])} imagined and {len(got['seen'][1])} seen moments stand beside what was felt then; the scene memory lies beside the slots: PASS")
    told = U.rows(wm, c, 6, "cpu", batch=3, told=True)
    assert all((z[:, K, 2] == 0).all() and (z[:, K, 3] == 7).all() for z, _ in got.values()) and body[..., 6].sum() == felt.sum()
    assert torch.equal(told["seen"][0][:, K, 2], told["seen"][1]) and told["seen"][1].sum() > 10
    print("[E] the scene memory is told the body's other numbers and never what the hand feels; in the first form it was the answer itself: PASS")
    st = {"z": torch.zeros(12, K * D), "h": torch.arange(3.).repeat_interleave(4)[:, None].expand(12, HH)}
    assert U.WithMemory(Core(), swapped=4).slots_of(st)[:, K, 0].tolist() == [2.] * 4 + [0.] * 4 + [1.] * 4 and U.WithMemory(Core()).slots_of(st)[:, K, 0].tolist() == st["h"][:, 0].tolist()
    assert (U.WithMemory(Core(), swapped=4).slots_of({k: v[4:8] for k, v in st.items()})[:, K:] == 0).all()
    print("[F] every ball is read with the next ball's memory, a ball alone with an empty one: PASS")

    side, hand = rng.integers(0, 2, 3000) * 2.0 - 1, rng.integers(0, 2, 3000) * 2.0 - 1
    z = torch.as_tensor(rng.normal(0, .3, (3000, K + HH // D, D)), dtype=torch.float32)
    z[:, 0, 1], z[:, K, 2], y = torch.as_tensor(hand), torch.as_tensor(side), torch.as_tensor(side == hand).float()
    empty = z.clone()
    empty[:, K:] = 0
    right = {}
    for name, (scene, x) in {"slots": (False, z), "scene": (True, z), "emptied": (True, empty)}.items():
        net = U.teach(lambda: U.Reader(K, D, HH, scene), x[:2400], y[:2400], "cpu", 400)
        right[name] = float(((net(x[2400:])[:, 0] > 0).float() == y[2400:]).float().mean())
    assert right["scene"] > 0.95 and max(right["slots"], right["emptied"]) < 0.62, right
    print(f"[B] what only the memory holds: {({k: round(v, 2) for k, v in right.items()})}: PASS")

    import study_on as O
    s = {"observations": np.arange(120)[:, None], "actions": np.arange(240).reshape(120, 2), "proprio": np.zeros((120, 60)), "dones": np.isin(np.arange(120), (6, 56, 106))}
    three = {k: np.concatenate([v] * 3) for k, v in s.items()}
    three["observations"] = np.arange(360)[:, None]
    was, O.kept = O.kept, lambda life: [s]
    try:
        o = U.own_life("x", worlds=1, without=9)
        O.kept = lambda life: [three]
        balls = U.own_life("x")
    finally:
        O.kept = was
    assert o["x"][:, 0, 0].tolist() == [7, 57] and (o["act"][:, 0] == 0).all() and np.array_equal(o["act"][0, 1:], s["actions"][7:56]) and o["body"].shape == (2, 50, 50)
    assert balls["x"][:, 0, 0].tolist() == [7, 57, 247, 297], balls["x"][:, 0, 0]
    print("[C] 2 whole balls of a memory with a broken one at each end; a movement stands beside the moment it led to; the middle world is left out: PASS")

    exam = lambda right, unseen=0.5, open_=0.95, later=None, looks=0.9: {c: {"cases": 200, "chosen": looks if c == "open" else 0.9, "right": r} for c, r in (
        ("hidden", right), ("unseen", unseen), ("open", open_), ("hidden_later", right if later is None else later), ("unseen_later", unseen))}
    brains = lambda n=3, **good: {str(i): {a: exam(0.9 if good.get(a.replace("/", "_")) else 0.5) for a in ("lived", *U.ARMS)} for i in range(n)}
    say = lambda *names, n=3: (lambda v: (v["needs"], v["own_life_is_enough"]))(U.verdict(brains(n, **{x: True for x in names})))
    assert say("many_ahead_scene") == ("both", False) and say("many_ahead_scene", "own_ahead_scene") == ("both", True) and say("many_ahead_scene", "many_ahead_slots") == ("only the look ahead", False)
    assert say("many_seen_scene", "many_ahead_scene") == ("only the memory", False) and say("many_seen_slots", "many_ahead_scene", "own_seen_slots") == ("only more practice", True) and say("lived")[0] == "nothing: it passes already"
    assert say() == ("not by the touch sense", False) and say("many_ahead_scene", n=2)[0].startswith("no answer")
    assert U.passes(exam(0.9)) and not U.passes(exam(0.9, open_=0.7)) and not U.passes(exam(0.9, unseen=0.85)) and not U.passes(exam(0.6))
    assert not U.passes(exam(0.9, later=0.5)) and not U.passes(exam(0.9, looks=0.05))
    poor = brains()
    for i in ("0", "1"):
        poor[i]["many/ahead_scene"] = exam(0.95, open_=0.8)
    assert U.verdict(poor)["needs"].startswith("no answer")
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in brains().items():
            json.dump({"dry": True, "tree": "t", "arms": r, "swapped": {}}, open(os.path.join(tmp, f"s{i}.json"), "w"))
        run = lambda *more: subprocess.run([sys.executable, "tools/devworld/use_memory.py", "score", tmp, "--seeds", "0", "1", "2", *more], capture_output=True).returncode
        assert run() != 0 and run("--dry") == 0
    print("[D] every answer has its case, two brains are not enough, a lost sight of the ball fails an arm, practice is refused: PASS")
    print("[use_memory] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
