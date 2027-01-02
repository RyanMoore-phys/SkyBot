"""Contracts of "what would let SkyBot use what it remembers?" (GOV-038 3.28; use_memory.py).

  A  every row stands at its own moment: what was imagined u moments on is taught with what the hand felt THEN, through the movements really made. FALSIFIER: labels one moment off.
  B  a touch sense that reads the scene memory learns what only the scene memory holds; one that reads the slots alone stays at chance. FALSIFIER: the same with the memory emptied.
  C  a life's own balls come back whole, each movement beside the moment it led to.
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
        return {"z": z, "h": torch.cat([2 * z[:, :2], torch.zeros(len(z), HH - 2)], 1)}

    def observe_step(self, st, a, e):
        return self.imagine_step(st, a), {}

    def slots_of(self, st):
        return st["z"].view(-1, K, D)


def main() -> int:
    rng, n, T = np.random.default_rng(0), 6, 24
    act, felt = rng.integers(-4, 5, (n, T, 2)) / 4, rng.random((n, T)) < 0.3
    act[:, 0] = 0
    body = np.zeros((n, T, 8), np.float32)
    body[..., 6] = felt
    got = U.rows(types.SimpleNamespace(rssm=Core(), embed=lambda x, b: None), {"x": np.zeros((n, T, 3), np.uint8), "body": body, "act": act}, 6, "cpu", batch=3)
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
    was, O.kept = O.kept, lambda life: [s]
    try:
        o = U.own_life("x")
    finally:
        O.kept = was
    assert o["x"][:, 0, 0].tolist() == [7, 57] and (o["act"][:, 0] == 0).all() and np.array_equal(o["act"][0, 1:], s["actions"][7:56]) and o["body"].shape == (2, 50, 50)
    print("[C] 2 whole balls of a memory with a broken one at each end; a movement stands beside the moment it led to: PASS")

    exam = lambda right, unseen=0.5, open_=0.95: {c: {"cases": 200, "chosen": 0.9, "right": r} for c, r in (("hidden", right), ("unseen", unseen), ("open", open_))}
    brains = lambda n=3, **good: {str(i): {a: exam(0.9 if good.get(a.replace("/", "_")) else 0.5) for a in ("lived", *U.ARMS)} for i in range(n)}
    say = lambda *names, n=3: (lambda v: (v["needs"], v["own_life_is_enough"]))(U.verdict(brains(n, **{x: True for x in names})))
    assert say("many_ahead_scene") == ("both", False) and say("many_ahead_scene", "own_ahead_scene") == ("both", True) and say("many_ahead_scene", "many_ahead_slots") == ("only the look ahead", False)
    assert say("many_seen_scene", "many_ahead_scene") == ("only the memory", False) and say("many_seen_slots", "many_ahead_scene", "own_seen_slots") == ("only more practice", True) and say("lived")[0] == "nothing: it passes already"
    assert say() == say("many_ahead_scene", n=2) == ("not by the touch sense", False)
    assert U.passes(exam(0.9)) and not U.passes(exam(0.9, open_=0.7)) and not U.passes(exam(0.9, unseen=0.85)) and not U.passes(exam(0.6))
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in brains().items():
            json.dump({"dry": True, "tree": "t", "arms": r}, open(os.path.join(tmp, f"s{i}.json"), "w"))
        run = lambda *more: subprocess.run([sys.executable, "tools/devworld/use_memory.py", "score", tmp, "--seeds", "0", "1", "2", *more], capture_output=True).returncode
        assert run() != 0 and run("--dry") == 0
    print("[D] every answer has its case, two brains are not enough, a lost sight of the ball fails an arm, practice is refused: PASS")
    print("[use_memory] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
