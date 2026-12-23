"""SkyBot acts by imagining, in its own loop (policy/body_planner.py; GOV-038 3.8).

A-D use a stand-in world whose slots carry the posture and whose imagination is right, so only the planner is on trial:
  A  newborn it only moves at random, held; then it plans; one goal in five stays random; the brain's own random numbers are untouched.
  B  it learns to read its posture and gets where it wants, its own goals and told ones. FALSIFIERS: a body sense that belongs to other
     moments, and an imagination that ignores the movement: neither gets there.
  B2 WM2 learns too, so what a posture LOOKS like changes all life long. Learning from clips as they look now, it still reaches;
     FALSIFIER: learning from notes of how they looked then (the first version, 2026-12-23: 0.35 m, GOV-038 3.8.1), it does not.
  C  an episode's end clears the aim; a told goal lasts the episode and is never remembered into the next.
  D  saved and loaded it goes on as the same planner.
  E  from_config: off by default; refuses buttons, options, the RSSM and a missing body sense.
  F  touch (GOV-038 3.9): only told "touch", it finds a ball it sees, somewhere new every episode. FALSIFIERS: a ball it cannot see; a touch
     sense that belongs to other moments. Off, the planner moves and learns exactly as it did (a second reader draws nothing from it).
     Saved and loaded it keeps the sense; a posture told after a touch is a posture again.
Run: PYTHONPATH=. python tests/policy/_body_planner_smoke.py [posture|touch]      (the two halves share nothing: run them side by side)
"""
import sys
import types

import numpy as np
import torch

from developmental_ai.policy.body_planner import BodyPlanner, angle_gap, from_config

K, D = 5, 64


def feel_of(q):
    return np.concatenate([np.cos(q), np.sin(q)], -1).astype(np.float32)


class Core:
    """Slots = a fixed random picture of the posture q; imagining moves q a quarter of the way to the commanded posture (2 rad x a)."""

    def __init__(self, blind=False):
        g = torch.Generator().manual_seed(0)
        self.M, self.blind = torch.randn(4, K * D, generator=g), blind
        self.M0, self.M1 = self.M, torch.randn(4, K * D, generator=g)

    def grow(self, x):
        """WM2 has learned: the same posture now looks different."""
        self.M = np.cos(x) * self.M0 + np.sin(x) * self.M1

    def z(self, q):
        q = torch.as_tensor(q, dtype=torch.float32)
        return torch.cat([torch.cos(q), torch.sin(q)], -1) @ self.M

    def slots_of(self, st):
        return st["z"].view(-1, K, D)

    def imagine_step(self, st, a):
        q = st["q"] if self.blind else st["q"] + 0.25 * (2 * a - st["q"])
        return {"q": q, "z": self.z(q)}


def live(steps=1000, wrong=False, blind=False, told=False, seed=0, p=None, ends=50, grow=0.0, notes=False):
    core, n = Core(blind), 2
    p = p or BodyPlanner(2, n, "cpu", slot_dim=D, seed=seed, birth=600, candidates=64, learn_steps=24)
    past = []
    rng = np.random.default_rng(seed)
    q, ask, acts = np.zeros((n, 2)), None, []
    for t in range(steps):
        st = {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)}
        a = p.act(core, st)
        assert a.shape == (n, 2) and np.abs(a).max() <= 1
        acts.append(a)
        q = q + 0.25 * (2 * a - q)
        end = t % ends == ends - 1
        if t % ends == 0:
            ask = feel_of(rng.uniform(-1.5, 1.5, (n, 2))) if told and t > steps // 2 else None
        f = feel_of(rng.uniform(-1.8, 1.8, q.shape)) if wrong else feel_of(q)
        f = np.concatenate([f, np.zeros((n, 9), np.float32)], 1)   # the whole body vector: posture first, nothing touched
        p.observe(core, {"q": torch.as_tensor(q, dtype=torch.float32), "z": core.z(q)}, torch.as_tensor(f), [end] * n,
                  None if ask is None or end else list(ask))
        past.append((q.copy(), core.z(q), f))
        if t % 8 == 7 and t > 40:                                 # WM2 replays clips of 16 moments out of everything lived
            core.grow(grow * t / steps)
            w = rng.integers(0, t - 16, 8)
            ix = w[:, None] + np.arange(16)
            Q, S, Fl = (np.stack([np.asarray(x[k]) for x in past]) for k in range(3))
            z = torch.as_tensor(S[ix, 0]) if notes else core.z(Q[ix, 0].reshape(-1, 2))
            p.lesson(z.reshape(8, 16, K, D), torch.as_tensor(Fl[ix, 0]))
        if end:
            q = np.zeros((n, 2))
    return p, np.stack(acts)


class Room(Core):
    """The stand-in world with a ball at a posture `b`: the slots show the arm in some places and the ball in others."""

    def __init__(self, glass=False):
        super().__init__()
        self.N, self.glass = torch.randn(4, K * D, generator=torch.Generator().manual_seed(5)), glass

    def see(self, q, b):
        q, b = torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)
        ball = torch.cat([torch.cos(b), torch.sin(b)], -1) @ self.N
        return self.z(q) + (0 if self.glass else 1) * ball

    def imagine_step(self, st, a):
        q = st["q"] + 0.25 * (2 * a - st["q"])
        return {"q": q, "b": st["b"], "z": self.see(q, st["b"])}


def touch_life(glass=False, wrong=False, steps=1500, seed=0):
    """Final gap between hand and ball (rad, worst joint) in the episodes it was told "touch", and the planner."""
    core, n, rng = Room(glass), 2, np.random.default_rng(seed)
    p = BodyPlanner(2, n, "cpu", slot_dim=D, seed=seed, birth=600, candidates=64, learn_steps=12, touch=6)
    q, past, ends, near = np.zeros((n, 2)), [], [], 0.35
    for t in range(steps):
        if t % 30 == 0:
            b, ask = rng.uniform(-1.4, 1.4, (n, 2)), t >= steps * 2 // 3
        st = {"q": torch.as_tensor(q, dtype=torch.float32), "b": torch.as_tensor(b, dtype=torch.float32), "z": core.see(q, b)}
        q = q + 0.25 * (2 * p.act(core, st) - q)
        end, hit = t % 30 == 29, np.abs(q - b).max(1) < near
        f = np.zeros((n, 13), np.float32)
        f[:, :4], f[:, 6] = feel_of(q), (rng.random(n) < 0.06) if wrong else hit
        s1 = {"q": torch.as_tensor(q, dtype=torch.float32), "b": torch.as_tensor(b, dtype=torch.float32), "z": core.see(q, b)}
        p.observe(core, s1, torch.as_tensor(f), [end] * n, ["touch"] * n if ask and not end else None)
        past.append((s1["z"].numpy(), f))
        if t % 4 == 3 and t > 40:
            ix = rng.integers(0, t - 16, 8)[:, None] + np.arange(16)
            Z, Fl = (np.stack([x[k] for x in past[:t]]) for k in range(2)) if t % 40 == 3 or t < 44 else (Z, Fl)
            ix = np.minimum(ix, len(Z) - 1)
            p.lesson(torch.as_tensor(Z[ix, 0]).reshape(8, 16, K, D), torch.as_tensor(Fl[ix, 0]))
        if end:
            if ask:
                ends += np.abs(q - b).max(1).tolist()
            q = np.zeros((n, 2))
    return float(np.mean(ends)), p


def touch() -> int:
    ok, ask = dict(wm=types.SimpleNamespace(proprio_dim=13, rssm=types.SimpleNamespace(D=64)), wm_kind="wm2", discrete=False, options=False,
                   action_dim=2, n=2, device="cpu"), feel_of(np.array([1.0, -1.0]))
    (good, p), (glass, g), (wrong, _) = touch_life(), touch_life(glass=True), touch_life(wrong=True)
    s = p.stats()
    assert good < 0.5 and glass > 2 * good and wrong > 2 * good and s["told"] > 900 and s["touched"] > 50, (good, glass, wrong, s)
    assert s["touch_seen"] > 0.75 and s["touch_seen"] > g.stats()["touch_seen"] + 0.05, (s, g.stats())
    n = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, touch=6)
    n.load_state_dict(p.state_dict())
    x = torch.randn(4, K, D)
    assert torch.equal(p.skin(x), n.skin(x)) and n.touched == p.touched
    off = BodyPlanner(2, 2, "cpu", slot_dim=D)                    # lived with the sense switched off for a while: nothing learned is lost
    off.load_state_dict(p.state_dict())
    n = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, touch=6)
    n.load_state_dict(off.state_dict())
    assert off.skin is None and torch.equal(p.skin(x), n.skin(x)) and n.touched == p.touched
    n.load_state_dict(BodyPlanner(2, 2, "cpu", slot_dim=D).state_dict())      # a brain from before it had touch
    core, st, f = Room(), {"q": torch.zeros(2, 2), "b": torch.ones(2, 2), "z": Room().see(np.zeros((2, 2)), np.ones((2, 2)))}, torch.zeros(2, 13)
    f[:, :2] = 1.0
    p.observe(core, st, f, [False, False], ["touch", None])
    was = p.want[0]
    p.act(core, st)
    p.observe(core, st, f, [False, False], [ask, None])
    assert was == "touch" and p.want[0] == "posture" and p.kind[0] == "told"
    p.observe(core, st, f, [True, False], ["touch", None])
    assert p.kind[0] == "random" and p.want[0] == "posture"
    for bad in (lambda: BodyPlanner(2, 2, "cpu").observe(core, st, f, [False] * 2, ["touch", None]), lambda: BodyPlanner(2, 2, "cpu", touch=2),
                lambda: from_config({"body_planner": {"enabled": True, "touch": 13}}, **ok)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("not refused")
    same = [live(700, told=True, p=BodyPlanner(2, 2, "cpu", slot_dim=D, seed=3, birth=300, candidates=64, touch=k)) for k in (-1, 6)]
    assert np.array_equal(same[0][1], same[1][1]) and same[0][0].skin is None and "touched" not in same[0][0].stats()
    assert all(torch.equal(a, b) for a, b in zip(same[0][0].reader.state_dict().values(), same[1][0].reader.state_dict().values()))
    print(f"[F] told only \"touch\", it ends {good:.2f} rad from a ball it sees; falsifiers: a glass ball {glass:.2f}, another moment's touch {wrong:.2f}; "
          f"a touch looks like one {s['touch_seen']:.2f} (glass {g.stats()['touch_seen']:.2f}); the posture side is unchanged to the last bit: PASS")
    return 0


def main() -> int:
    torch.manual_seed(1)
    want = torch.rand(3)
    torch.manual_seed(1)
    p, a = live(told=True)
    assert torch.equal(torch.rand(3), want), "the planner moved the brain's random numbers"
    s = p.stats()
    first = a[:300]
    held = np.mean([(np.diff(first[:, i], axis=0) == 0).all(-1).mean() for i in range(2)])
    old, drawn = p.kind[0], []
    for _ in range(1000):
        p._choose(0)
        drawn.append(p.kind[0] == "own")
    share, p.kind[0] = float(np.mean(drawn)), old
    assert held > 0.6 and 0.75 < share < 0.85 and s["random"] >= p.birth and s["planned"] > 1000, (held, share, s)
    print(f"[A] newborn: random movements held ({held:.2f} of moments), then {share:.2f} of its own aims are postures it has felt, the rest random; other random numbers untouched: PASS")
    w, _ = live(told=True, wrong=True)
    b, _ = live(told=True, blind=True)
    sw, sb = w.stats(), b.stats()
    assert s["told_end_rad"] < 0.12 and s["own_end_rad"] < 0.12 and s["told_start_rad"] > 0.4, s
    assert sw["told_end_rad"] > 3 * s["told_end_rad"] and sb["told_end_rad"] > 3 * s["told_end_rad"], (sw, sb)
    print(f"[B] told goals {s['told_start_rad']:.2f} -> {s['told_end_rad']:.3f} rad, own {s['own_start_rad']:.2f} -> {s['own_end_rad']:.3f}; "
          f"falsifiers: another moment's feeling {sw['told_end_rad']:.2f}, an imagination blind to the movement {sb['told_end_rad']:.2f}: PASS")
    g, h = live(told=True, grow=2.0)[0].stats(), live(told=True, grow=2.0, notes=True)[0].stats()
    assert g["told_end_rad"] < 0.15 and h["told_end_rad"] > 3 * g["told_end_rad"], (g, h)
    print(f"[B2] while its eyes change: clips seen as they look now {g['told_end_rad']:.3f} rad; falsifier, old notes {h['told_end_rad']:.2f}: PASS")
    core, st, f = Core(), {"q": torch.zeros(2, 2), "z": Core().z(np.zeros((2, 2)))}, torch.as_tensor(feel_of(np.zeros((2, 2))))
    ask = feel_of(np.array([1.0, -1.0]))
    n0 = len(p.gaps["told"])
    p.observe(core, st, f, [False, False], [ask, None])
    for _ in range(60):
        p.act(core, st)
        p.observe(core, st, f, [False, False], [ask, None])
    assert p.kind[0] == "told" and p.kind[1] != "told" and len(p.gaps["told"]) == n0
    p.observe(core, st, f, [True, False], [None, None])
    assert p.kind[0] != "told" and len(p.gaps["told"]) == n0 + 1 and p.age[0] == 0 and not p.mu[0].any()
    p.age[:], p.kind = 10, ["told", "own"]
    m = p.at
    p.observe(core, st, f, [False, False], [ask, None])           # told: where it is sent is no aim of its own
    assert p.at == m + 1
    p.observe(core, st, f * 0, [False, False], [None, None])      # a crashed step: no body reading, no posture
    assert p.at == m + 1
    print("[C] a told goal lasts its episode, is read once at its end, does not outlive it and never becomes its own aim; a crashed step is no posture: PASS")
    q = BodyPlanner(2, 2, "cpu", slot_dim=D, seed=9, birth=600, candidates=64, learn_steps=24)
    q.load_state_dict(p.state_dict())
    x = torch.randn(4, K, D)
    assert torch.equal(p.reader(x), q.reader(x)) and q.lived == p.lived and q._pairs() == p._pairs()
    small, tiny = BodyPlanner(2, 2, "cpu", slot_dim=D, memory=10), BodyPlanner(2, 2, "cpu", slot_dim=D, memory=6)
    for k in range(13):                                           # a wrapped memory comes back with its NEWEST postures
        small.Y[small.at], small.at = k, (small.at + 1) % 10
    small.full = True
    tiny.load_state_dict(small.state_dict())
    assert sorted(tiny.Y[:, 0]) == [7, 8, 9, 10, 11, 12], tiny.Y[:, 0]
    q, _ = live(300, told=True, p=q, seed=4)
    assert q.stats()["told_end_rad"] < 0.15, q.stats()
    print(f"[D] loaded into a new planner it still reaches ({q.stats()['told_end_rad']:.3f} rad), with no second birth: PASS")
    wm = types.SimpleNamespace(proprio_dim=13, rssm=types.SimpleNamespace(D=64))
    on = {"body_planner": {"enabled": True}}
    ok = dict(wm=wm, wm_kind="wm2", discrete=False, options=False, action_dim=2, n=2, device="cpu")
    assert from_config({}, **ok) is None and from_config(on, **ok) is not None
    for bad in (dict(wm_kind="rssm_v1"), dict(discrete=True), dict(options=True), dict(wm=types.SimpleNamespace(proprio_dim=0, rssm=wm.rssm)),
                dict(background=True)):
        try:
            from_config(on, **dict(ok, **bad))
        except ValueError:
            continue
        raise AssertionError(f"not refused: {bad}")
    assert abs(float(angle_gap(feel_of(np.array([3.1, 0.0])), feel_of(np.array([-3.1, 0.0])))) - (2 * np.pi - 6.2) / 2) < 1e-4
    print("[E] off by default; what it cannot do is refused: PASS")
    return 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    torch.set_num_threads(2)
    rc = (main() if what in ("all", "posture") else 0) or (touch() if what in ("all", "touch") else 0)
    print(f"[body_planner] {what.upper()} PASS")
    sys.exit(rc)
