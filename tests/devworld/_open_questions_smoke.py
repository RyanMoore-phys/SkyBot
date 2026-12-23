"""Contracts of LB-2's three ways of asking (GOV-039 section 5; tools/devworld/open_questions.py), on lives whose truth is known.

  A  looking back finds a cause 100 and 600 moments away among random things and a decoy, names the right suspect, and leaves the random lamp.
     FALSIFIER: the same life with the lawful lamp's times drawn afresh is not asked about.
  B  chance: in lives where nothing causes anything, hardly anything is asked about.
  C  a cause nearer than one lesson is left to ordinary lessons.
  D  happenings are peaks, one each, none lost beside a bigger one, and ripples are none; surprises that look alike are one kind, others are not.
  E  what is usually surprising is learned: a constant flicker stops standing out. FALSIFIER: by size alone it does.
  F  the walk over a life gives the surprises of the life lived moment by moment; no truth enters the asking.
"""
import inspect
import sys

import numpy as np
import torch

sys.path[:0] = [".", "tools/devworld"]
import lamp_room as L  # noqa: E402
import open_questions as Q  # noqa: E402


def life(seed, delay, n):
    room, on = L.LampRoom(seed, delay, render=False), {k: [] for k in Q.KINDS}
    real, room._mj = room._mj, type("still", (), {"mj_step": staticmethod(lambda *a: None)})     # only the clocks are needed here
    for _ in range(n):
        t = room.t
        for k, name in (("button", "button"), ("decoy", "decoy")):
            room.data.qpos[room.adr[name]] = -0.02 if any(s + 3 <= t + 1 < s + 6 for s in room.plan[name]) else 0.0
        info = room.step(L.REST)[-1]["truth"]
        for b in info["begins"]:
            on[b].append(info["t"])
    room._mj = real
    return {k: np.array(v, int) for k, v in on.items()}


def asked(on, n):
    at = np.concatenate([on[k] for k in Q.KINDS])
    kind = np.concatenate([np.full(len(on[k]), i) for i, k in enumerate(Q.KINDS)])
    o = np.argsort(at, kind="stable")
    keep = at[o] < n
    return {Q.KINDS[f["kind"]]: (Q.KINDS[f["suspect"]], f["ago"], f["gain_later"]) for f in Q.look_back(at[o][keep], kind[o][keep], n) if f["asked"]}


def main() -> int:
    said, miss = {}, []
    for d, n in ((100, 20000), (600, 60000)):
        lives = [life(s, d, n) for s in range(4)]
        got = [asked(on, n) for on in lives]
        assert all("lawful" in g and g["lawful"][0] == "button" and g["lawful"][1][0] <= d < g["lawful"][1][1] for g in got), (d, got)
        said[d] = [sorted(g) for g in got]
        miss += ["random" in g for g in got]
        for s, on in enumerate(lives):
            other = dict(on, lawful=life(s + 50, d, n)["lawful"])
            assert "lawful" not in asked(other, n), (d, s, asked(other, n))
    assert sum(miss) <= 1 and sum(len(g) - 1 for k in said for g in said[k]) <= 3, said
    print(f"[A] the lawful lamp is asked about, with the button that long ago as suspect, in 8 of 8 lives (delays 100 and 600), the random one in {sum(miss)}; "
          f"falsifier: a lamp with new times is not: PASS   all asked: {said}")

    rng, n, false, tried = np.random.default_rng(0), 20000, 0, 0
    for _ in range(12):
        on = {k: np.sort(rng.choice(n, 80, replace=False)) for k in Q.KINDS}
        false, tried = false + len(asked(on, n)), tried + 4
    assert false <= 4, (false, tried)
    print(f"[B] {false} of {tried} kinds asked about where nothing causes anything: PASS")

    # 8, not 16: the decoy goes up to 19 before the press, so at 16 it is itself up to 35 moments before the lamp, truly further than a lesson
    near = [asked(life(s, 8, 20000), 20000).get("lawful") for s in range(3)]
    assert all(g is None for g in near), near
    print(f"[C] a cause 8 moments away is not what looking back is for ({near}): PASS")

    s = np.full(400, 1e-4)
    s[[100, 103, 200, 300]] = [1e-2, 5e-3, 2e-2, 3e-2]
    assert Q.happenings(s)[:3] == [300, 200, 100] and 103 not in Q.happenings(s)[:20]
    s[350] = 2e-3                                                 # smaller than 103: the search once stopped there and lost all that followed
    assert Q.happenings(s)[:4] == [300, 200, 100, 350]
    calm = np.full(400, 1e-4)                                     # nothing moves: its spread is nil, and ripples of 1 % are not happenings
    calm[[60, 160, 260]] *= 1.01
    calm[[100, 300]] *= 10
    least, Q.LEAST = Q.LEAST, 1.0
    assert Q.notable(calm) == [60, 100, 160, 260, 300], "the falsifier: without LEAST the ripples stand out"
    Q.LEAST = least
    assert Q.notable(calm) == [100, 300], Q.notable(calm)
    fade = np.full(400, 1e-4)                                     # one surprise that fades for 40 moments is one happening
    fade[100:140] = 1e-2 * 0.93 ** np.arange(40)
    assert Q.notable(fade) == [100], Q.notable(fade)
    pic = rng.normal(0, 0.02, (6, 3, 8, 8))
    pic[[0, 2, 4], 0, 1, 1] += 1.0
    pic[[1, 3, 5], 0, 1, 6] += 1.0
    assert Q.alike(pic, np.arange(6)).tolist() == [0, 1, 0, 1, 0, 1]
    print("[D] one happening a peak; alike is one kind, elsewhere another: PASS")

    n = 6000
    was, s = rng.normal(0, 1, (n, 12)).astype(np.float32), np.exp(rng.normal(-9, 0.2, n))
    noisy = rng.random(n) < 0.1                                   # a state in which it always flickers
    was[:, 0] = np.where(noisy, 4.0, 0.0) + rng.normal(0, 0.1, n)
    s[noisy] *= np.exp(4.0)
    odd = rng.choice(np.nonzero(~noisy)[0], 15, replace=False)
    s[odd] *= np.exp(3.0)                                         # smaller than the flicker, but out of place
    b = Q.usual(was, s.astype(np.float32))
    top, big = np.argsort(-b)[:15], np.argsort(-s)[:15]
    assert np.isin(top, odd).mean() > 0.8 and np.isin(big, odd).mean() < 0.1, (np.isin(top, odd).mean(), np.isin(big, odd).mean())
    print(f"[E] {np.isin(top, odd).sum()} of the 15 most unusual moments are the odd ones; by size alone {np.isin(big, odd).sum()}: PASS")

    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(0)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=6).eval()
    n = 40
    c = {"observations": rng.integers(0, 255, (n, 3, 64, 64), np.uint8).reshape(n, -1), "actions": rng.uniform(-1, 1, (n, 2)).astype(np.float32),
         "feel": rng.uniform(-1, 1, (n, 6)).astype(np.float32)}
    one, _, w1 = Q.walk(wm, c, "cpu", rows=1, warm=3)
    many, _, w2 = Q.walk(wm, c, "cpu", rows=4, warm=40)
    st, plain = wm.rssm.initial_state(1, "cpu"), []
    with torch.no_grad():
        for t in range(n):
            e = wm.embed(torch.as_tensor(c["observations"][t:t + 1]).float() / 255, torch.as_tensor(c["feel"][t:t + 1]))
            st, info = wm.rssm.observe_step(st, torch.as_tensor(c["actions"][t - 1:t]) if t else torch.zeros(1, 2), e)
            plain.append(float(info["surprise"]))
    assert np.allclose(one, plain, rtol=1e-3) and np.allclose(many, plain, rtol=1e-3) and np.allclose(w1, w2, atol=1e-3)
    for f in (Q.happenings, Q.usual, Q.notable, Q.alike, Q.rhythm, Q.ago, Q.gains, Q.look_back, Q.walk, Q.study):
        assert "truth" not in inspect.signature(f).parameters
    print("[F] walked side by side = lived moment by moment; the asking never gets the truth: PASS")
    print("[open_questions] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
