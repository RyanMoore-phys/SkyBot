"""What GOV-038 3.9.9 teaches its touch readers from is what the brain lived.

  A  the slots replayed from a stored life are the ones WM2 gets living it moment by moment: each picture with the movement that LED to it.
     FALSIFIER: with each picture beside the movement chosen THEN, they are not.
  B  a touch belongs to its own moment; the first moments of a ball are left out; every ball of every stream is there once.
  C  `half`: half of every batch are touches. FALSIFIER: the plain draw gives about their share of the life.
  D  plain teaching is reach_seen_probe's own, weight for weight.
  E  the reading names the first arm that gives at least half of what there is to gain, and refuses to when it may not.
  F  the lesson of a life runs on the replayed clips.
  G  a rest (reach_seen_rest, 3.9.12): the brain's own reader goes on from where it is, WM2 is not there to change, and the shortest rest that is enough
     is named, also when the longest is not the best. Runs side by side are the runs alone (2026-12-25: they shared Adam's memory and wrote over each other).
     FALSIFIERS: a newborn's reader is another one; nothing to gain names none; handed the state itself instead of a copy, the brain's own is changed.
Run: PYTHONPATH=. python tests/devworld/_reach_seen_few_smoke.py
"""
import multiprocessing as mp
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools", "devworld")]
import reach_seen_few as F  # noqa: E402
import reach_seen_probe as P  # noqa: E402
import reach_seen_rest as RR  # noqa: E402


def main() -> int:
    from developmental_ai.policy.body_planner import SlotReader
    from developmental_ai.world_model.wm2 import WM2WorldModel
    torch.manual_seed(0)
    torch.set_num_threads(4)
    wm = WM2WorldModel(obs_dim=3 * 64 * 64, action_dim=2, image_size=64, proprio_dim=4).eval()
    with torch.no_grad():                                         # a newborn's prediction starts at zero: no movement would matter
        [q.add_(0.05 * torch.randn_like(q)) for q in wm.rssm.parameters()]
    rng, balls, T = np.random.default_rng(0), 2, F.MOMENTS
    with tempfile.TemporaryDirectory() as life:
        lived = []
        for s in range(2):
            d = os.path.join(life, "out", "brain", "logs", "checkpoints", "replay_buffer", f"stream_{s}")
            os.makedirs(d)
            n = balls * T
            a = dict(observations=rng.integers(0, 256, (n, 3 * 64 * 64), np.uint8), actions=rng.uniform(-1, 1, (n, 2)).astype(np.float32),
                     dones=(np.arange(n) % T == T - 1).astype(np.float32), proprio=rng.random((n, 9)).astype(np.float32))
            q = rng.uniform(-3, 3, (n, 2))
            a["proprio"][:, :4] = np.concatenate([np.cos(q), np.sin(q)], 1)              # a lesson refuses a body that is no posture
            [np.save(os.path.join(d, k + ".npy"), v) for k, v in a.items()]
            lived.append(a)
        (z, body), (cz, cb) = F.own_life(wm, life, "cpu")
        z, t, feel = z[:, P.WARM:], body[:, P.WARM:, 6] > 0.5, body[:, P.WARM:, :4]

    def step_by_step(a, e, shift):
        st, rows, r = wm.rssm.initial_state(1, "cpu"), [], slice(e * T, (e + 1) * T)
        x, act, body = (torch.as_tensor(a[k][r]).float() for k in ("observations", "actions", "proprio"))
        with torch.no_grad():
            for i in range(T):
                led = act[i - shift][None] if i >= shift else torch.zeros(1, 2)
                st, _ = wm.rssm.observe_step(st, led, wm.embed(x[i][None] / 255.0, body[i][None]))
                rows.append(wm.rssm.slots_of(st)[0])
        return torch.stack(rows)[P.WARM:]
    gap = [max(float((z[2 * s + e] - step_by_step(lived[s], e, k)).abs().max()) for s in range(2) for e in range(balls)) for k in (1, 0)]
    assert gap[0] < 1e-3 and gap[1] > 20 * max(gap[0], 1e-6), gap
    print(f"  A ok: replayed = lived (largest difference {gap[0]:.1e}); with the wrong movement {gap[1]:.1e}")

    assert z.shape[:2] == (4, T - P.WARM) == t.shape
    for s in range(2):
        want = lived[s]["proprio"].reshape(balls, T, 9)[:, P.WARM:]
        assert np.array_equal(t[2 * s:2 * s + 2].numpy(), want[..., 6] > 0.5) and np.array_equal(feel[2 * s:2 * s + 2].numpy(), want[..., :4])
    starts = F.MOMENTS - F.WINDOW + 1
    assert cz.shape[:2] == (4 * starts, F.WINDOW) and starts == 19
    k = 2 * 5 + 1                                                # stream 0, start 5, ball 1
    a = {n: v[T + 5:T + 5 + F.WINDOW] for n, v in lived[0].items()}
    alone = wm.observe_sequence(*(torch.as_tensor(a[n])[None].float() / d for n, d in (("observations", 255.0), ("actions", 1), ("proprio", 1))))[0]["z"]
    assert (cz[k].flatten() - alone.detach().flatten()).abs().max() < 1e-3 and np.array_equal(cb[k].numpy(), a["proprio"][:, :7])
    print("  B ok: touches and feeling sit at their own moments; a lesson's clips are the 19 of each ball, seen from their own first moment")

    Y, g = (torch.arange(2000) % 25 == 0).float(), torch.Generator().manual_seed(0)
    half, plain = (np.mean([float(Y[F.draw(Y, h, g)].mean()) for _ in range(200)]) for h in (True, False))
    assert half == 0.5 and 0.03 < plain < 0.05, (half, plain)
    print(f"  C ok: touches in a batch: half {half}, plain {plain:.3f} (life 0.04)")

    X, Y = torch.randn(6, 40, 5, wm.rssm.D), torch.rand(6, 40) > 0.9
    same = lambda a, b: all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    one, two = F.teach_touch(wm.rssm.D, X, Y, "cpu", steps=20)[0], P.teach(lambda: SlotReader(wm.rssm.D, 1), X, Y, "cpu", touch=True, steps=20)
    assert same(one, two) and not same(one, F.teach_touch(wm.rssm.D, X, Y, "cpu", half=True, steps=20)[0])
    assert not same(one, F.teach_touch(wm.rssm.D, X, Y, "cpu", steps=20, seed=1)[0])
    print("  D ok: plain teaching is the probe's; `half` and another seed are not")

    rng = np.random.default_rng(1)
    base = np.clip(rng.normal(0.14, 0.08, 120), 0, None)

    def arms(**gain):
        r = {n: {"each": base - gain.get(n, 0.0) + rng.normal(0, 0.02, 120)} for n in ("all", *F.ORDER)}
        return {"lived": {"each": base}, **r}
    j = F.judge(arms(all=0.07, helped=0.06, random_4x=0.06), 0.03)
    assert j["counts"] and j["clear"] and j["first"] == "helped", j
    j = F.judge(arms(all=0.07, lesson=0.06, own=0.06, helped=0.06), 0.03)
    assert j["first"] == "lesson", j
    assert F.judge(arms(all=0.07), 0.03)["first"] is None
    assert not F.judge(arms(all=0.01, own=0.01), 0.03)["counts"], "a brain with nothing to gain cannot choose"
    assert not F.judge(arms(all=0.07, own=0.06), 0.3)["counts"], "a life that is not replayed right cannot choose"
    a = arms(all=0.07, helped=0.06)
    a["own_half"]["touch_seen_by_steps"] = [[0.9, 0.85, 0.8]]
    j = F.judge(a, 0.03)
    assert j["overlearned"] == ["own_half"] and not j["clear"] and j["first"] == "helped", j
    print("  E ok: the first arm that gives half of what there is to gain is named; FALSIFIERS: nothing to gain, a bad replay, a no that overlearned")

    sd = F.life_lesson((wm.rssm.D, cz, cb, 6, 40, 0))
    assert set(sd) == set(one.state_dict()) and all(torch.isfinite(v).all() for v in sd.values())
    assert not all(torch.equal(v, w) for v, w in zip(sd.values(), F.life_lesson((wm.rssm.D, cz, cb, 6, 80, 0)).values()))
    print("  F ok: a life's own lesson teaches a reader of the same shape")
    from developmental_ai.policy.body_planner import BodyPlanner
    b = BodyPlanner(2, 1, "cpu", slot_dim=wm.rssm.D, touch=6, seed=9)
    [b.lesson(cz[i:i + 4], cb[i:i + 4]) for i in range(30)]
    mine = RR.on_cpu(b.state_dict())
    start = {k: v.clone() for k, v in b.skin.state_dict().items()}
    one, two = RR.rest((wm.rssm.D, cz, cb, 6, (1, 30), 0, mine)), RR.rest((wm.rssm.D, cz, cb, 6, (30,), 0, None))
    far = lambda p, q: float(sum((p[k] - q[k]).abs().sum() for k in p))
    assert len(one) == 2 and 0 < far(one[0], start) < far(one[1], start) < 0.5 * far(two[0], start), [far(x, start) for x in (*one, *two)]
    assert all(torch.equal(v, start[k]) for k, v in b.skin.state_dict().items()), "the brain itself was taught"
    flat = lambda x: torch.cat([v.flatten().double() for v in (x.values() if isinstance(x, dict) else x) for v in ([v] if torch.is_tensor(v) else [flat(v)] if isinstance(v, (dict, list)) else [])] or [torch.zeros(0)])
    held = flat(mine["skin_opt"]["state"]).clone()
    jobs = [(wm.rssm.D, cz, cb, 6, (60,), k, mine) for k in range(3)]
    alone = [RR.rest(j)[0] for j in jobs]
    with mp.get_context("spawn").Pool(3) as pool:
        beside = pool.map(RR.rest, jobs)
    assert all(far(x, y[0]) == 0 for x, y in zip(alone, beside)) and far(alone[0], alone[1]) > 0, "runs side by side disturb each other"
    assert len(held) and torch.equal(held, flat(mine["skin_opt"]["state"])), "a rest changed the state it was handed"
    keep, RR.copy.deepcopy = RR.copy.deepcopy, lambda x: x
    RR.rest(jobs[0])
    RR.copy.deepcopy = keep
    assert not torch.equal(held, flat(mine["skin_opt"]["state"])), "the falsifier no longer bites"
    give = lambda *g, new=(0.0, 0.0): {"lived": {"each": base}, **{n: {"each": base - x + rng.normal(0, 0.02, 120)} for n, x in
                                       zip([f"rest_{k}" for k in RR.RESTS] + [f"newborn_{k}" for k in RR.NEWBORN], (*g, *new))}}
    pick = lambda *g, **k: RR.judge(give(*g, **k))["shortest"]
    assert pick(0.0, 0.05, 0.05, 0.05) == "rest_1280" and pick(0.0, 0.01, 0.02, 0.05) == "rest_20352"
    assert pick(0.05, 0.05, 0.05, 0.01) == "rest_320" and pick(0.03, 0.06, 0.06, 0.035) == "rest_1280", "the longest is not always the best"
    j = RR.judge(give(0.0, 0.0, 0.0, 0.0, new=(0.0, 0.05)))
    assert j["shortest"] is None and not j["counts"] and j["newborn_has_it"] == ["newborn_20352"], j
    print("  G ok: a rest teaches the brain's own reader on, side by side as alone, the brain itself is untouched, and the shortest rest that is enough is named")
    print("[reach_seen_few] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
