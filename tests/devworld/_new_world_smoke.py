"""Contracts of the readers of ASS-047 5.3, GOV-038 3.11 (play_life.py) and 3.12 (new_world.py, rail_world.py).

  A  the unrelated world: same controls and senses as the arm's, lawful (same movements, same pictures), its discs go where they are told and can meet.
  B  new_world: a change counts as helped only when the raised brain beats BOTH others in every seed; "any life helps" and "similar life helps" are told apart;
     a missing seed or exam is never a pass. FALSIFIER: lives drawn from one hat pass almost never.
  C  play_life: aims are read in the right zone (a posture's own hand), only after FROM; `steers` and `pays_off` need every seed over both controls.
     FALSIFIER: the same numbers with one seed turned round, or no aim ever chosen by the pay, do not pass.
"""
import os
import sys

import numpy as np

sys.path[:0] = [".", "tools", "tools/devworld"]
import new_world as N  # noqa: E402
import play_life as L  # noqa: E402
import play_world as W  # noqa: E402
import reach_world as R  # noqa: E402
from tools.devworld.reach_body import ReachBody, world_of  # noqa: E402


def main() -> int:
    def body(**kw):
        return ReachBody(dict(env_name="x", body=True, body_sense=True, touch=True, place="rails", controller=[{}], **kw), seed=3)
    a, b, rng, met = body(), body(), np.random.default_rng(0), 0
    fa, fb = a.reset()[0], b.reset()[0]
    for t in range(120):
        u = np.full(2, 0.4) * np.array([1, 2.0 / 2.4]) if t % 50 > 25 else rng.uniform(-1, 1, 2)
        ra, rb = a.step(u), b.step(u)
        assert np.array_equal(ra[0], rb[0]) and ra[4]["proprio"][6] == float(a.world.touching())
        met += a.world.touching()
        if ra[2] or ra[3]:
            a.reset(), b.reset()
    q = a.world.data.qpos
    assert np.array_equal(fa, fb) and met > 10 and np.asarray(fa).size == 3 * 64 * 64 and np.allclose(ra[4]["proprio"][:4], np.r_[np.cos(q), np.sin(q)], atol=1e-5)
    [x.close() for x in (a, b)]
    try:
        body(world={"forearm": 0.26})
        raise AssertionError("the rails took a longer arm")
    except ValueError:
        pass
    print(f"[A] the unrelated world is lawful, felt and seen; its discs met in {met} of 120 moments: PASS")

    def lives(raised, newborn, elsewhere, seeds="567"):
        return {w: {s: [None if w == "newborn" else m + 0.05, m, m] for s, m in zip(seeds, v)} for w, v in zip(N.WAYS, (raised, newborn, elsewhere))}
    good, any_, bad = lives([.06, .07, .08], [.2, .2, .2], [.15, .2, .1]), lives([.1, .1, .1], [.25, .25, .25], [.09, .2, .2]), lives([.2, .1, .1], [.1, .2, .2], [.2, .2, .2])
    r = N.judge({"ball": good, "table": good, "arm": bad})
    assert r["valid"] and r["passes"] and r["changes"]["ball"]["helped"] and r["changes"]["ball"]["reached_at"]["raised"] == [2560] * 3 and not r["changes"]["arm"]["helped"]
    x = N.judge({"ball": any_, "table": good, "arm": bad})
    assert not x["passes"] and x["changes"]["ball"]["any_life_helps"] and not x["changes"]["ball"]["helped"]
    assert not N.judge({"ball": good, "table": good})["passes"] and not N.judge({"ball": good, "table": good, "arm": lives([.1] * 2, [.2] * 2, [.2] * 2, "56")})["passes"]
    luck = np.mean([N.judge({c: lives(*rng.uniform(.05, .25, (3, 3))) for c in ("ball", "table", "arm")})["passes"] for _ in range(1500)])
    assert luck < 0.02, luck
    print(f"[B] similar experience, any experience and none are told apart; lives out of one hat pass {luck:.4f} of the time: PASS")

    kw = world_of("rich", 11)
    assert kw == world_of("rich", 11) and len({world_of("rich", s)["lawful_sector"] for s in range(30)}) > 4
    w = W.PlayWorld(seed=0, render=False, **kw)
    aims, n = [], {z: 0 for z in W.ZONES}
    for k in range(300):
        w.data.qpos[:2] = rng.uniform([R.J1[0], R.J2[0]], [R.J1[1], R.J2[1]])
        w._mj.mj_forward(w.model, w.data)
        q = w.data.qpos[:2]
        aims.append((L.FROM + k, np.r_[np.cos(q), np.sin(q)].tolist(), True))
        n[w.zone()] += 1
    got = L.aims_of(aims + [(0, aims[0][1], False)] * 50, w.zone)
    assert got["n"] == 300 and got["by_pay"] == 300 and all(abs(got[z] - n[z] / 300) < 0.01 for z in W.ZONES) and 0.03 < got["lawful"] < 0.2, (got, n)

    def life(aim, seen, by=50, dark=0.2):
        return {"decisions": 10240, "aims": {"n": 100, "lawful_count": round(100 * aim), "dark_count": round(100 * dark), "lawful": aim, "noisy": round(1 - aim - dark, 2), "by_pay": by},
                "hand": {"lawful": aim}, "foreseen": {"lawful": seen}}
    def table(p, r, by=50, **k):
        assert L.WAYS == ("progress", "random")
        return {w: {str(i + 11): life(a, b, by if w != "random" else 0, **(k if w != "random" else {})) for i, (a, b) in enumerate(v)} for w, v in zip(L.WAYS, (p, r))}
    p, c = [(.6, .7), (.5, .6), (.4, .7)], [(.3, .5), (.3, .5), (.3, .5)]
    assert (lambda j: j["valid"] and j["steers"] and j["pays_off"])(L.judge(table(p, c)))
    j = L.judge(table(p, [(.3, .5), (.6, .5), (.3, .8)]))         # one seed aims better by chance, one foresees better without the drive
    assert j["valid"] and not j["steers"] and not j["pays_off"]
    assert not L.judge(table(p, c, by=0))["valid"] and not L.judge(table(p[:2], c))["valid"]
    j = L.judge(table(p, [(.55, .5), (.45, .5), (.35, .5)]))
    assert j["valid"] and all(j["wins"]["aims"]) and not j["steers"], "ahead of the control in every seed, but by next to nothing"
    j = L.judge(table([(.45, .7)] * 3, c, dark=0.5))              # it only shuns the flicker: more of its goals at the lawful lamp, but as many more in the dark
    assert j["valid"] and all(j["wins"]["aims"]) and not any(j["wins"]["quiet"]) and not j["steers"]
    print(f"[C] aims are read where the hand would be ({got}); every seed must beat the control, by enough, and not only by shunning the flicker: PASS")

    import json, subprocess, tempfile
    with tempfile.TemporaryDirectory() as td:
        def tree(of):
            for c_ in ("ball", "table", "arm"):
                for w_, m in (("raised", .06), ("newborn", .2), ("elsewhere", .15)):
                    for s in "567":
                        d_ = os.path.join(td, f"{w_}_{c_}_s{s}")
                        os.makedirs(d_, exist_ok=True)
                        for k in range(3):
                            json.dump({"final_m": m, "of": of}, open(os.path.join(d_, f"exam_{k}.json"), "w"))
            return subprocess.run([sys.executable, "tools/devworld/new_world.py", "score", td, "--seeds", "5", "6", "7"], capture_output=True, text=True)
        dry, whole = tree(8), tree(N.BALLS)
        assert dry.returncode != 0 and "not a counted exam" in dry.stderr, dry
        assert "not a counted exam" not in whole.stderr, whole.stderr
    print("[D] a dry exam of 8 balls is refused by the score: PASS")
    print("[new_world] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
