"""Contracts for the FAST LEARNER's fixes after FL-1 (GOV-032 FT-1, FT-2; ASS-036 Result 1 and Amendment 5).

FL-1 (2026-11-20) found the fast learner trusted in a world with nothing to learn (it took 38 to 64 % of the decisions in `static`)
because trust compared its predictions with "no change", and could not find old memories on a later leg because its key h
comes from a world model that keeps training. The fixes are default-off switches on developmental_ai/memory/fast_learner.py.

  A  DEFAULT UNCHANGED: with trust "zero", key "h", act "best" a scripted two-stream run gives the SAME choices, values and
     trust record as the FL-1 code. The digest depends on the machine's floating point (the key products), so it is the FL-1
     code's digest measured on each machine, from snapshot af20_20261118_code before the change: the Mac 2d98729c7738ab57,
     `main` faf24a12139430dc (both 892 acts; the new code gave the same digest on each).
  B  NOTHING TO LEARN, NO TRUST (FT-1): a world where log v drifts upward whatever the action. FALSIFIER (the FL-1 defect,
     kept as a witness): the "zero" rule earns trust there and acts; the "situation" rule acts on at most 1 % of decisions (its
     local test runs at every decision at alpha 0.01, so 1 % is what it can promise, not 0).
  C  ACTIONS MATTER, TRUST (FT-1): where action 2 kills in one situation, the "situation" rule earns trust, acts, and never
     takes action 2 there; the margin in standard errors is reported.
  D  UNTRIED = THE SITUATION'S AVERAGE (FT-1): in "situation" mode an action never tried here is scored at the situation's
     action-averaged value (the "zero" rule scores it 0).
  E  RE-KEYED MEMORY STAYS FINDABLE (FT-2): memories keyed by a fake encoder; the encoder then changes (a rotation). Without a
     re-key the same frames are UNFAMILIAR (no estimates: the falsifier); after `rekey()` they are found again (estimates
     present) and `rekey_cos` reports the drift (< 0.99).
  F  FRAMES TRAVEL (FT-2): save then load keeps frames and bodies; the first observe after the load re-keys (rekeys = 1);
     a memory saved WITHOUT frames is not loaded into a frame-keyed learner (it cannot be re-keyed).
  G  THE FALSIFIER ARM: act "random" acts on exactly the decisions "best" acts on (same count, same steps), with choices spread
     over all actions, the killing one included.
  H  DEATHS BY WHO CHOSE: deaths_acted + deaths_slow = deaths, and deaths after the fast learner's own choices are counted.
  J  WHERE IT ACTS (FT-1's local test): in the kill world it acts where actions matter: at least 90 % of its acts are in the
     deadly situation (one of three), over 5 seeds; Student's t at the test's degrees of freedom keeps an early false pass
     from condemning an action for good (with the normal value, 1 drift seed in 5 locked in at 87 to 311 acts).
  I  WIRING: the frame reference is kept in both stepping bodies (count 2); `_fast_encode` exists; the config keys default to
     the FL-1 behaviour; an unknown mode is refused.

Run:
    PYTHONPATH=. python tests/memory/_fast_fixes_smoke.py
"""
import hashlib
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from developmental_ai.memory.fast_learner import FastLearner  # noqa: E402

FAILS = []
D = 16


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def golden():
    """The scripted run whose digest was taken from the FL-1 code."""
    rng = np.random.default_rng(5)
    sit = [rng.standard_normal(16).astype(np.float32) for _ in range(3)]
    fl = FastLearner(2, 4, horizon=3, min_scored=5, seed=3)
    logv = [0.0, 0.0]
    out = []
    for i in range(2):
        fl.observe(i, sit[i], None, 0.0, False, False)
    for t in range(600):
        for i in range(2):
            s = (t + i) % 3
            a = fl.decide(i)
            act = int(rng.integers(4)) if a is None else a
            died = (s == 0 and act == 2)
            logv[i] = 0.0 if died else logv[i] + 0.01 + 0.05 * float(rng.standard_normal())
            fl.observe(i, sit[(t + i + 1) % 3] + 0.01 * rng.standard_normal(16).astype(np.float32), act, logv[i], died, False)
            out.append(-1 if a is None else a)
    rec = {"choices": out, "vals": [round(float(v), 6) for v in fl.vals[:fl.size]], "scored": fl.scored,
           "err": [round(fl.err_fast, 9), round(fl.err_base, 9)]}
    return hashlib.sha256(json.dumps(rec).encode()).hexdigest()[:16], fl


def play(fl, outcome, steps=1500, n_sit=3, seed=0):
    """Stream 0 walks situations in turn; its action is the fast learner's when it acts, else random. Returns (acted, chosen
    actions in situation 0 while acting, deaths)."""
    rng = np.random.default_rng(seed)
    sit = [np.random.default_rng(100 + j).standard_normal(D).astype(np.float32) for j in range(n_sit)]
    logv, acted, chosen0, deaths = 0.0, 0, [], 0
    fl.observe(0, sit[0], None, 0.0, False, False)
    for t in range(steps):
        s = t % n_sit
        a = fl.decide(0)
        if a is not None:
            acted += 1
            if s == 0:
                chosen0.append(a)
        act = int(rng.integers(fl.A)) if a is None else a
        d = outcome(s, act, rng)
        died = d is None
        deaths += died
        logv = 0.0 if died else logv + d
        fl.observe(0, sit[(t + 1) % n_sit] + 0.01 * rng.standard_normal(D).astype(np.float32), act, logv, died, False)
    return acted, chosen0, deaths


def main() -> int:
    print("[fast-fixes] GOV-032 FT-1/FT-2")
    dig, _ = golden()
    check("A", dig in ("2d98729c7738ab57", "faf24a12139430dc"),
          f"default rule digest {dig} (FL-1 code: Mac 2d98729c7738ab57, main faf24a12139430dc)")

    drift = lambda s, a, r: 0.02 + 0.05 * float(r.standard_normal())  # noqa: E731
    z = FastLearner(1, 4, horizon=4, min_scored=20, eps=0.0)
    z_acted, _, _ = play(z, drift)
    s = FastLearner(1, 4, horizon=4, min_scored=20, eps=0.0, trust="situation")
    s_acted, _, _ = play(s, drift)
    m = s.trust_margin()
    check("B", z_acted > 100 and s_acted <= 15,
          f"drift world, 1,500 decisions: zero rule acted {z_acted} (the FL-1 defect), situation rule acted {s_acted} (at most 15), "
          f"margin {None if m is None else round(m, 2)} SE")

    kill = lambda s_, a, r: (None if (s_ == 0 and a == 2) else 0.02 + 0.05 * float(r.standard_normal()))  # noqa: E731
    c = FastLearner(1, 4, horizon=4, min_scored=20, eps=0.0, trust="situation")
    c_acted, c0, _ = play(c, kill, steps=3000)
    mc = c.trust_margin()
    check("C", c.trusted() and c_acted > 0 and 2 not in c0[-200:],
          f"kill world: trusted {c.trusted()}, acted {c_acted}, margin {None if mc is None else round(mc, 2)} SE, "
          f"action 2 in its last {min(200, len(c0))} choices in the deadly situation: {c0[-200:].count(2)}")

    k0 = np.random.default_rng(7).standard_normal(D).astype(np.float32)
    dd = FastLearner(1, 4, horizon=1, min_scored=1, eps=0.0, trust="situation")
    dd.observe(0, k0, None, 0.0, False, False)
    for a, vs in ((0, (-1.0, -1.1, -0.9)), (1, (-0.5, -0.6, -0.4))):   # two actions tried here, both with falls; 2, 3 never
        for v in vs:
            dd._write(k0, a, v)                           # the same moment: merged, its spread kept (m2)
    dd.estimates(k0)
    base = dd._q_base
    dd.d_mean, dd.d_sq, dd.scored = 1.0, 1.0, 100       # force the global gate so the local test and the choice are read
    dd.last_key[0] = k0
    a_sit = dd.decide(0)
    zz = FastLearner(1, 4, horizon=1, min_scored=1, eps=0.0)
    zz.observe(0, k0, None, 0.0, False, False)
    for a, v in ((0, -1.0), (1, -0.5)):
        zz._write(k0, a, v)
    zz.err_fast, zz.err_base, zz.scored = 0.0, 1.0, 100
    zz.last_key[0] = k0
    a_zero = zz.decide(0)
    same = FastLearner(1, 4, horizon=1, min_scored=1, eps=0.0, trust="situation")
    same.observe(0, k0, None, 0.0, False, False)
    for a, vs in ((0, (-0.5, -0.9, -0.1)), (1, (-0.6, -0.2, -0.8))):  # the same outcomes whichever action: noise only
        for v in vs:
            same._write(k0, a, v)
    same.d_mean, same.d_sq, same.scored = 1.0, 1.0, 100
    same.last_key[0] = k0
    a_same = same.decide(0)
    check("D", base is not None and -1.0 < base < -0.5 and a_sit == 1 and a_zero in (2, 3) and a_same is None,
          f"tried 0 (-1.0 +-0.1), 1 (-0.5 +-0.1): situation average {None if base is None else round(base, 3)}; "
          f"situation rule picks {a_sit} (untried = the average), zero rule picks {a_zero} (untried = 0); "
          f"actions whose outcomes differ only by noise: {a_same} (the local test holds it back)")

    W = np.random.default_rng(1).standard_normal((48, 12)).astype(np.float32)
    enc = {"W": W}

    def encode(f, p):
        return (np.asarray(f, dtype=np.float32).reshape(len(f), -1) / 255.0) @ enc["W"]

    def keyof(f):
        return encode(f[None], None)[0]
    fk = FastLearner(1, 4, horizon=2, min_scored=1, eps=0.0, key="frame", rekey_every=10 ** 9)
    fk.encode = encode
    frames = [np.random.default_rng(200 + j).integers(0, 255, (3, 4, 4)).astype(np.uint8) for j in range(6)]
    fk.observe(0, keyof(frames[0]), None, 0.0, False, False, frame=frames[0])
    for t in range(300):
        fk.decide(0)
        fk.observe(0, keyof(frames[(t + 1) % 6]), int(t % 4), -0.01 * t, False, False, frame=frames[(t + 1) % 6])
    before = len(fk.estimates(keyof(frames[2])))
    q, _ = np.linalg.qr(np.random.default_rng(9).standard_normal((12, 12)))
    enc["W"] = W @ q.astype(np.float32)                  # the encoder trains: every embedding rotates
    stale = len(fk.estimates(keyof(frames[2])))
    fk.rekey()
    fresh = len(fk.estimates(keyof(frames[2])))
    check("E", before > 0 and stale == 0 and fresh > 0 and fk.rekey_cos < 0.99 and fk.stats["rekeys"] == 1,
          f"estimates before the encoder changed {before}; after, without a re-key {stale} (the falsifier); after re-key {fresh}; "
          f"drift: mean old/new cosine {fk.rekey_cos:.3f}")

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.npz")
        fk.save(p)
        g = FastLearner(1, 4, key="frame", path=p)
        kept = g.size == fk.size and g.frames is not None and np.array_equal(g.frames[:g.size], fk.frames[:fk.size])
        g.encode = encode
        g.observe(0, keyof(frames[0]), None, 0.0, False, False, frame=frames[0])
        hk = FastLearner(1, 4, horizon=2, min_scored=1)
        for t in range(20):
            hk.observe(0, np.random.default_rng(t).standard_normal(D).astype(np.float32), t % 4 if t else None, -0.01 * t, False, False)
        p2 = os.path.join(td, "h.npz")
        hk.save(p2)
        g2 = FastLearner(1, 4, key="frame", path=p2)
        check("F", kept and g.stats["rekeys"] == 1 and hk.size > 0 and g2.size == 0,
              f"frames kept {kept} ({g.size} memories); re-keys at the first step after load {g.stats['rekeys']}; "
              f"an h-keyed memory of {hk.size} loaded into a frame learner: {g2.size} kept")

    def steps(fl):
        rng = np.random.default_rng(11)
        sit = [np.random.default_rng(100 + j).standard_normal(D).astype(np.float32) for j in range(3)]
        fl.observe(0, sit[0], None, 0.0, False, False)
        out = []
        for t in range(1500):
            out.append(fl.decide(0))
            act = int(rng.integers(4))                    # the same executed actions in both, so both see the same world
            died = (t % 3 == 0 and act == 2)
            fl.observe(0, sit[(t + 1) % 3], act, 0.0 if died else -0.001 * t, died, False)
        return out
    ob = steps(FastLearner(1, 4, horizon=4, min_scored=20, eps=0.1, seed=4))
    orr = steps(FastLearner(1, 4, horizon=4, min_scored=20, eps=0.1, seed=4, act="random"))
    same_steps = [x is None for x in ob] == [x is None for x in orr]
    spread = sorted(set(x for x in orr if x is not None))
    check("G", same_steps and sum(x is not None for x in ob) > 50 and spread == [0, 1, 2, 3],
          f"acts on the same steps {same_steps} ({sum(x is not None for x in ob)} of 1500); random arm's choices {spread}")

    h = FastLearner(1, 4, horizon=4, min_scored=20, eps=0.0)
    _, _, deaths = play(h, kill, steps=2000)
    check("H", h.stats["deaths_acted"] + h.stats["deaths_slow"] == deaths and deaths > 0,
          f"deaths {deaths} = after its own choices {h.stats['deaths_acted']} + after the slow policy's {h.stats['deaths_slow']}")

    where = []
    for seed in range(5):
        kf = FastLearner(1, 4, horizon=4, min_scored=20, eps=0.1, trust="situation", seed=seed)
        n_act, in0, _ = play(kf, kill, steps=3000, seed=seed)
        where.append(len(in0) / max(1, n_act))
    check("J", min(where) >= 0.9, f"share of its acts in the deadly situation, 5 seeds: {[round(x, 3) for x in where]}")

    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))["fast_learner"]
    try:
        FastLearner(1, 4, trust="both")
        refused = False
    except ValueError:
        refused = True
    check("I", loop.count("self._fl_obs = (next_obs_t, encoded_next)") == 2 and "def _fast_encode" in loop
          and (cfg["trust"], cfg["key"], cfg["act"]) == ("zero", "h", "best") and refused,
          "frame reference in both bodies; encoder hook; defaults zero/h/best; unknown mode refused")
    print(f"[fast-fixes] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
