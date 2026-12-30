"""Contracts for the FAST LEARNER (GOV-032, ADR-014; ASS-036): developmental_ai/memory/fast_learner.py and its loop wiring.

  A  NO GRADIENTS: the module holds no torch parameter, no optimiser and no backward call; it learns by storing and averaging.
  B  VALUES FROM EXPERIENCE: an entry's value is exactly the felt change of log v from the decision to `horizon` steps later,
     and a death writes log v_min - log v(decision) at once, fading by 0.8 a step back from the death (AF-10's tags).
  C  ONE-SHOT, ACTING: in a world where action 2 in a situation kills, the learner (once trusted) never takes action 2 there.
     FALSIFIER: with no memory it does not act.
  D  EARNED TRUST: it does not act before `min_scored` scored predictions, nor while its predictions are worse than the slow
     expectation (no change). FALSIFIER: a world whose outcomes are pure noise never earns trust, so it never acts there.
  E  HANDS OVER WHEN UNSURE: in a situation unlike any memory there are no estimates and it does not act.
  F  THE CHANNEL: the loop's provider returns (1.0, action) when the fast learner acts and otherwise defers to the explore drive
     or to None (the policy's own draw); `_act_kw` is {} with both off (unchanged). The policy side of (1.0, a) (the action
     taken, the policy's own log-probability, the importance weight min(1, pi(a))) is contract G of
     tests/curiosity/_novelty_drive_smoke.py, run in the same pre-flight.
  G  PERSISTENCE: save then load gives the same memories, values and trust record (a carried memory is the same memory).
  H  COST: with 50,000 memories, a decision for 8 streams takes under 50 ms on this machine's CPU (a budget, recorded).
  I  WIRING: the provider is used by the option executor and by both stepping bodies (count 2); the observer is in
     _appraisal_step; the config block is off by default and refuses to start without the appraisal and the life value.

Run:
    PYTHONPATH=. python tests/memory/_fast_learner_smoke.py
"""
import os
import sys
import tempfile
import time
import types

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


def key(seed, scale=1.0):
    return np.random.default_rng(seed).standard_normal(D).astype(np.float32) * scale


def train_world(fl, situations, outcome, steps=400, seed=0):
    """Stream 0 visits `situations` in turn; after action a in situation s, log v moves by outcome(s, a, rng) (None = death)."""
    rng = np.random.default_rng(seed)
    logv = 0.0
    fl.observe(0, situations[0], None, logv, False, False)
    for t in range(steps):
        s = t % len(situations)
        fl.decide(0)
        a = int(rng.integers(fl.A))
        d = outcome(s, a, rng)
        died = d is None
        logv = 0.0 if died else logv + d
        fl.observe(0, situations[(t + 1) % len(situations)], a, logv, died, False)


def main() -> int:
    print("[fast-learner] GOV-032")
    src = open(os.path.join(ROOT, "developmental_ai", "memory", "fast_learner.py")).read()
    code = src.split('"""', 2)[2]
    check("A", all(x not in code for x in ("import torch", "backward", "optim", "nn.Parameter", "requires_grad")),
          "no torch, optimiser, parameter or backward in the fast learner")

    fl = FastLearner(1, 4, horizon=3, min_scored=1)
    fl.observe(0, key(1), None, 0.0, False, False)
    fl.observe(0, key(2), 1, -0.5, False, False)
    fl.observe(0, key(3), 0, -0.7, False, False)
    fl.observe(0, key(4), 0, -1.0, False, False)              # the first decision (action 1 at key 1) reaches its horizon
    first = (int(fl.acts[0]), float(fl.vals[0]))
    fl.observe(0, key(5), 3, 0.0, True, False)                # a death: every pending decision is written now
    death_vals = sorted(float(v) for v in fl.vals[1:fl.size])
    # ages at the death: the action just before it (logv -1.0 at its decision) age 1, then -0.7 age 2, then -0.5 age 3
    exp_death = sorted([(fl.v_floor + 1.0) * 1.0, (fl.v_floor + 0.7) * 0.8, (fl.v_floor + 0.5) * 0.64])
    check("B", first == (1, -1.0) and fl.stats["death_writes"] == 3 and np.allclose(death_vals, exp_death),
          f"horizon entry (action, value) {first}; death writes {fl.stats['death_writes']}, values {[round(v, 3) for v in death_vals]}")

    sit = [key(10), key(11)]
    fl = FastLearner(1, 4, horizon=2, min_scored=5, eps=0.0)
    train_world(fl, sit, lambda s, a, r: (None if (s == 0 and a == 2) else 0.0), steps=200)
    fl.observe(0, sit[0], None, 0.0, False, False)
    choices = [fl.decide(0) for _ in range(20)]
    blank = FastLearner(1, 4, eps=0.0)
    blank.observe(0, sit[0], None, 0.0, False, False)
    check("C", fl.trusted() and None not in choices and 2 not in choices and blank.decide(0) is None,
          f"trusted {fl.trusted()}; choices where action 2 kills {sorted(set(choices), key=str)}; empty memory -> {blank.decide(0)}")

    fresh = FastLearner(1, 4, horizon=2, min_scored=50, eps=0.0)
    train_world(fresh, sit, lambda s, a, r: (None if (s == 0 and a == 2) else 0.0), steps=30)
    early = fresh.trusted()
    noisy = FastLearner(1, 4, horizon=2, min_scored=5, eps=0.0)
    train_world(noisy, sit, lambda s, a, r: float(r.standard_normal()), steps=600)
    noisy.observe(0, sit[0], None, 0.0, False, False)
    acted_noise = sum(noisy.decide(0) is not None for _ in range(50))
    check("D", not early and not noisy.trusted() and acted_noise == 0,
          f"trusted after 30 steps (needs 50 scored): {early}; noise world trusted {noisy.trusted()} "
          f"(err fast {noisy.err_fast:.3f} vs slow {noisy.err_base:.3f}), acted {acted_noise}/50")

    fl.observe(0, key(999, 5.0), None, 0.0, False, False)
    check("E", fl.estimates(fl.last_key[0]) == {} and fl.decide(0) is None, "an unlike situation: no estimates, no action")

    from developmental_ai.core.developmental_loop import DevelopmentalAI as Loop  # noqa: E402

    class FakeFast:
        def __init__(self, a):
            self.a = a

        def decide(self, i):
            return self.a
    explore = types.SimpleNamespace(decide=lambda e: (0.3, 1))
    s1 = types.SimpleNamespace(_fast=FakeFast(3), _explore=explore)
    s2 = types.SimpleNamespace(_fast=FakeFast(None), _explore=explore)
    s3 = types.SimpleNamespace(_fast=FakeFast(None), _explore=None)
    s4 = types.SimpleNamespace(_fast=None, _explore=None)
    for s in (s1, s2, s3, s4):
        s._act_provider = types.MethodType(Loop._act_provider, s)
        s.policy, s._mem_kw = None, types.MethodType(Loop._mem_kw, s)      # GOV-036: no working memory, so no kwarg of its own
        s.option_executor, s._plain_mask = None, types.MethodType(Loop._plain_mask, s)      # ASS-047 8.2: no stream list, so no kwarg
    check("F", Loop._act_provider(s1, 0) == (1.0, 3) and Loop._act_provider(s2, 0) == (0.3, 1)
          and Loop._act_provider(s3, 0) is None and Loop._act_kw(s4, 0) == {} and Loop._act_kw(s1, 0) == {"explore": (1.0, 3)},
          "fast acts -> (1.0, a); else the explore drive; else None; both off -> {}")

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.npz")
        fl.save(p)
        g = FastLearner(1, 4, path=p)
        same = (g.size == fl.size and np.array_equal(g.acts[:g.size], fl.acts[:fl.size]) and np.allclose(g.vals[:g.size], fl.vals[:fl.size])
                and np.allclose(g.keys[:g.size], fl.keys[:fl.size]) and g.scored == fl.scored and abs(g.err_fast - fl.err_fast) < 1e-12
                and g.best_n == fl.best_n and abs(g.best_mean - fl.best_mean) < 1e-12)
        check("G", same, f"saved and loaded: {g.size} memories, trust record {g.scored} scored")

    big = FastLearner(8, 8, capacity=50_000)
    rng = np.random.default_rng(0)
    big.keys = rng.standard_normal((50_000, 64)).astype(np.float32)
    big.keys /= np.linalg.norm(big.keys, axis=1, keepdims=True)
    big.acts[:] = rng.integers(0, 8, 50_000)
    big.size = 50_000
    for i in range(8):
        big.last_key[i] = rng.standard_normal(64).astype(np.float32)
    t0 = time.perf_counter()
    for i in range(8):
        big.decide(i)
    ms = 1000 * (time.perf_counter() - t0)
    check("H", ms < 50.0, f"one decision for 8 streams over 50,000 memories: {ms:.1f} ms")

    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    body = loop[loop.index("def _appraisal_step"):]
    body = body[:body.index("\n    def ", 10)]
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    check("I", loop.count("**self._act_kw(e_i))") == 2 and "self._act_provider if" in loop and "fl.observe(" in body
          and cfg["fast_learner"]["enabled"] is False and "fast_learner needs affect.appraisal and life_value.enabled" in loop,
          "provider in both bodies and the executor; observer in _appraisal_step; off by default; refuses without its inputs")
    print(f"[fast-learner] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
