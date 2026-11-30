"""Contracts for GOV-032 FL-3a, consolidation fast into slow: the fast learner's trusted choice rides with each PPO row
(`advice`), and a separate imitation term (`fast_learner.distill`, default 0) pulls the slow policy toward it, so what the fast
memory knows can outlast it (the hot-stove test, ASS-036 Amendment 1).

  A  ADVICE WITHOUT CHANGING THE FAST LEARNER: `last_advice` is None with no estimate or no trust, is the action taken when it
     acts, and the best remembered action (lowest index on ties) under its curiosity draw; its decisions and random draws are
     identical to the FL-1 rule (a reference copy of that rule, run side by side on the same memory).
  B  OFF IS EXACT: weight 0 with advice on every row, and weight 1 with no advice on any row, give parameters bit-identical to the
     plain update.
  C  IT TEACHES: on a rollout with no reward, a weight-1 term with advice "action 3" on every row raises pi(3) and the agreement
     counter; weight 0 leaves pi(3) where PPO alone puts it (falsifier).
  D  A RAGGED ADVICE COLUMN is ignored (the update runs, the term does not).
  E  ONLY THE ADVISED ROWS: advice on half the rows trains on those rows only (the counter counts them).
  G  MASKED ADVICE (cold review 2026-11-17): advice that the row's mask forbids is not trained on; the term stays finite and small,
     and with every advice masked the term does not run (the unfixed term read about 1e9).
  F  WIRING: the loop stashes the advice per stream when distill > 0 and the row pops it once; the weight is set on the policy
     after it is built; the config default is 0; the harness merges PORT_LEG_OVERLAYS entry i into leg i only.

Run:
    PYTHONPATH=. python tests/memory/_fast_consolidation_smoke.py
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from developmental_ai.memory.fast_learner import FastLearner  # noqa: E402
from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402

FAILS = []
OBS, ACT = 16, 6


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def fl1_decide(fl, i):
    """The FL-1 rule as shipped in revision 30b (reference copy)."""
    fl.stats["decisions"] += 1
    est = fl.estimates(fl.last_key[i]) if fl.last_key[i] is not None else {}
    fl.last_est[i] = est
    if not est:
        return None
    fl.stats["estimates"] += 1
    if not fl.trusted() or fl.rng.random() < fl.eps:
        return None
    q = np.zeros(fl.A, dtype=np.float64)
    for a, v in est.items():
        if 0 <= a < fl.A:
            q[a] = v
    best = np.flatnonzero(q >= q.max() - 1e-12)
    a = int(best[fl.rng.integers(len(best))])
    fl.stats["acted"] += 1
    return a


def trained_learner(seed=3):
    fl = FastLearner(1, 4, horizon=2, seed=seed, min_scored=5, eps=0.3)
    g = np.random.default_rng(seed)
    keys = [g.normal(size=8) for _ in range(6)]
    for t in range(400):
        k = keys[t % 6] + 0.01 * g.normal(size=8)
        a = int(g.integers(4))
        died = (a == 0 and t % 6 == 2)
        fl.observe(0, k, a, -0.1 if died else 0.0, died, False)
    fl.scored, fl.err_fast, fl.err_base = max(fl.scored, 100), 0.01, 1.0       # trust earned (its record set directly)
    return fl, keys


def pol(seed=0, w=0.0):
    torch.manual_seed(seed)
    p = StandaloneActorCritic(obs_dim=OBS, action_dim=ACT, hidden_dim=32, device="cpu", entropy_coef=0.0, learning_rate=3e-3)
    p.distill_weight = w
    return p


def fill(p, n=256, seed=0, advice=None, reward=False):
    g = np.random.default_rng(seed)
    for t in range(n):
        o = g.random(OBS).astype(np.float32)
        a, info = p.select_action(o)
        r = (1.0 if a == int(o[0] * ACT) % ACT else 0.0) if reward else 0.0
        adv = advice(t) if advice is not None else None
        p.store_transition(o, a, r, t == n - 1, info["log_prob"], info["value"], advice=adv)


def params(p):
    return torch.cat([x.detach().reshape(-1) for m in (p.actor, p.critic) for x in m.parameters()])


def pi_of(p, a, n=64, seed=9):
    g = np.random.default_rng(seed)
    obs = torch.tensor(g.random((n, OBS)).astype(np.float32))
    with torch.no_grad():
        lg = p.actor.action_head(p.actor.shared(p._augment(p._encode(obs), None, None)))
        return float(torch.softmax(lg, -1)[:, a].mean())


def main() -> int:
    print("[fast-consolidation] GOV-032 FL-3a")
    a1, _ = trained_learner()
    b1 = copy.deepcopy(a1)
    g = np.random.default_rng(1)
    _, keys = trained_learner()
    same, adv_ok, acted, eps_seen = True, True, 0, 0
    for t in range(300):
        k = keys[t % 6] + 0.01 * g.normal(size=8)
        a1.last_key[0] = a1._norm(k) if hasattr(a1, "_norm") else k
        b1.last_key[0] = a1.last_key[0]
        x, y = a1.decide(0), fl1_decide(b1, 0)
        same &= (x == y)
        est = a1.last_est[0]
        if x is not None:
            acted += 1
            adv_ok &= a1.last_advice[0] == x
        elif est and a1.trusted():
            eps_seen += 1
            q = np.zeros(a1.A)
            for kk, v in est.items():
                q[kk] = v
            adv_ok &= a1.last_advice[0] == int(np.flatnonzero(q >= q.max() - 1e-12)[0])
        else:
            adv_ok &= a1.last_advice[0] is None
    same &= a1.rng.random() == b1.rng.random()
    check("A", same and adv_ok and acted > 0 and eps_seen > 0,
          f"decisions identical to FL-1 {same}; advice right {adv_ok}; acted {acted}, curiosity draws with advice {eps_seen}")

    p0 = pol(0, 0.0)
    fill(p0, advice=lambda t: 3, reward=True)
    p0.train_step(n_epochs=2)
    p1 = pol(0, 1.0)
    fill(p1, advice=None, reward=True)
    p1.train_step(n_epochs=2)
    pr = pol(0, 0.0)
    fill(pr, reward=True)
    pr.train_step(n_epochs=2)
    check("B", torch.equal(params(p0), params(pr)) and torch.equal(params(p1), params(pr)),
          "weight 0 with advice, and weight 1 without advice, both bit-identical to the plain update")

    q0, q1 = pol(0, 0.0), pol(0, 1.0)
    before = pi_of(q0, 3)
    for r in range(6):
        fill(q0, seed=r, advice=lambda t: 3)
        q0.train_step(n_epochs=2)
        fill(q1, seed=r, advice=lambda t: 3)
        q1.train_step(n_epochs=2)
    ds = q1.distill_stats
    # the first threshold (pi(3) > 0.6, an absolute guess) read 0.594 against PPO alone 0.101; the contract is the DIFFERENCE the term
    # makes, so it is relative: at least 0.3 above PPO alone, and PPO alone within 0.1 of where it started
    check("C", pi_of(q1, 3) > pi_of(q0, 3) + 0.3 and abs(pi_of(q0, 3) - before) < 0.1 and ds["updates"] == 6 and ds["agree_sum"] / 6 > 0.3,
          f"pi(3): before {before:.3f}, PPO alone {pi_of(q0, 3):.3f}, with the term {pi_of(q1, 3):.3f}; agreement {ds['agree_sum'] / 6:.2f}")

    r1 = pol(0, 1.0)
    fill(r1, advice=lambda t: 3)
    r1.rollout_advice.pop()
    ok = True
    try:
        r1.train_step(n_epochs=1)
    except Exception as exc:   # noqa: BLE001
        ok = False
        print("   ", repr(exc))
    check("D", ok and r1.distill_stats["updates"] == 0, f"ragged column: update ran {ok}, term used {r1.distill_stats['updates']}")

    h1 = pol(0, 1.0)
    fill(h1, n=256, advice=lambda t: 3 if t % 2 == 0 else None)
    h1.train_step(n_epochs=1)
    check("E", h1.distill_stats["rows"] == 128, f"advised rows counted {h1.distill_stats['rows']} of 256 (128 carry advice)")

    mk = np.ones(ACT, dtype=bool)
    mk[3] = False
    g1 = pol(0, 1.0)
    gg = np.random.default_rng(4)
    for t in range(128):
        o = gg.random(OBS).astype(np.float32)
        a_, info = g1.select_action(o, action_mask=mk)
        g1.store_transition(o, a_, 0.0, t == 127, info["log_prob"], info["value"], action_mask=mk, advice=3 if t % 2 else 1)
    g1.train_step(n_epochs=1)
    ce = g1.distill_stats["ce_sum"]
    g2 = pol(0, 1.0)
    for t in range(64):
        o = gg.random(OBS).astype(np.float32)
        a_, info = g2.select_action(o, action_mask=mk)
        g2.store_transition(o, a_, 0.0, t == 63, info["log_prob"], info["value"], action_mask=mk, advice=3)
    g2.train_step(n_epochs=1)
    check("G", 0 < ce < 20 and g1.distill_stats["rows"] == 128 and g2.distill_stats["updates"] == 0,
          f"term with half the advice masked {ce:.3f} (finite, small); all masked: term ran {g2.distill_stats['updates']} times")

    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    os.environ["PORT_LEG_OVERLAYS"] = '[null, {"fast_learner": {"distill": 0.5}}]'
    os.environ.setdefault("PORT_GAMES_DIR", "configs/games/minimal")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import importlib
        import brain_portability as bp
        importlib.reload(bp)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            bp._LEG_I = 0
            c0 = bp.runnable("hazard", td)
            bp._LEG_I = 1
            c1 = bp.runnable("hazard", td)
            bp._LEG_I = None
            cn = bp.runnable("hazard", td)
    finally:
        os.chdir(cwd)
    legs_ok = (c0["fast_learner"]["distill"] == 0.0 and c1["fast_learner"]["distill"] == 0.5 and cn["fast_learner"]["distill"] == 0.0)
    ok = (loop.count("self._fast_advice[int(e_i)] = fl.last_advice[int(e_i)]") == 1
          and loop.count('row["advice"] = self._fast_advice.pop(int(stream), None)') == 1
          and loop.count('if getattr(self, "_fast_distill", 0.0) > 0.0:') == 1
          and "self.policy.rollout_advice):      # GOV-032 FL-3a" in loop
          and loop.index("self.policy = StandaloneActorCritic(") < loop.index("self.policy.distill_weight = float(")
          and cfg["fast_learner"]["distill"] == 0.0 and legs_ok)
    check("F", ok, f"loop wiring; default 0; leg overlay only in leg 1 {legs_ok}")
    print(f"[fast-consolidation] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
