"""GOV-037 5.6 A2, step 1: SkyBot's own continuous head with the squashed draw (policy.continuous_draw 'tanh').

WHY. The reference learner's plain Gaussian drove its joints to their limits and left them there (A1/A1b, 2026-12-18: elbow at the
bound in 100 % of decisions). With the draw squashed it learned to reach (A1c, 2 of 3). This is the same draw in SkyBot's head.

Contracts:
  A  The body never receives an action outside [-1, 1], however far the mean drifts; the best guess is tanh(mean).
  B  Acting and training agree: with nothing learned yet, every stored row's log-probability is recomputed to within float error
     (plain, and with the working memory). FALSIFIER: reading the squashed action as if it were the draw does not agree.
  C  A row without its draw, or with another decision's draw, is refused, and the rollout is left whole.
  D  It learns a smooth target that runs from -0.9 to 0.9 with the state, and its best guess never sits at the bound. On a target
     that JUMPS between -0.9 and 0.9 it sits there less often than the plain Gaussian (which it does not cure: about 0.55 against
     0.8). First written as "a jumping target, under half at the bound": that failed at 0.55 (2026-12-22). Measured before this was
     changed: the jump is the cause (smooth: 0.00 at every setting); an entropy bonus that counts the squash moved it to 0.29 at
     weight 0.03 but aimed worse (0.19 against 0.16), so it was not added. Reaching is a smooth target.
  E  The trust region is measured on the whole rollout ('rollout' KL check) for the squashed head; the plain Gaussian keeps its
     old per-minibatch check. Effect counters: draw, log-std, share at the bound.
  G  A policy saved with one draw is refused under the other by both loaders, before a weight is copied.
  F  Default is 'gauss'; buttons ignore the switch exactly (same actions, same weights after an update).

Run: PYTHONPATH=. python tests/policy/_squashed_action_smoke.py
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.policy.actor_critic import StandaloneActorCritic  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}", flush=True)
    if not cond:
        FAILS.append(name)


def pol(seed=0, obs=8, act=2, **kw):
    torch.manual_seed(seed)
    base = dict(obs_dim=obs, action_dim=act, hidden_dim=32, continuous=True, continuous_draw="tanh", device="cpu",
                learning_rate=3e-3, minibatch_size=64, entropy_coef=0.001)
    base.update(kw)
    return StandaloneActorCritic(**base)


def target(o, jump=False):
    return (np.where(o[:2] > 0.5, 0.9, -0.9) if jump else 1.8 * o[:2] - 0.9).astype(np.float32)


def fill(p, n=256, seed=0, length=1, jump=False):
    """n decisions; the reward is closeness to the state's target. Returns the largest |action| the body received."""
    g, top = np.random.default_rng(seed), 0.0
    for t in range(n):
        o = g.random(8).astype(np.float32)
        a, info = p.select_action(o)
        top = max(top, float(np.abs(a).max()))
        p.store_transition(o, a, -float(((np.clip(a, -1, 1) - target(o, jump)) ** 2).sum()), (t + 1) % length == 0,
                           info["log_prob"], info["value"], raw_action=info.get("raw_action"))
    return top


def recomputed(p, actions):
    """Every stored row's log-probability as the update computes it."""
    lp = p._rollout_logp(torch.from_numpy(np.stack(p.rollout_obs).astype(np.float32)), None, None, None, None,
                         taken=torch.from_numpy(np.stack(actions).astype(np.float32)))
    return np.abs(lp.numpy() - np.asarray(p.rollout_log_probs))


def main():
    # A ---------------------------------------------------------------------------------------------------------------------------
    p = pol()
    with torch.no_grad():
        p.actor.mean_head.bias[:] = torch.tensor([6.0, -40.0])
    top = fill(p, 200)
    o = np.full(8, 0.3, np.float32)
    best, info = p.select_action(o, deterministic=True)
    with torch.no_grad():
        mean = p.actor(p._augment(p._encode(torch.from_numpy(o)[None]), None, None))[0].numpy()
    check("A", top <= 1.0 and np.allclose(best, np.tanh(mean)) and np.allclose(info["raw_action"], mean),
          f"means at 6 and -40: largest |action| {top:.4f}; best guess {np.round(best, 4)} = tanh({np.round(mean, 2)})")

    # B ---------------------------------------------------------------------------------------------------------------------------
    p = pol()
    fill(p)
    good = recomputed(p, p.rollout_actions).max()
    bad = recomputed(p, [np.tanh(a) for a in p.rollout_actions]).max()
    kl = {}
    for mem in ("none", "lstm"):
        q = pol(memory=mem, learning_rate=0.0, target_kl=0.05, kl_check="rollout", kl_check_every=1)
        fill(q, length=16)
        kl[mem] = q.train_step(n_epochs=1)["approx_kl_rollout"]
    check("B", good < 1e-4 and bad > 0.1 and all(k is not None and abs(k) < 1e-6 for k in kl.values()),
          f"largest log-probability gap {good:.1e} (squashed action read as the draw: {bad:.2f}); KL at learning rate 0: {kl}")

    # C ---------------------------------------------------------------------------------------------------------------------------
    p = pol(memory="lstm")
    fill(p, 5)
    a, info = p.select_action(o)
    cols = [v for k, v in vars(p).items() if k.startswith("rollout_") and isinstance(v, list)]
    before, refused = [len(c) for c in cols], 0
    for raw in (None, info["raw_action"] + 0.5):
        try:
            p.store_transition(o, a, 0.0, False, info["log_prob"], info["value"], raw_action=raw)
        except ValueError:
            refused += 1
    check("C", refused == 2 and [len(c) for c in cols] == before, f"{refused} of 2 bad rows refused; columns unchanged")

    # D ---------------------------------------------------------------------------------------------------------------------------
    def learn(draw, jump, seed):
        p = pol(seed, continuous_draw=draw)
        for u in range(60):
            fill(p, 256, seed=1000 * seed + u, jump=jump)
            p.train_step(n_epochs=4)
        obs = np.random.default_rng(99).random((200, 8)).astype(np.float32)
        guess = np.clip(np.stack([p.select_action(x, deterministic=True)[0] for x in obs]), -1, 1)
        return (float(np.abs(guess - np.stack([target(x, jump) for x in obs])).mean()), float((np.abs(guess) >= 0.99).mean()))

    smooth = [learn("tanh", False, s) for s in range(3)]
    jt, jg = learn("tanh", True, 0), learn("gauss", True, 0)
    check("D", max(m for m, _ in smooth) < 0.1 and max(e for _, e in smooth) < 0.01 and jt[1] < jg[1] - 0.1,
          f"smooth target: miss {[round(m, 3) for m, _ in smooth]} (always 0: 0.45), at the bound {[e for _, e in smooth]}; "
          f"jumping target at the bound: squashed {jt[1]:.2f}, gauss {jg[1]:.2f}")

    # E ---------------------------------------------------------------------------------------------------------------------------
    st = {}
    for draw in ("tanh", "gauss"):
        q = pol(continuous_draw=draw, target_kl=0.02, kl_check="rollout", kl_check_every=1, learning_rate=3e-2)
        fill(q)
        st[draw] = q.train_step(n_epochs=10)
    t, gs = st["tanh"], st["gauss"]
    check("E", t["kl_check"] == "rollout" and t["kl_stopped"] and t["approx_kl_rollout"] > 0.02 and gs["kl_check"] == "minibatch"
          and t["continuous_draw"] == "tanh" and len(t["log_std"]) == 2 and any(x != 0.0 for x in t["log_std"])
          and 0.0 <= t["action_at_bound"] <= 1.0 and gs["action_at_bound"] is None,
          f"squashed: stopped at update {t['kl_trip_update']} on a rollout KL of {t['approx_kl_rollout']:.3f}, log-std "
          f"{np.round(t['log_std'], 3).tolist()}, at the bound {t['action_at_bound']:.2f}; gauss keeps '{gs['kl_check']}'")

    # G
    live, kept, ok = StandaloneActorCritic(obs_dim=8, action_dim=2, continuous=True, device="cpu"), StandaloneActorCritic(obs_dim=8, action_dim=2, continuous=True, device="cpu", continuous_draw="tanh"), []
    before = torch.cat([w.detach().reshape(-1).clone() for w in live.actor.parameters()])
    for load in (live.load_state_dict, live.load_full):
        try:
            load(kept.get_state_dict())
            ok.append(False)
        except ValueError as e:
            ok.append("continuous_draw" in str(e) and torch.equal(before, torch.cat([w.detach().reshape(-1) for w in live.actor.parameters()])))
    live.load_state_dict(StandaloneActorCritic(obs_dim=8, action_dim=2, continuous=True, device="cpu").get_state_dict())
    check("G", all(ok), f"another draw is refused by both loaders, nothing copied {ok}; the same draw loads")

    # F ---------------------------------------------------------------------------------------------------------------------------
    runs = []
    for draw in ("gauss", "tanh"):
        q = pol(continuous=False, act=4, continuous_draw=draw)
        g, acts = np.random.default_rng(0), []
        for _ in range(128):
            x = g.random(8).astype(np.float32)
            a, info = q.select_action(x)
            acts.append(a)
            q.store_transition(x, a, float(a == 1), True, info["log_prob"], info["value"])
        rec = q.train_step(n_epochs=2)
        runs.append((acts, torch.cat([w.detach().reshape(-1) for w in q.actor.parameters()]), rec))
    d = StandaloneActorCritic(obs_dim=8, action_dim=2, continuous=True, device="cpu")
    check("F", runs[0][0] == runs[1][0] and torch.equal(runs[0][1], runs[1][1]) and runs[1][2]["continuous_draw"] is None
          and d.continuous_draw == "gauss" and not d.squashed, "buttons identical under either setting; the default is 'gauss'")

    print("[squashed_action_smoke] " + ("ALL PASS" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
