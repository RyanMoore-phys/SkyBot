"""RES-019's switches (owner 2026-12-06: "Do all of T-1 to T-6 in order of your recommended"). All default off.

  A  T-3 policy.logit_bound_mode 'tanh': with two valid actions past the cap (raw gap 8) the raw logits get a gradient
     (> 1e-4); the bounded spread stays under the range; the order is kept. Falsifier: 'rescale' (the default) gives 0
     there (RES-019 F-1).
  B  T-6 policy.adv_norm_scope 'valid': on a rollout where half the rows have one valid action, the scale comes from the
     multi-action rows only (adv_norm_rows = their count; 'all' counts every row) and the update differs from 'all'.
     With no masks at all 'valid' falls back and the update is bit-identical to 'all'.
  C  Telemetry (policy.telemetry.ppo_extra, F-4 / F-5) changes nothing: weights and Adam state after an update are
     bit-identical with it on and off (conv encoder, CPU). It reports kl_pre about 0 (float observations, nothing
     rounded), and the encoder's value and policy gradient norms and the clip-binding fraction.
  D  Defaults: a policy built without the new arguments reports 'rescale' / 'all' and no telemetry.

Run:
    PYTHONPATH=. ./venv/bin/python tests/policy/_res019_switches_smoke.py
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
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def pol(seed=0, obs=16, act=6, **kw):
    torch.manual_seed(seed)
    base = dict(obs_dim=obs, action_dim=act, hidden_dim=32, device="cpu", entropy_coef=0.01, learning_rate=3e-3,
                minibatch_size=32)
    base.update(kw)
    return StandaloneActorCritic(**base)


def fill(p, obs=16, act=6, n=256, seed=0, masks=None):
    g = np.random.default_rng(seed)
    for t in range(n):
        o = g.random(obs).astype(np.float32)
        m = None if masks is None else masks[t % len(masks)]
        a, info = p.select_action(o, action_mask=m)
        r = 1.0 if a == int(o[0] * act) % act else -0.2 * float(g.random())
        p.store_transition(o, a, r, (t + 1) % 6 == 0, info["log_prob"], info["value"], action_mask=m)


def params(p):
    return torch.cat([q.detach().reshape(-1) for q in list(p.actor.parameters()) + list(p.critic.parameters())
                      + (list(p.encoder.parameters()) if p.encoder is not None else [])])


def grad_two(mode):
    p = pol(logit_range=5.0, logit_bound_valid_only=True, logit_bound_mode=mode)
    raw = torch.tensor([[0, 0, 0, 0, 4.0, -4.0]], requires_grad=True)
    mask = torch.tensor([[False] * 4 + [True, True]])
    lg = p._bound_logits(raw, mask)
    out = lg.masked_fill(~mask, -1e9)
    dist = torch.distributions.Categorical(logits=out)
    (-dist.log_prob(torch.tensor([4])).sum() - 0.03 * dist.entropy().sum()).backward()
    spread = float(lg[0, 4] - lg[0, 5])
    return raw.grad.abs().max().item(), spread


def main():
    gt, st = grad_two("tanh")
    gr, sr = grad_two("rescale")
    check("A", gt > 1e-4 and 0 < st < 5.0 and gr < 1e-8 and abs(sr - 5.0) < 1e-5,
          f"tanh: gradient {gt:.2e}, spread {st:.3f} (< 5, order kept); rescale: gradient {gr:.1e}, spread {sr:.3f}")

    one = np.array([False, True, False, False, False, False])
    many = np.array([True, True, True, False, False, False])
    out = {}
    for scope in ("all", "valid"):
        p = pol(seed=1, adv_norm_scope=scope)
        fill(p, seed=2, masks=[one, one, many])
        torch.manual_seed(9)
        m = p.train_step(n_epochs=2)
        out[scope] = (m["adv_norm_rows"], params(p))
    nomask = {}
    for scope in ("all", "valid"):
        p = pol(seed=1, adv_norm_scope=scope)
        fill(p, seed=2)
        torch.manual_seed(9)
        p.train_step(n_epochs=2)
        nomask[scope] = params(p)
    check("B", out["all"][0] == 256 and out["valid"][0] == 85 and not torch.equal(out["all"][1], out["valid"][1])
          and torch.equal(nomask["all"], nomask["valid"]),
          f"rows used: all {out['all'][0]}, valid {out['valid'][0]}; updates differ "
          f"{not torch.equal(out['all'][1], out['valid'][1])}; no masks bit-identical {torch.equal(nomask['all'], nomask['valid'])}")

    res = {}
    for tel in (False, True):
        p = pol(seed=3, obs=3 * 16 * 16, act=4, arch="conv", enc_dim=32, ppo_telemetry=tel)
        fill(p, obs=3 * 16 * 16, act=4, n=128, seed=4)
        torch.manual_seed(5)
        m = p.train_step(n_epochs=2)
        adam = torch.cat([v.reshape(-1) for st_ in p.optimizer.state.values() for v in st_.values()
                          if torch.is_tensor(v) and v.dim() > 0])
        res[tel] = (params(p), adam, m)
    m_on = res[True][2]
    check("C", torch.equal(res[False][0], res[True][0]) and torch.equal(res[False][1], res[True][1])
          and m_on["kl_pre"] is not None and abs(m_on["kl_pre"]) < 1e-6
          and m_on["enc_grad_value_mean"] is not None and m_on["enc_grad_policy_mean"] is not None
          and m_on["actor_clip_bound_frac"] is not None and res[False][2]["kl_pre"] is None,
          f"weights and Adam identical {torch.equal(res[False][0], res[True][0]) and torch.equal(res[False][1], res[True][1])}; "
          f"kl_pre {m_on['kl_pre']}; encoder grad value {m_on['enc_grad_value_mean']} policy "
          f"{m_on['enc_grad_policy_mean']}; clip bound {m_on['actor_clip_bound_frac']}")

    d = pol()
    check("D", d.logit_bound_mode == "rescale" and d.adv_norm_scope == "all" and d.ppo_telemetry is False,
          f"defaults {d.logit_bound_mode}, {d.adv_norm_scope}, telemetry {d.ppo_telemetry}")
    print(f"[res019-switches] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
