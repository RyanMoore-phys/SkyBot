"""WITNESS of a known defect (RES-019 F-1; owner 2026-12-06: "if there is anything clearly flawed please document and
propose tests"). StandaloneActorCritic._bound_logits caps the logit spread by RESCALING. Past the cap the output does not
depend on the spread, so the gradient through it is zero along that direction; with TWO valid actions that is the only
direction, so a saturated row gives the network NO gradient at all, from the PPO term or the entropy bonus. The raw
logits can then drift with nothing pulling them back, and a sign change flips the choice whole: KL 4.93 at a range of
5.0, the size of every single-step break in M-1, M-1a and M-1d (minibatch KL 4.27-5.45, ASS-043 6.5.1).

This file asserts the defect AS IT IS. A fix that restores the gradient must turn contracts A and C red in the same
edit and replace them (CLAUDE.md section 4: witness tests stay, with their numbers, until the fix updates them).

  A  Two valid actions: gradient on the raw logits is > 1e-3 below the cap (gap 4.9) and 0 above it (gaps 5.1, 8, 40)
     for loss = -log p(best) - 0.03 * entropy. Falsifier: the uncapped policy (range 0) has a gradient at gap 8.
  B  The flip: p(best) at the cap is 0.9933 and KL(p || flipped p) is 4.93 (+- 0.01).
  C  Four valid actions (the Doom maps): past the cap the gradient along the spread direction is 0 (the gap between the
     best and worst action cannot grow or be pushed back by this row), while the middle action keeps a gradient.

Run:
    PYTHONPATH=. ./venv/bin/python tests/policy/_logit_cap_gradient_smoke.py
"""
import math
import sys

import torch

from developmental_ai.policy.actor_critic import StandaloneActorCritic

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


class _Cap:
    def __init__(self, rng):
        self.logit_range = rng
        self.logit_bound_valid_only = True


def grad_at(raw_vals, mask_vals, rng, best):
    raw = torch.tensor([raw_vals], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([mask_vals])
    lg = StandaloneActorCritic._bound_logits(_Cap(rng), raw, mask).masked_fill(~mask, -1e9)
    dist = torch.distributions.Categorical(logits=lg)
    loss = -dist.log_prob(torch.tensor([best])).sum() - 0.03 * dist.entropy().sum()
    loss.backward()
    return raw.grad[0], dist.probs[0]


def two(gap, rng=5.0):
    return grad_at([0, 0, 0, 0, gap / 2, -gap / 2], [False] * 4 + [True, True], rng, 4)


def main():
    below = two(4.9)[0].abs().max().item()
    above = [two(g)[0].abs().max().item() for g in (5.1, 8.0, 40.0)]
    free = two(8.0, rng=0.0)[0].abs().max().item()
    check("A", below > 1e-3 and all(a < 1e-8 for a in above) and free > 1e-6,
          f"gradient below the cap {below:.2e}; above it {['%.1e' % a for a in above]}; uncapped at gap 8 {free:.2e}")

    p = two(8.0)[1][4].item()
    q = 1 - p
    kl = p * math.log(p / q) + q * math.log(q / p)
    check("B", abs(p - 0.9933) < 5e-4 and abs(kl - 4.93) < 0.01, f"p(best) at the cap {p:.4f}; KL of a flip {kl:.3f}")

    g, _ = grad_at([4.0, 1.0, -0.5, -4.0, 0, 0], [True] * 4 + [False, False], 5.0, 0)
    raw = torch.tensor([4.0, 1.0, -0.5, -4.0])
    c = raw - raw.mean()
    radial = float((g[:4] * c).sum() / c.norm())
    check("C", abs(radial) < 1e-6 and g[1].abs().item() > 1e-4,
          f"4 valid actions past the cap: gradient along the spread {radial:.1e}; middle action {g[1].item():.2e}")
    print(f"[logit-cap-gradient] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
