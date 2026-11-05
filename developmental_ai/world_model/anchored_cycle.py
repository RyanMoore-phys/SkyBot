"""WP-29 (GOV-019 section 6, ADR-009, RES-011 4.7): ANCHORED FORWARD-BACKWARD CONSISTENCY. BUILT, UNTESTED. Default OFF:
`world_model.anchored_cycle` absent or `mode: off` builds no module, no keys and no extra computation.

THE IDEA (owner, 2026-10-29). A forward model predicts where an action leads. A BACKWARD model predicts where the agent must have come from, given the
state it is in and the actions it took. Both are only worth trusting if they start from truth. So:

    state vector      y_t  = [ LayerNorm(h_t) , softmax(posterior logits_t) ]            the REAL posterior state at time t (no gradient)
    backward model    B:  (y_j , a_{j-1}) -> y_{j-1}      h part: a regression on LayerNorm(h); z part: 32 categoricals, cross-entropy to the posterior probabilities

    29a  L_back   Start at the REAL end y_{t+k}. Roll B backward k steps with the real actions, each step fed its own previous output. Compare EVERY step with the
                  real y. Gradient reaches B only (all inputs are real and detached). B is thereby a truthful reverse model.
    29b  L_cycle  Start at the REAL y_t (detached). Roll the RSSM PRIOR forward k steps with the real actions to the IMAGINED end y^_{t+k}. Run B backward from
                  y^_{t+k} for k steps and compare EVERY backward step with the REAL y (the loop ends back in truth). B's parameters are FROZEN in this term
                  (functional_call on detached parameters): the gradient flows through B's input into the FORWARD model only (GRU, prior, FiLM).

WHY B IS FROZEN IN THE CYCLE. A cycle can be satisfied by a wrong forward model that merely keeps its input recoverable (the CycleGAN "steganography" failure:
here the hidden state h_{t+1} is BUILT from a_t, so an imagined state can carry the action in plain sight). Truth enters the loop only through its two ends. A
B trained on REAL states only, and not allowed to adapt in the cycle, can decode an imagined end only if that end looks like what a real state looks like.
`freeze_backward: false` is the FALSIFIER arm: expected to lower the cycle loss without making the forward model any more accurate.

WHAT IT DOES NOT TOUCH. The start of the cycle is detached: it trains the TRANSITION, not the encoder (the same choice as the multi-horizon term). The inverse
head (inverse_input: embed) reads encoder embeddings and shapes the ENCODER; this term shapes the dynamics; they act on different parameters.
`cy_ratio` = L_cycle / L_back is logged: how much worse the loop through the forward model's prediction is than the loop from truth = the forward model's
error as seen by a truth-trained reverse model (a drift measurement that needs no decoder).

NOT COMBINED with core: pc. Growth refuses it (B reads the latent width). A stored world model without these keys is a key mismatch at resume.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

MODES = ("off", "back", "cycle")
DEFAULTS = {"mode": "off", "horizons": [4], "back_weight": 1.0, "cycle_weight": 1.0, "hidden": 256, "freeze_backward": True}


def parse(cfg: Optional[dict]) -> Optional[dict]:
    """Validate an `anchored_cycle` block. None for off/absent (no module is built), else the block with defaults filled in."""
    if not cfg:
        return None
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"anchored_cycle: unknown key(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    c = dict(DEFAULTS)
    c.update(cfg)
    if c["mode"] is False or c["mode"] is None:         # YAML 1.1 reads an unquoted `off` as the boolean False: that IS off
        c["mode"] = "off"
    if c["mode"] not in MODES:
        raise ValueError(f"anchored_cycle.mode must be one of {MODES}, got {c['mode']!r}")
    if c["mode"] == "off":
        return None
    hz = [int(k) for k in c["horizons"]]
    if not hz or min(hz) < 1:
        raise ValueError("anchored_cycle.horizons must be a non-empty list of integers >= 1")
    c["horizons"] = sorted(set(hz))
    for k in ("back_weight", "cycle_weight"):
        if float(c[k]) < 0.0:
            raise ValueError(f"anchored_cycle.{k} must be >= 0")
    if int(c["hidden"]) < 1:
        raise ValueError("anchored_cycle.hidden must be >= 1")
    if not isinstance(c["freeze_backward"], bool):
        raise ValueError("anchored_cycle.freeze_backward must be a boolean")
    return c


class AnchoredCycle(nn.Module):
    def __init__(self, deter: int, stoch: int, classes: int, action_dim: int, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.horizons = list(cfg["horizons"])
        self.back_weight = float(cfg["back_weight"])
        self.cycle_weight = float(cfg["cycle_weight"])
        self.freeze = bool(cfg["freeze_backward"])
        self.H, self.S, self.C, self.A = int(deter), int(stoch), int(classes), int(action_dim)
        self.Dy = self.H + self.S * self.C
        hid = int(cfg["hidden"])
        self.net = nn.Sequential(nn.Linear(self.Dy + self.A, hid), nn.LayerNorm(hid), nn.ELU(), nn.Linear(hid, self.Dy))
        self.last: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------ the state vector y
    def y_of(self, h: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """[LayerNorm(h), probs] for h [..., H] and probs [..., S*C]."""
        return torch.cat([F.layer_norm(h.float(), (self.H,)), probs.float()], dim=-1)

    def real_states(self, states: Dict[str, torch.Tensor], infos: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The REAL posterior state vectors y_t [B, T, Dy], detached."""
        B, T, _ = states["h"].shape
        p = F.softmax(infos["posterior_logits"].float().view(B, T, self.S, self.C), dim=-1).view(B, T, -1)
        return self.y_of(states["h"], p).detach()

    # ------------------------------------------------------------ one backward step
    def step(self, y: torch.Tensor, a: torch.Tensor, params: Optional[dict] = None):
        """(y_j, a_{j-1}) -> (h_hat, z_logits, y_{j-1}); `params` (detached) freezes B for this call."""
        x = torch.cat([y, a.float()], dim=-1)
        out = functional_call(self.net, params, (x,)) if params is not None else self.net(x)
        h_hat, zl = out[..., :self.H], out[..., self.H:]
        y_prev = torch.cat([h_hat, F.softmax(zl.view(*zl.shape[:-1], self.S, self.C), dim=-1).reshape(*zl.shape[:-1], -1)], dim=-1)
        return h_hat, zl, y_prev

    def _step_loss(self, h_hat: torch.Tensor, zl: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Regression on the h part + cross-entropy of the z part against the real posterior probabilities."""
        l_h = F.mse_loss(h_hat.float(), y_true[..., :self.H])
        p = y_true[..., self.H:].reshape(-1, self.S, self.C)
        logp = F.log_softmax(zl.float().reshape(-1, self.S, self.C), dim=-1)
        l_z = -(p * logp).sum(dim=-1).mean()
        return l_h + l_z

    def _roll_back(self, y_end: torch.Tensor, y_real: torch.Tensor, actions: torch.Tensor, idx: torch.Tensor, k: int,
                   params: Optional[dict]) -> torch.Tensor:
        """From y_end (at t+k, rows = windows x starts) walk back k steps with the real actions; return the mean per-step loss against y_real."""
        cur, total = y_end, y_end.new_zeros(())
        for m in range(1, k + 1):
            a = actions[:, idx + (k - m)].reshape(-1, actions.shape[-1])           # a_{j-1} carries y_{j-1} to y_j, j = t + k - m + 1
            h_hat, zl, cur = self.step(cur, a, params)
            total = total + self._step_loss(h_hat, zl, y_real[:, idx + (k - m)].reshape(-1, self.Dy))
        return total / k

    # ------------------------------------------------------------ the two terms (pure on tensors: unit-testable)
    def back_loss(self, y_real: torch.Tensor, actions: torch.Tensor, k: int, idx: torch.Tensor) -> torch.Tensor:
        """29a: from the REAL end, backward k steps, every step against the real state. Gradient reaches B only."""
        y_end = y_real[:, idx + k].reshape(-1, self.Dy)
        return self._roll_back(y_end, y_real, actions, idx, k, params=None)

    def cycle_loss(self, rssm, states: Dict[str, torch.Tensor], y_real: torch.Tensor, actions: torch.Tensor, k: int,
                   idx: torch.Tensor) -> torch.Tensor:
        """29b: from the REAL (detached) start, forward k steps with the prior to the IMAGINED end, then backward through B (frozen unless
        `freeze_backward` is false) to the real start, every backward step against the real state."""
        st = {"h": states["h"][:, idx].detach().reshape(-1, states["h"].shape[-1]),
              "z": states["z"][:, idx].detach().reshape(-1, states["z"].shape[-1])}
        for j in range(k):
            st = rssm.imagine_step(st, actions[:, idx + j].reshape(-1, actions.shape[-1]))
        pri = F.softmax(rssm.prior_net(st["h"]).float().view(-1, self.S, self.C), dim=-1).reshape(-1, self.S * self.C)
        y_end = self.y_of(st["h"], pri)
        params = {n: p.detach() for n, p in self.net.named_parameters()} if self.freeze else None
        return self._roll_back(y_end, y_real, actions, idx, k, params)

    def loss(self, rssm, states: Dict[str, torch.Tensor], infos: Dict[str, torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
        """The total this package adds to the world-model loss (weights applied). `actions` is the caller's UNSHIFTED tensor: actions[:, t]
        carries o_t to o_{t+1}, the pairing the horizon term and WP-22 use."""
        B, T, _ = states["h"].shape
        y_real = self.real_states(states, infos)
        l_back = y_real.new_zeros(())
        l_cyc = y_real.new_zeros(())
        n = 0
        for k in self.horizons:
            if T <= k:
                continue
            idx = torch.tensor(list(range(0, T - k, k)), device=states["h"].device)
            l_back = l_back + self.back_loss(y_real, actions, k, idx)
            if self.mode == "cycle":
                l_cyc = l_cyc + self.cycle_loss(rssm, states, y_real, actions, k, idx)
            n += 1
        if n:
            l_back, l_cyc = l_back / n, l_cyc / n
        total = self.back_weight * l_back
        if self.mode == "cycle":
            total = total + self.cycle_weight * l_cyc
        with torch.no_grad():
            self.last = {"cy_back": l_back.detach(), "cy_cycle": l_cyc.detach()}
            if self.mode == "cycle":
                self.last["cy_ratio"] = (l_cyc.detach() / l_back.detach().clamp(min=1e-8))
        return total
