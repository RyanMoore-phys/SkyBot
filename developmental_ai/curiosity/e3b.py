"""RW-E3B: the elliptical episodic bonus (Henaff et al. 2022, "Exploration via Elliptical Episodic Bonuses"; ASS-038).

`curiosity.e3b`, default OFF (enabled: false = nothing built, nothing paid). Universal: the input is the agent's own frozen view
key of the frame it sees (the same `_view_key` episodic novelty reads), no game state.

    phi      a small MLP on the view key, trained ONLINE by inverse dynamics only: predict the executed action a_t from
             (phi(o_t), phi(o_{t+1})). So phi keeps what the agent's action changes and drops what it cannot affect (flicker,
             moving monsters it does not touch), which is E3B's reason for this feature map. Output L2-normalised.
    C_life   lambda * I + sum over THIS LIFE of phi phi^T, per stream; its inverse kept by Sherman-Morrison rank-1 updates
             (O(d^2) a step), reset to I / lambda at every life boundary of that stream.
    b_t      lambda * phi_t^T C^{-1} phi_t, in (0, 1]: 1 for a direction never seen this life, falling as views like it
             accumulate. The lambda factor is a FIXED change of units (b = 1 for a new direction at the start of a life),
             never a running-mean division: dividing by the stream's own recent level is what put AU-01's episodic novelty
             at its ceiling under random play (ASS-037 section 2.1).

mode `replace`: E3B's pay replaces episodic novelty's pay (episodic still computes its bonus, unpaid, so the appraisal's N and
the view keys are unchanged). mode `add`: both pay. Effect counter: `stats` (scored, mean bonus, paid sum, inverse-dynamics loss).
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class E3B:
    def __init__(self, action_dim: int, feat_dim: int = 32, hidden: int = 128, lam: float = 0.1, lr: float = 1e-3,
                 train_every: int = 4, batch: int = 64, buffer: int = 8192, seed: int = 0):
        if lam <= 0.0:
            raise ValueError("curiosity.e3b.lam must be > 0")
        self.A, self.d, self.hidden = int(action_dim), int(feat_dim), int(hidden)
        self.lam, self.lr = float(lam), float(lr)
        self.train_every, self.batch = max(1, int(train_every)), max(2, int(batch))
        self.buf = deque(maxlen=max(self.batch, int(buffer)))
        self.seed = int(seed)
        self.phi: Optional[nn.Module] = None
        self.inv: Optional[nn.Module] = None
        self.opt = None
        self.device = torch.device("cpu")
        self._cinv: Dict[int, torch.Tensor] = {}
        self._prev: Dict[int, torch.Tensor] = {}
        self._steps = 0
        self.stats = {"scored": 0, "bonus_sum": 0.0, "paid_sum": 0.0, "resets": 0, "train_steps": 0, "inv_loss": 0.0}

    def _build(self, in_dim: int, device) -> None:
        g = torch.Generator().manual_seed(self.seed)
        self.device = torch.device(device)
        self.phi = nn.Sequential(nn.Linear(in_dim, self.hidden), nn.ELU(), nn.Linear(self.hidden, self.d))
        self.inv = nn.Sequential(nn.Linear(2 * self.d, self.hidden), nn.ELU(), nn.Linear(self.hidden, self.A))
        for m in list(self.phi) + list(self.inv):         # a seeded init, independent of the global RNG (acting is unchanged)
            if isinstance(m, nn.Linear):
                with torch.no_grad():
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g) * (1.0 / m.weight.shape[1]) ** 0.5)
                    m.bias.zero_()
        self.phi.to(self.device)
        self.inv.to(self.device)
        self.opt = torch.optim.Adam(list(self.phi.parameters()) + list(self.inv.parameters()), lr=self.lr)

    def features(self, key: torch.Tensor) -> torch.Tensor:
        x = key.reshape(1, -1).float().to(self.device)
        return F.normalize(self.phi(x), dim=-1)[0]

    def reset(self, stream: int) -> None:
        """A life boundary of `stream`: forget this life's views (C back to lambda I) and the previous key."""
        if self._cinv.pop(int(stream), None) is not None:
            self.stats["resets"] += 1
        self._prev.pop(int(stream), None)

    @torch.no_grad()
    def bonus(self, stream: int, key: Optional[torch.Tensor], action: Optional[int]) -> float:
        """The bonus for the view `key` of `stream`, then remember it (C update) and queue the (prev, now, action) triple that
        trains phi. `action` is the executed action that led from the previous view to this one. 0.0 for a missing key."""
        if key is None:
            return 0.0
        key = key.detach().reshape(-1).float()
        if self.phi is None:
            self._build(key.numel(), key.device)
        s = int(stream)
        f = self.features(key)
        ci = self._cinv.get(s)
        if ci is None:
            ci = torch.eye(self.d, device=self.device) / self.lam
        u = ci @ f
        q = float(f @ u)
        b = self.lam * q
        self._cinv[s] = ci - torch.outer(u, u) / (1.0 + q)      # Sherman-Morrison: (C + f f^T)^-1
        prev = self._prev.get(s)
        if prev is not None and action is not None and 0 <= int(action) < self.A:
            self.buf.append((prev, key.to(self.device), int(action)))
        self._prev[s] = key.to(self.device)
        self.stats["scored"] += 1
        self.stats["bonus_sum"] += b
        return float(b)

    def maybe_train(self) -> None:
        """One inverse-dynamics step every `train_every` calls, on a random minibatch of stored triples (numpy RNG of its own,
        so the acting random streams are untouched)."""
        self._steps += 1
        if self.phi is None or self._steps % self.train_every or len(self.buf) < self.batch:
            return
        rng = np.random.default_rng(self.seed + self._steps)
        idx = rng.choice(len(self.buf), size=self.batch, replace=False)
        p = torch.stack([self.buf[i][0] for i in idx])
        n = torch.stack([self.buf[i][1] for i in idx])
        a = torch.tensor([self.buf[i][2] for i in idx], device=self.device)
        with torch.enable_grad():
            fp, fn = F.normalize(self.phi(p), dim=-1), F.normalize(self.phi(n), dim=-1)
            loss = F.cross_entropy(self.inv(torch.cat([fp, fn], -1)), a)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.stats["train_steps"] += 1
        self.stats["inv_loss"] = float(loss.detach())

    def summary(self) -> Dict[str, float]:
        n = max(1, self.stats["scored"])
        return {"scored": self.stats["scored"], "mean_bonus": self.stats["bonus_sum"] / n, "paid_sum": self.stats["paid_sum"],
                "resets": self.stats["resets"], "train_steps": self.stats["train_steps"], "inv_loss": self.stats["inv_loss"]}
