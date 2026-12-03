"""Lifelong novelty: how unlike everything seen in this WHOLE LIFETIME is what I see now (RES-015 IMP-40, owner 2026-11-02). Default off.

Never Give Up (Badia et al., 2020) pays exploration as the PRODUCT of two terms: an episodic bonus that is high for a view unlike this
life's views (curiosity/episodic_novelty.py), and a lifelong multiplier that is high for a view unlike anything the agent has seen
over its whole lifetime and falls slowly, over many lives, as the agent comes to know a place. SkyBot had only the first term: a
place it had died in a hundred times paid as much at the start of a life as a place it had never been. This is the second.

    target  f(x): a FIXED random network on the view key            (never trained)
    predictor g(x): trained online to match f on the views it is shown
    e(x)  = ||g(x) - f(x)||^2           small where the agent has often looked, large where it has not (RND, Burda et al., 2018)
    alpha = clip(1 + (e - mean) / std, m_min, m_max)                 mean and std are running, over every stream

The input is the agent's own frozen view key, the one episodic novelty uses, so it is the same in every game (CLAUDE.md section 1).
Deviation from NGU, deliberate: NGU clips alpha to [1, L], so it can only raise the bonus of the unknown. Here m_min < 1, so a
lifetime-familiar place is paid LESS than the episodic term alone says, which is the owner's "interest turned down" (RES-015 IMP-40);
alpha has mean about 1, so the arm changes the shape of the pay, not its scale. "Slowly" is the predictor's learning rate.

The networks are built under a forked, seeded RNG, so turning this on does not move any other draw in the run.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn


def _fresh_tel() -> dict:
    return {"calls": 0, "alpha_sum": 0.0, "alpha_n": 0, "low": 0, "high": 0}


class LifelongNovelty:
    def __init__(self, hidden: int = 128, out: int = 64, lr: float = 1e-4, m_min: float = 0.2, m_max: float = 5.0,
                 ema: float = 0.999, warmup: int = 200, seed: int = 0):
        if not (0.0 < m_min <= 1.0 <= m_max):
            raise ValueError(f"lifelong novelty needs 0 < m_min <= 1 <= m_max, got {m_min}, {m_max}")
        self.hidden, self.out, self.lr = int(hidden), int(out), float(lr)
        self.m_min, self.m_max, self.ema, self.warmup, self.seed = float(m_min), float(m_max), float(ema), int(warmup), int(seed)
        self.target: Optional[nn.Module] = None
        self.pred: Optional[nn.Module] = None
        self.opt: Optional[torch.optim.Optimizer] = None
        self.mean, self.var, self.n = 0.0, 1.0, 0
        self.tel = _fresh_tel()

    def _build(self, dim: int, device) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.target = nn.Sequential(nn.Linear(dim, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.out))
            self.pred = nn.Sequential(nn.Linear(dim, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.hidden), nn.ReLU(),
                                      nn.Linear(self.hidden, self.out))
        self.target.to(device).requires_grad_(False)
        self.pred.to(device)
        self.opt = torch.optim.Adam(self.pred.parameters(), lr=self.lr)

    def multipliers(self, keys: Sequence[Optional[torch.Tensor]]) -> List[float]:
        """One multiplier per stream for this step's views (1.0 for a missing view and during warm-up), then one slow training step."""
        out = [1.0] * len(keys)
        idx = [i for i, k in enumerate(keys) if k is not None]
        if not idx:
            return out
        x = torch.stack([torch.as_tensor(keys[i]).reshape(-1).float() for i in idx])
        x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
        if self.target is None:
            self._build(int(x.shape[1]), x.device)
        x = x.to(next(self.pred.parameters()).device)
        with torch.no_grad():
            tgt = self.target(x)
            errs = ((self.pred(x) - tgt) ** 2).mean(1).tolist()
        sd = max(self.var, 1e-12) ** 0.5
        for j, i in enumerate(idx):
            if self.n >= self.warmup:
                a = min(self.m_max, max(self.m_min, 1.0 + (errs[j] - self.mean) / sd))
                out[i] = a
                self.tel["alpha_sum"] += a
                self.tel["alpha_n"] += 1
                self.tel["low"] += int(a <= self.m_min)
                self.tel["high"] += int(a >= self.m_max)
        for e in errs:
            if self.n == 0:
                self.mean, self.var = e, max(e * e, 1e-12)
            else:
                d = e - self.mean
                self.mean += (1.0 - self.ema) * d
                self.var = self.ema * self.var + (1.0 - self.ema) * d * d
            self.n += 1
        loss = ((self.pred(x) - tgt) ** 2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.tel["calls"] += 1
        return out

    def summary(self) -> dict:
        """Since the last call, for the segment log line; resets the counters."""
        t, self.tel = self.tel, _fresh_tel()
        n = max(1, t["alpha_n"])
        return {"alpha_mean": t["alpha_sum"] / n if t["alpha_n"] else 1.0, "alpha_at_min": t["low"] / n, "alpha_at_max": t["high"] / n,
                "err_mean": self.mean, "err_sd": max(self.var, 0.0) ** 0.5, "seen": float(self.n)}
