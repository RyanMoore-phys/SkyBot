"""RW-CTRL: progress in control (owner approved GOV-030 Q3 in this form, 2026-11-27; ASS-038).

`curiosity.control_progress`, default OFF (enabled: false = nothing built, nothing paid). Universal: it reads only the world model's
own latent and priors and the executed action id; no game state, no named effect.

INFLUENCE (Seitzer et al. 2021, causal influence detection, in the latent): KL( prior(z_{t+1} | h_t, z_t, a_t) || prior_free(z_{t+1} |
h_t, z_t) ). The action-conditioned prior is the one the world model already computed for this step (observe_step's prior). The
ACTION-FREE prior is a small head of its own, `ActionFreePrior`, trained online on the acting stream to predict that prior's
logits from the state before the step WITHOUT the action (it learns the prior averaged over the actions this agent takes): one
extra forward pass a step, not one per action. Its inputs and targets are detached, so nothing reaches the world model.

PAY = PROGRESS IN CONTROL, NOT ITS LEVEL (Oudeyer & Kaplan 2007; Colas et al. 2019): a learned kind of effect is a cluster of the
latent change z_{t+1} - z_t (online nearest-centroid, a new centroid when the nearest is beyond `spawn` x the running mean nearest
distance: learned, never declared). Per kind, the pay at a visit is the rise of that kind's mean influence: the mean over its
last `window` visits minus the mean over the `window` before (0 until both exist, 0 when it did not rise). Then:
  habituation   x 1 / sqrt(visits of this kind in this life);
  confidence    x exp(-S_t / mean S), S the world model's own surprise this step (continuous, never a threshold);
  budget        the pay of a life is capped at `budget` per stream (reset at the life boundary);
  reopening     a new kind starts with empty windows and its own count, so pay reopens by itself (no latch, CLAUDE.md 4.1).
An effect the action does not change (flicker) has influence ~0 and no rise: it pays 0. A mastered effect has a flat influence:
it pays 0. Pay only: it never steers or masks an action.

FALSIFIER `shift: K`: each stream is paid the value it computed K decisions earlier (same values, wrong time), like life_value's
shift. Effect counters: `stats`.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def categorical_kl(logits_p: torch.Tensor, logits_q: torch.Tensor, stoch: int, classes: int) -> torch.Tensor:
    """Per row: sum over the latent's variables of KL(p || q), in nats."""
    lp = F.log_softmax(logits_p.reshape(-1, stoch, classes).float(), -1)
    lq = F.log_softmax(logits_q.reshape(-1, stoch, classes).float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).sum(-1)


class ActionFreePrior(nn.Module):
    """prior_free(z_{t+1} | h_t, z_t): the world model's next-step prior with the action left out, trained by KL to the
    action-conditioned prior the world model produced (distillation onto the action-marginal)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, lr: float = 1e-3, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Linear(hidden, out_dim))
        for m in self.net:
            if isinstance(m, nn.Linear):
                with torch.no_grad():
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g) * (1.0 / m.weight.shape[1]) ** 0.5)
                    m.bias.zero_()
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.loss = 0.0

    def influence_and_learn(self, state: torch.Tensor, prior_logits: torch.Tensor, stoch: int, classes: int) -> List[float]:
        """Influence per row (computed BEFORE this sample trains the head), then one gradient step on the batch."""
        x, tgt = state.detach().float(), prior_logits.detach().float()
        with torch.enable_grad():
            free = self.net(x)
            kl = categorical_kl(tgt, free, stoch, classes)
            loss = kl.mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.loss = float(loss.detach())
        return kl.detach().cpu().tolist()


class ControlProgress:
    def __init__(self, streams: int, window: int = 16, spawn: float = 3.0, max_kinds: int = 32, budget: float = 1.0,
                 shift: int = 0, centroid_lr_floor: float = 0.01):
        self.n = int(streams)
        self.W = max(2, int(window))
        self.spawn, self.max_kinds = float(spawn), max(1, int(max_kinds))
        self.budget, self.shift = float(budget), max(0, int(shift))
        self.lr_floor = float(centroid_lr_floor)
        self.centroids: List[np.ndarray] = []
        self.ccount: List[int] = []
        self.dist_mean: Optional[float] = None
        self.hist: List[deque] = []                     # per kind: the last 2W influences
        self.life_visits: List[Dict[int, int]] = [dict() for _ in range(self.n)]
        self.life_paid = [0.0] * self.n
        self.surprise_mean: Optional[float] = None
        self.pending = [deque() for _ in range(self.n)]
        self.stats = {"steps": 0, "influence_sum": 0.0, "computed_sum": 0.0, "paid_sum": 0.0, "paid_steps": 0,
                      "capped": 0, "kinds": 0, "kind_visits": [], "actions": {}}

    # ---- kinds of effect -------------------------------------------------------------------------------------------
    def kind_of(self, effect: np.ndarray) -> int:
        e = np.asarray(effect, dtype=np.float64).reshape(-1)
        if not self.centroids:
            return self._new_kind(e)
        d = np.array([float(np.linalg.norm(e - c)) for c in self.centroids])
        j = int(d.argmin())
        dm = self.dist_mean
        # dm == 0 (every effect so far identical): any different effect is a new kind -- never a latch on a zero scale
        if dm is not None and d[j] > self.spawn * dm and d[j] > 0.0 and len(self.centroids) < self.max_kinds:
            self.dist_mean = 0.99 * dm + 0.01 * float(d[j])
            return self._new_kind(e)
        self.dist_mean = float(d[j]) if dm is None else 0.99 * dm + 0.01 * float(d[j])
        self.ccount[j] += 1
        lr = max(self.lr_floor, 1.0 / self.ccount[j])
        self.centroids[j] = self.centroids[j] + lr * (e - self.centroids[j])
        return j

    def _new_kind(self, e: np.ndarray) -> int:
        self.centroids.append(e.copy())
        self.ccount.append(1)
        self.hist.append(deque(maxlen=2 * self.W))
        self.stats["kind_visits"].append(0)
        self.stats["kinds"] = len(self.centroids)
        return len(self.centroids) - 1

    # ---- one decision of one stream ---------------------------------------------------------------------------------
    def progress(self, kind: int) -> float:
        h = self.hist[kind]
        if len(h) < 2 * self.W:
            return 0.0
        v = list(h)
        return max(0.0, float(np.mean(v[self.W:])) - float(np.mean(v[:self.W])))

    def step(self, stream: int, influence: float, effect: np.ndarray, surprise: Optional[float] = None,
             action: Optional[int] = None) -> float:
        """Record this decision's influence under its kind of effect and return the pay for this stream now (shifted when
        `shift` > 0). Call `life_end(stream)` AFTER this when the life ended on this decision."""
        s = int(stream)
        k = self.kind_of(effect)
        self.hist[k].append(float(influence))
        self.stats["kind_visits"][k] += 1
        vis = self.life_visits[s][k] = self.life_visits[s].get(k, 0) + 1
        conf = 1.0
        if surprise is not None and math.isfinite(surprise):
            sm = self.surprise_mean
            self.surprise_mean = float(surprise) if sm is None else 0.99 * sm + 0.01 * float(surprise)
            conf = math.exp(-float(surprise) / max(self.surprise_mean, 1e-8))
        pay = self.progress(k) * conf / math.sqrt(vis)
        room = max(0.0, self.budget - self.life_paid[s])
        if pay > room:
            self.stats["capped"] += 1
            pay = room
        self.life_paid[s] += pay
        self.stats["steps"] += 1
        self.stats["influence_sum"] += float(influence)
        self.stats["computed_sum"] += pay
        if action is not None:
            self.stats["actions"][int(action)] = self.stats["actions"].get(int(action), 0) + 1
        if self.shift > 0:                                # the falsifier: the same values, `shift` decisions late
            self.pending[s].append(pay)
            pay = self.pending[s].popleft() if len(self.pending[s]) > self.shift else 0.0
        self.stats["paid_sum"] += pay
        self.stats["paid_steps"] += int(pay > 0.0)
        return float(pay)

    def life_end(self, stream: int) -> None:
        """A life boundary: per-life visit counts and budget start again (the learned kinds and their windows are kept)."""
        s = int(stream)
        self.life_visits[s] = {}
        self.life_paid[s] = 0.0

    def summary(self) -> Dict[str, float]:
        st = self.stats
        n = max(1, st["steps"])
        kv = st["kind_visits"]
        acts = st["actions"]
        na = max(1, sum(acts.values()))
        return {"steps": st["steps"], "influence_mean": st["influence_sum"] / n, "paid_sum": st["paid_sum"],
                "paid_steps": st["paid_steps"], "capped": st["capped"], "kinds": st["kinds"],
                "top_kind_share": (max(kv) / max(1, sum(kv))) if kv else 0.0,
                "top_action_share": (max(acts.values()) / na) if acts else 0.0,
                "action_hist": " ".join(f"{a}:{c}" for a, c in sorted(acts.items()))}
