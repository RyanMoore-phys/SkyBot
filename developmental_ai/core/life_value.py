"""The agent's own prediction of how long it will live, and the pain and fear it makes (RES-015 IMP-44, IMP-45; owner, 2026-11-04).

BUILT UNTESTED, default off (`life_value` block absent = off). Universal: the same code and the same meaning in every game. It reads only
the agent's latent and one event every player perceives, the end of its own life. Nothing names an enemy, a colour, a health bar or a
cue: a flash, a monster or a low number becomes painful only if, in this agent's experience, it comes before death. That is the
human-like link the owner asked for ("seeing a mob might trigger pain despite there not being any pain"), and it is learned, not
declared. The single built-in assumption is that a longer life is better, which ADR-011 allows (self-preservation, WP-57, MOT-10).

LIFE VALUE. v(s) = (1 - g) * E[ sum_k g^k alive_{t+k} | s ], the share of a horizon of 1 / (1 - g) decisions the agent expects to live,
in (0, 1]. A small MLP on the DETACHED post-observe latent. Lives end every minute or so, so most stored transitions soon have a TRUE
label: when a life ends in a death, each of its transitions gets v = 1 - g^(decisions left), the exact discounted remainder. A
transition whose life has not ended yet (or was overwritten first) learns by TD(0) with an EMA target instead:
    v(s_t) <- (1 - g) + g * (1 - died_{t+1}) * v_target(s_{t+1})
A death ends the sum; any other break (a rewind, a level exit, a healed stream) is not a death, so the life goes on through it.
Which ends are deaths is the game interface's own signal (gym games: `game.death`; a game with none: the loop's
`life_value.death_without_flag`, ASS-038 section 4.3); a success that ends an episode is not a death. The
latent is detached, so this head changes neither the world model nor the policy: at zero weight it is a pure measurement of whether
the agent can predict its own life.

PAIN (IMP-44, `pain_weight`). The plain difference of log v between consecutive decisions, CLAUDE.md 4.3:
    r_pain,t = w * [ log v(s_{t+1}) - log v(s_t) ],   at a death:  w * [ log(1 - g) - log v(s_t) ]
It pays 0 while the predicted life holds, so standing still in a safe place costs nothing; it charges when the predicted life falls,
which is when danger appears, before any death; a recovery refunds it. Over a life it telescopes to w * [log(1 - g) - log v(start)],
so it cannot be farmed by going in and out of danger. Nothing is paid across a break that is not a death (a rewind's jump in v is
not the agent's doing), for being reborn, or before `warmup` trained transitions, when an untrained head would only add noise.

FEAR (IMP-45, `fear_weight`): harm foreseen in imagined futures. Every `fear_every` decisions the world model imagines
`fear_samples` futures of `fear_horizon` decisions under the live policy from each stream's state, and the life value of each is
    v_imag = (1 - g) * sum_{k < H-1} g^k p_k + g^(H-1) p_(H-1) v(s_(H-1)),   p_k = prod_{j<k} c_j  (c: the world model's continue head)
d = log v(now) - mean log v_imag is how much shorter the imagined lives are than the head's own estimate. The model's usual bias is
removed by a per-stream running mean of d, and only a drop beyond it is felt, now, as a per-decision cost held until the next probe:
    r_fear,t = -w_f * max(0, d - mean d)
So a foreseen danger costs before it is seen, a constant bias never becomes a tax that would make dying early pay, and a state with
no foreseen drop costs 0. It is a genuine per-step cost on purpose: a potential cannot discourage dwelling (CLAUDE.md 4.3).

CONTROLS. `shift: S` pays each stream the pain it computed S decisions earlier, and `fear_shift: S` the fear: the same values and
the same totals, at the wrong time, so an effect of the term's timing can be told from an effect of extra negative pay (as the
explore drive's shifted twin, RES-015 IMP-41).

Reports (`summary()`, a `life/value:` line in the loop, evaluator-free): the TD loss, mean log v, deaths, how well log v predicts the
true remaining life of finished lives (Pearson r of logs), whether v falls before deaths (rank AUC of the last `near` decisions of a
dying life against its decisions more than `far` before the death), and the pain and fear paid. A failure idles the term (logged once
by the caller) and pays 0.
"""
from __future__ import annotations

import contextlib
import math
import os
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """Rank AUC of `score` for label 1 against label 0, ties averaged; nan when a class is absent."""
    pos, neg = score[label > 0.5], score[label <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                                 # average the ranks of ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class LifeValue:
    VERSION = 1

    def __init__(self, latent_dim: int, streams: int, device, gamma: float = 0.998, hidden: int = 128, lr: float = 3e-4,
                 batch: int = 256, train_every: int = 16, steps: int = 1, capacity: int = 20000, tau: float = 0.01,
                 warmup: int = 25000, pain_weight: float = 0.0, fear_weight: float = 0.0, fear_horizon: int = 8,
                 fear_samples: int = 4, fear_every: int = 4, fear_ema: float = 0.99, shift: int = 0, fear_shift: int = 0,
                 near: int = 32, far: int = 160, seed: int = 0, path: Optional[str] = None):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"life_value.gamma must be in (0, 1), got {gamma}")
        if pain_weight < 0 or fear_weight < 0:
            raise ValueError("life_value weights are magnitudes and must be >= 0")
        if fear_horizon < 2:
            raise ValueError("life_value.fear_horizon must be at least 2")
        self.g, self.dim, self.n, self.device = float(gamma), int(latent_dim), int(streams), device
        self.v_min = 1.0 - self.g
        self.batch, self.train_every, self.steps, self.tau = int(batch), max(1, int(train_every)), int(steps), float(tau)
        self.warmup, self.w, self.wf = int(warmup), float(pain_weight), float(fear_weight)
        self.H, self.M, self.fear_every, self.fear_ema = int(fear_horizon), int(fear_samples), max(1, int(fear_every)), float(fear_ema)
        self.shift, self.fear_shift, self.near, self.far, self.path = max(0, int(shift)), max(0, int(fear_shift)), int(near), int(far), path
        self._gen = torch.Generator().manual_seed(int(seed) + 4401)   # the replay sample only; the head's init uses the global one, like every head
        self.head = self._mlp(int(hidden)).to(device)
        self.target = self._mlp(int(hidden)).to(device)
        self.target.load_state_dict(self.head.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.head.parameters(), lr=float(lr))
        self.cap = int(capacity)
        self._s0 = torch.zeros(self.cap, self.dim, dtype=torch.float16)
        self._s1 = torch.zeros(self.cap, self.dim, dtype=torch.float16)
        self._dead = torch.zeros(self.cap, dtype=torch.float32)
        self._y = torch.full((self.cap,), -1.0)              # the true label once the transition's life has ended in a death; -1 = not yet
        self._wid = np.zeros(self.cap, dtype=np.int64)       # which write a slot holds, so a label never lands on an overwritten slot
        self._writes = 0
        self._fill, self._ptr = 0, 0
        self.trained = 0                                       # transitions trained on (sum of batch sizes); the warm-up counts these
        self.calls = 0
        self._prev: List[Optional[torch.Tensor]] = [None] * self.n
        self._prev_logv: List[Optional[float]] = [None] * self.n
        self._life: List[List[float]] = [[] for _ in range(self.n)]   # this life's predicted log v, for the validity report
        self._slots: List[List[tuple]] = [[] for _ in range(self.n)]   # this life's stored transitions (slot, write id), for its labels
        self._scored: deque = deque(maxlen=20000)              # (pred log v, true log v, near label or -1) from finished lives
        self._pain_q = [deque(maxlen=self.shift + 1) for _ in range(self.n)]
        self._fear_q = [deque(maxlen=self.fear_shift + 1) for _ in range(self.n)]
        self._fear_now = [0.0] * self.n
        self._dev_mean: List[Optional[float]] = [None] * self.n
        self.tel = self._tel0()
        # ASS-035 Result 1 (2026-11-19): `tel` is reset by every summary(), and the loop calls summary() at each report, so a
        # reader at the end of a leg saw an empty window. These totals are never reset by a report.
        self.totals = {"steps": 0, "deaths": 0, "pain_sum": 0.0, "fear_sum": 0.0, "pain_paid": 0, "summaries": 0}
        self._load()

    def _mlp(self, hidden: int) -> nn.Module:
        return nn.Sequential(nn.Linear(self.dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

    @staticmethod
    def _tel0() -> Dict[str, float]:
        return {"steps": 0, "deaths": 0, "pain_sum": 0.0, "pain_paid": 0, "fear_sum": 0.0, "fear_probes": 0, "loss_sum": 0.0, "loss_n": 0,
                "logv_sum": 0.0, "logv_n": 0, "dev_sum": 0.0, "dev_n": 0}

    # ------------------------------------------------------------------ the value
    def log_v(self, latent: torch.Tensor, target: bool = False) -> torch.Tensor:
        """log v(s) in [log(1 - g), 0], no gradient. `latent` (B, D)."""
        net = self.target if target else self.head
        with torch.no_grad():
            p = torch.sigmoid(net(latent.detach().float().to(self.device))).squeeze(-1)
        return torch.log(p.clamp(min=self.v_min, max=1.0))

    @property
    def warm(self) -> bool:
        return self.trained >= self.warmup

    # ------------------------------------------------------------------ one decision
    def observe(self, latent: torch.Tensor, died: List[bool], broke: List[bool]) -> List[float]:
        """One decision of every stream. `latent` (n, D) post-observe; `died[i]` the stream's life ended in a death on this step,
        `broke[i]` any other discontinuity (rewind, exit, healed stream). Returns what to add to each stream's intrinsic reward."""
        n = int(latent.shape[0])
        self.calls += 1
        self.tel["steps"] += 1
        self.totals["steps"] += 1
        lv = self.log_v(latent).cpu().numpy()
        lat_cpu = latent.detach().float().cpu()
        out = [0.0] * n
        for i in range(min(n, self.n)):
            x = 0.0
            if self._prev[i] is not None:
                self._slots[i].append(self._store(self._prev[i], lat_cpu[i], bool(died[i])))
                if len(self._slots[i]) > self.cap:
                    del self._slots[i][:len(self._slots[i]) - self.cap]
                if died[i]:
                    x = math.log(self.v_min) - self._prev_logv[i]
                elif not broke[i]:
                    x = float(lv[i]) - self._prev_logv[i]
            if died[i]:
                self.tel["deaths"] += 1
                self.totals["deaths"] += 1
                self._close_life(i)
                self._prev[i], self._prev_logv[i] = None, None   # the respawn is a new life; nothing is paid for being reborn
                self._fear_now[i] = 0.0
            else:
                self._prev[i], self._prev_logv[i] = lat_cpu[i].clone(), float(lv[i])
                self._life[i].append(float(lv[i]))
                if len(self._life[i]) > 6000:                    # a very long life: keep its last part for the report
                    del self._life[i][:1000]
            self.tel["logv_sum"] += float(lv[i])
            self.tel["logv_n"] += 1
            pain = self.w * x if self.warm else 0.0
            fear = -self.wf * self._fear_now[i] if self.warm else 0.0
            p_paid = self._shifted(self._pain_q[i], pain, self.shift)
            f_paid = self._shifted(self._fear_q[i], fear, self.fear_shift)
            out[i] = p_paid + f_paid
            self.tel["pain_sum"] += p_paid
            self.tel["fear_sum"] += f_paid
            self.totals["pain_sum"] += p_paid
            self.totals["fear_sum"] += f_paid
            if out[i]:
                self.tel["pain_paid"] += 1
                self.totals["pain_paid"] += 1
        if self.calls % self.train_every == 0:
            self._train()
        return out

    @staticmethod
    def _shifted(q: deque, value: float, shift: int) -> float:
        """Pay now (shift 0), or the value computed `shift` decisions ago (the control)."""
        if not shift:
            return value
        q.append(value)
        return q[0] if len(q) > shift else 0.0

    def wants_fear(self) -> bool:
        return self.wf > 0.0 and self.calls % self.fear_every == 0

    def fear_probe(self, world_model, rssm_state: Dict[str, torch.Tensor], policy_fn, knowledge=None) -> None:
        """Imagine `fear_samples` futures of `fear_horizon` decisions from every stream's state and set each stream's held fear.
        The caller holds the world model's parameter lock. Eval mode and no gradient; train() is restored even on failure."""
        n = int(rssm_state["h"].shape[0])
        was = world_model.training
        world_model.eval()
        try:
            rssm = world_model.rssm
            scope = rssm.sampling("stochastic") if hasattr(rssm, "sampling") else contextlib.nullcontext()
            with torch.no_grad(), scope:
                s0 = {k: rssm_state[k].detach().repeat_interleave(self.M, 0) for k in ("h", "z")}
                kn = None if knowledge is None else knowledge.reshape(1, -1).expand(n * self.M, -1)
                im = world_model.imagine_trajectory(s0, policy_fn=policy_fn, horizon=self.H, knowledge=kn)
                lat = im["latents"]
                lat = torch.stack(list(lat), dim=1) if isinstance(lat, (list, tuple)) else lat          # (B, H, D)
                c = im["continues"]
                c = torch.stack(list(c), dim=1) if isinstance(c, (list, tuple)) else c
                c = c.reshape(lat.shape[0], -1)[:, :self.H].float().clamp(0.0, 1.0)                     # (B, H)
                v_end = torch.exp(self.log_v(lat[:, self.H - 1]))
                lv_imag = torch.log(self.imagined_value(c, v_end).clamp(min=self.v_min, max=1.0)).reshape(n, self.M).mean(1)
                lv_now = self.log_v(lat[:, 0]).reshape(n, self.M)[:, 0]
                d = (lv_now - lv_imag).cpu().numpy()
        finally:
            world_model.train(was)
        self.tel["fear_probes"] += 1
        for i in range(min(n, self.n)):
            m = self._dev_mean[i]
            m = float(d[i]) if m is None else self.fear_ema * m + (1.0 - self.fear_ema) * float(d[i])
            self._dev_mean[i] = m                              # the model's usual bias is the agent's own, and outlives a death
            self._fear_now[i] = max(0.0, float(d[i]) - m)
            self.tel["dev_sum"] += float(d[i])
            self.tel["dev_n"] += 1

    def imagined_value(self, c: torch.Tensor, v_end: torch.Tensor) -> torch.Tensor:
        """(1 - g) sum_{k < H-1} g^k p_k + g^(H-1) p_(H-1) v_end, p_k = prod_{j<k} c_j. `c` (B, H), `v_end` (B,)."""
        B, H = c.shape
        p = torch.cumprod(torch.cat([torch.ones(B, 1, device=c.device), c[:, :H - 1]], dim=1), dim=1)   # p_0 .. p_(H-1)
        gk = self.g ** torch.arange(H, device=c.device, dtype=torch.float32)
        head = (1.0 - self.g) * (gk[:H - 1] * p[:, :H - 1]).sum(1)
        return head + gk[H - 1] * p[:, H - 1] * v_end.to(c.device)

    # ------------------------------------------------------------------ learning
    def _store(self, s0: torch.Tensor, s1: torch.Tensor, dead: bool) -> tuple:
        j = self._ptr
        self._writes += 1
        self._s0[j], self._s1[j], self._dead[j], self._y[j] = s0.to(torch.float16), s1.to(torch.float16), float(dead), -1.0
        self._wid[j] = self._writes
        self._ptr = (j + 1) % self.cap
        self._fill = min(self._fill + 1, self.cap)
        return (j, self._writes)

    def _train(self) -> None:
        if self._fill < min(self.batch, 64):
            return
        for _ in range(self.steps):
            idx = torch.randint(0, self._fill, (min(self.batch, self._fill),), generator=self._gen)
            s0 = self._s0[idx].float().to(self.device)
            s1 = self._s1[idx].float().to(self.device)
            dead = self._dead[idx].to(self.device)
            y_true = self._y[idx].to(self.device)
            with torch.no_grad():
                v1 = torch.sigmoid(self.target(s1)).squeeze(-1)
                y = (self.v_min + self.g * (1.0 - dead) * v1).clamp(self.v_min, 1.0)
                y = torch.where(y_true >= 0, y_true, y)
            loss = F.binary_cross_entropy_with_logits(self.head(s0).squeeze(-1), y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            with torch.no_grad():
                for pt, ph in zip(self.target.parameters(), self.head.parameters()):
                    pt.mul_(1.0 - self.tau).add_(ph, alpha=self.tau)
            self.trained += int(idx.numel())
            self.tel["loss_sum"] += float(loss.item())
            self.tel["loss_n"] += 1

    def _close_life(self, i: int) -> None:
        """A life ended in a death: label its stored transitions with the truth, 1 - g^(decisions left), and score every remembered
        prediction of it against the same truth (predictions made before the death, so this is a test, not a fit)."""
        S = self._slots[i]
        for k, (slot, wid) in enumerate(S):
            if self._wid[slot] == wid:
                self._y[slot] = 1.0 - self.g ** (len(S) - k)
        self._slots[i] = []
        L = self._life[i]
        T = len(L)
        for k, pred in enumerate(L):
            left = T - k
            true = math.log(max(self.v_min, 1.0 - self.g ** left))
            near = 1 if left <= self.near else (0 if left > self.far else -1)
            self._scored.append((pred, true, near))
        self._life[i] = []

    # ------------------------------------------------------------------ reports and state
    def summary(self) -> Dict[str, float]:
        """Since the last summary (counters reset), plus the validity of the predictions over the last finished lives."""
        t = self.tel
        out = {"deaths": float(t["deaths"]), "steps": float(t["steps"]), "trained": float(self.trained), "warm": float(self.warm),
               "buffer": float(self._fill), "loss": t["loss_sum"] / t["loss_n"] if t["loss_n"] else float("nan"),
               "logv_mean": t["logv_sum"] / t["logv_n"] if t["logv_n"] else float("nan"),
               "pain_sum": t["pain_sum"], "fear_sum": t["fear_sum"], "fear_probes": float(t["fear_probes"]),
               "dev_mean": t["dev_sum"] / t["dev_n"] if t["dev_n"] else float("nan"),
               "pain_weight": self.w, "fear_weight": self.wf, "shift": float(self.shift), "fear_shift": float(self.fear_shift),
               "labelled": float((self._y[:self._fill] >= 0).sum().item())}
        out["life_r"], out["death_auc"], out["scored"] = float("nan"), float("nan"), float(len(self._scored))
        # leg totals, never reset by a report; `summaries_before` = how many summaries (report windows) came before this one
        out.update({"steps_total": float(self.totals["steps"]), "deaths_total": float(self.totals["deaths"]),
                    "pain_total": float(self.totals["pain_sum"]), "fear_total": float(self.totals["fear_sum"]),
                    "pain_paid_total": float(self.totals["pain_paid"]), "summaries_before": float(self.totals["summaries"])})
        self.totals["summaries"] += 1
        if len(self._scored) >= 50:
            a = np.asarray(self._scored, dtype=np.float64)
            if a[:, 0].std() > 0 and a[:, 1].std() > 0:
                out["life_r"] = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
            m = a[:, 2] >= 0
            if m.any():
                out["death_auc"] = _auc(-a[m, 0], a[m, 2])          # a LOWER predicted life near a death scores high
        self.tel = self._tel0()
        return out

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            torch.save({"version": self.VERSION, "latent_dim": self.dim, "head": self.head.state_dict(), "target": self.target.state_dict(),
                        "trained": int(self.trained)}, self.path + ".tmp")
            os.replace(self.path + ".tmp", self.path)
        except Exception:
            pass                                               # a head that will not save must not stop a run

    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            st = torch.load(self.path, map_location=self.device)
            if int(st.get("latent_dim", -1)) != self.dim or int(st.get("version", -1)) != self.VERSION:
                return                                         # another latent width: start fresh rather than load a wrong head
            self.head.load_state_dict(st["head"])
            self.target.load_state_dict(st["target"])
            self.trained = int(st.get("trained", 0))
        except Exception:
            pass
