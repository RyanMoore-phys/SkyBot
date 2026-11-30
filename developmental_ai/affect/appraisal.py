"""The appraisal channels, MEASURED ONLY (GOV-030 Phase 2 step 2, AF-06; RES-018 section 3.2; ARC-011 part A).

Nothing here pays, gates or changes learning. Each channel is read from what SkyBot's own models already compute, in every game
(no engine state; the owner's rulings in ADR-012 clauses 2 and 15):

  S  surprise     KL(posterior || prior) of this step's latent, unclamped (the world model's own "that was unexpected")
  K  control      KL(prior after the action taken || prior after another action this stream has used), from the state before
                  the step: how much SkyBot's own choice changes what it expects. A measurement, never a drive (the owner's
                  ruling against a surprise-times-agency drive, 2026-11-04, stands)
  C  consequence  change of log v, the life-value head's prediction of remaining life (RES-015 IMP-44), when that module runs
  N  novelty      the episodic novelty bonus of this step (curiosity/episodic_novelty.py), before any weight

Value surprise (V) and boredom (B) are a second pass (GOV-030 section 11). A game's truth record (`evaluator.event_now`, and the
life ends) is kept BESIDE the channels for the validation of AF-07: per segment, each channel's mean at each kind of event against
its overall mean ("lift"), and optionally every step to a JSON-lines file. The truth never reaches a channel.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional

import torch

CHANNELS = ("S", "K", "C", "N", "R")   # R: AF-16 anticipation, present only when affect.anticipation is on (dump rows and
# summaries list a channel only when it has values, so with R off both are unchanged)


def latent_surprise(obs_info: Dict[str, torch.Tensor], stoch: int, classes: int) -> List[float]:
    """Per stream: sum over the latent's variables of KL(posterior || prior), in nats, from observe_step's info."""
    lsm = torch.nn.functional.log_softmax
    post = lsm(obs_info["posterior_logits"].reshape(-1, stoch, classes).float(), -1)
    pri = lsm(obs_info["prior_logits"].reshape(-1, stoch, classes).float(), -1)
    return (post.exp() * (post - pri)).sum(-1).sum(-1).tolist()


def action_effect(rssm, prev_state: Dict[str, torch.Tensor], taken: torch.Tensor, alt: torch.Tensor) -> List[float]:
    """Per stream: KL(prior | taken action || prior | alternative action), from the state before the step. Runs on a FORKED random
    stream (imagine_step samples), so acting's random draws are exactly as without it; no gradient."""
    dev = taken.device
    devices = [dev] if dev.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        h_t = rssm.imagine_step(prev_state, taken)["h"]
        h_a = rssm.imagine_step(prev_state, alt)["h"]
        lt = rssm.prior_net(h_t).reshape(taken.shape[0], rssm.stochastic_size, rssm.stochastic_classes).float()
        la = rssm.prior_net(h_a).reshape(taken.shape[0], rssm.stochastic_size, rssm.stochastic_classes).float()
    lsm = torch.nn.functional.log_softmax
    pt, pa = lsm(lt, -1), lsm(la, -1)
    return (pt.exp() * (pt - pa)).sum(-1).sum(-1).tolist()


class Appraisal:
    """Per-stream channel records, segment summaries and the truth beside them. Measurement only."""

    def __init__(self, streams: int, dump: Optional[str] = None, report_every: int = 1024):
        self.n = int(streams)
        self.dump = dump
        self.report_every = max(1, int(report_every))
        self.calls = 0
        self.prev_logv: List[Optional[float]] = [None] * self.n
        self.used_actions: List[set] = [set() for _ in range(self.n)]
        self._fh = None
        if dump:
            os.makedirs(os.path.dirname(os.path.abspath(dump)) or ".", exist_ok=True)
            self._fh = open(dump, "a")
        self._reset()

    def _reset(self) -> None:
        self.sum = {c: 0.0 for c in CHANNELS}
        self.sq = {c: 0.0 for c in CHANNELS}
        self.cnt = {c: 0 for c in CHANNELS}
        self.ev: Dict[str, Dict[str, List[float]]] = {}      # event -> channel -> [sum, count]

    def consequence(self, i: int, logv: Optional[float], broke: bool, died: bool = False,
                    floor: Optional[float] = None) -> Optional[float]:
        """Change of log v on stream i, read the way the life-value module pays it (core/life_value.py observe, RES-015 IMP-44/45):
        at a death, log v_min (the end of life) minus the last reading of that life, and the respawn starts a new life with no
        reading (nothing is scored for being reborn); after any other break (a rewind, a healed stream), None. The first form of
        this method (2026-11-15) scored a death as the respawn frame's log v minus the dying frame's, a jump UP across the life
        boundary (ASS-034 Amendment 5)."""
        if died:
            prev = self.prev_logv[i]
            self.prev_logv[i] = None
            return None if (prev is None or floor is None) else float(floor - prev)
        if logv is None:
            return None
        prev = self.prev_logv[i]
        self.prev_logv[i] = logv
        return None if (prev is None or broke) else float(logv - prev)

    def step(self, values: Dict[str, List[Optional[float]]], events: List[str], tags: Optional[List[str]] = None,
             actions: Optional[List[int]] = None) -> Optional[str]:
        """One decision of every stream. `values[c][i]` (None = not available), `events[i]` this step's truth ('' for nothing,
        'died' for a death). Returns the summary line every `report_every` calls, else None."""
        self.calls += 1
        for i in range(self.n):
            ev = events[i] if i < len(events) else ""
            row = {"t": self.calls, "s": i, "ev": ev}
            if tags is not None and i < len(tags) and tags[i]:
                row["g"] = str(tags[i])                     # which game the step came from (dump only)
            if actions is not None and i < len(actions) and actions[i] is not None:
                row["a"] = int(actions[i])                  # GOV-030 AF-17 B-1: the action taken (dump only; affect.log_actions)
            for c in CHANNELS:
                v = values.get(c, [None] * self.n)[i] if i < len(values.get(c, [])) else None
                if v is None or not math.isfinite(v):
                    continue
                row[c] = round(float(v), 6)
                self.sum[c] += v
                self.sq[c] += v * v
                self.cnt[c] += 1
                if ev:
                    e = self.ev.setdefault(ev, {})
                    e.setdefault(c, [0.0, 0])
                    e[c][0] += v
                    e[c][1] += 1
            if self._fh is not None:
                self._fh.write(json.dumps(row) + "\n")
        if self.calls % self.report_every == 0:
            line = self.summary_line()
            if self._fh is not None:
                self._fh.flush()
            self._reset()
            return line
        return None

    def summary(self) -> Dict:
        out = {"channels": {}, "events": {}}
        means = {}
        for c in CHANNELS:
            k = self.cnt[c]
            if k:
                m = self.sum[c] / k
                means[c] = m
                out["channels"][c] = {"mean": m, "sd": math.sqrt(max(0.0, self.sq[c] / k - m * m)), "n": k}
        for ev, chans in self.ev.items():
            out["events"][ev] = {c: {"mean": s / k, "n": k, "lift": (s / k) / means[c] if means.get(c) else None}
                                 for c, (s, k) in chans.items() if k}
        return out

    def summary_line(self) -> str:
        s = self.summary()
        ch = " ".join(f"{c}={v['mean']:.4g}+-{v['sd']:.3g}" for c, v in s["channels"].items())
        ev = " ".join(f"{e}[" + ",".join(f"{c}x{v['lift']:.2f}" for c, v in d.items() if v["lift"] is not None) + f"]n={max(v['n'] for v in d.values())}"
                      for e, d in sorted(s["events"].items()))
        return f"affect/appraisal: {ch} | {ev}".rstrip(" |")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
