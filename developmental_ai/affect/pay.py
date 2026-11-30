"""RW-EMO: SkyBot's own emotion as reward (ADR-012 clause 16; GOV-030 step 2.5 AF-06r; owner's Q-3 answer 2026-11-11: "Have
SkyBot's own emotion signal become the reward"; ASS-038).

`affect.pay`, default OFF (enabled: false = nothing paid). Pay = sum over channels of weight x channel value, from the appraisal
channels `developmental_ai/affect/appraisal.py` already computes each step (so it needs `affect.appraisal: true`). Universal: the
channels read only SkyBot's own models.

THE DOCS' RULE: a channel pays only after it passes its validation on known truth (ADR-012 clause 16; GOV-030 section 9 Q-3 and
step 2.5; ASS-034 section 3). Read against ASS-034 Results 4 and 5:
  C  consequence (change of log v)   VALIDATED: P-AF07-4b met (1.000, by construction at a death) and, in hazard, C falls in the
                                     10 steps before a death (AUROC 0.71). It is a STATE difference already in plain form
                                     (log v' - log v, CLAUDE.md 4.3): 0 while the predicted life holds, a refund on recovery.
                                     It is the same quantity life_value pays as pain (IMP-44), so an arm pays ONE of them, never
                                     both (the `emo` arm pays C here with life_value.pain_weight 0, and keeps life_value's fear).
  S  surprise                        NOT for pay: P-AF07-1/-2 met, but those say S is HIGH at deaths and when stuck, so paying S
                                     would pay dying and being stuck; P-AF07-3 (caused happenings) NOT met; S is unvalenced.
  K  control                         NOT for pay: no validation prediction was scored, and the owner ruled out a drive on the
                                     level of agency (2026-11-04); its approved form is progress in control (RW-CTRL).
  N  novelty                         already paid as episodic novelty (or E3B); paying it again would double it.
  R  anticipation                    measured only (AF-16); its validation is open.
So the shipped weights pay C only. Another channel's weight must stay 0 unless `allow_unvalidated: true` is set on purpose (a
refusal at build time names the channel), so the rule cannot be bypassed by a typo in an overlay.

Effect counter: per channel, steps paid, sum paid.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

VALIDATED = ("C",)
CHANNELS = ("S", "K", "C", "N", "R")


class AppraisalPay:
    def __init__(self, weights: Optional[Dict[str, float]] = None, allow_unvalidated: bool = False):
        w = {c: float((weights or {}).get(c, 0.0) or 0.0) for c in CHANNELS}
        bad = sorted(k for k in (weights or {}) if k not in CHANNELS)
        if bad:
            raise ValueError(f"affect.pay.weights: unknown channel(s) {bad}; channels are {list(CHANNELS)}")
        unval = sorted(c for c, v in w.items() if v != 0.0 and c not in VALIDATED)
        if unval and not allow_unvalidated:
            raise ValueError(f"affect.pay: channel(s) {unval} have not passed validation (ASS-034; ADR-012 clause 16) and may not "
                             f"pay; set affect.pay.allow_unvalidated: true to do it on purpose")
        self.w = w
        self.stats = {c: {"steps": 0, "sum": 0.0} for c in CHANNELS}

    def pay(self, values: Dict[str, List[Optional[float]]], n: int) -> List[float]:
        """Per stream, sum of weight x value over the channels with a nonzero weight and a finite value (None = not read = 0)."""
        out = [0.0] * n
        for c, wc in self.w.items():
            if wc == 0.0:
                continue
            vals = values.get(c) or []
            for i in range(n):
                v = vals[i] if i < len(vals) else None
                if v is None or not math.isfinite(v):
                    continue
                p = wc * float(v)
                out[i] += p
                self.stats[c]["steps"] += 1
                self.stats[c]["sum"] += p
        return out

    def summary_line(self) -> str:
        return " ".join(f"{c}:w={self.w[c]:g},n={s['steps']},sum={s['sum']:+.4f}" for c, s in self.stats.items() if self.w[c])
