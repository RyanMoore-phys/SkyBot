"""WP-35 (GOV-021, RES-013 section 1, RES-012 LAT-01): the price of a nat in the world model's KL. BUILT, UNTESTED ON `main`.
Default OFF: `world_model.rate` absent or `mode: off` builds no module, no keys and no extra computation.

WHY. compute_kl_loss takes a MEAN over the S categoricals and compute_loss multiplies it by 0.3, while reconstruction is a SUM over the
pixel values. At tiny size one nat of frame information therefore costs 0.3 * 1.0 / 16 = 0.019 on the dynamics term and 0.0019 on the
representation term; DreamerV3's official code charges 1.0 and 0.1. Reconstruction is about 99.5 % of the total. That is a reading from the
weights, not a measurement of the gradient, and this module exists so it can be tested (ASS-027 P-35a to P-35e).

THE FORM. Per frame, summed over categoricals, with a per-frame floor on BOTH terms as DreamerV3 does (RES-011 section 9c):
    L_KL = dyn_scale * max(free_nats, Σ_i KL_i(sg q ‖ p)) + rep_scale * max(free_nats, Σ_i KL_i(q ‖ sg p))

MODES.  fixed   dyn_scale and rep_scale as given.
        target  a bounded controller on rep_scale only, toward `target_nats` of raw KL per frame:
                    log rep_scale += eta * clip( log(raw_KL / target_nats), -clip, clip ),   rep_scale in [lo, hi]

ESCAPE (CLAUDE.md 4.1). The controller moves both ways from either bound, so neither bound is a latch: a collapse (raw KL under target)
lowers the price until it re-opens. It only ever scales a loss; it gates nothing.

NOT COMBINED with the WP-21 KL options, the predictive-coding core or an `experimental` package in one arm (ADR-009 3). Growth refuses it by
name until growth has been shown to preserve it. The unclamped horizon term is left exactly as it is: one difference.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

MODES = ("off", "fixed", "target")
DEFAULTS = {"mode": "off", "dyn_scale": 1.0, "rep_scale": 0.1, "free_nats": 1.0, "target_nats": 8.0, "eta": 0.01, "clip": 0.1,
            "lo": 0.001, "hi": 10.0}


def parse(cfg: Optional[dict]) -> Optional[dict]:
    """Validate a `rate` block. Returns None for off/absent (no module is built), else the block with defaults filled in."""
    if not cfg:
        return None
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"rate: unknown key(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    c = dict(DEFAULTS)
    c.update(cfg)
    if c["mode"] is False or c["mode"] is None:        # YAML 1.1 reads an unquoted `off` as the boolean False: that IS off
        c["mode"] = "off"
    if c["mode"] not in MODES:
        raise ValueError(f"rate.mode must be one of {MODES}, got {c['mode']!r}")
    if c["mode"] == "off":
        return None
    for k in ("dyn_scale", "rep_scale", "target_nats", "eta", "clip", "lo", "hi"):
        if not math.isfinite(float(c[k])) or float(c[k]) <= 0.0:
            raise ValueError(f"rate.{k} must be finite and positive")
    if not math.isfinite(float(c["free_nats"])) or float(c["free_nats"]) < 0.0:
        raise ValueError("rate.free_nats must be finite and >= 0")
    if float(c["lo"]) >= float(c["hi"]):
        raise ValueError("rate.lo must be below rate.hi")
    if c["mode"] == "target" and not float(c["lo"]) <= float(c["rep_scale"]) <= float(c["hi"]):
        raise ValueError("rate.rep_scale must start inside [lo, hi]")
    return c


class RateControl(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.dyn_scale = float(cfg["dyn_scale"])
        self.free_nats = float(cfg["free_nats"])
        self.register_buffer("rep_scale", torch.tensor(float(cfg["rep_scale"]), dtype=torch.float32))
        self.last: Dict[str, torch.Tensor] = {}
        self._raw: Optional[float] = None

    def kl(self, prior_logits: torch.Tensor, posterior_logits: torch.Tensor, categorical, S: int, C: int) -> torch.Tensor:
        """The weighted KL term, in nats per frame. Inputs are (N, S * C); computed in fp32 by the caller's island."""
        b = prior_logits.shape[0]
        pri = categorical.mixed_probs(prior_logits.view(b, S, C))
        pos = categorical.mixed_probs(posterior_logits.view(b, S, C))
        eps = 0.0 if getattr(categorical, "unimix", 0.0) > 0.0 else 1e-8
        lp, lq = torch.log(pri + eps), torch.log(pos + eps)
        dyn_f = (pos.detach() * (lq.detach() - lp)).sum(dim=(-1, -2))      # (N,)  KL(sg[q] ‖ p), summed over categoricals
        rep_f = (pos * (lq - lp.detach())).sum(dim=(-1, -2))               # (N,)  KL(q ‖ sg[p])
        dyn = torch.clamp(dyn_f, min=self.free_nats).mean()
        rep = torch.clamp(rep_f, min=self.free_nats).mean()
        raw = rep_f.detach().mean()
        self._raw = float(raw)
        scale = self.rep_scale.detach().to(rep.dtype)
        self.last = {"rate_raw_kl": raw, "rate_dyn": dyn.detach(), "rate_rep": rep.detach(), "rate_rep_scale": scale}
        return self.dyn_scale * dyn + scale * rep

    @torch.no_grad()
    def update(self) -> None:
        """After a FINITE optimiser step. Mode `target` moves the price; `fixed` does nothing."""
        if self.mode != "target" or self._raw is None or not math.isfinite(self._raw):
            return
        c = self.cfg
        step = float(c["eta"]) * max(-float(c["clip"]), min(float(c["clip"]), math.log(max(self._raw, 1e-6) / float(c["target_nats"]))))
        self.rep_scale.mul_(math.exp(step)).clamp_(float(c["lo"]), float(c["hi"]))
