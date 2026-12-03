"""WP-28 (GOV-019 section 6, ADR-009 clause 9, RES-011 7a): CONFIDENCE SCORES ABOUT THE WORLD MODEL'S OWN PREDICTIONS, AS OUTPUTS ONLY. BUILT, UNTESTED.
Default OFF: `world_model.confidence` absent or `mode: off` builds no module, no keys and no extra computation.

OWNER DECISION (2026-10-29). Keep the confidence scores; ignore the policy gate, the safety trigger and the imagined-reward penalty. So this module is a
MEASURING INSTRUMENT: nothing in the policy, the curiosity, the reward, the dream training or the replay reads it, and it feeds nothing back into the model it
describes. ADR-009 clause 9: using a score to gate, discount or penalise anything requires a superseding record.

TWO READOUTS (modes `ens`, `err`, `both`):

    (a) ENSEMBLE DISAGREEMENT  ("the model does not know": epistemic)
        K extra prior heads  p_k(z | sg[h]) , each trained like the prior (KL( sg[q] || p_k ), no floor) on its own random `bootstrap` fraction of the
        (window, step) rows, so the heads differ.
        u_ens(t) = mean over the categoricals of the mean over head pairs (j, k) of  JS( p_j , p_k )                          (nats; 0 = all heads agree)
    (b) LEARNED ERROR HEAD  ("I expect to be this wrong here")
        c(t) = MLP( sg[h_t] )  predicts  log( e(t) + err_floor ),   e(t) = sg[ KL( q_t || p_t ) ]  summed over the categoricals (nats per frame, the
        realised one-step prior error);   u_err(t) = exp( c(t) ).

STOP-GRADIENT EVERYWHERE. The heads read sg[h]; the targets are sg[q] and sg[e]; so no confidence loss reaches the encoder, GRU, prior, posterior, decoder or any
other head, and the model trains exactly as it would without this module (asserted, parameter by parameter, by the suite). The module's own parameters are the
only ones its loss moves.

WHERE THE SCORES APPEAR. In the training metrics (cf_* keys: mean and 90th percentile of each score, the realised error, both losses) and, on demand, from
`WorldModel.confidence_scores(h)`. They are NOT computed in the acting path (observe_sequence): nothing reads them there, and the acting loop is cost-limited.

HOW THEY ARE JUDGED. tools/wm_calibration.py `confidence_quality` (ASS-023 2.3, measure C7): rank correlation of each score with the realised one-step error and
with the realised k-step drift, AUROC for flagging the worst quarter of steps, the shift ratio (mean score on held-out windows / on training windows), and the
reliability (ECE) of the ensemble-mean prior against the single prior. Reported, never gated. No stage 2: it changes nothing the policy sees.

Growth refuses it (the heads read the deterministic width). A stored world model without these keys is a key mismatch at resume.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("off", "ens", "err", "both")
DEFAULTS = {"mode": "off", "heads": 4, "bootstrap": 0.5, "hidden": 128, "weight": 1.0, "err_floor": 1e-3}


def parse(cfg: Optional[dict]) -> Optional[dict]:
    """Validate a `confidence` block. None for off/absent (no module is built), else the block with defaults filled in."""
    if not cfg:
        return None
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"confidence: unknown key(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    c = dict(DEFAULTS)
    c.update(cfg)
    if c["mode"] is False or c["mode"] is None:         # YAML 1.1 reads an unquoted `off` as the boolean False: that IS off
        c["mode"] = "off"
    if c["mode"] not in MODES:
        raise ValueError(f"confidence.mode must be one of {MODES}, got {c['mode']!r}")
    if c["mode"] == "off":
        return None
    if int(c["heads"]) < 2:
        raise ValueError("confidence.heads must be >= 2 (disagreement needs at least two heads)")
    c["heads"] = int(c["heads"])
    if not (0.0 < float(c["bootstrap"]) <= 1.0):
        raise ValueError("confidence.bootstrap must be in (0, 1]")
    if int(c["hidden"]) < 1:
        raise ValueError("confidence.hidden must be >= 1")
    if float(c["weight"]) < 0.0:
        raise ValueError("confidence.weight must be >= 0")
    if float(c["err_floor"]) <= 0.0:
        raise ValueError("confidence.err_floor must be > 0")
    return c


def js_disagreement(probs: torch.Tensor) -> torch.Tensor:
    """Mean pairwise Jensen-Shannon divergence between K heads, averaged over the categoricals: probs [K, N, S, C] -> [N] (nats)."""
    K = probs.shape[0]
    eps = 1e-8
    tot, n = probs.new_zeros(probs.shape[1]), 0
    for j in range(K):
        for k in range(j + 1, K):
            pj, pk = probs[j], probs[k]
            m = 0.5 * (pj + pk)
            kl_jm = (pj * (torch.log(pj + eps) - torch.log(m + eps))).sum(-1)
            kl_km = (pk * (torch.log(pk + eps) - torch.log(m + eps))).sum(-1)
            tot = tot + (0.5 * (kl_jm + kl_km)).mean(dim=-1)
            n += 1
    return tot / max(1, n)


def _mlp(i: int, hid: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, hid), nn.LayerNorm(hid), nn.ELU(), nn.Linear(hid, o))


class Confidence(nn.Module):
    def __init__(self, deter: int, stoch: int, classes: int, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.K = int(cfg["heads"])
        self.bootstrap = float(cfg["bootstrap"])
        self.weight = float(cfg["weight"])
        self.err_floor = float(cfg["err_floor"])
        self.H, self.S, self.C = int(deter), int(stoch), int(classes)
        hid = int(cfg["hidden"])
        self.has_ens = self.mode in ("ens", "both")
        self.has_err = self.mode in ("err", "both")
        self.heads = nn.ModuleList([_mlp(self.H, hid, self.S * self.C) for _ in range(self.K)]) if self.has_ens else None
        self.err = _mlp(self.H, hid, 1) if self.has_err else None
        self.last: Dict[str, torch.Tensor] = {}
        self._calls = 0
        self._gens: Dict[str, torch.Generator] = {}

    # ------------------------------------------------------------ pure readouts (also used by the pilot)
    def head_probs(self, h: torch.Tensor) -> torch.Tensor:
        """The K ensemble heads' categorical probabilities for h [N, H]: [K, N, S, C]."""
        return torch.stack([F.softmax(hd(h).float().view(-1, self.S, self.C), dim=-1) for hd in self.heads], dim=0)

    def scores(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Confidence scores for h [N, H], no gradient: u_ens [N] (nats), u_err [N] (nats per frame), and the ensemble-mean prior [N, S, C]."""
        out: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            h = h.detach()
            if self.has_ens:
                pr = self.head_probs(h)
                out["u_ens"] = js_disagreement(pr)
                out["p_ens_mean"] = pr.mean(dim=0)
            if self.has_err:
                out["u_err"] = torch.exp(self.err(h).float().squeeze(-1).clamp(-10.0, 10.0))
        return out

    def _masks(self, B: int, T: int, device) -> torch.Tensor:
        """[K, B, T] bootstrap masks from the module's OWN generator (the global RNG stream is never touched)."""
        key = str(device)
        if key not in self._gens:
            g = torch.Generator(device=device)
            g.manual_seed(7919)
            self._gens[key] = g
        return (torch.rand(self.K, B, T, device=device, generator=self._gens[key]) < self.bootstrap).float()

    @staticmethod
    def _kl_frame(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """KL(q || p) summed over the categoricals: q, p [..., S, C] -> [...] (nats per frame)."""
        return (q * (torch.log(q + 1e-8) - torch.log(p + 1e-8))).sum(dim=(-1, -2))

    # ------------------------------------------------------------ training
    def err_loss(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """The error head's loss: squared error of c(h) against log(e + err_floor), e the realised one-step error (pure on tensors; h and e detached)."""
        c = self.err(h.detach()).float().squeeze(-1)
        return (c - torch.log(e.detach().float() + self.err_floor)).pow(2).mean()

    def loss(self, states: Dict[str, torch.Tensor], infos: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Both readouts' losses (weighted). Every input is detached: the only parameters this moves are its own."""
        B, T, _ = states["h"].shape
        S, C = self.S, self.C
        h = states["h"].detach()[:, 1:]                                    # t >= 1 (t = 0 starts from the zero state)
        q = F.softmax(infos["posterior_logits"].detach().float().view(B, T, S, C), dim=-1)[:, 1:]
        p = F.softmax(infos["prior_logits"].detach().float().view(B, T, S, C), dim=-1)[:, 1:]
        e = self._kl_frame(q, p)                                           # [B, T-1] the realised one-step error
        total = h.new_zeros(()).float()
        stats: Dict[str, torch.Tensor] = {"cf_e_mean": e.mean().detach()}
        if self.has_ens:
            m = self._masks(B, T, h.device)[:, :, 1:]
            l_ens = h.new_zeros(()).float()
            pks = []
            for k, head in enumerate(self.heads):
                pk = F.softmax(head(h).float().view(B, T - 1, S, C), dim=-1)
                kl = self._kl_frame(q, pk)
                l_ens = l_ens + (m[k] * kl).sum() / m[k].sum().clamp(min=1.0)
                pks.append(pk.detach().reshape(-1, S, C))
            l_ens = l_ens / self.K
            total = total + l_ens
            with torch.no_grad():
                u_ens = js_disagreement(torch.stack(pks, dim=0))
            stats.update({"cf_ens_loss": l_ens.detach(), "cf_u_ens": u_ens.mean(), "cf_u_ens_p90": torch.quantile(u_ens, 0.9)})
        if self.has_err:
            l_err = self.err_loss(h, e)
            total = total + l_err
            with torch.no_grad():
                u = torch.exp(self.err(h).float().squeeze(-1).clamp(-10.0, 10.0))
            stats.update({"cf_err_loss": l_err.detach(), "cf_u_err": u.mean(), "cf_u_err_p90": torch.quantile(u.reshape(-1), 0.9)})
        self._calls += 1
        self.last = stats
        return self.weight * total
