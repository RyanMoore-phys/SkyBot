"""WP-22 (GOV-019 section 4, ADR-009, RES-011 4.1): a latent-prediction target (JEPA-style) inside the RSSM. BUILT, UNTESTED.
Default OFF: `world_model.latent_target` absent or `mode: off` builds no module, no keys and no extra computation.

THE IDEA. The world model is paid for predicting a REPRESENTATION of the future frame, from its own rolled-forward prior with the actions
actually taken, instead of (or beside) painting pixels. The target is the embedding of the future frame under a slowly moving average of the
encoder (BYOL / I-JEPA style), with no gradient; nothing about it says what to represent (learned, not declared).

    online embedding     e_t   = encoder(o_t)                         (the vector the posterior reads; width encoder.vec_dim = D)
    target embedding     e'_t  = LayerNorm( encoder_ema(o_t) )         no gradient;  xi <- m xi + (1 - m) theta  after every optimiser step
    prediction           e^_{t+k} = P( [h, z] of the PRIOR rolled k steps from the posterior state s_t with a_t .. a_{t+k-1} )
    L_pred = mean over horizons k of  0.5 * Σ_d ( e^_{t+k,d} - e'_{t+k,d} )^2          (a sum over D, like the pixel sum: the KL then prices it)
    anti-collapse (VICReg form, on LayerNorm(e)):  L_var = mean_d relu( gamma - std_batch(e_d) );  L_cov = Σ_{d != d'} Cov(e)_{dd'}^2 / D
    total added    = weight * ( L_pred + var_weight * L_var + cov_weight * L_cov )

MODES (each its own pilot arm, ADR-009 5; the owner's aim, 2026-10-29, is `free`):
    aux    the pixel loss is unchanged; the term above is added.
    lead   the pixel loss is multiplied by `pixel_weight` (< 1); the decoder still shapes the latent at that weight.
    free   nothing in the training signal comes from reconstructing pixels: the decoder reads a DETACHED latent (a probe that is still trained,
           so open-loop error, the viewer and the pixel tests keep working) and the pixel loss reaches no other parameter.
`anticollapse: false` is the FALSIFIER arm (run in the pilot, never in an A/B): without the guard, `free` is expected to collapse.

COLLAPSE IS DETECTED, NOT ASSUMED AWAY. `last` carries the embedding's mean per-dimension standard deviation and its effective rank
(exp of the entropy of the normalised singular values of the batch embedding; every 10th call). Escape (CLAUDE.md 4.1): nothing here gates
anything; a collapsed run ends in the stage record as a collapse.

NOT COMBINED with the predictive-coding core in one arm (ADR-009 3). Growth refuses it (the predictor reads the latent width). A stored world
model without these keys is a key mismatch at resume, as for WP-19.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("off", "aux", "lead", "free")
DEFAULTS = {"mode": "off", "horizons": [1, 4, 16], "ema": 0.996, "weight": 1.0, "var_weight": 1.0, "cov_weight": 0.05,
            "var_floor": 0.5, "pixel_weight": 1.0, "anticollapse": True, "predictor_hidden": 256,
            # ASS-023 Amendment 8, falsifier and control arms ONLY, never in an A/B. target_grad: the target is the online embedding WITH its
            # gradient, removing the stop-gradient the literature names as the protection. constant_target: the target is all zeros, a positive
            # control that the rank measure can read a collapse at all.
            "target_grad": False, "constant_target": False}


def parse(cfg: Optional[dict]) -> Optional[dict]:
    """Validate a `latent_target` block. Returns None for off/absent (no module is built), else the block with defaults filled in."""
    if not cfg:
        return None
    c = dict(DEFAULTS)
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"latent_target: unknown key(s) {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    c.update(cfg)
    if c["mode"] is False or c["mode"] is None:        # YAML 1.1 reads an unquoted `off` as the boolean False: that IS off
        c["mode"] = "off"
    if c["mode"] not in MODES:
        raise ValueError(f"latent_target.mode must be one of {MODES}, got {c['mode']!r}")
    if c["mode"] == "off":
        return None
    hz = [int(k) for k in c["horizons"]]
    if not hz or min(hz) < 1:
        raise ValueError("latent_target.horizons must be a non-empty list of integers >= 1")
    c["horizons"] = sorted(set(hz))
    if not (0.0 <= float(c["ema"]) < 1.0):
        raise ValueError("latent_target.ema must be in [0, 1)")
    for k in ("weight", "var_weight", "cov_weight", "var_floor"):
        if float(c[k]) < 0.0:
            raise ValueError(f"latent_target.{k} must be >= 0")
    if not (0.0 <= float(c["pixel_weight"]) <= 1.0):
        raise ValueError("latent_target.pixel_weight must be in [0, 1]")
    if int(c["predictor_hidden"]) < 1:
        raise ValueError("latent_target.predictor_hidden must be >= 1")
    c["anticollapse"] = bool(c["anticollapse"])
    c["target_grad"], c["constant_target"] = bool(c["target_grad"]), bool(c["constant_target"])
    if c["target_grad"] and c["constant_target"]:
        raise ValueError("latent_target: target_grad and constant_target are separate arms")
    return c


def effective_rank(x: torch.Tensor) -> float:
    """exp(entropy of the normalised singular values) of the centred batch x [N, D]: ~D for a spread embedding, ~1 for a collapsed one."""
    x = x.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 1.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()))


class LatentTarget(nn.Module):
    def __init__(self, encoder: nn.Module, latent_dim: int, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.horizons: List[int] = list(cfg["horizons"])
        self.ema = float(cfg["ema"])
        self.weight = float(cfg["weight"])
        self.var_weight = float(cfg["var_weight"])
        self.cov_weight = float(cfg["cov_weight"])
        self.var_floor = float(cfg["var_floor"])
        self.pixel_weight = float(cfg["pixel_weight"])
        self.anticollapse = bool(cfg["anticollapse"])
        self.target_grad = bool(cfg.get("target_grad", False))
        self.constant_target = bool(cfg.get("constant_target", False))
        self.D = int(encoder.vec_dim)
        self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()
        hid = int(cfg["predictor_hidden"])
        self.predictor = nn.Sequential(nn.Linear(latent_dim, hid), nn.LayerNorm(hid), nn.ELU(), nn.Linear(hid, self.D))
        self.last: Dict[str, torch.Tensor] = {}
        self._calls = 0

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()               # the target encoder is never in training mode
        return self

    @property
    def decoder_detached(self) -> bool:
        return self.mode == "free"

    @property
    def pixel_scale(self) -> float:
        """Multiplier on the pixel loss: `pixel_weight` in lead; 1.0 otherwise (in `free` the decoder still trains, on a detached latent)."""
        return self.pixel_weight if self.mode == "lead" else 1.0

    @torch.no_grad()
    def update_ema(self, online_encoder: nn.Module) -> None:
        """xi <- m xi + (1 - m) theta for parameters; buffers are copied. Call after a FINITE optimiser step."""
        for pt, po in zip(self.target_encoder.parameters(), online_encoder.parameters()):
            pt.mul_(self.ema).add_(po.detach(), alpha=1.0 - self.ema)
        for bt, bo in zip(self.target_encoder.buffers(), online_encoder.buffers()):
            bt.copy_(bo)

    def _anticollapse(self, e: torch.Tensor):
        """VICReg-form guard on LayerNorm(e) [N, D]: returns (variance term, covariance term), computed in fp32."""
        z = F.layer_norm(e.float(), (self.D,))
        n = z.shape[0]
        zc = z - z.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.pow(2).sum(dim=0) / max(1, n - 1) + 1e-4)
        l_var = F.relu(self.var_floor - std).mean()
        cov = (zc.t() @ zc) / max(1, n - 1)
        off = cov - torch.diag(torch.diag(cov))
        l_cov = off.pow(2).sum() / self.D
        return l_var, l_cov, std

    def loss(self, rssm, states: Dict[str, torch.Tensor], infos: Dict[str, torch.Tensor],
             observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """The total this package adds to the world-model loss (already multiplied by `weight`). `states` and `infos` are observe_sequence's;
        `actions` is the caller's UNSHIFTED tensor (actions[:, t] carries o_t to o_{t+1}, the same pairing the horizon term uses)."""
        B, T, _ = states["h"].shape
        D = self.D
        with torch.no_grad():
            tgt = F.layer_norm(self.target_encoder(observations.reshape(B * T, -1)).float(), (D,)).view(B, T, D)
        online = infos["embed"][..., :D]
        if self.target_grad:
            tgt = F.layer_norm(online.float(), (D,))
        elif self.constant_target:
            tgt = torch.zeros_like(tgt)
        l_pred, n_h = observations.new_zeros(()).float(), 0
        for k in self.horizons:
            if T <= k:
                continue
            idx = torch.tensor(list(range(0, T - k, k)), device=states["h"].device)
            st = {"h": states["h"][:, idx].reshape(-1, states["h"].shape[-1]),
                  "z": states["z"][:, idx].reshape(-1, states["z"].shape[-1])}
            for j in range(k):
                st = rssm.imagine_step(st, actions[:, idx + j].reshape(-1, actions.shape[-1]))
            pred = self.predictor(torch.cat([st["h"], st["z"]], dim=-1)).float()
            tk = tgt[:, idx + k].reshape(-1, D)
            l_pred = l_pred + 0.5 * (pred - tk).pow(2).sum(dim=-1).mean()
            n_h += 1
        if n_h:
            l_pred = l_pred / n_h
        total = l_pred
        flat = online.reshape(B * T, D)
        l_var = l_cov = flat.new_zeros(()).float()
        if self.anticollapse:
            l_var, l_cov, std = self._anticollapse(flat)
            total = total + self.var_weight * l_var + self.cov_weight * l_cov
        self._calls += 1
        with torch.no_grad():
            zc = F.layer_norm(flat.detach().float(), (D,))
            self.last = {"lt_pred": l_pred.detach(), "lt_var": l_var.detach(), "lt_cov": l_cov.detach(),
                         "lt_std": zc.std(dim=0).mean()}
            if self._calls % 10 == 1:
                self.last["lt_rank"] = torch.tensor(effective_rank(zc), device=zc.device)
        return self.weight * total
