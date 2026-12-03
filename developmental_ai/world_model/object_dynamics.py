"""GOV-026 OC-1: object-centric dynamics ALONGSIDE the RSSM latent. Default OFF (`world_model.object_dynamics.enabled`).

WHAT IT IS. The RSSM's latent (h, z) keeps the scene and its uncertainty; the slots (world_model/../slots/attention.py, SAVi-style,
decoding optical flow, so an object is what moves together) carry individual things. This module predicts how each slot changes:

    S_hat(t+1) = S(t) + f( S(t), h(t), a(t) )

a small transformer over K slot tokens, one CONTEXT token from the RSSM's deterministic state h(t) and one ACTION token; relational
attention between slots is where interactions live (SOLD, Mosbach et al. ICML 2025; SlotFormer, Wu et al. ICLR 2023). It is
deterministic: the stochastic part of the future stays in the RSSM latent, which is why both are kept (SOLD has slots only and
struggles on simple control such as Cartpole). The last layer starts at zero, so the module starts as "objects do not change".

THE LOSS (SOLD's hybrid, in this model's own target space):
    slot term  || S_hat(t+1) - sg(S(t+1)) ||^2 / sg(var(S(t+1)))     the predicted slots against the slots inferred from frame t+1
    flow term  the flow decoded from S_hat(t+1), scored photometrically on frames t+1 -> t+2     (what the predicted objects explain)
Reported, never trained on: the same slot error for "copy" (S_hat = S(t)), so `od_vs_copy` < 1 means the dynamics beat no-change.

TWO MODES.
    probe (default)  every input is detached (slots, h) and the flow decoder is applied with detached weights; the module is its
                     own clipping group (`WorldModel._optimization_groups`). Nothing it learns reaches the slots, the RSSM or the
                     learner's clip factor, so with it ON the rest of the world model learns exactly what it learns with it OFF
                     (tests/world_model/_object_dynamics_smoke.py, contract C). Pure measurement of how predictable the objects are.
    joint            SOLD's choice: gradients reach the slot encoder and decoder too (the RSSM context stays detached); a learning
                     change, judged by A/B only.

NOT HERE (GOV-026 later phases): slots seeded from the mover residual in training; slots read by the policy or by imagination;
the latent reading the slots. Each is its own switch.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DEFAULTS = {"enabled": False, "mode": "probe", "d_model": 128, "layers": 2, "heads": 4, "ff": 256, "weight": 1.0, "flow_weight": 1.0}


def parse(cfg: Optional[dict]) -> Optional[Dict[str, Any]]:
    """None (off) or a complete config. A mapping that is not off must say enabled: true."""
    if not cfg:
        return None
    c = dict(DEFAULTS, **dict(cfg))
    if not bool(c.get("enabled")):
        return None
    if c["mode"] not in ("probe", "joint"):
        raise ValueError(f"world_model.object_dynamics.mode must be probe or joint, not {c['mode']!r}")
    return c


class ObjectDynamics(nn.Module):
    def __init__(self, slot_dim: int, deter_dim: int, action_dim: int, d_model: int = 128, layers: int = 2, heads: int = 4,
                 ff: int = 256, mode: str = "probe", weight: float = 1.0, flow_weight: float = 1.0, **_ignored):
        super().__init__()
        self.mode, self.weight, self.flow_weight = str(mode), float(weight), float(flow_weight)
        self.slot_in = nn.Linear(slot_dim, d_model)
        self.ctx_in = nn.Linear(deter_dim, d_model)
        self.act_in = nn.Linear(action_dim, d_model)
        self.type_emb = nn.Parameter(torch.zeros(3, d_model))          # slot / context / action
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, slot_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.last: Dict[str, float] = {}
        self.calls = 0
        self.log_every = 200

    @property
    def probe(self) -> bool:
        return self.mode == "probe"

    def forward(self, slots: torch.Tensor, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """slots (B, K, D), h (B, H), action (B, A) -> predicted next slots (B, K, D)."""
        k = slots.shape[1]
        tok = torch.cat([self.slot_in(slots) + self.type_emb[0],
                         (self.ctx_in(h) + self.type_emb[1]).unsqueeze(1),
                         (self.act_in(action) + self.type_emb[2]).unsqueeze(1)], dim=1)
        y = self.body(tok)
        return slots + self.out(y[:, :k])

    def loss(self, slot_seq, h_seq, act_seq, decode_flow, photometric_next, pair_mask=None):
        """slot_seq (B, T, K, D) inferred slots; h_seq (B, T, H); act_seq (B, T, A) with act_seq[:, t] the action that drives
        t -> t+1; decode_flow(slots, detached) -> flow (B, 2, s, s); photometric_next(t, flow) -> per-pixel error for frames
        t+1 -> t+2 (None when t+2 is past the window). Returns (loss, metrics).

        pair_mask (B, T-1) or None (GOV-029 PR-5, MEM-1b): weight 1 where slots t and t+1 belong to one episode, 0 where the pair
        straddles an episode start; a masked pair adds nothing. None = every pair, the arithmetic of before (bit-identical)."""
        T = slot_seq.shape[1]
        if T < 2:
            z = slot_seq.new_zeros(())
            return z, {}
        src = slot_seq.detach() if self.probe else slot_seq
        h = h_seq.detach()                                          # the latent is read, never shaped, in every mode
        slot_terms, copy_terms, flow_terms = [], [], []
        for t in range(T - 1):
            w = None
            if pair_mask is not None:
                w = pair_mask[:, t].to(slot_seq.dtype)
                if float(w.sum()) <= 0:
                    continue
            tgt = slot_seq[:, t + 1].detach()
            # the normaliser reads only the pairs that count: a masked row's target (a dead life's last slots) must not set it
            var = (tgt if w is None else tgt[w > 0]).var().detach().clamp(min=1e-6)
            pred = self(src[:, t], h[:, t], act_seq[:, t].detach())
            if w is None:
                slot_terms.append(((pred - tgt) ** 2).mean() / var)
                with torch.no_grad():
                    copy_terms.append(((slot_seq[:, t].detach() - tgt) ** 2).mean() / var)
            else:
                slot_terms.append((((pred - tgt) ** 2).flatten(1).mean(1) * w).sum() / w.sum() / var)
                with torch.no_grad():
                    copy_terms.append((((slot_seq[:, t].detach() - tgt) ** 2).flatten(1).mean(1) * w).sum() / w.sum() / var)
            if self.flow_weight > 0:
                err = photometric_next(t, decode_flow(pred, self.probe))
                if err is not None:
                    flow_terms.append(err)
        if not slot_terms:                                            # every pair straddled an episode start
            return slot_seq.new_zeros(()), {}
        slot_l = torch.stack(slot_terms).mean()
        copy_l = torch.stack(copy_terms).mean()
        flow_l = torch.stack(flow_terms).mean() if flow_terms else slot_l.new_zeros(())
        loss = self.weight * (slot_l + self.flow_weight * flow_l)
        self.last = {"od_slot": float(slot_l.detach()), "od_copy": float(copy_l), "od_flow": float(flow_l.detach()),
                     "od_vs_copy": float(slot_l.detach() / copy_l.clamp(min=1e-9))}
        self.calls += 1
        if self.calls % self.log_every == 0:             # the live trainer prints few world-model numbers; the dry-run check reads this
            logger.info("object dynamics: updates %d mode %s od_vs_copy %.4f od_slot %.5f od_copy %.5f od_flow %.5f", self.calls,
                        self.mode, self.last["od_vs_copy"], self.last["od_slot"], self.last["od_copy"], self.last["od_flow"])
        return loss, dict(self.last)


def slot_usage(attn: torch.Tensor) -> Dict[str, float]:
    """attn (B, K, N), each cell's assignment over slots. How many slots claim at least 5 % of the map, and how peaked each slot's
    claim is (1 = one cell, 0 = uniform), averaged: a quick read on whether slots bind regions at all (GOV-026 measurement M-1)."""
    with torch.no_grad():
        share = attn.mean(-1)                                       # (B, K)
        used = (share > 0.05).float().sum(-1).mean()
        p = attn / attn.sum(-1, keepdim=True).clamp(min=1e-9)
        ent = -(p * p.clamp(min=1e-9).log()).sum(-1)                # (B, K)
        n = attn.shape[-1]
        peak = (1.0 - ent / torch.log(torch.tensor(float(n)))).mean()
    return {"slots_used": float(used), "slot_peak": float(peak)}
