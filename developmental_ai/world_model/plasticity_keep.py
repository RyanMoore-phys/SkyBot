"""Keeping the world model able to learn, for a whole life (GOV-024 item 5; RES-016; ASS-029 R4-5). Default OFF.

WHY. The end goal is a brain that learns forever across any environment (owner, 2026-11-06). Networks trained on one
task after another lose the ability to learn the next one (loss of plasticity: dormant units, collapsing feature rank,
growing weights; Dohare et al. 2024, Lyle et al. 2023, Kumar et al. 2023). The portability tours showed a pattern that
reads like it (ASS-029 Result 4, R4-5, H, untested): a toured brain stalls on FrozenLake at about 0.06 held-out error
where a fresh brain reaches 0.001, and ends worse than a fresh brain on four of six unseen games despite starting better.

WHAT EXISTS ALREADY (not duplicated here).
  - WP-9 `policy/adaptive_optim.PlasticityMonitor`: dormant units and a ReDo-style refresh, POLICY only.
  - GOV-020 E07 `world_model/experiments.py` 'plasticity': dormant-unit refresh in the RSSM's PRIOR network only, one
    experimental package at a time, screened within one game.
Neither measures or protects the encoder and decoder, where the FrozenLake plateau is (reconstruction).

THIS MODULE.
  measure(wm, obs, act, anchor=None)   EVALUATION ONLY, no gradient, no state change. On held-out sequences:
        dormant_frac         share of units (channels for convolutions) across every activation layer of the WHOLE world
                             model whose output hardly VARIES over the held-out inputs: its standard deviation, relative
                             to its layer's mean standard deviation, is <= tau (0.025, the tau of WP-9). Sokar et al.
                             use mean |activation|, which finds dead ReLUs but not this model's ELUs: an ELU stuck at
                             -0.63 has a large |activation| and carries nothing. A unit that does not vary carries no
                             information whatever its activation (contract F3 of the suite);
        dormant_by_layer     the same per layer;
        srank                effective rank of the encoder's embeddings: the smallest k whose top-k singular values hold
                             99 % of the sum (Kumar et al.); a falling srank is a narrowing representation;
        weight_rms           root mean square of the learner's weights; growth is a known plasticity loss;
        rel_dist_from_anchor ||theta - anchor|| / ||anchor|| when an anchor (a weight snapshot) is given; the harness
                             passes the weights at the START OF THE LEG, so it reads how far the leg moved them.
  PlasticityKeep(wm, cfg)              the REMEDIES, `world_model.plasticity_keep`, mode:
        off             no module (None), no keys: the model before this work, byte-identical.
        l2_init         regenerative regularisation (Kumar et al. 2023): + weight * sum (theta - theta0)^2 over the
                        learner's parameters, theta0 the weights as constructed. A weak, permanent pull toward a random
                        initialisation, which keeps units alive and weights small without forgetting by force.
        shrink_perturb  every `every` optimiser steps: theta <- alpha * theta + sigma * eps * std(theta0) per tensor
                        (Ash and Adams 2020), eps standard normal. Shrinks toward zero and re-injects initialisation-scale
                        noise. The Adam moments of the shrunk tensors are scaled by alpha (first) and alpha^2 (second),
                        so the step size stays matched to the shrunk weights.
  Both act only on the LEARNER's parameters (`WorldModel._optimization_groups()['learner']`), never on detached probes.
  Both are universal: they read no game, no task and no engine; they change how the model learns, not what it is paid.

NOT DONE HERE, ON PURPOSE. No mode is on by default; no default is changed; no schedule is tied to a change of game (the
brain is not told when the game changes: learned, not declared). Nothing is added to the checkpoint, so every saved brain
still resumes.

KNOWN LIMITS (independent review, 2026-11-06), recorded rather than hidden:
  - theta0 (fixed after a real tour showed the harm, see PlasticityKeep.__init__): it is now built under a FIXED seed by the
    model's own constructor and a fresh model starts AT it, so every launch and every relaunch has the same anchor, which
    is the brain's true initial weights. Arms with the module therefore start from a different (equally random) draw than
    arms without it. A growth changes shapes, so a grown brain gets a new anchor at the new size.
  - The shrink_perturb cadence counts applied steps since THIS process started (`steps` is not checkpointed), so a process
    that makes fewer than `every` steps never fires. `events` is reported, and the portability report marks an arm whose
    remedy never fired INVALID.
  - shrink_perturb also decays LayerNorm gains (init std 0, so no noise is added to them), which is part of the method.

Contracts: tests/world_model/_plasticity_keep_smoke.py.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

MODES = ("off", "l2_init", "shrink_perturb")
ACTS = (nn.ReLU, nn.GELU, nn.SiLU, nn.ELU, nn.LeakyReLU, nn.Tanh, nn.Mish)
TAU = 0.025


def parse(cfg: Optional[dict]) -> Optional[dict]:
    """The validated config, or None for off. Raises on anything unknown."""
    if not cfg:
        return None
    cfg = dict(cfg)
    mode = cfg.pop("mode", "off")
    if mode is False or mode is None:      # an unquoted `off` in YAML is the boolean False
        mode = "off"
    if mode not in MODES:
        raise ValueError(f"world_model.plasticity_keep.mode must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return None
    out = {"mode": mode,
           "weight": float(cfg.pop("weight", 1e-4)),
           "every": int(cfg.pop("every", 1000)),
           "alpha": float(cfg.pop("alpha", 0.99)),
           "sigma": float(cfg.pop("sigma", 0.01))}
    if cfg:
        raise ValueError(f"unknown world_model.plasticity_keep keys: {sorted(cfg)}")
    if not (math.isfinite(out["weight"]) and out["weight"] > 0):
        raise ValueError("plasticity_keep.weight must be finite and > 0")
    if out["every"] < 1:
        raise ValueError("plasticity_keep.every must be >= 1")
    if not (0.0 < out["alpha"] <= 1.0) or not (math.isfinite(out["sigma"]) and out["sigma"] >= 0.0):
        raise ValueError("plasticity_keep.alpha must be in (0, 1] and sigma >= 0")
    return out


ANCHOR_SEED = 20261106


def _anchor(wm: nn.Module) -> Dict[str, torch.Tensor]:
    """The weights `wm`'s own constructor produces under ANCHOR_SEED, whatever the global RNG. Built on a copy with no
    plasticity_keep (no recursion); the global RNG is forked, so the caller's random stream is unchanged."""
    kw = dict(getattr(wm, "init_kwargs", {}) or {})
    kw.pop("plasticity_keep", None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(ANCHOR_SEED)
        twin = type(wm)(**kw)
    return {n: p.detach().clone() for n, p in twin.named_parameters()}


class PlasticityKeep:
    def __init__(self, wm: nn.Module, cfg: dict):
        self.cfg = cfg
        self.mode = cfg["mode"]
        ids = {id(p) for p in wm._optimization_groups()["learner"]}
        self.names = [n for n, p in wm.named_parameters() if id(p) in ids and p.requires_grad]
        params = dict(wm.named_parameters())
        # THE ANCHOR IS THE SAME IN EVERY PROCESS (fixed 2026-11-06). theta0 was first this process's construction-time
        # draw, which depends on the run seed: the portability harness relaunches every leg with a new seed, so each leg
        # pulled toward a NEW random point. Measured on a real tour (cartpole -> frozenlake, seed 1): FrozenLake stopped
        # learning (0.0642 -> 0.0665, weights moved 0.33) where the control learned (0.0698 -> 0.0169, moved 0.18).
        # Now the anchor is the same architecture built by its own constructor under a FIXED seed (so every special
        # initialisation is kept), and a fresh model is set to it: theta0 IS the brain's initial weights in every launch,
        # and after a resume the loaded weights are pulled toward the init the brain really started from. A change of
        # shape (growth) builds a new anchor at the new shape.
        anchor = _anchor(wm)
        with torch.no_grad():
            for n in self.names:
                if n in anchor and anchor[n].shape == params[n].shape:
                    params[n].copy_(anchor[n].to(params[n].device, params[n].dtype))
        self.theta0 = {n: params[n].detach().clone() for n in self.names}
        self.init_std = {n: float(t.float().std()) if t.numel() > 1 else 0.0 for n, t in self.theta0.items()}
        self.steps = 0
        self.events = 0
        self.last: Dict[str, float] = {}
        self._gen = torch.Generator(device="cpu").manual_seed(20261106)

    def loss(self, wm: nn.Module) -> Optional[torch.Tensor]:
        """The l2_init term for this step, or None in other modes."""
        if self.mode != "l2_init":
            return None
        params = dict(wm.named_parameters())
        total = None
        for n in self.names:
            p = params.get(n)
            if p is None or p.shape != self.theta0[n].shape:
                continue
            if self.theta0[n].device != p.device:           # once, after the model moves to its device
                self.theta0[n] = self.theta0[n].to(p.device)
            t = ((p.float() - self.theta0[n].float()) ** 2).sum()
            total = t if total is None else total + t
        if total is None:
            return None
        self.last["l2_init_sq"] = total.detach()          # a tensor: no device sync on the training step
        return self.cfg["weight"] * total

    @torch.no_grad()
    def after_step(self, wm: nn.Module, optimizer) -> bool:
        """Called after every applied optimiser step. True when shrink-and-perturb fired."""
        self.steps += 1
        if self.mode != "shrink_perturb" or self.steps % self.cfg["every"]:
            return False
        a, s = self.cfg["alpha"], self.cfg["sigma"]
        params = dict(wm.named_parameters())
        for n in self.names:
            p = params.get(n)
            if p is None:
                continue
            p.mul_(a)
            if s > 0 and self.init_std[n] > 0:
                eps = torch.randn(p.shape, generator=self._gen).to(device=p.device, dtype=p.dtype)
                p.add_(eps, alpha=s * self.init_std[n])
            st = optimizer.state.get(p) if optimizer is not None else None
            if st:
                if "exp_avg" in st:
                    st["exp_avg"].mul_(a)
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"].mul_(a * a)
        self.events += 1
        self.last["shrink_perturb_events"] = float(self.events)
        return True


# ---------------------------------------------------------------- measurement (evaluation only)
def _srank(x: torch.Tensor, keep: float = 0.99) -> int:
    x = x.float().reshape(x.shape[0], -1)
    if x.shape[0] < 2:
        return 0
    s = torch.linalg.svdvals(x - x.mean(0, keepdim=True))
    if float(s.sum()) <= 0:
        return 0
    c = torch.cumsum(s, 0) / s.sum()
    return int((c < keep).sum().item()) + 1


@torch.no_grad()
def measure(wm: nn.Module, obs, act, anchor: Optional[Dict[str, torch.Tensor]] = None, tau: float = TAU) -> dict:
    """Plasticity readings of `wm` on held-out sequences obs [N, T, D], act [N, T, A]. No gradient, no state change:
    the model's train/eval mode is restored and nothing it holds is written."""
    dev = next(wm.parameters()).device
    o = torch.as_tensor(obs, device=dev, dtype=torch.float32)
    a = torch.as_tensor(act, device=dev, dtype=torch.float32)
    n, T = o.shape[:2]
    stats: Dict[str, list] = {}        # name -> [count, sum, sum of squares] per unit
    hooks = []
    for name, m in wm.named_modules():
        if isinstance(m, ACTS):
            def mk(nm):
                def h(_m, _i, out):
                    if not torch.is_tensor(out) or out.dim() < 2:
                        return
                    v = out.detach().float()
                    v = v.transpose(1, -1).reshape(-1, v.shape[1]) if v.dim() > 2 else v.reshape(-1, v.shape[-1])
                    acc = stats.setdefault(nm, [0, torch.zeros(v.shape[1], device=v.device),
                                                torch.zeros(v.shape[1], device=v.device)])
                    if acc[1].shape[0] != v.shape[1]:
                        return                  # a module reused at another width: keep its first width only
                    acc[0] += v.shape[0]
                    acc[1] += v.sum(0)
                    acc[2] += (v * v).sum(0)
                return h
            hooks.append(m.register_forward_hook(mk(name)))
    was = wm.training
    wm.eval()
    try:
        wm.compute_loss(o, a, torch.zeros(n, T, device=dev), torch.ones(n, T, device=dev))
        emb = wm.encoder(o.reshape(n * T, *o.shape[2:]))
    finally:
        for h in hooks:
            h.remove()
        wm.train(was)
    by_layer, dormant, units = {}, 0, 0
    for name, (cnt, sm, sq) in stats.items():
        if cnt < 2:
            continue
        mean = sm / cnt
        sd = (sq / cnt - mean * mean).clamp(min=0).sqrt()
        mask = (sd / (sd.mean() + 1e-8)) <= tau
        by_layer[name] = round(float(mask.float().mean()), 4)
        dormant += int(mask.sum())
        units += int(mask.numel())
    learner = {id(p) for p in wm._optimization_groups()["learner"]}
    named = [(k, p) for k, p in wm.named_parameters() if id(p) in learner]
    sq = sum(float((p.float() ** 2).sum()) for _, p in named)
    cnt = sum(p.numel() for _, p in named)
    out = {"dormant_frac": round(dormant / max(units, 1), 4), "dormant_units": dormant, "units": units,
           "dormant_by_layer": by_layer, "srank": _srank(emb if torch.is_tensor(emb) else emb[0]),
           "srank_of": int(min(emb.shape[0], emb.reshape(emb.shape[0], -1).shape[1])) if torch.is_tensor(emb) else None,
           "weight_rms": math.sqrt(sq / max(cnt, 1))}
    if anchor:
        num = den = 0.0
        for k, p in named:
            q = anchor.get(k)
            if q is not None and q.shape == p.shape:
                num += float(((p.float() - q.to(p.device).float()) ** 2).sum())
                den += float((q.float() ** 2).sum())
        out["rel_dist_from_anchor"] = math.sqrt(num / den) if den > 0 else None
    return out


def snapshot(wm: nn.Module) -> Dict[str, torch.Tensor]:
    """A CPU copy of the learner's weights, for `measure(anchor=...)`."""
    learner = {id(p) for p in wm._optimization_groups()["learner"]}
    return {k: p.detach().to("cpu").clone() for k, p in wm.named_parameters() if id(p) in learner}
