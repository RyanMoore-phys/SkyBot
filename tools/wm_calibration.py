#!/usr/bin/env python3
"""Calibration and sampling-mode measurements of the world model (ASS-023 section 2.3, RES-011 section 3.1, GOV-019 WP-21 step 0).

WHY. The open-loop number every pilot reports (tools/rssm_size_experiment.py `evaluate`) runs in eval mode, where the categorical
sampler is an ARGMAX: it compares ONE most-likely rollout with ONE realised future. The model is stochastic; whether its sampled
futures cover reality at the rates it states was never measured. This module measures that, on held-out windows, by switching ONLY
the sampler back to its stochastic behaviour (`m.rssm.categorical.train()`), the rest of the model staying in eval mode.

MEASURES (per window: `context` observed steps, then `horizon` imagined steps with the real actions, `n_samples` sampled rollouts):
  C1 mode_mse        MSE of the argmax rollout (the existing number, kept for continuity)
  C2 sampled_mse     mean MSE of a sampled rollout against the truth (per step and mean)
  C3 best_of_n_mse   per window, the best of the N samples against the truth, averaged
  C4 dispersion      E[MSE(sample_i, sample_j)] / E[MSE(sample_i, truth)], i != j  (1.0 calibrated, < 1 over-confident, > 1 over-dispersed)
  C5 drift_kl        KL(q_{t+k} || p_{t+k|t}) nats per frame at k = 1, 4, 12 (posterior vs the prior after k imagined steps; only the k that fit the horizon), and the longest-to-1 ratio (12:1 by default)
  C6 reliability     one-step teacher-forced: the prior's confidence max_k p vs how often it equals the posterior's argmax (ECE, confidence, hit rate)
  z_info             teacher-forced unclamped KL(q || p) per frame (the quantity the autoscaler holds above 1 nat)
Nothing here is a gate: ASS-023 2.3 reports them and flags (never fails) a package arm that moves them.

    PYTHONPATH=. python tools/wm_calibration.py --data DATA.npz --out DIR [--steps 3000] [--device cuda]
trains the UNCHANGED baseline exactly as the pilots do (same batches) and measures it: the stage-0 baseline measurement. Exit 0 = it completed,
2 = it could not run. `calibration()` is imported by tools/wm_pilot.py.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

DRIFT_K = (1, 4, 12)


def _probs(m, logits):
    """The model's own categorical probabilities (includes WP-21 unimix when it is on). logits: (..., S*C) -> (..., S, C)."""
    S, C = m.rssm.stochastic_size, m.rssm.stochastic_classes
    return m.rssm.categorical.mixed_probs(logits.reshape(*logits.shape[:-1], S, C))


def _kl_frame(q, p, eps=1e-8):
    """KL(q || p) summed over classes and categoricals: nats per frame. q, p: (..., S, C)."""
    return (q * (torch.log(q + eps) - torch.log(p + eps))).sum(dim=(-1, -2))


def calibration(m, obs, act, starts, seq, device, X, context=16, horizon=12, n_samples=8, batch=8, bins=10, seed=0):
    """Measure C1..C6 and z_info on windows `starts` (see the module docstring). Pure measurement: no gradient, the model's mode
    and RNG state are restored. Needs seq >= context + horizon."""
    if seq < context + horizon:
        raise ValueError(f"sequence {seq} < context + horizon {context + horizon}")
    gen_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    torch.manual_seed(seed)
    was_training = m.training
    m.eval()
    N = int(n_samples)
    sums = {"mode": 0.0, "samp": torch.zeros(horizon), "best": 0.0, "pair_num": torch.zeros(horizon), "z_info": 0.0, "z_n": 0}
    ks = [k for k in DRIFT_K if k <= horizon]
    drift = {k: 0.0 for k in ks}
    rel_conf = torch.zeros(bins)
    rel_hit = torch.zeros(bins)
    rel_n = torch.zeros(bins)
    n_win = 0
    try:
        with torch.no_grad():
            for i in range(0, len(starts), batch):
                o, a, r, c = X.make_batch(obs, act, starts[i:i + batch], seq, device)
                B = o.shape[0]
                states, infos = m.observe_sequence(o, a)                     # teacher-forced over the whole window (mode posterior)
                pri_l, pos_l = infos["prior_logits"], infos["posterior_logits"]
                pri_p, pos_p = _probs(m, pri_l), _probs(m, pos_l)            # (B, T, S, C)
                # z_info and C6 over t >= 1 (t = 0 starts from the zero state)
                kl_t = _kl_frame(pos_p[:, 1:], pri_p[:, 1:])
                sums["z_info"] += float(kl_t.sum())
                sums["z_n"] += int(kl_t.numel())
                conf, pri_arg = pri_p[:, 1:].max(dim=-1)                     # (B, T-1, S)
                hit = (pri_arg == pos_p[:, 1:].argmax(dim=-1)).float()
                bi = torch.clamp(((conf - 1.0 / pri_p.shape[-1]) / (1.0 - 1.0 / pri_p.shape[-1]) * bins).long(), 0, bins - 1).reshape(-1)
                rel_conf.index_add_(0, bi.cpu(), conf.reshape(-1).float().cpu())
                rel_hit.index_add_(0, bi.cpu(), hit.reshape(-1).cpu())
                rel_n.index_add_(0, bi.cpu(), torch.ones_like(bi, dtype=torch.float32).cpu())

                true = o[:, context:context + horizon]                       # (B, H, P)
                st0 = {"h": states["h"][:, context - 1], "z": states["z"][:, context - 1]}

                def rollout(stochastic):
                    m.rssm.categorical.train(stochastic)
                    st, preds, logits = dict(st0), [], []
                    for k in range(horizon):
                        st = m.rssm.imagine_step(st, a[:, context - 1 + k])
                        lat = torch.cat([st["h"], st["z"]], dim=-1)
                        preds.append(m.decoder(lat).reshape(B, -1).clamp(0, 1))
                        logits.append(m.rssm.prior_net(st["h"]))
                    m.rssm.categorical.eval()
                    return torch.stack(preds, 1), torch.stack(logits, 1)

                mode_pred, _ = rollout(False)
                sums["mode"] += float(((mode_pred - true) ** 2).mean(dim=(1, 2)).sum())
                samp_mse, samples = [], []                                   # per sample: (B, H)
                drift_acc = {k: 0.0 for k in ks}
                for _ in range(N):
                    pred, lg = rollout(True)
                    samples.append(pred)
                    samp_mse.append(((pred - true) ** 2).mean(dim=2))
                    p_img = _probs(m, lg)                                    # (B, H, S, C)
                    q_obs = pos_p[:, context:context + horizon]
                    d = _kl_frame(q_obs, p_img)                              # (B, H)
                    for k in ks:
                        drift_acc[k] += float(d[:, k - 1].sum()) / N
                for k in ks:
                    drift[k] += drift_acc[k]
                sm = torch.stack(samp_mse, 0)                                # (N, B, H)
                sums["samp"] += sm.mean(dim=0).sum(dim=0).cpu()              # sum over windows of the per-step mean-over-samples
                sums["best"] += float(sm.mean(dim=2).min(dim=0).values.sum())
                pair = torch.zeros(horizon)
                npairs = 0
                for x in range(N):
                    for y in range(x + 1, N):
                        pair += ((samples[x] - samples[y]) ** 2).mean(dim=2).sum(dim=0).cpu()
                        npairs += 1
                sums["pair_num"] += pair / max(1, npairs)
                n_win += B
    finally:
        m.rssm.categorical.train(was_training)
        m.train(was_training)
        torch.set_rng_state(gen_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    n = max(1, n_win)
    samp_k = (sums["samp"] / n)
    pair_k = (sums["pair_num"] / n)
    disp_k = pair_k / samp_k.clamp(min=1e-12)
    rn = rel_n.clamp(min=1.0)
    ece = float((rel_n / rel_n.sum().clamp(min=1.0) * (rel_hit / rn - rel_conf / rn).abs()).sum())
    out = {
        "windows": n_win, "context": context, "horizon": horizon, "n_samples": N,
        "C1_mode_mse": sums["mode"] / n,
        "C2_sampled_mse": float(samp_k.mean()), "C2_sampled_mse_by_step": [float(x) for x in samp_k],
        "C3_best_of_n_mse": sums["best"] / n,
        "C4_dispersion": float(pair_k.mean() / samp_k.mean().clamp(min=1e-12)), "C4_dispersion_by_step": [float(x) for x in disp_k],
        "C5_drift_kl": {str(k): drift[k] / n for k in ks},
        "C5_drift_ratio_last_to_1": drift[ks[-1]] / max(1e-12, drift[1]),         # the longest k that fits the horizon (12 by default)
        "C6_reliability": {"ece": ece, "mean_confidence": float(rel_conf.sum() / rel_n.sum().clamp(min=1.0)),
                           "hit_rate": float(rel_hit.sum() / rel_n.sum().clamp(min=1.0))},
        "z_info": sums["z_info"] / max(1, sums["z_n"]),
    }
    return out


def z_info_quick(m, obs, act, starts, seq, device, X, batch=8) -> float:
    """Teacher-forced unclamped KL(q || p) per frame on `starts` (t >= 1): the information the posterior carries beyond the prior."""
    was = m.training
    m.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            o, a, _r, _c = X.make_batch(obs, act, starts[i:i + batch], seq, device)
            _s, infos = m.observe_sequence(o, a)
            kl = _kl_frame(_probs(m, infos["posterior_logits"])[:, 1:], _probs(m, infos["prior_logits"])[:, 1:])
            tot += float(kl.sum())
            n += int(kl.numel())
    m.train(was)
    return tot / max(1, n)


def _embeddings(m, obs, act, starts, seq, device, X, batch=8):
    """The encoder vectors the posterior reads, [windows, seq, D], for the windows `starts` (eval mode, no grad)."""
    D = int(m.encoder.vec_dim)
    was = m.training
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            o, a, _r, _c = X.make_batch(obs, act, starts[i:i + batch], seq, device)
            _s, infos = m.observe_sequence(o, a)
            out.append(infos["embed"][..., :D].float().cpu())
    m.train(was)
    return torch.cat(out, 0)


def embedding_stats(m, obs, act, starts, seq, device, X, batch=8) -> dict:
    """Collapse monitors on held-out windows (WP-22, ASS-023 W2): the effective rank and the mean per-dimension std of LayerNorm(embedding)."""
    import torch.nn.functional as F
    from developmental_ai.world_model.latent_target import effective_rank
    e = _embeddings(m, obs, act, starts, seq, device, X, batch)
    D = e.shape[-1]
    z = F.layer_norm(e.reshape(-1, D), (D,))
    return {"eff_rank": effective_rank(z), "std_mean": float(z.std(dim=0).mean()), "dims": int(D)}


def inverse_probe(m, obs, act, fit_starts, eval_starts, seq, device, X, steps=300, batch=8, wd=1e-3, lr=0.05) -> dict:
    """Does the encoder keep what is needed to tell which action was taken? A linear softmax probe on [e_t, e_{t+1}] -> a_t, fitted on `fit_starts`
    windows and scored on held-out `eval_starts` windows. Uses the ENCODER vectors, never the RSSM latent: the latent at t+1 is built from a_t
    (causal alignment) and would hand the probe its own answer (the reason the inverse head reads embeddings, CLAUDE.md 'inverse_input').
    Reported with the majority-class rate. Needs no rewards and no labelled head, so it can be measured on the pilot's fixed data."""
    def feats(starts):
        e = _embeddings(m, obs, act, starts, seq, device, X, batch)               # [W, T, D]
        f = torch.cat([e[:, :-1], e[:, 1:]], dim=-1).reshape(-1, 2 * e.shape[-1])
        y = torch.as_tensor(np.stack([act[s:s + seq - 1] for s in starts])).reshape(-1).long()
        return f, y

    xf, yf = feats(fit_starts)
    xe, ye = feats(eval_starts)
    mu, sd = xf.mean(0, keepdim=True), xf.std(0, keepdim=True) + 1e-6
    xf, xe = (xf - mu) / sd, (xe - mu) / sd
    A = int(max(int(yf.max()), int(ye.max()))) + 1
    W = torch.zeros(xf.shape[1], A, requires_grad=True)
    b = torch.zeros(A, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(xf @ W + b, yf).backward()
            opt.step()
    with torch.no_grad():
        acc = float(((xe @ W + b).argmax(-1) == ye).float().mean())
        maj = float((ye == torch.bincount(yf, minlength=A).argmax()).float().mean())
    return {"acc": acc, "majority": maj, "n_fit": int(len(yf)), "n_eval": int(len(ye)), "actions": A}


# ------------------------------------------------------------------ C7: the quality of the confidence scores (WP-28, ASS-023 2.3)
def _ranks(x: torch.Tensor) -> torch.Tensor:
    """Ranks (average over ties) of a 1-D tensor, as floats starting at 1."""
    x = x.detach().float().cpu()
    order = torch.argsort(x)
    r = torch.empty_like(x)
    r[order] = torch.arange(1, len(x) + 1, dtype=x.dtype)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = r[order[i:j + 1]].mean()
        i = j + 1
    return r


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation of two 1-D tensors (0.0 when either is constant or there are fewer than 3 points)."""
    if a.numel() < 3 or a.numel() != b.numel():
        return 0.0
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = float(ra.norm() * rb.norm())
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


def auroc_top_quartile(score: torch.Tensor, err: torch.Tensor) -> float:
    """AUROC of `score` for flagging the worst quarter of `err` (positives: err >= its 75th percentile). 0.5 = no information."""
    n = err.numel()
    if n < 8:
        return 0.5
    pos = err >= torch.quantile(err.detach().float(), 0.75)
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r = _ranks(score)
    return float((r[pos.cpu()].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _ece(p: torch.Tensor, q: torch.Tensor, bins: int = 10) -> float:
    """Expected calibration error of the prior probabilities p [N, S, C] against the posterior's argmax (as in C6)."""
    conf, arg = p.max(dim=-1)
    hit = (arg == q.argmax(dim=-1)).float()
    C = p.shape[-1]
    bi = torch.clamp(((conf - 1.0 / C) / (1.0 - 1.0 / C) * bins).long(), 0, bins - 1).reshape(-1).cpu()
    n = torch.zeros(bins).index_add_(0, bi, torch.ones(bi.numel()))
    cf = torch.zeros(bins).index_add_(0, bi, conf.reshape(-1).float().cpu())
    ht = torch.zeros(bins).index_add_(0, bi, hit.reshape(-1).cpu())
    nn_ = n.clamp(min=1.0)
    return float((n / n.sum().clamp(min=1.0) * (ht / nn_ - cf / nn_).abs()).sum())


def confidence_quality(m, obs, act, ev_starts, train_starts, seq, device, X, context=16, horizon=12, k=4, batch=8) -> dict:
    """C7 for a model built with world_model.confidence (None otherwise). On held-out windows (`ev_starts`), in eval mode, no gradient:
      rho_step_<score>   Spearman of the score at step t with the realised one-step prior error KL(q_t || p_t)
      auroc_<score>      AUROC of the score for flagging the worst quarter of those steps
      rho_drift_<score>  Spearman of the score at the last observed state with the realised k-step drift KL(q_{t+k} || p_{t+k|t}) (mode rollout)
      shift_<score>      mean score over the held-out steps / mean score over the steps of `train_starts` windows (above 1 = higher on unseen data)
      ece_main, ece_ens_mean   reliability (C6) of the single prior and of the ensemble-mean prior on the held-out steps
    Never a gate (ASS-023 2.3); nothing may consume the scores without a new record (ADR-009 clause 9)."""
    cf = getattr(m, "confidence", None)
    if cf is None:
        return None
    if seq < context + k:
        raise ValueError(f"sequence {seq} < context + k {context + k}")
    was = m.training
    m.eval()
    keys = [n for n, on in (("u_ens", cf.has_ens), ("u_err", cf.has_err)) if on]

    def collect(starts, with_drift):
        steps = {n: [] for n in keys}
        err, p_main, p_ens, post = [], [], [], []
        start_sc = {n: [] for n in keys}
        drift = []
        with torch.no_grad():
            for i in range(0, len(starts), batch):
                o, a, _r, _c = X.make_batch(obs, act, starts[i:i + batch], seq, device)
                st, inf = m.observe_sequence(o, a)
                B = o.shape[0]
                q, p = _probs(m, inf["posterior_logits"]), _probs(m, inf["prior_logits"])          # [B, T, S, C]
                e = _kl_frame(q[:, 1:], p[:, 1:])                                                  # [B, T-1]
                sc = cf.scores(st["h"][:, 1:].reshape(-1, st["h"].shape[-1]))
                for n in keys:
                    steps[n].append(sc[n].cpu())
                err.append(e.reshape(-1).cpu())
                if with_drift:
                    p_main.append(p[:, 1:].reshape(-1, *p.shape[-2:]).cpu())
                    post.append(q[:, 1:].reshape(-1, *q.shape[-2:]).cpu())
                    if cf.has_ens:
                        p_ens.append(sc["p_ens_mean"].cpu())
                    h0 = st["h"][:, context - 1]
                    s0 = cf.scores(h0)
                    cur = {"h": st["h"][:, context - 1], "z": st["z"][:, context - 1]}
                    for j in range(k):
                        cur = m.rssm.imagine_step(cur, a[:, context - 1 + j])
                    p_img = _probs(m, m.rssm.prior_net(cur["h"]))
                    drift.append(_kl_frame(q[:, context - 1 + k], p_img).cpu())
                    for n in keys:
                        start_sc[n].append(s0[n].cpu())
        cat = lambda xs: torch.cat(xs, 0) if xs else torch.zeros(0)
        return ({n: cat(v) for n, v in steps.items()}, cat(err), cat(drift), {n: cat(v) for n, v in start_sc.items()},
                cat(p_main), cat(p_ens), cat(post))

    try:
        ev_steps, ev_err, ev_drift, ev_start, ev_pmain, ev_pens, ev_post = collect(ev_starts, True)
        tr_steps, _e, _d, _s, _pm, _pe, _po = collect(train_starts, False)
    finally:
        m.train(was)
    out = {"windows": int(len(ev_starts)), "steps": int(ev_err.numel()), "k": k}
    for n in keys:
        tag = n[2:]
        out[f"rho_step_{tag}"] = spearman(ev_steps[n], ev_err)
        out[f"auroc_{tag}"] = auroc_top_quartile(ev_steps[n], ev_err)
        out[f"rho_drift_{tag}"] = spearman(ev_start[n], ev_drift)
        out[f"shift_{tag}"] = float(ev_steps[n].mean() / tr_steps[n].mean().clamp(min=1e-12))
        out[f"mean_{tag}"] = float(ev_steps[n].mean())
    out["ece_main"] = _ece(ev_pmain, ev_post)
    if cf.has_ens:
        out["ece_ens_mean"] = _ece(ev_pens, ev_post)
    return out


def flags(base: dict, arm: dict) -> list:
    """ASS-023 2.3 rule 3: flag (never fail) a package arm that worsens C2/C3/C5 by > 25 % or moves C4 away from 1.0 by > 0.25 more than base."""
    f = []
    for key in ("C2_sampled_mse", "C3_best_of_n_mse"):
        if base.get(key) and arm.get(key) and arm[key] > 1.25 * base[key]:
            f.append(f"{key} {arm[key]:.5g} > 1.25 x base {base[key]:.5g}")
    b5, a5 = base.get("C5_drift_kl", {}), arm.get("C5_drift_kl", {})
    for k in DRIFT_K:
        if b5.get(str(k)) and a5.get(str(k)) and a5[str(k)] > 1.25 * b5[str(k)]:
            f.append(f"C5 drift k={k} {a5[str(k)]:.4g} > 1.25 x base {b5[str(k)]:.4g}")
    if "C4_dispersion" in base and "C4_dispersion" in arm:
        if abs(arm["C4_dispersion"] - 1.0) > abs(base["C4_dispersion"] - 1.0) + 0.25:
            f.append(f"C4 dispersion {arm['C4_dispersion']:.3f} is farther from 1 than base {base['C4_dispersion']:.3f} by > 0.25")
    return f


def reading(c: dict) -> dict:
    """The H-C reading rule of ASS-023 2.3 rule 4 (a description of the numbers, not a verdict on the model)."""
    ratio = c.get("C5_drift_ratio_last_to_1", c.get("C5_drift_ratio_12_to_1", 1.0))
    return {"under_dispersed": c["C4_dispersion"] < 0.8, "over_dispersed": c["C4_dispersion"] > 1.25, "drifting": ratio > 4.0}


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    from tools import wm_pilot
    return wm_pilot.main(["--data", a.data, "--out", a.out, "--steps", str(a.steps), "--device", a.device,
                          "--arms", "base", "--measure-only"])


if __name__ == "__main__":
    sys.exit(main())
