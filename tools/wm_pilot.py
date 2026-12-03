#!/usr/bin/env python3
"""Pilot for the world-model objective and structure packages (GOV-019, ASS-023 stage 1). Offline, fixed data, same batches.

Same shape as tools/pc_pilot2.py: the fixed Doom data of the first WP-20 pilot, tiny size, the SAME batches in the SAME order for every arm,
the real WorldModel with the Doom run's composed settings. An ARM is the baseline plus ONE world_model option set (ADR-009: one difference
per arm). Every arm also gets the calibration and sampling-mode measurements of ASS-023 2.3 (tools/wm_calibration.py).

ARMS (WP-21, GOV-019 section 3; every key default-off, registered in ASS-023 section 2 before this ran):
    base   the unchanged model                                     (the comparator)
    21a    kl_dyn_floor: none                                      (no free-nats floor on the term that trains the prior)
    21b1   21a + kl_rep_floor: frame, kl_rep_free_nats 1.0         (one per-frame floor on the posterior term)
    21b32  21a + kl_rep_floor: frame, kl_rep_free_nats 3.2         (the per-frame equivalent of today's total allowance)
    21c    unimix: 0.01                                            (1 % uniform in every categorical)
    21d    z_sampler: st_probs                                     (probabilities' gradient instead of gumbel_softmax)

THE GATE (ASS-023 2.1, thresholds proposed for WP-21: the strict set), each arm against base:
    W0 trainable parameters <= 1.05 x base         W1 no divergence, every logged value finite
    W2 no collapse: final z-info >= 1 nat AND >= 0.5 x the largest z-info seen during training
    W3 quality: final open-loop MSE <= 1.10 x base AND final reconstruction <= 1.10 x base
    W4 cost: seconds per training step, acting ms and peak VRAM each <= 1.25 x base
    W5 (the off-state is bit-identical) is the unit suite's, not this run's.
Calibration (C1-C6) is REPORTED for every arm; an arm that moves it is FLAGGED (`calibration_flags`), never failed (ASS-023 2.3 rule 3).
Reward-head and inverse-dynamics measures need rewards and a labelled action head; the pilot data has neither (rewards are zeros),
so they are carried by stage 2 (ASS-023 section 3), not gated here.

    PYTHONPATH=. python tools/wm_pilot.py --data DATA.npz --out DIR [--steps 3000] [--device cuda] [--arms base,21a,...] [--measure-only]
Exit: 0 = at least one arm passed (or --measure-only completed), 1 = no arm passed, 2 = the run could not complete.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ARMS = {
    "base": {},
    "21a": {"kl_dyn_floor": "none"},
    "21b1": {"kl_dyn_floor": "none", "kl_rep_floor": "frame", "kl_rep_free_nats": 1.0},
    "21b32": {"kl_dyn_floor": "none", "kl_rep_floor": "frame", "kl_rep_free_nats": 3.2},
    "21c": {"unimix": 0.01},
    "21d": {"z_sampler": "st_probs"},
    # WP-22 (GOV-019 section 4): the latent-prediction target. aux -> lead -> free; free_nog is the falsifier (guard off), never gated.
    "22aux": {"latent_target": {"mode": "aux"}},
    "22lead3": {"latent_target": {"mode": "lead", "pixel_weight": 0.3}},
    "22lead1": {"latent_target": {"mode": "lead", "pixel_weight": 0.1}},
    "22free": {"latent_target": {"mode": "free"}},
    "22free_nog": {"latent_target": {"mode": "free", "anticollapse": False}},
    # ASS-023 Amendment 8: the required falsifier, with no EMA and the gradient through the target, and a constant-target control of the rank measure.
    "22free_collapse": {"latent_target": {"mode": "free", "anticollapse": False, "ema": 0.0, "target_grad": True}},
    "22free_const": {"latent_target": {"mode": "free", "anticollapse": False, "constant_target": True}},
    # WP-35 (GOV-021, RES-013 section 1, ASS-027 P-35): the price of a nat, read on the ladder and not by pixels alone.
    "rate_v3": {"rate": {"mode": "fixed", "dyn_scale": 1.0, "rep_scale": 0.1, "free_nats": 1.0}},
    "rate_lo": {"rate": {"mode": "fixed", "dyn_scale": 0.1, "rep_scale": 0.01, "free_nats": 1.0}},
    "rate_t2": {"rate": {"mode": "target", "target_nats": 2.0}},
    "rate_t4": {"rate": {"mode": "target", "target_nats": 4.0}},
    "rate_t8": {"rate": {"mode": "target", "target_nats": 8.0}},
    "rate_t16": {"rate": {"mode": "target", "target_nats": 16.0}},
    # WP-29 (GOV-019 section 6): anchored forward-backward consistency. 29back = the reverse model alone (changes nothing else: a control and the
    # measurement of how well the model can run backward from truth); 29cyc = the loop with the reverse model FROZEN; 29cyc_unfrozen = the falsifier
    # (steganography: the loop can be satisfied by a wrong forward model); 29noinv / 29cyc_noinv = the inverse head removed, alone and with the
    # loop (the owner's question: does the head get in the way?). Diagnostics are reported, never gated.
    "29back": {"anchored_cycle": {"mode": "back"}},
    "29cyc": {"anchored_cycle": {"mode": "cycle"}},
    "29cyc_unfrozen": {"anchored_cycle": {"mode": "cycle", "freeze_backward": False}},
    "29noinv": {"inverse_dynamics": False},
    "29cyc_noinv": {"inverse_dynamics": False, "anchored_cycle": {"mode": "cycle"}},
    # WP-28 (GOV-019 section 6, ADR-009 clause 9): confidence scores, OUTPUTS ONLY. Judged by the measure C7 (ASS-023 2.3), never gated, no stage 2. The model
    # trains exactly as base (stop-gradient everywhere), so every other metric must equal base's: a first check on the instrument.
    "conf_ens": {"confidence": {"mode": "ens"}},
    "conf_err": {"confidence": {"mode": "err"}},
    # GOV-030 Phase 0 (steps 0.6, 0.7): learned per-pixel precision (WP-24), and slots seeded from the mover residual (OC-2) against
    # slots alone. Diagnostics, never gated: slots_mover is read against `slots`, 24prec against `base` (RES-018 section 3.3).
    "24prec": {"precision": {"enabled": True}},
    "slots": {"slots": True},
    "slots_mover": {"slots": True, "slot_seed": "mover"},
}
# the gate profile of each arm: wp21 = the strict set; wp22_aux = pixels still gated; wp22_lead / wp22_free = pixels reported, not gated;
# falsifier = never gated (its job is to collapse)
PROFILE = {"22aux": "wp22_aux", "22lead3": "wp22_lead", "22lead1": "wp22_lead", "22free": "wp22_free", "22free_nog": "falsifier",
           "22free_collapse": "falsifier", "22free_const": "falsifier",
           "29back": "wp29", "29cyc": "wp29", "29cyc_unfrozen": "falsifier29", "29noinv": "diag", "29cyc_noinv": "diag",
           "conf_ens": "wp28", "conf_err": "wp28", "24prec": "diag", "slots": "diag", "slots_mover": "diag"}
DEFAULT_ARMS = tuple(n for n in ARMS if not n.startswith(("22", "29", "conf", "rate")))    # the WP-21 pilot; WP-22 / WP-29 / WP-28 are selected with --arms
WP22_ARMS = ("base", "22aux", "22lead3", "22lead1", "22free", "22free_nog")
WP22F_ARMS = ("base", "22free", "22free_collapse", "22free_const")     # ASS-023 Amendment 8
RATE_ARMS = ("base", "rate_v3", "rate_lo", "rate_t2", "rate_t4", "rate_t8", "rate_t16")
WP29_ARMS = ("base", "29back", "29cyc", "29cyc_unfrozen", "29noinv", "29cyc_noinv")
WP28_ARMS = ("base", "conf_ens", "conf_err")
P0_ARMS = ("base", "24prec", "slots", "slots_mover")      # GOV-030 Phase 0
GATE = {"params": 1.05, "params_wp22": 1.25, "params_wp29": 1.10, "quality": 1.10, "cost": 1.25, "z_info_min": 1.0, "z_info_keep": 0.5,
        "rank_keep": 0.5, "probe_keep": 0.95}


def _f(x):
    try:
        return float(x)
    except Exception:
        return None


def _finite(x) -> bool:
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite(v) for v in x)
    if isinstance(x, float):
        return math.isfinite(x)
    return True


def precision_reading(m, obs, act, ev, T, device, X, n_windows: int = 16, n_pixels: int = 200000) -> dict:
    """GOV-030 step 0.6: is the learned log-variance where the error is? Pearson r between each pixel's predicted log sigma^2 and
    log of its squared error, on held-out windows (a calibrated head reads clearly positive), and the mean log-variance."""
    import numpy as np
    import torch
    with torch.no_grad():
        o, a, r, c = X.make_batch(obs, act, ev[:n_windows], T, device)
        states, _ = m.observe_sequence(o, a)
        lat = torch.cat([states["h"], states["z"]], dim=-1).reshape(-1, states["h"].shape[-1] + states["z"].shape[-1])
        pred = m.decoder(lat).reshape(o.shape[0] * o.shape[1], -1).float()
        tgt = o.reshape(pred.shape).float()
        pc = m.precision_cfg
        v = (pc["vmin"] + (pc["vmax"] - pc["vmin"]) * torch.sigmoid(m.precision_head(lat).float())).reshape(pred.shape)
        e = torch.log((pred - tgt) ** 2 + 1e-8)
    v, e = v.flatten().cpu().numpy(), e.flatten().cpu().numpy()
    idx = np.random.default_rng(5).choice(len(v), min(n_pixels, len(v)), replace=False)
    return {"logvar_mean": float(v.mean()), "logvar_sd": float(v.std()), "logvar_err_r": float(np.corrcoef(v[idx], e[idx])[0, 1])}


def run_arm(name: str, data: str, steps: int, eval_every: int, device_name: str, X, C, n_eval: int = 64, seed: int = 0) -> dict:
    import numpy as np
    import torch
    device = torch.device(device_name)
    d = np.load(data)
    obs, act, ep = d["obs"], d["act"], d["ep"]
    eps = np.unique(ep)
    n_held = max(1, int(round(len(eps) * 0.15)))
    held, tr = set(eps[-n_held:].tolist()), set(eps[:-n_held].tolist())
    overlay = dict(ARMS[name])
    m, B, T = X.build("tiny", obs.shape[-1], device, core="rssm", wm=overlay, seed=seed)
    tr_starts, ev_starts = X.windows(ep, T, tr), X.windows(ep, T, held)
    rng = np.random.default_rng(1234 + seed)  # paired within a seed; independent replicas
    ev = ev_starts[np.random.default_rng(99).choice(len(ev_starts), min(n_eval, len(ev_starts)), replace=False)]
    params = sum(p.numel() for p in m.parameters() if p.requires_grad)      # TRAINABLE (the EMA target encoder is reported separately)
    params_all = sum(p.numel() for p in m.parameters())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    z0 = C.z_info_quick(m, obs, act, ev, T, device, X)
    curve, t_train = [{"step": 0, "z_info": z0, **X.evaluate(m, obs, act, ev, T, device)}], 0.0
    print(f"\n== {name}: {overlay or 'unchanged'}  params {params / 1e6:.2f}M", flush=True)
    for s in range(1, steps + 1):
        o, a, r, c = X.make_batch(obs, act, tr_starts[rng.integers(len(tr_starts), size=B)], T, device)
        t0 = time.time()
        met = m.train_step(o, a, r, c)
        t_train += time.time() - t0
        bad = [k for k, v in met.items() if not math.isfinite(float(v))]
        if bad:
            print(f"  {name} DIVERGED at step {s} ({', '.join(bad)})", flush=True)
            return {"overlay": overlay, "params": params, "diverged_at": s, "curve": curve}
        if s % eval_every == 0 or s == steps:
            e = X.evaluate(m, obs, act, ev, T, device)
            z = C.z_info_quick(m, obs, act, ev, T, device, X)
            curve.append({"step": s, "train_seconds": round(t_train, 1), "z_info": z, **e,
                          "train": {k: _f(v) for k, v in met.items()}})
            print(f"  {name:6s} step {s:5d}  recon {e['recon']:.4f}  kl {e['kl']:.3f}  z-info {z:.3f}  open-loop {e['open_loop_mse']:.5f} "
                  f"({e['open_loop_rel']:.3f}x copy-last)  {t_train / s:.3f}s/step", flush=True)
    run = {"overlay": overlay, "seed": seed, "eval_windows": len(ev), "params": params, "params_all": params_all, "profile": PROFILE.get(name, "wp21"),
           "s_per_step": t_train / steps, "curve": curve, "act_ms_2_streams": X.act_ms(m, obs, act, device)}
    run["calibration"] = C.calibration(m, obs, act, ev, T, device, X)
    run["calibration_reading"] = C.reading(run["calibration"])
    run["embedding"] = C.embedding_stats(m, obs, act, ev, T, device, X)
    fit = tr_starts[np.random.default_rng(7).choice(len(tr_starts), min(128, len(tr_starts)), replace=False)]
    run["inverse_probe"] = C.inverse_probe(m, obs, act, fit, ev, T, device, X)
    lt = getattr(m, "latent_target", None)
    if lt is not None:
        run["latent_target_last"] = {k: _f(v) for k, v in lt.last.items()}
    ac = getattr(m, "anchored_cycle", None)
    if ac is not None:
        run["anchored_cycle_last"] = {k: _f(v) for k, v in ac.last.items()}
    if getattr(m, "precision_head", None) is not None:
        run["precision"] = precision_reading(m, obs, act, ev, T, device, X)
        print(f"  {name:6s} precision: log-variance mean {run['precision']['logvar_mean']:.3f} sd {run['precision']['logvar_sd']:.3f}  "
              f"r(log-variance, log error^2) {run['precision']['logvar_err_r']:.3f}", flush=True)
    if getattr(m, "slots_enabled", False):
        run["slot_seed_stats"] = dict(getattr(m, "slot_seed_stats", {}))
        run["slot_loss_last"] = _f(curve[-1].get("train", {}).get("slot")) if curve and curve[-1].get("train") else None
    cf = getattr(m, "confidence", None)
    if cf is not None:
        run["confidence_last"] = {k: _f(v) for k, v in cf.last.items()}
        run["confidence_quality"] = C.confidence_quality(m, obs, act, ev, fit, T, device, X)
        print(f"  {name:6s} confidence C7: " + "  ".join(f"{k} {v:.3f}" for k, v in run["confidence_quality"].items() if isinstance(v, float)), flush=True)
    if device.type == "cuda":
        run["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    c5 = run["calibration"]["C5_drift_kl"]
    print(f"  {name:6s} embedding rank {run['embedding']['eff_rank']:.1f}/{run['embedding']['dims']} std {run['embedding']['std_mean']:.3f}  "
          f"inverse probe {run['inverse_probe']['acc']:.3f} (majority {run['inverse_probe']['majority']:.3f})", flush=True)
    print(f"  {name:6s} calibration: mode {run['calibration']['C1_mode_mse']:.5f}  sampled {run['calibration']['C2_sampled_mse']:.5f}  "
          f"best-of-8 {run['calibration']['C3_best_of_n_mse']:.5f}  dispersion {run['calibration']['C4_dispersion']:.3f}  "
          f"drift k1/k4/k12 {c5.get('1', float('nan')):.3f}/{c5.get('4', float('nan')):.3f}/{c5.get('12', float('nan')):.3f}  ECE {run['calibration']['C6_reliability']['ece']:.3f}", flush=True)
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return run


def gate_arm(base: dict, arm: dict, C) -> dict:
    """ASS-023 2.1 for one arm against base (pure; unit-tested without training). The arm's `profile` selects the thresholds:
    wp21 (default) | wp22_aux | wp22_lead | wp22_free | falsifier (never gated: it reports whether it collapsed)."""
    profile = arm.get("profile", "wp21")
    out = {"gates": {}, "passed": False, "profile": profile}
    if base is None or "diverged_at" in base or not base.get("curve") or not _finite(base):
        out["reason"] = "the baseline did not complete"
        return out
    if "diverged_at" in arm or not arm.get("curve"):
        out["gates"]["W1"] = {"ok": False, "why": f"diverged at step {arm.get('diverged_at')}"}
        if profile == "falsifier":
            out["passed"] = None
        return out
    g, last = out["gates"], (lambda r: r["curve"][-1])
    wp22 = profile.startswith("wp22")
    wp29 = profile in ("wp29", "diag", "falsifier29", "wp28")
    ratio = arm["params"] / max(1, base["params"])
    g["W0"] = {"ok": ratio <= (GATE["params_wp22"] if wp22 else GATE["params_wp29"] if wp29 else GATE["params"]), "params_ratio": round(ratio, 4)}
    g["W1"] = {"ok": _finite(arm), "finite": _finite(arm)}
    zs = [p["z_info"] for p in arm["curve"][1:] if p.get("z_info") is not None]
    z_last, z_max = (zs[-1], max(zs)) if zs else (float("nan"), float("nan"))
    w2 = bool(zs) and z_last >= GATE["z_info_min"] and z_last >= GATE["z_info_keep"] * z_max
    g["W2"] = {"ok": w2, "z_info_final": z_last, "z_info_max": z_max}
    if "embedding" in arm and "embedding" in base:
        rk, rb = arm["embedding"]["eff_rank"], base["embedding"]["eff_rank"]
        g["W2"]["eff_rank"], g["W2"]["eff_rank_base"] = rk, rb
        if wp22:
            g["W2"]["ok"] = w2 and rk >= GATE["rank_keep"] * rb
        if profile == "falsifier":
            out["passed"] = None
            out["collapsed"] = rk < GATE["rank_keep"] * rb
            out["note"] = ("the guard-off arm collapsed, as expected" if out["collapsed"] else
                           "the guard-off arm did NOT collapse: the guard is not what protects the model, or collapse is not measured (ASS-023 decision rules: stop)")
            return out
    if profile == "falsifier":
        out.update(passed=None, collapsed=None, note="collapse measurement missing; protocol review required")
        return out
    la, lb = last(arm), last(base)
    pix = {"ok": la["open_loop_mse"] <= GATE["quality"] * lb["open_loop_mse"] and la["recon"] <= GATE["quality"] * lb["recon"],
           "open_loop_ratio": round(la["open_loop_mse"] / max(1e-12, lb["open_loop_mse"]), 4),
           "recon_ratio": round(la["recon"] / max(1e-12, lb["recon"]), 4)}
    if profile in ("wp22_lead", "wp22_free"):
        pix["ok"] = True                                      # reported, not gated, by design (ASS-023 2.1)
        pix["gated"] = False
    g["W3"] = pix
    if wp22 and "inverse_probe" in arm and "inverse_probe" in base:
        pa, pb = arm["inverse_probe"]["acc"], base["inverse_probe"]["acc"]
        g["W3"]["probe_acc"], g["W3"]["probe_acc_base"] = pa, pb
        g["W3"]["ok"] = pix["ok"] and pa >= GATE["probe_keep"] * pb
    cost = {"s_per_step": arm["s_per_step"] / max(1e-9, base["s_per_step"]),
            "act_ms": arm["act_ms_2_streams"] / max(1e-9, base["act_ms_2_streams"])}
    if "peak_vram_mb" in arm and "peak_vram_mb" in base:
        cost["vram"] = arm["peak_vram_mb"] / max(1.0, base["peak_vram_mb"])
    g["W4"] = {"ok": all(v <= GATE["cost"] for v in cost.values()), **{k: round(v, 3) for k, v in cost.items()}}
    out["passed"] = all(v["ok"] for v in g.values())
    if "calibration" in arm and "calibration" in base:
        out["calibration_flags"] = C.flags(base["calibration"], arm["calibration"])
    if wp29:
        # BENEFIT, reported and never gated (a pass is a licence for the A/B, not a claim): is the long horizon better than base's?
        ben = {"open_loop_ratio": round(la["open_loop_mse"] / max(1e-12, lb["open_loop_mse"]), 4)}
        ca, cb = arm.get("calibration", {}), base.get("calibration", {})
        if ca.get("C2_sampled_mse_by_step") and cb.get("C2_sampled_mse_by_step"):
            ben["sampled_error_last_step_ratio"] = round(ca["C2_sampled_mse_by_step"][-1] / max(1e-12, cb["C2_sampled_mse_by_step"][-1]), 4)
        if ca.get("C5_drift_ratio_last_to_1") and cb.get("C5_drift_ratio_last_to_1"):
            ben["drift_ratio_ratio"] = round(ca["C5_drift_ratio_last_to_1"] / max(1e-12, cb["C5_drift_ratio_last_to_1"]), 4)
        if arm.get("anchored_cycle_last"):
            ben.update({k: arm["anchored_cycle_last"].get(k) for k in ("cy_back", "cy_cycle", "cy_ratio")})
        out["benefit"] = ben
        if profile in ("diag", "falsifier29", "wp28"):
            out["passed_gates"] = out["passed"]
            out["passed"] = None                           # reported, never gated
        if arm.get("confidence_quality"):
            out["confidence"] = arm["confidence_quality"]
    return out


def make_verdict(runs: dict, steps: int, C) -> dict:
    base = runs.get("base")
    v = {"steps": steps, "arms": {}, "thresholds": GATE}
    for name, run in runs.items():
        if name == "base":
            continue
        v["arms"][name] = gate_arm(base, run, C)
    v["passed_arms"] = [n for n, g in v["arms"].items() if g.get("passed") is True]
    v["falsifiers"] = {n: {**{k: g.get(k) for k in ("collapsed", "note")},
                            "valid": g.get("gates", {}).get("W1", {}).get("ok") is True}
                       for n, g in v["arms"].items() if g.get("profile") == "falsifier"}
    if "29cyc_unfrozen" in runs and "29cyc" in runs and runs["29cyc"].get("curve") and runs["29cyc_unfrozen"].get("curve"):
        fz, un = runs["29cyc"], runs["29cyc_unfrozen"]
        ol = lambda r: r["curve"][-1]["open_loop_mse"]
        cy = lambda r: (r.get("anchored_cycle_last") or {}).get("cy_cycle")
        v["falsifiers"]["29cyc_unfrozen"] = {
            "open_loop_vs_frozen": round(ol(un) / max(1e-12, ol(fz)), 4),
            "cycle_loss_vs_frozen": (round(cy(un) / max(1e-12, cy(fz)), 4) if cy(un) is not None and cy(fz) else None),
            "note": "expected: the unfrozen loop reaches a LOWER cycle loss without a lower open-loop error than the frozen loop (a cycle satisfied "
                    "by a wrong forward model); if its open-loop error is clearly better too, the freeze is not what matters and the design is to be reviewed"}
    # An arm clearing the numeric gates is not a package licence when its
    # pre-registered falsifier failed or was never measured (ASS-023 section 4).
    v["eligible_arms"] = list(v["passed_arms"])
    v["package_stops"] = {}
    wp22 = [n for n, g in v["arms"].items() if g["profile"].startswith("wp22")]
    collapse_check = v["falsifiers"].get("22free_collapse") or v["falsifiers"].get("22free_nog", {})     # ASS-023 Amendment 8
    if wp22 and not (collapse_check.get("valid") is True and collapse_check.get("collapsed") is True):
        reason = "WP-22 collapse falsifier missing, incomplete or did not collapse; protocol review required"
        v["package_stops"]["wp22"] = reason
        for name in wp22:
            v["arms"][name]["passed_gates"] = v["arms"][name]["passed"]
            v["arms"][name].update(passed=False, stop=reason)
        v["passed_arms"] = [n for n in v["passed_arms"] if n not in wp22]
    v["passed"] = bool(v["passed_arms"])
    v["note"] = ("a pass licenses the five-seed A/B for that option, it is not evidence the option is better; calibration is reported and "
                 "flagged, not gated (ASS-023 2.3)")
    last = lambda r: (r["curve"][-1] if r and r.get("curve") else {})
    v["final"] = {n: {**{k: last(r).get(k) for k in ("recon", "kl", "z_info", "open_loop_mse", "open_loop_rel")},
                      "s_per_step": r.get("s_per_step"), "act_ms": r.get("act_ms_2_streams")} for n, r in runs.items()}
    v["confidence"] = {n: r.get("confidence_quality") for n, r in runs.items() if r.get("confidence_quality")}
    v["embedding"] = {n: r.get("embedding") for n, r in runs.items() if r.get("embedding")}
    v["inverse_probe"] = {n: r.get("inverse_probe") for n, r in runs.items() if r.get("inverse_probe")}
    v["calibration"] = {n: r.get("calibration") for n, r in runs.items() if r.get("calibration")}
    v["calibration_reading"] = {n: r.get("calibration_reading") for n, r in runs.items() if r.get("calibration_reading")}
    return v


def diagnostic_only(verdict) -> bool:
    """wm29_pilot2 held only diagnostic arms, said so in its title, and still ended `failed` (rc=1) because nothing had passed."""
    return bool(verdict["arms"]) and all(g.get("profile") == "diag" for g in verdict["arms"].values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--measure-only", action="store_true", help="stage-0 baseline measurement: nothing is gated")
    a = ap.parse_args(argv)
    if a.steps < 1 or a.eval_windows < 1:
        ap.error("steps and eval-windows must be positive")
    os.makedirs(a.out, exist_ok=True)
    names = [x.strip() for x in a.arms.split(",") if x.strip()]
    unknown = [n for n in names if n not in ARMS]
    if unknown:
        print(f"unknown arm(s): {unknown}; known: {list(ARMS)}")
        return 2
    if "base" not in names:
        names.insert(0, "base")
    from tools import rssm_size_experiment as X
    from tools import wm_calibration as C
    res_path = os.path.join(a.out, "results.json")
    runs = {}
    try:
        for name in names:
            runs[name] = run_arm(name, a.data, a.steps, max(100, a.steps // 12), a.device, X, C,
                                 n_eval=a.eval_windows, seed=a.seed)
            with open(res_path, "w") as f:
                json.dump({"data": a.data, "steps": a.steps, "runs": runs}, f, indent=1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"WM PILOT COULD NOT RUN: {e!r}")
        return 2
    if a.measure_only:
        v = {"measure_only": True, "steps": a.steps, "calibration": runs["base"].get("calibration"),
             "reading": runs["base"].get("calibration_reading"), "z_info_final": runs["base"]["curve"][-1].get("z_info")
             if runs["base"].get("curve") else None}
        with open(os.path.join(a.out, "verdict.json"), "w") as f:
            json.dump(v, f, indent=1)
        print(json.dumps(v, indent=1))
        print("WM CALIBRATION BASELINE (measurement only; nothing gated)")
        return 0 if "diverged_at" not in runs["base"] else 2
    v = make_verdict(runs, a.steps, C)
    with open(os.path.join(a.out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps(v, indent=1))
    if diagnostic_only(v):
        print("WM PILOT: DIAGNOSTIC ONLY (no gated arm in this run; nothing can pass or fail)")
        return 0 if "diverged_at" not in runs["base"] else 2
    print("WM PILOT: " + ("PASS (at least one arm: " + ", ".join(v["passed_arms"]) + ")" if v["passed"] else "FAIL (no arm passed)"))
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
