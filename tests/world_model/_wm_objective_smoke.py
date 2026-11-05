"""WP-21 (GOV-019 section 3): KL objective repair, behind default-off switches, and the calibration measurements (ASS-023 2.3).

Born 2026-10-29. docs/research/res-011-world-model-math-critique-and-human-like-options.md (M-1 to M-4, M-9, L-1 to L-5);
plan docs/governance/gov-019-world-model-objective-and-structure-plan.md; decision docs/decisions/adr-009-world-model-changes-are-selectable-options.md;
protocol docs/assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md. This suite is the build-time contract. Whether any option
LEARNS BETTER is decided by the pilot (tools/wm_pilot.py) and the A/B, not here.

Contracts:
    A. OFF IS BIT-IDENTICAL (W5): with every option at its default, compute_kl_loss equals an inline copy of the pre-WP-21 formula and the sampler
       equals an inline gumbel_softmax with the same seed; WorldModel records the five keys in init_kwargs and a default-built model and an
       explicitly-default-built one produce identical losses.
    B. 21a (M-1): where every categorical's divergence is under 0.1 nats the OLD dynamics term gives the prior NO gradient (the defect), and
       kl_dyn_floor=none gives it one. (Falsifier: the first half fails if the old code had no floor.)
    C. 21b (M-2): one floor on the per-frame sum; below it the posterior term has no gradient, above it it has; at F=3.2 with 32 categoricals the
       frame floor on the posterior term has the SAME magnitude as today's per-categorical total (the normalisation is the mean over categoricals,
       so kl_scale keeps its meaning and the arms differ in the named option only).
    D. 21c (M-3): unimix keeps every class probability at or above unimix/K, keeps the KL finite and bounded for a prior that gives a class zero
       mass (the old form returns about 18 nats per categorical), keeps gradients finite, and prior_divergence uses the same mixed probabilities.
    E. 21d (M-4): the st_probs sampler returns an exact one-hot, draws from the right distribution, and its gradient is the probabilities' gradient
       (analytic); the gumbel sampler's gradient on the same loss is NOT (so the test can fail).
    F. VALIDATION: bad option values are refused by name; unimix with core=pc is refused.
    G. WIRING: the loop passes the five keys; configs/universal.yaml carries them at their defaults (off); every option trains (finite losses and
       train_step); growth round-trips the options.
    H. CALIBRATION (C1-C6): on a tiny model and synthetic data every measure is finite and has its stated range; the model's mode and the RNG
       state are restored; sampling is real (dispersion > 0 and sampled error differs from the mode error: falsifier of "it was an argmax").
    I. PILOT GATE: gate_arm passes an arm equal to base, and fails each of W0, W1, W2, W3, W4 when that one thing is broken; calibration moves FLAG
       but never fail; each arm differs from its comparator in exactly the named keys and every key is a real WorldModel argument.

Run: PYTHONPATH=. python tests/world_model/_wm_objective_smoke.py
"""
import inspect
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.world_model.growth import Dims, build_from_arch   # noqa: E402
from developmental_ai.world_model.rssm import RSSM, StraightThroughCategorical, WorldModel   # noqa: E402

NAME = "wm-objective"
N = [0]
S, C = 32, 32


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def raises(fn, needle):
    try:
        fn()
    except (ValueError, TypeError) as e:
        return needle in str(e)
    return False


def legacy_kl(prior_logits, posterior_logits):
    """The body of compute_kl_loss as it was before WP-21 (inline copy: the reference the off-state must equal)."""
    b = prior_logits.shape[0]
    prior = prior_logits.view(b, S, C)
    posterior = posterior_logits.view(b, S, C)
    pp, qq = F.softmax(prior, dim=-1), F.softmax(posterior, dim=-1)
    pl = (qq.detach() * (torch.log(qq.detach() + 1e-8) - torch.log(pp + 1e-8))).sum(dim=-1)
    ql = (qq * (torch.log(qq + 1e-8) - torch.log(pp.detach() + 1e-8))).sum(dim=-1)
    return 1.0 * torch.clamp(pl, min=0.1).mean() + 0.1 * torch.clamp(ql, min=0.1).mean()


def rssm(**opts):
    r = RSSM(obs_dim=16, action_dim=4, stochastic_size=S, stochastic_classes=C, deterministic_size=16, hidden_size=16)
    if opts:
        r.configure_objective(**opts)
    return r


def near_logits(seed, eps=0.05, B=6):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(B, S * C, generator=g)
    return base, base + eps * torch.randn(B, S * C, generator=g)


def tiny_wm(seed=0, **kw):
    torch.manual_seed(seed)
    return WorldModel(obs_dim=3 * 32 * 32, action_dim=6, stochastic_size=4, stochastic_classes=4, deterministic_size=32,
                      hidden_dim=32, pixel_obs=True, image_size=32, recon_reduction="sum", inverse_dynamics=True,
                      inverse_input="embed", **kw)


def data(seed=0, B=2, T=6):
    g = torch.Generator().manual_seed(seed)
    o = torch.rand(B, T, 3 * 32 * 32, generator=g)
    a = F.one_hot(torch.randint(0, 6, (B, T), generator=g), 6).float()
    return o, a, torch.zeros(B, T), torch.ones(B, T)


def main():
    # ---- A. off is bit-identical
    pri, pos = near_logits(1, eps=2.0)
    r0 = rssm()
    check(r0._legacy_objective(), "A. the default RSSM is on the legacy objective")
    check(torch.equal(r0.compute_kl_loss(pri, pos), legacy_kl(pri, pos)), "A. default compute_kl_loss equals the pre-WP-21 formula bit for bit")
    cat = StraightThroughCategorical(S, C)
    cat.train()
    lg = torch.randn(5, S * C)
    torch.manual_seed(7)
    a1 = cat(lg)
    torch.manual_seed(7)
    a2 = F.gumbel_softmax(lg.view(5, S, C), tau=1.0, hard=True, dim=-1).view(5, -1)
    check(torch.equal(a1, a2), "A. default sampler equals gumbel_softmax(hard=True) with the same seed, bit for bit")
    cat.eval()
    b1 = cat(lg)
    idx = torch.argmax(lg.view(5, S, C), dim=-1)
    probs = F.softmax(lg.view(5, S, C), dim=-1)
    b2 = (F.one_hot(idx, C).float() + probs - probs.detach()).view(5, -1)
    check(torch.equal(b1, b2), "A. default eval sampler equals the pre-WP-21 argmax expression")
    wd, wx = tiny_wm(0), tiny_wm(0, kl_dyn_floor="perfeature", kl_rep_floor="perfeature", kl_rep_free_nats=0.1, unimix=0.0, z_sampler="gumbel")
    ik = wd.init_kwargs
    check(all(k in ik for k in ("kl_dyn_floor", "kl_rep_floor", "kl_rep_free_nats", "unimix", "z_sampler")),
          "A. WorldModel records the five options in init_kwargs (so world_model_arch.json and growth carry them)")
    o, a, rr, cc = data()
    wd.train(), wx.train()
    torch.manual_seed(3)
    ld = wd.compute_loss(o, a, rr, cc)
    torch.manual_seed(3)
    lx = wx.compute_loss(o, a, rr, cc)
    check(torch.equal(ld["total"], lx["total"]), "A. a default-built model and an explicitly-default-built one give identical total losses")

    # ---- B. 21a
    pri, pos = near_logits(2, eps=0.05)
    pri_o = pri.clone().requires_grad_(True)
    legacy_kl(pri_o, pos).backward()
    check(float(pri_o.grad.abs().max()) == 0.0, "B. DEFECT: with every categorical under 0.1 nats the old dynamics term gives the prior exactly zero gradient")
    r1 = rssm(kl_dyn_floor="none")
    pri_n = pri.clone().requires_grad_(True)
    r1.compute_kl_loss(pri_n, pos).backward()
    check(float(pri_n.grad.abs().max()) > 0.0 and bool(torch.isfinite(pri_n.grad).all()), "B. kl_dyn_floor=none gives the prior a finite, non-zero gradient")

    # ---- C. 21b
    r2 = rssm(kl_dyn_floor="none", kl_rep_floor="frame", kl_rep_free_nats=1.0)
    pri_c, pos_c = near_logits(3, eps=0.02)
    pos_g = pos_c.clone().requires_grad_(True)
    r2.compute_kl_loss(pri_c, pos_g).backward()
    check(float(pos_g.grad.abs().max()) == 0.0, "C. per-frame sum below the floor (1 nat): the posterior term has no gradient")
    pri_f, pos_f = near_logits(4, eps=3.0)
    pos_h = pos_f.clone().requires_grad_(True)
    r2.compute_kl_loss(pri_f, pos_h).backward()
    check(float(pos_h.grad.abs().max()) > 0.0, "C. per-frame sum above the floor: the posterior term has a gradient")
    same = torch.randn(4, S * C)
    legacy_val = legacy_kl(same, same)
    r3 = rssm(kl_dyn_floor="perfeature", kl_rep_floor="frame", kl_rep_free_nats=3.2)
    check(abs(float(r3.compute_kl_loss(same, same)) - float(legacy_val)) < 1e-6 and abs(float(legacy_val) - 0.11) < 1e-6,
          "C. at F=3.2 over 32 categoricals the frame floor equals today's total allowance: loss(q=p) = 0.11 in both (normalisation kept)")

    # ---- D. 21c
    q_l = torch.full((3, S, C), -1e4)
    q_l[:, :, 0] = 1e4
    p_l = torch.full((3, S, C), -1e4)
    p_l[:, :, 1] = 1e4
    q_l, p_l = q_l.view(3, -1), p_l.view(3, -1)
    old = float(legacy_kl(p_l, q_l))
    r4 = rssm(unimix=0.01)
    pg = p_l.clone().requires_grad_(True)
    new = r4.compute_kl_loss(pg, q_l)
    new.backward()
    check(old > 15.0 and float(new) < 10.0 and float(new) < old / 2 and math.isfinite(float(new)),
          "D. a prior with zero mass on the posterior's class: old KL term %.2f, unimix %.2f (bounded, finite)" % (old, float(new)))
    check(bool(torch.isfinite(pg.grad).all()), "D. gradients stay finite under unimix with saturated logits")
    mp = r4.categorical.mixed_probs(torch.randn(2, S, C) * 50)
    check(float(mp.min()) >= 0.01 / C - 1e-9 and bool(torch.allclose(mp.sum(-1), torch.ones(2, S), atol=1e-5)),
          "D. every class probability is at least unimix/K and each categorical still sums to 1")
    pd = r4.prior_divergence(p_l, q_l)
    check(math.isfinite(float(pd)) and float(pd) > 0.0, "D. prior_divergence uses the mixed probabilities (finite on the saturated case)")

    # ---- E. 21d
    cat2 = StraightThroughCategorical(S, C)
    cat2.mode = "st_probs"
    cat2.train()
    lg1 = torch.randn(1, S * C)
    z = cat2(lg1)
    zz = z.view(S, C)
    # `hard + probs - probs.detach()` is evaluated left to right, so the value is one-hot only up to float rounding (about 1e-8); it is not bit-exact
    check(bool(torch.allclose(zz, zz.round(), atol=1e-6)) and bool(torch.allclose(zz.sum(-1), torch.ones(S), atol=1e-6))
          and bool((zz.round().sum(-1) == 1).all()), "E. st_probs returns a one-hot per categorical (to float rounding)")
    two = torch.tensor([[1.5, 0.0, -1.0, 0.3] + [-30.0] * (C - 4)] * S).view(1, -1)
    torch.manual_seed(0)
    counts = torch.zeros(C)
    for _ in range(3000):
        counts += cat2(two).view(S, C)[0]
    freq = counts / 3000.0
    target = F.softmax(two.view(S, C)[0], dim=-1)
    check(float((freq - target).abs().max()) < 0.05, "E. st_probs draws from the categorical (max frequency error %.3f)" % float((freq - target).abs().max()))
    w = torch.randn(1, S, C)

    def grad_of(mode, seed):
        c = StraightThroughCategorical(S, C)
        c.mode = mode
        c.train()
        l = lg1.clone().requires_grad_(True)
        torch.manual_seed(seed)
        (c(l).view(1, S, C) * w).sum().backward()
        return l.grad.view(S, C)

    p = F.softmax(lg1.view(S, C), dim=-1)
    analytic = p * (w[0] - (p * w[0]).sum(-1, keepdim=True))
    check(bool(torch.allclose(grad_of("st_probs", 1), analytic, atol=1e-5)), "E. st_probs gradient equals the analytic gradient of the probabilities")
    check(float((grad_of("gumbel", 1) - analytic).abs().max()) > 1e-3, "E. falsifier: gumbel_softmax gradient on the same loss is NOT the probabilities' gradient")

    # ---- F. validation
    check(raises(lambda: rssm(kl_dyn_floor="x"), "kl_dyn_floor"), "F. a bad kl_dyn_floor is refused by name")
    check(raises(lambda: rssm(kl_rep_floor="x"), "kl_rep_floor"), "F. a bad kl_rep_floor is refused by name")
    check(raises(lambda: rssm(z_sampler="x"), "z_sampler"), "F. a bad z_sampler is refused by name")
    check(raises(lambda: rssm(unimix=1.5), "unimix"), "F. unimix outside [0, 1) is refused")
    check(raises(lambda: tiny_wm(core="pc", unimix=0.01), "unimix"), "F. unimix with core=pc is refused")

    # ---- G. wiring and training
    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    check(all(f'{k}=' in src and f'"{k}"' in src for k in ("kl_dyn_floor", "kl_rep_floor", "kl_rep_free_nats", "unimix", "z_sampler")),
          "G. the loop reads the five world_model keys")
    import yaml
    wmc = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))["world_model"]
    check((wmc["kl_dyn_floor"], wmc["kl_rep_floor"], wmc["kl_rep_free_nats"], wmc["unimix"], wmc["z_sampler"])
          == ("perfeature", "perfeature", 0.1, 0.0, "gumbel"), "G. configs/universal.yaml carries the five keys at their defaults (every option off)")
    for opts in ({"kl_dyn_floor": "none"}, {"kl_dyn_floor": "none", "kl_rep_floor": "frame", "kl_rep_free_nats": 1.0},
                 {"unimix": 0.01}, {"z_sampler": "st_probs"}):
        m = tiny_wm(1, **opts)
        m.train()
        L = m.compute_loss(*data())
        met = m.train_step(*data(1))
        check(all(math.isfinite(float(L[k])) for k in ("total", "reconstruction", "kl")) and all(math.isfinite(float(v)) for v in met.values()),
              "G. %s: finite losses and a finite train_step" % opts)
    mg = build_from_arch(dict(tiny_wm(0, kl_dyn_floor="none", unimix=0.01).init_kwargs), Dims(64, 4, 4))
    check(mg.rssm.kl_dyn_floor == "none" and abs(mg.rssm.unimix - 0.01) < 1e-9, "G. growth rebuilds a model with the options preserved")

    # ---- H. calibration
    from tools import wm_calibration as CAL

    class XS:                                   # the part of tools/rssm_size_experiment.py the calibration needs
        @staticmethod
        def make_batch(obs, act, starts, seq, device):
            o = np.stack([obs[s:s + seq] for s in starts]).astype(np.float32) / 255.0
            a = np.zeros((len(starts), seq, 6), np.float32)
            for i, s in enumerate(starts):
                a[i, np.arange(seq), act[s:s + seq]] = 1.0
            B = len(starts)
            return (torch.from_numpy(o.reshape(B, seq, -1)), torch.from_numpy(a), torch.zeros(B, seq), torch.ones(B, seq))

    rng = np.random.default_rng(0)
    obs_np = rng.integers(0, 255, size=(60, 3 * 32 * 32), dtype=np.uint8)
    act_np = rng.integers(0, 6, size=60)
    starts = np.array([0, 10, 20, 30], dtype=np.int64)
    m = tiny_wm(2)
    m.train()
    rng_before = torch.get_rng_state().clone()
    cal = CAL.calibration(m, obs_np, act_np, starts, 10, torch.device("cpu"), XS, context=4, horizon=5, n_samples=3, batch=2)
    check(torch.equal(rng_before, torch.get_rng_state()) and m.training and m.rssm.categorical.training,
          "H. the model's mode and the RNG state are restored after a measurement")
    flat = [cal["C1_mode_mse"], cal["C2_sampled_mse"], cal["C3_best_of_n_mse"], cal["C4_dispersion"], cal["C5_drift_ratio_last_to_1"], cal["z_info"],
            cal["C6_reliability"]["ece"]] + list(cal["C5_drift_kl"].values())
    check(set(cal["C5_drift_kl"]) == {"1", "4"}, "H. drift is reported only for the k that fit the horizon (1 and 4 of 1, 4, 12 at horizon 5)")
    check(all(math.isfinite(x) for x in flat), "H. every measure is finite")
    check(cal["C3_best_of_n_mse"] <= cal["C2_sampled_mse"] + 1e-9, "H. best-of-N error is never above the mean sampled error")
    check(0.0 <= cal["C6_reliability"]["ece"] <= 1.0 and 0.0 <= cal["C6_reliability"]["hit_rate"] <= 1.0, "H. reliability error and hit rate are in [0, 1]")
    check(cal["C4_dispersion"] > 0.0 and abs(cal["C2_sampled_mse"] - cal["C1_mode_mse"]) > 1e-9,
          "H. falsifier: sampling is real (dispersion %.3f > 0 and the sampled error differs from the argmax error)" % cal["C4_dispersion"])
    check(CAL.reading({"C4_dispersion": 0.5, "C5_drift_ratio_last_to_1": 5.0})["under_dispersed"]
          and CAL.reading({"C4_dispersion": 0.5, "C5_drift_ratio_last_to_1": 5.0})["drifting"]
          and not CAL.reading({"C4_dispersion": 1.0, "C5_drift_ratio_last_to_1": 2.0})["drifting"], "H. the H-C reading rule (under-dispersed below 0.8, drifting above 4x)")
    b = {"C2_sampled_mse": 1.0, "C3_best_of_n_mse": 1.0, "C4_dispersion": 1.0, "C5_drift_kl": {"1": 1.0, "4": 1.0, "12": 1.0}}
    check(CAL.flags(b, b) == [] and len(CAL.flags(b, dict(b, C2_sampled_mse=1.3))) == 1 and len(CAL.flags(b, dict(b, C4_dispersion=1.4))) == 1,
          "H. flags: none for an equal arm; one for C2 worse by > 25 %; one for dispersion moving > 0.25 further from 1")

    # ---- I. pilot gate
    from tools import wm_pilot as P

    def run(**kw):
        d = {"params": 100, "s_per_step": 1.0, "act_ms_2_streams": 1.0, "peak_vram_mb": 100.0,
             "curve": [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                       {"step": 100, "z_info": 5.0, "open_loop_mse": 0.5, "recon": 0.5}],
             "calibration": {"C2_sampled_mse": 1.0, "C3_best_of_n_mse": 1.0, "C4_dispersion": 1.0, "C5_drift_kl": {"1": 1.0, "4": 1.0, "12": 1.0}}}
        d.update(kw)
        return d

    base = run()
    check(P.gate_arm(base, run(), CAL)["passed"], "I. an arm equal to base passes the gate")
    cases = {"W0": run(params=106), "W2": run(curve=[{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                                                     {"step": 100, "z_info": 0.4, "open_loop_mse": 0.5, "recon": 0.5}]),
             "W3": run(curve=[{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                              {"step": 100, "z_info": 5.0, "open_loop_mse": 0.56, "recon": 0.5}]),
             "W4": run(s_per_step=1.3), "W1": {"diverged_at": 7, "curve": [], "params": 100}}
    for gname, arm in cases.items():
        g = P.gate_arm(base, arm, CAL)
        check((not g["passed"]) and not g["gates"][gname]["ok"], "I. %s fails when that one thing is broken" % gname)
    decl = P.gate_arm(base, run(curve=[{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                                       {"step": 100, "z_info": 5.0, "open_loop_mse": 0.5, "recon": 0.5},
                                       {"step": 200, "z_info": 2.0, "open_loop_mse": 0.5, "recon": 0.5}]), CAL)
    check(not decl["passed"] and not decl["gates"]["W2"]["ok"], "I. W2 also fails a z-info that fell below half of its own maximum")
    fl = P.gate_arm(base, run(calibration=dict(base["calibration"], C2_sampled_mse=1.5)), CAL)
    check(fl["passed"] and len(fl["calibration_flags"]) == 1, "I. a calibration move is FLAGGED and does not fail the arm")
    diff = lambda a, b: {k for k in set(P.ARMS[a]) | set(P.ARMS[b]) if P.ARMS[a].get(k) != P.ARMS[b].get(k)}
    check(P.ARMS["base"] == {}, "I. the base arm has no overlay")
    check(diff("21a", "base") == {"kl_dyn_floor"} and diff("21c", "base") == {"unimix"} and diff("21d", "base") == {"z_sampler"}
          and diff("21b1", "21a") == {"kl_rep_floor", "kl_rep_free_nats"} and diff("21b32", "21b1") == {"kl_rep_free_nats"},
          "I. each arm differs from its comparator in exactly the named option (one difference per arm, ADR-009)")
    sig = set(inspect.signature(WorldModel.__init__).parameters)
    check(all(k in sig for arm in P.ARMS.values() for k in arm), "I. every overlay key is a real WorldModel argument")
    # wm29_pilot crashed on `main` at its fifth arm: an overlay key (inverse_dynamics) named an argument build() sets itself ("multiple values for keyword
    # argument"), and no test had built the arms. Every arm now has to BUILD, and an overlay overrides the composed setting.
    from tools import rssm_size_experiment as XB
    cpu = torch.device("cpu")
    built = {name: XB.build("tiny", 128, cpu, core="rssm", wm=overlay)[0] for name, overlay in P.ARMS.items()}
    check(len(built) == len(P.ARMS), "I. every pilot arm (%d) builds a model" % len(built))
    check(built["base"].inverse_head is not None and built["29noinv"].inverse_head is None and built["29cyc_noinv"].inverse_head is None
          and built["29cyc_noinv"].anchored_cycle is not None, "I. an overlay overrides a composed setting: 29noinv has no inverse head, base has one, 29cyc_noinv has the loop")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
