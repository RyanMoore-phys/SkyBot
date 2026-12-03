"""WP-29 (GOV-019 section 6): anchored forward-backward consistency, behind a default-off switch.

Born 2026-10-29. docs/research/res-011-world-model-math-critique-and-human-like-options.md 4.5; plan docs/governance/gov-019-world-model-objective-and-structure-plan.md
section 6; decision docs/decisions/adr-009-world-model-changes-are-selectable-options.md; protocol docs/assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md.
This suite is the build-time contract. Whether the loop makes the forward model more accurate or the learning faster is decided by the pilot (tools/wm_pilot.py,
arms 29back .. 29cyc_noinv) and the A/B, not here.

Contracts:
    A. OFF IS INVISIBLE: no anchored_cycle / mode off / mode False (YAML) build no module, no extra state_dict keys, no loss entry, and the same loss.
    B. VALIDATION by name: bad mode, unknown key, empty horizons, negative weight, hidden 0, non-boolean freeze_backward, core pc.
    C. THE REVERSE MODEL IS PAIRED RIGHT AND LEARNS FROM TRUTH: on a fixture with an exact backward relation (y_{j-1} = y_j - shift[a_{j-1}]) the backward loss falls
       a lot; with the actions permuted, or shifted one step (the off-by-one the codebase has had before), it does not (falsifiers).
    D. 29a TOUCHES ONLY THE REVERSE MODEL: in mode `back` the gradient of the whole loss on every RSSM and encoder parameter equals the gradient without the package.
    E. 29b: THE GRADIENT GOES WHERE THE DESIGN SAYS: the cycle loss reaches the forward model (GRU), never the encoder or the posterior (the start is detached), and never
       the reverse model when it is frozen; with freeze_backward false (the falsifier) it DOES reach the reverse model.
    F. IT TRAINS: both modes give finite losses and a finite train_step; the metrics carry cy_back, and in cycle mode cy_cycle and cy_ratio.
    G. PERSISTENCE: state_dict round-trips; rebuilding from the recorded arch keeps the option; growth refuses it by name; horizons longer than the sequence are skipped.
    H. THE PILOT'S GATE FOR WP-29: the wp29 profile gates parameters (<= 1.10 x), z-info, pixels and cost; diagnostics and the falsifier are reported and never gated;
       benefit is reported; every arm differs from its comparator in exactly the named key; the unfrozen falsifier is compared with the frozen arm.

Run: PYTHONPATH=. python tests/world_model/_wm_anchored_cycle_smoke.py
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.world_model import anchored_cycle as AC   # noqa: E402
from developmental_ai.world_model.growth import Dims, build_from_arch   # noqa: E402
from developmental_ai.world_model.rssm import WorldModel   # noqa: E402

NAME = "wm-anchored-cycle"
N = [0]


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


def tiny(seed=0, **kw):
    torch.manual_seed(seed)
    return WorldModel(obs_dim=3 * 32 * 32, action_dim=6, stochastic_size=4, stochastic_classes=4, deterministic_size=32,
                      hidden_dim=32, pixel_obs=True, image_size=32, recon_reduction="sum", inverse_dynamics=True,
                      inverse_input="embed", **kw)


def data(seed=0, B=2, T=10):
    g = torch.Generator().manual_seed(seed)
    o = torch.rand(B, T, 3 * 32 * 32, generator=g)
    a = F.one_hot(torch.randint(0, 6, (B, T), generator=g), 6).float()
    return o, a, torch.zeros(B, T), torch.ones(B, T)


def has_grad(params):
    return any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in params)


def main():
    # ---- A. off is invisible
    base = tiny(0)
    check(base.anchored_cycle is None, "A. the default model has no anchored_cycle module")
    off = [tiny(0, anchored_cycle={"mode": "off"}), tiny(0, anchored_cycle={"mode": False}), tiny(0, anchored_cycle={})]
    check(all(m.anchored_cycle is None for m in off) and all(set(m.state_dict()) == set(base.state_dict()) for m in off),
          "A. mode off, mode False (YAML) and an empty block build nothing and add no state_dict keys")
    o, a, r, c = data()
    torch.manual_seed(5)
    l0 = base.compute_loss(o, a, r, c)
    torch.manual_seed(5)
    l1 = off[0].compute_loss(o, a, r, c)
    check(torch.equal(l0["total"], l1["total"]) and "anchored_cycle" not in l1, "A. identical total loss and no loss entry when off")

    # ---- B. validation
    check(raises(lambda: tiny(anchored_cycle={"mode": "x"}), "mode"), "B. a bad mode is refused by name")
    check(raises(lambda: tiny(anchored_cycle={"mode": "cycle", "bogus": 1}), "bogus"), "B. an unknown key is refused by name")
    check(raises(lambda: tiny(anchored_cycle={"mode": "cycle", "horizons": []}), "horizons"), "B. empty horizons are refused")
    check(raises(lambda: tiny(anchored_cycle={"mode": "cycle", "cycle_weight": -1.0}), "cycle_weight"), "B. a negative weight is refused")
    check(raises(lambda: tiny(anchored_cycle={"mode": "cycle", "hidden": 0}), "hidden"), "B. hidden 0 is refused")
    check(raises(lambda: tiny(anchored_cycle={"mode": "cycle", "freeze_backward": "yes"}), "freeze_backward"), "B. a non-boolean freeze_backward is refused")
    check(raises(lambda: tiny(core="pc", anchored_cycle={"mode": "cycle"}), "pc"), "B. core pc is refused")

    # ---- C. pairing and learning from truth (a fixture with an exact backward relation)
    cfg = AC.parse({"mode": "back", "horizons": [4], "hidden": 64})

    def fixture(seed=0, B=48, T=10, H=8, S=2, C_=4, A=3):
        g = torch.Generator().manual_seed(seed)
        shift = torch.randn(A, H, generator=g)
        acts = torch.randint(0, A, (B, T), generator=g)
        h = torch.zeros(B, T, H)
        h[:, 0] = torch.randn(B, H, generator=g)
        for j in range(T - 1):
            h[:, j + 1] = h[:, j] + shift[acts[:, j]]                    # y_{j+1} = y_j + shift[a_j]  =>  y_{j-1} = y_j - shift[a_{j-1}]
        probs = torch.full((B, T, S * C_), 1.0 / C_)
        return torch.cat([h, probs], dim=-1), F.one_hot(acts, A).float(), (H, S, C_, A)

    def train_b(y, acts, dims, perm=None, shift_by=0, steps=250):
        torch.manual_seed(1)
        m_ = AC.AnchoredCycle(dims[0], dims[1], dims[2], dims[3], cfg)
        opt = torch.optim.Adam(m_.parameters(), lr=3e-3)
        idx = torch.arange(0, 6)
        a_used = acts if perm is None else acts[perm]
        if shift_by:
            a_used = torch.roll(a_used, shifts=shift_by, dims=1)
        first = float(m_.back_loss(y, a_used, 4, idx).detach())
        for _ in range(steps):
            opt.zero_grad()
            loss = m_.back_loss(y, a_used, 4, idx)
            loss.backward()
            opt.step()
        return first, float(m_.back_loss(y, a_used, 4, idx).detach())

    y_fx, a_fx, dims = fixture()
    f_real, l_real = train_b(y_fx, a_fx, dims)
    _f_perm, l_perm = train_b(y_fx, a_fx, dims, perm=torch.randperm(y_fx.shape[0], generator=torch.Generator().manual_seed(3)))
    _f_off, l_off = train_b(y_fx, a_fx, dims, shift_by=1)
    # the z part of the loss has a constant floor here (the targets are uniform: cross-entropy ln 4); compare what is ABOVE it, i.e. the h part
    floor = math.log(4)
    h_real, h_perm, h_off = l_real - floor, l_perm - floor, l_off - floor
    check(f_real - l_real > 1.0, "C. the backward loss falls on an exactly invertible fixture (%.2f -> %.2f)" % (f_real, l_real))
    check(h_perm > 1.8 * h_real + 0.05, "C. falsifier: with the actions permuted across windows the h error stays high (%.3f vs %.3f)" % (h_perm, h_real))
    check(h_off > 1.8 * h_real + 0.05, "C. falsifier: with the actions shifted one step (an off-by-one pairing) the h error stays high (%.3f vs %.3f)" % (h_off, h_real))

    # ---- D. mode `back` touches only the reverse model
    def total_grads(mode_cfg):
        mm = tiny(2, anchored_cycle=mode_cfg)
        mm.train()
        mm.zero_grad()
        torch.manual_seed(6)
        L = mm.compute_loss(*data(2))
        L["total"].backward()
        shared = [p for n, p in mm.named_parameters() if not n.startswith("anchored_cycle.")]
        return [None if p.grad is None else p.grad.clone() for p in shared]

    g_base, g_back = total_grads(None), total_grads({"mode": "back"})
    same = all((x is None and y is None) or (x is not None and y is not None and torch.allclose(x, y, atol=1e-6)) for x, y in zip(g_base, g_back))
    check(same, "D. in mode back the gradient on every RSSM / encoder / head parameter equals the gradient without the package")

    # ---- E. mode cycle: where the gradient goes
    def cycle_grads(freeze):
        mm = tiny(3, anchored_cycle={"mode": "cycle", "freeze_backward": freeze})
        mm.train()
        mm.zero_grad()
        oo, aa, _r, _c = data(3)
        st, inf = mm.observe_sequence(oo, aa)
        y = mm.anchored_cycle.real_states(st, inf)
        idx = torch.arange(0, 6)
        loss = mm.anchored_cycle.cycle_loss(mm.rssm, st, y, aa, 4, idx)
        loss.backward()
        return mm, float(loss)

    mf, lf = cycle_grads(True)
    check(math.isfinite(lf) and has_grad(list(mf.rssm.gru.parameters())) and has_grad(list(mf.rssm.prior_net.parameters())),
          "E. the cycle loss reaches the forward model (GRU and prior)")
    check(not has_grad(list(mf.encoder.parameters())) and not has_grad(list(mf.rssm.posterior_net.parameters())),
          "E. it never reaches the encoder or the posterior (the start of the loop is detached)")
    check(not has_grad(list(mf.anchored_cycle.parameters())), "E. with the reverse model FROZEN it receives no gradient from the cycle")
    mu, _lu = cycle_grads(False)
    check(has_grad(list(mu.anchored_cycle.parameters())), "E. falsifier: with freeze_backward false the cycle DOES train the reverse model")

    # ---- F. it trains
    for mode in ("back", "cycle"):
        mm = tiny(7, anchored_cycle={"mode": mode})
        met = mm.train_step(*data(4))
        met2 = mm.train_step(*data(5))
        want = {"anchored_cycle", "cy_back"} | ({"cy_cycle", "cy_ratio"} if mode == "cycle" else set())
        check(all(math.isfinite(v) for v in met.values()) and all(math.isfinite(v) for v in met2.values()) and want <= set(met),
              "F. %s: finite train_steps and the metrics %s" % (mode, sorted(want)))

    # ---- G. persistence, growth, horizons
    ma = tiny(8, anchored_cycle={"mode": "cycle", "horizons": [4, 16]})
    mb = tiny(9, anchored_cycle={"mode": "cycle", "horizons": [4, 16]})
    mb.load_state_dict(ma.state_dict(), strict=True)
    check(any(k.startswith("anchored_cycle.net") for k in ma.state_dict()), "G. the state_dict holds the reverse model and loads strictly")
    rb = build_from_arch(dict(ma.init_kwargs))
    check(rb.anchored_cycle is not None and rb.anchored_cycle.mode == "cycle", "G. rebuilding from the recorded arch keeps the option")
    check(raises(lambda: build_from_arch(dict(ma.init_kwargs), Dims(64, 4, 4)), "anchored_cycle"), "G. growth refuses an anchored_cycle model by name")
    check(math.isfinite(float(ma.compute_loss(*data(6, T=6))["anchored_cycle"])), "G. horizons [4, 16] on a 6-step sequence: the 16 is skipped and the loss is finite")

    # ---- H. the pilot's gate for WP-29
    from tools import wm_calibration as CAL
    from tools import wm_pilot as P

    def run(profile="wp29", **kw):
        d = {"profile": profile, "params": 100, "s_per_step": 1.0, "act_ms_2_streams": 1.0, "peak_vram_mb": 100.0,
             "curve": [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                       {"step": 100, "z_info": 5.0, "open_loop_mse": 0.5, "recon": 0.5}],
             "calibration": {"C2_sampled_mse": 1.0, "C2_sampled_mse_by_step": [0.5, 1.0], "C3_best_of_n_mse": 1.0, "C4_dispersion": 1.0,
                             "C5_drift_kl": {"1": 1.0, "4": 1.0, "12": 1.0}, "C5_drift_ratio_last_to_1": 2.0},
             "anchored_cycle_last": {"cy_back": 1.0, "cy_cycle": 1.5, "cy_ratio": 1.5}}
        d.update(kw)
        return d

    b = run("wp21", anchored_cycle_last=None)
    g_ok = P.gate_arm(b, run(), CAL)
    check(g_ok["passed"] is True and "benefit" in g_ok and g_ok["benefit"]["open_loop_ratio"] == 1.0 and g_ok["benefit"]["cy_ratio"] == 1.5,
          "H. a wp29 arm equal to base passes and carries a benefit report")
    check(P.gate_arm(b, run(params=112), CAL)["passed"] is False and P.gate_arm(b, run(params=108), CAL)["passed"] is True,
          "H. parameters <= 1.10 x base for WP-29 (108 passes, 112 fails)")
    worse = [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0}, {"step": 100, "z_info": 5.0, "open_loop_mse": 0.6, "recon": 0.5}]
    check(P.gate_arm(b, run(curve=worse), CAL)["passed"] is False, "H. wp29 gates pixels: an open-loop error 1.2 x base fails")
    d_ = P.gate_arm(b, run("diag"), CAL)
    f_ = P.gate_arm(b, run("falsifier29"), CAL)
    check(d_["passed"] is None and d_["passed_gates"] is True and f_["passed"] is None and "benefit" in f_,
          "H. diagnostic and falsifier arms are reported, never gated")
    runs = {"base": b, "29cyc": run(), "29cyc_unfrozen": run("falsifier29", anchored_cycle_last={"cy_back": 1.0, "cy_cycle": 0.9, "cy_ratio": 0.9})}
    v = P.make_verdict(runs, 100, CAL)
    fz = v["falsifiers"]["29cyc_unfrozen"]
    check(v["passed_arms"] == ["29cyc"] and fz["open_loop_vs_frozen"] == 1.0 and fz["cycle_loss_vs_frozen"] == 0.6,
          "H. the verdict counts only the gated arm and compares the unfrozen falsifier with the frozen arm (cycle loss 0.6 x, open-loop 1.0 x)")
    diff = lambda x, y: {k for k in set(P.ARMS[x]) | set(P.ARMS[y]) if P.ARMS[x].get(k) != P.ARMS[y].get(k)}
    inner = lambda x, y: {k for k in set(P.ARMS[x]["anchored_cycle"]) | set(P.ARMS[y]["anchored_cycle"]) if P.ARMS[x]["anchored_cycle"].get(k) != P.ARMS[y]["anchored_cycle"].get(k)}
    check(diff("29noinv", "base") == {"inverse_dynamics"} and diff("29cyc_noinv", "29noinv") == {"anchored_cycle"} and inner("29cyc_unfrozen", "29cyc") == {"freeze_backward"}
          and inner("29cyc", "29back") == {"mode"} and all(AC.parse(P.ARMS[n]["anchored_cycle"]) is not None for n in ("29back", "29cyc", "29cyc_unfrozen", "29cyc_noinv")),
          "H. every WP-29 arm differs from its comparator in exactly the named key and every block parses")
    check(all(not n.startswith("29") for n in P.DEFAULT_ARMS) and P.WP29_ARMS[0] == "base", "H. the default pilot arms are the WP-21 arms; WP-29 is selected with --arms")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
