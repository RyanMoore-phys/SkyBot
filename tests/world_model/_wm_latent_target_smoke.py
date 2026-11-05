"""WP-22 (GOV-019 section 4): a JEPA-style latent-prediction target inside the RSSM, decoder-free in mode `free`, behind a default-off switch.

Born 2026-10-29. docs/research/res-011-world-model-math-critique-and-human-like-options.md 4.1; plan docs/governance/gov-019-world-model-objective-and-structure-plan.md
section 4; decision docs/decisions/adr-009-world-model-changes-are-selectable-options.md; protocol docs/assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md.
This suite is the build-time contract. Whether the target LEARNS BETTER, or whether `free` keeps what the agent needs, is decided by the pilot
(tools/wm_pilot.py, arms 22aux .. 22free_nog) and the A/B, not here.

Contracts:
    A. OFF IS INVISIBLE: no latent_target / mode off / mode False (YAML reads an unquoted `off` as False) build no module, no extra state_dict keys,
       no loss entry, and the same loss as a model built without the argument.
    B. VALIDATION by name: bad mode, unknown key, empty horizons, ema outside [0,1), pixel_weight outside [0,1], non-pixel observations, core pc.
    C. THE TARGET ENCODER: starts equal to the online encoder, has no gradient, moves only by EMA (t' = m t + (1-m) theta, exactly), and the online
       encoder DOES receive the prediction gradient.
    D. THE GUARD WORKS BOTH WAYS: a constant embedding is charged by the variance term; a spread one is not; with the guard off the same collapsed
       encoder costs less (the falsifier of "the guard is what prevents collapse").
    E. MODES: in `free` the pixel loss reaches the decoder and NOTHING else (a detached probe); in `aux` it reaches the encoder; in `lead` the
       pixel term is scaled by pixel_weight (the total differs by exactly (1 - w) x recon_scale x recon).
    F. IT TRAINS: every mode gives finite losses and a finite train_step, the target encoder moves after a step, metrics carry the guard monitors.
    G. PERSISTENCE: state_dict round-trips strictly and holds the target encoder and predictor; rebuilding from the recorded arch keeps the option;
       growth refuses it by name; horizons longer than the sequence are skipped.
    H. THE PILOT'S MEASURES: effective rank separates a spread embedding from a collapsed one; the inverse probe decodes the action when the
       embeddings carry it and sits at the majority rate when they do not (falsifier); embedding_stats and inverse_probe run on a real tiny model.
    I. THE PILOT GATE FOR WP-22: aux gates pixels; lead / free do not; probe and rank gate the three; params <= 1.25 for WP-22 (1.05 for WP-21); the
       falsifier arm is never gated and reports whether it collapsed; every WP-22 arm differs from its comparator in exactly the named key.

Run: PYTHONPATH=. python tests/world_model/_wm_latent_target_smoke.py
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.world_model import latent_target as LT   # noqa: E402
from developmental_ai.world_model.growth import Dims, build_from_arch   # noqa: E402
from developmental_ai.world_model.rssm import WorldModel   # noqa: E402

NAME = "wm-latent-target"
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


def data(seed=0, B=2, T=6):
    g = torch.Generator().manual_seed(seed)
    o = torch.rand(B, T, 3 * 32 * 32, generator=g)
    a = F.one_hot(torch.randint(0, 6, (B, T), generator=g), 6).float()
    return o, a, torch.zeros(B, T), torch.ones(B, T)


def grads_of(params):
    return [p.grad for p in params]


def has_grad(params):
    return any(g is not None and float(g.abs().sum()) > 0.0 for g in grads_of(params))


def main():
    # ---- A. off is invisible
    base = tiny(0)
    check(base.latent_target is None, "A. the default model has no latent_target module")
    off = [tiny(0, latent_target={"mode": "off"}), tiny(0, latent_target={"mode": False}), tiny(0, latent_target={})]
    check(all(m.latent_target is None for m in off), "A. mode off, mode False (YAML's reading of an unquoted off) and an empty block build nothing")
    check(all(set(m.state_dict()) == set(base.state_dict()) for m in off), "A. no extra state_dict keys when off")
    o, a, r, c = data()
    torch.manual_seed(5)
    l0 = base.compute_loss(o, a, r, c)
    torch.manual_seed(5)
    l1 = off[0].compute_loss(o, a, r, c)
    check(torch.equal(l0["total"], l1["total"]) and "latent_target" not in l1, "A. identical total loss and no loss entry when off")

    # ---- B. validation
    check(raises(lambda: tiny(latent_target={"mode": "x"}), "mode"), "B. a bad mode is refused by name")
    check(raises(lambda: tiny(latent_target={"mode": "aux", "bogus": 1}), "bogus"), "B. an unknown key is refused by name")
    check(raises(lambda: tiny(latent_target={"mode": "aux", "horizons": []}), "horizons"), "B. empty horizons are refused")
    check(raises(lambda: tiny(latent_target={"mode": "aux", "ema": 1.0}), "ema"), "B. ema outside [0, 1) is refused")
    check(raises(lambda: tiny(latent_target={"mode": "lead", "pixel_weight": 1.5}), "pixel_weight"), "B. pixel_weight outside [0, 1] is refused")
    check(raises(lambda: WorldModel(obs_dim=8, action_dim=3, pixel_obs=False, stochastic_size=4, stochastic_classes=4, deterministic_size=16,
                                    hidden_dim=16, latent_target={"mode": "aux"}), "pixel"), "B. non-pixel observations are refused")
    check(raises(lambda: tiny(core="pc", latent_target={"mode": "aux"}), "pc"), "B. core pc is refused (not combined in one arm)")

    # ---- C. the target encoder
    m = tiny(1, latent_target={"mode": "aux", "ema": 0.9})
    lt = m.latent_target
    same = all(torch.equal(pt, po) for pt, po in zip(lt.target_encoder.parameters(), m.encoder.parameters()))
    check(same and not any(p.requires_grad for p in lt.target_encoder.parameters()), "C. the target encoder starts equal to the online encoder and has no gradient")
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(0.5)
    before = [p.clone() for p in lt.target_encoder.parameters()]
    lt.update_ema(m.encoder)
    ok = all(torch.allclose(pt, 0.9 * pb + 0.1 * po, atol=1e-6) for pt, pb, po in zip(lt.target_encoder.parameters(), before, m.encoder.parameters()))
    check(ok, "C. update_ema is exactly t' = m t + (1 - m) theta")
    m2 = tiny(2, latent_target={"mode": "aux"})
    m2.train()
    m2.zero_grad()
    out = m2.compute_loss(*data())
    out["latent_target"].backward()
    check(has_grad(list(m2.encoder.parameters())) and not has_grad(list(m2.latent_target.target_encoder.parameters()))
          and has_grad(list(m2.latent_target.predictor.parameters())),
          "C. the prediction loss reaches the online encoder and the predictor, never the target encoder")

    # ---- D. the guard works both ways
    cfg = LT.parse({"mode": "aux"})
    probe = LT.LatentTarget(tiny(0).encoder, 8, cfg)
    const = torch.zeros(64, probe.D) + 0.3
    lv_c, lc_c, _ = probe._anticollapse(const)
    spread = torch.randn(256, probe.D, generator=torch.Generator().manual_seed(0))
    lv_s, lc_s, _ = probe._anticollapse(spread)
    check(float(lv_c) > 0.4 and float(lv_s) == 0.0 and float(lc_s) < 0.5,
          "D. a constant embedding is charged by the variance term (%.2f) and a spread one is not (%.2f, cov %.2f)" % (float(lv_c), float(lv_s), float(lc_s)))

    def collapsed_loss(guard):
        mm = tiny(3, latent_target={"mode": "aux", "anticollapse": guard})
        with torch.no_grad():
            for p in mm.encoder.parameters():
                p.zero_()                                              # every embedding is now the same constant
        mm.eval()
        oo, aa, _r, _c = data(1)
        st, inf = mm.observe_sequence(oo, aa)
        return float(mm.latent_target.loss(mm.rssm, st, inf, oo, aa))

    on, offg = collapsed_loss(True), collapsed_loss(False)
    check(on - offg > 0.3, "D. falsifier: with the guard off the same collapsed encoder costs %.2f less, so the guard is what charges collapse" % (on - offg))

    # ---- E. modes
    def recon_grads(mode_cfg):
        mm = tiny(4, latent_target=mode_cfg)
        mm.train()
        mm.zero_grad()
        torch.manual_seed(2)
        L = mm.compute_loss(*data(2))
        L["reconstruction"].backward()
        shared = list(mm.encoder.parameters()) + list(mm.rssm.parameters())
        return has_grad(list(mm.decoder.parameters())), has_grad(shared)

    dec_f, sh_f = recon_grads({"mode": "free"})
    dec_a, sh_a = recon_grads({"mode": "aux"})
    check(dec_f and not sh_f, "E. free: the pixel loss trains the decoder (a probe) and reaches no encoder or RSSM parameter")
    check(dec_a and sh_a, "E. aux (falsifier of the detach): the pixel loss reaches the encoder and the RSSM")

    def total_of(cfg_):
        mm = tiny(6, latent_target=cfg_)
        mm.train()
        torch.manual_seed(9)
        return mm.compute_loss(*data(3))

    l_w1, l_w3 = total_of({"mode": "lead", "pixel_weight": 1.0}), total_of({"mode": "lead", "pixel_weight": 0.3})
    scale = 3 * 32 * 32
    expect = 0.7 * scale * float(l_w1["reconstruction"])
    check(abs(float(l_w1["total"]) - float(l_w3["total"]) - expect) < 1e-3 * max(1.0, expect),
          "E. lead: the total differs by exactly (1 - w) x recon_scale x recon (%.2f vs %.2f)" % (float(l_w1["total"]) - float(l_w3["total"]), expect))

    # ---- F. it trains
    for mode in ("aux", "lead", "free"):
        mm = tiny(7, latent_target={"mode": mode, "pixel_weight": 0.3})
        t0 = [p.clone() for p in mm.latent_target.target_encoder.parameters()]
        met = mm.train_step(*data(4))
        met2 = mm.train_step(*data(5))
        moved = any(not torch.equal(a_, b_) for a_, b_ in zip(t0, mm.latent_target.target_encoder.parameters()))
        check(all(math.isfinite(v) for v in met.values()) and all(math.isfinite(v) for v in met2.values()) and "latent_target" in met
              and "lt_pred" in met and "lt_std" in met and "lt_rank" in met, "F. %s: finite train_steps and the guard monitors in the metrics" % mode)
        check(moved, "F. %s: the target encoder moved after the step (EMA)" % mode)

    # ---- G. persistence, growth, horizons
    ma = tiny(8, latent_target={"mode": "free"})
    mb = tiny(9, latent_target={"mode": "free"})
    mb.load_state_dict(ma.state_dict(), strict=True)
    keys = list(ma.state_dict())
    check(any(k.startswith("latent_target.target_encoder") for k in keys) and any(k.startswith("latent_target.predictor") for k in keys),
          "G. the state_dict holds the target encoder and the predictor and loads strictly")
    rb = build_from_arch(dict(ma.init_kwargs))
    check(rb.latent_target is not None and rb.latent_target.mode == "free", "G. rebuilding from the recorded arch keeps the option")
    check(raises(lambda: build_from_arch(dict(ma.init_kwargs), Dims(64, 4, 4)), "latent_target"), "G. growth refuses a latent_target model by name")
    check(all(math.isfinite(float(v)) for v in ma.compute_loss(*data(6, T=6)).values() if hasattr(v, "shape")),
          "G. horizons [1, 4, 16] on a 6-step sequence: the ones that do not fit are skipped and the loss is finite")
    trainable = sum(p.numel() for p in ma.parameters() if p.requires_grad)
    check(trainable < sum(p.numel() for p in ma.parameters()), "G. the frozen target encoder is excluded from the trainable count")

    # ---- H. the pilot's measures
    from tools import wm_calibration as CAL
    q, _ = torch.linalg.qr(torch.randn(40, 16))
    spread_r = LT.effective_rank(q * 5)
    coll_r = LT.effective_rank(torch.randn(40, 1) @ torch.randn(1, 16) * 5 + 0.001 * torch.randn(40, 16))
    check(spread_r > 12 and coll_r < 3, "H. effective rank: %.1f for a spread embedding, %.1f for a collapsed one" % (spread_r, coll_r))

    rng = np.random.default_rng(0)
    act_np = rng.integers(0, 6, size=400)
    starts = np.arange(0, 380, 10, dtype=np.int64)
    seq, Dm = 10, 16

    def fake_embed(carry_action):
        def f(m_, obs, act, st, seq_, device, X, batch=8):
            g = np.random.default_rng(1)
            out = np.zeros((len(st), seq_, Dm), np.float32)
            for i, s in enumerate(st):
                e = g.normal(size=Dm).astype(np.float32)
                for t in range(seq_):
                    out[i, t] = e
                    step = np.zeros(Dm, np.float32)
                    if carry_action:
                        step[act[s + t]] = 3.0
                    e = e + step + 0.05 * g.normal(size=Dm).astype(np.float32)
            return torch.from_numpy(out)
        return f

    real = CAL._embeddings
    try:
        CAL._embeddings = fake_embed(True)
        pr = CAL.inverse_probe(None, None, act_np, starts[:28], starts[28:], seq, torch.device("cpu"), None)
        CAL._embeddings = fake_embed(False)
        pn = CAL.inverse_probe(None, None, act_np, starts[:28], starts[28:], seq, torch.device("cpu"), None)
    finally:
        CAL._embeddings = real
    check(pr["acc"] > 0.8, "H. the inverse probe decodes the action when the embeddings carry it (%.2f)" % pr["acc"])
    check(pn["acc"] < pn["majority"] + 0.15, "H. falsifier: with embeddings that do not carry it the probe sits near the majority rate (%.2f vs %.2f)" % (pn["acc"], pn["majority"]))

    class XS:
        @staticmethod
        def make_batch(obs, act, st, seq_, device):
            o_ = np.stack([obs[s:s + seq_] for s in st]).astype(np.float32) / 255.0
            a_ = np.zeros((len(st), seq_, 6), np.float32)
            for i, s in enumerate(st):
                a_[i, np.arange(seq_), act[s:s + seq_]] = 1.0
            B_ = len(st)
            return (torch.from_numpy(o_.reshape(B_, seq_, -1)), torch.from_numpy(a_), torch.zeros(B_, seq_), torch.ones(B_, seq_))

    obs_np = rng.integers(0, 255, size=(60, 3 * 32 * 32), dtype=np.uint8)
    act_s = rng.integers(0, 6, size=60)
    mt = tiny(10, latent_target={"mode": "free"})
    st_ = np.array([0, 10, 20, 30], dtype=np.int64)
    es = CAL.embedding_stats(mt, obs_np, act_s, st_, 10, torch.device("cpu"), XS)
    ip = CAL.inverse_probe(mt, obs_np, act_s, st_[:3], st_[3:], 10, torch.device("cpu"), XS, steps=20)
    check(math.isfinite(es["eff_rank"]) and es["dims"] == 32 and 0.0 <= ip["acc"] <= 1.0, "H. embedding_stats and inverse_probe run on a real tiny model")

    # ---- I. the pilot gate for WP-22
    from tools import wm_pilot as P

    def run(profile="wp22_aux", **kw):
        d = {"profile": profile, "params": 100, "s_per_step": 1.0, "act_ms_2_streams": 1.0, "peak_vram_mb": 100.0,
             "curve": [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0},
                       {"step": 100, "z_info": 5.0, "open_loop_mse": 0.5, "recon": 0.5}],
             "embedding": {"eff_rank": 20.0}, "inverse_probe": {"acc": 0.5, "majority": 0.2},
             "calibration": {"C2_sampled_mse": 1.0, "C3_best_of_n_mse": 1.0, "C4_dispersion": 1.0, "C5_drift_kl": {"1": 1.0, "4": 1.0, "12": 1.0}}}
        d.update(kw)
        return d

    b = run("wp21")
    worse_pix = [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0}, {"step": 100, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 0.9}]
    check(P.gate_arm(b, run("wp22_aux"), CAL)["passed"], "I. an aux arm equal to base passes")
    check(not P.gate_arm(b, run("wp22_aux", curve=worse_pix), CAL)["passed"], "I. aux gates pixels: open-loop error 2 x base fails")
    check(P.gate_arm(b, run("wp22_lead", curve=worse_pix), CAL)["passed"] and P.gate_arm(b, run("wp22_free", curve=worse_pix), CAL)["passed"],
          "I. lead and free do not gate pixels: the same worse pixels still pass")
    check(not P.gate_arm(b, run("wp22_free", inverse_probe={"acc": 0.4, "majority": 0.2}), CAL)["passed"], "I. free fails when the inverse probe falls below 0.95 x base")
    check(not P.gate_arm(b, run("wp22_free", embedding={"eff_rank": 8.0}), CAL)["passed"], "I. free fails when the effective rank falls below half of base's")
    check(P.gate_arm(b, run("wp22_lead", params=120), CAL)["passed"] and not P.gate_arm(b, run("wp21", params=120), CAL)["passed"],
          "I. parameters <= 1.25 x base for WP-22 (120 passes) but <= 1.05 x for WP-21 (120 fails)")
    fz = P.gate_arm(b, run("falsifier", embedding={"eff_rank": 2.0}), CAL)
    fz_no = P.gate_arm(b, run("falsifier", embedding={"eff_rank": 20.0}), CAL)
    check(fz["passed"] is None and fz["collapsed"] is True and fz_no["passed"] is None and fz_no["collapsed"] is False and "did NOT collapse" in fz_no["note"],
          "I. the falsifier arm is never gated and reports whether it collapsed (and says so when it did not)")
    runs = {"base": b, "22aux": run("wp22_aux"), "22free_nog": run("falsifier", embedding={"eff_rank": 2.0})}
    v = P.make_verdict(runs, 100, CAL)
    check(v["passed_arms"] == ["22aux"] and v["falsifiers"]["22free_nog"]["collapsed"] is True, "I. the verdict counts only gated arms and lists the falsifier separately")
    diff = lambda x, y: {k for k in set(P.ARMS[x]["latent_target"]) | set(P.ARMS[y]["latent_target"]) if P.ARMS[x]["latent_target"].get(k) != P.ARMS[y]["latent_target"].get(k)}
    check(diff("22lead3", "22lead1") == {"pixel_weight"} and diff("22free_nog", "22free") == {"anticollapse"} and diff("22aux", "22free") == {"mode"}
          and all(LT.parse(P.ARMS[n]["latent_target"]) is not None for n in P.WP22_ARMS if n != "base"),
          "I. every WP-22 arm differs from its comparator in exactly the named key and every block parses")
    check(all(n.startswith("22") is False for n in P.DEFAULT_ARMS), "I. the default pilot arms are the WP-21 arms; WP-22 is selected with --arms")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
