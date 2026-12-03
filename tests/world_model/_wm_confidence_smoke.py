"""WP-28 (GOV-019 section 6, ADR-009 clause 9): confidence scores about the world model's own predictions, OUTPUTS ONLY, behind a default-off switch.

Born 2026-10-29. docs/research/res-011-world-model-math-critique-and-human-like-options.md 7a; plan docs/governance/gov-019-world-model-objective-and-structure-plan.md
section 6; decision docs/decisions/adr-009-world-model-changes-are-selectable-options.md (clause 9); protocol docs/assurance/ass-023-world-model-changes-pilot-and-ab-protocol.md (C7).
Owner decision 2026-10-29: the scores are kept; the policy gate, the safety trigger and the imagined-reward penalty are declined. This suite is the build-time
contract. Whether the scores MEAN anything is decided by the pilot's measure C7 (tools/wm_calibration.py confidence_quality), not here.

Contracts:
    A. OFF IS INVISIBLE: no confidence / mode off / mode False (YAML) build no module, no extra state_dict keys, no loss entry, and the same loss.
    B. VALIDATION by name: bad mode, unknown key, heads < 2, bootstrap outside (0, 1], hidden 0, negative weight, non-positive err_floor.
    C. OUTPUTS ONLY: with the module on, the gradient of the whole loss on every non-confidence parameter equals the gradient without it (the model trains exactly as
       before); the confidence loss alone reaches its own parameters and nothing else; the global RNG stream is untouched (the bootstrap masks have their own generator).
    D. THE ARITHMETIC: Jensen-Shannon disagreement is 0 for identical heads and ln 2 for two heads that put all mass on different classes; the bootstrap masks differ
       between heads and have the stated rate.
    E. THE ERROR HEAD LEARNS WHAT IT IS FOR: on a fixture where half the states have a high realised error and half a low one, it predicts the higher error for the
       noisy half (falsifier: with the targets shuffled it does not).
    F. THE ENSEMBLE DISAGREES WHERE IT WAS NOT TRAINED: after training on one distribution of states, disagreement on it falls and disagreement on unseen states is larger.
    G. IT TRAINS: every mode gives finite losses and a finite train_step; the metrics carry the cf_* keys.
    H. PERSISTENCE AND API: state_dict round-trips; rebuilding from the arch keeps the option; growth refuses it; confidence_scores works and raises without the module; the
       scores are not computed in the acting path (observe_sequence adds nothing).
    I. THE MEASURE C7: rank correlation and AUROC behave on known cases (monotone, reversed, independent; perfect, reversed, random); confidence_quality runs on a real
       tiny model, is finite, returns None without the module.
    J. THE PILOT: the confidence arms differ from base only in the mode, carry the wp28 profile (gates computed for information, never counted), and are not in the
       default arms.

Run: PYTHONPATH=. python tests/world_model/_wm_confidence_smoke.py
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.world_model import confidence as CF   # noqa: E402
from developmental_ai.world_model.growth import Dims, build_from_arch   # noqa: E402
from developmental_ai.world_model.rssm import WorldModel   # noqa: E402

NAME = "wm-confidence"
N = [0]


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def raises(fn, needle, exc=(ValueError, TypeError)):
    try:
        fn()
    except exc as e:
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
    check(base.confidence is None, "A. the default model has no confidence module")
    off = [tiny(0, confidence={"mode": "off"}), tiny(0, confidence={"mode": False}), tiny(0, confidence={})]
    check(all(m.confidence is None for m in off) and all(set(m.state_dict()) == set(base.state_dict()) for m in off),
          "A. mode off, mode False (YAML) and an empty block build nothing and add no state_dict keys")
    o, a, r, c = data()
    torch.manual_seed(5)
    l0 = base.compute_loss(o, a, r, c)
    torch.manual_seed(5)
    l1 = off[0].compute_loss(o, a, r, c)
    check(torch.equal(l0["total"], l1["total"]) and "confidence" not in l1, "A. identical total loss and no loss entry when off")

    # ---- B. validation
    check(raises(lambda: tiny(confidence={"mode": "x"}), "mode"), "B. a bad mode is refused by name")
    check(raises(lambda: tiny(confidence={"mode": "ens", "bogus": 1}), "bogus"), "B. an unknown key is refused by name")
    check(raises(lambda: tiny(confidence={"mode": "ens", "heads": 1}), "heads"), "B. fewer than two heads are refused")
    check(raises(lambda: tiny(confidence={"mode": "ens", "bootstrap": 0.0}), "bootstrap") and raises(lambda: tiny(confidence={"mode": "ens", "bootstrap": 1.5}), "bootstrap"),
          "B. bootstrap outside (0, 1] is refused")
    check(raises(lambda: tiny(confidence={"mode": "err", "hidden": 0}), "hidden"), "B. hidden 0 is refused")
    check(raises(lambda: tiny(confidence={"mode": "err", "weight": -1.0}), "weight"), "B. a negative weight is refused")
    check(raises(lambda: tiny(confidence={"mode": "err", "err_floor": 0.0}), "err_floor"), "B. a non-positive err_floor is refused")

    # ---- C. outputs only
    def grads(mode_cfg):
        mm = tiny(2, confidence=mode_cfg)
        mm.train()
        mm.zero_grad()
        torch.manual_seed(6)
        L = mm.compute_loss(*data(2))
        L["total"].backward()
        shared = [p for n, p in mm.named_parameters() if not n.startswith("confidence.")]
        return mm, [None if p.grad is None else p.grad.clone() for p in shared]

    _m0, g_base = grads(None)
    m_cf, g_cf = grads({"mode": "both"})
    same = all((x is None and y is None) or (x is not None and y is not None and torch.allclose(x, y, atol=1e-6)) for x, y in zip(g_base, g_cf))
    check(same, "C. with the module on, the gradient on every non-confidence parameter equals the gradient without it (the model trains exactly as before)")
    check(has_grad(list(m_cf.confidence.parameters())), "C. the confidence loss reaches its own parameters")
    mm = tiny(3, confidence={"mode": "both"})
    mm.train()
    mm.zero_grad()
    out = mm.compute_loss(*data(3))
    out["confidence"].backward()
    check(not has_grad([p for n, p in mm.named_parameters() if not n.startswith("confidence.")]),
          "C. the confidence loss alone moves nothing outside the module (encoder, GRU, prior, posterior, decoder, heads)")
    before = torch.get_rng_state().clone()
    mm.confidence._masks(2, 5, torch.device("cpu"))
    check(torch.equal(before, torch.get_rng_state()), "C. drawing the bootstrap masks leaves the global RNG state untouched")

    # ---- D. the arithmetic
    same_p = F.softmax(torch.randn(1, 5, 2, 4), dim=-1).expand(3, 5, 2, 4)
    check(float(CF.js_disagreement(same_p).abs().max()) < 1e-6, "D. identical heads: disagreement is 0")
    onehot = lambda i: F.one_hot(torch.full((5, 2), i), 4).float()
    two = torch.stack([onehot(0), onehot(1)], dim=0)
    check(abs(float(CF.js_disagreement(two).mean()) - math.log(2)) < 1e-4, "D. two heads on different classes: disagreement is ln 2")
    cf_ = CF.Confidence(8, 2, 4, CF.parse({"mode": "ens", "heads": 4, "bootstrap": 0.5}))
    mk = cf_._masks(16, 40, torch.device("cpu"))
    check(mk.shape == (4, 16, 40) and abs(float(mk.mean()) - 0.5) < 0.05 and not torch.equal(mk[0], mk[1]),
          "D. bootstrap masks: one per head, different, at the stated rate (%.2f)" % float(mk.mean()))

    # ---- E. the error head learns where the error is high
    def err_fixture(shuffle):
        g = torch.Generator().manual_seed(0)
        noisy = torch.rand(512, generator=g) < 0.5
        h = torch.randn(512, 8, generator=g)
        h[:, 0] = torch.where(noisy, torch.tensor(1.5), torch.tensor(-1.5))
        e = torch.where(noisy, torch.tensor(2.0), torch.tensor(0.1)) * (1.0 + 0.1 * torch.randn(512, generator=g))
        if shuffle:
            e = e[torch.randperm(512, generator=g)]
        torch.manual_seed(1)
        cfe = CF.Confidence(8, 2, 4, CF.parse({"mode": "err", "hidden": 64}))
        opt = torch.optim.Adam(cfe.parameters(), lr=5e-3)
        for _ in range(400):
            opt.zero_grad()
            cfe.err_loss(h, e).backward()
            opt.step()
        u = cfe.scores(h)["u_err"]
        return float(u[noisy].mean() / u[~noisy].mean())

    ratio, ratio_shuf = err_fixture(False), err_fixture(True)
    check(ratio > 3.0, "E. the error head predicts a higher error for the noisy half (%.1f x)" % ratio)
    check(0.6 < ratio_shuf < 1.7, "E. falsifier: with the targets shuffled it does not (%.2f x)" % ratio_shuf)

    # ---- F. the ensemble disagrees where it was not trained
    torch.manual_seed(2)
    S_, C_, H_, B_, T_ = 2, 4, 8, 16, 8
    A_ = torch.randn(S_ * C_, H_) * 0.7
    h_in = torch.randn(B_, T_, H_)
    states = {"h": h_in}
    infos = {"posterior_logits": (h_in @ A_.t()), "prior_logits": torch.zeros(B_, T_, S_ * C_)}
    cfe = CF.Confidence(H_, S_, C_, CF.parse({"mode": "ens", "heads": 4, "bootstrap": 0.5, "hidden": 64}))
    u_before = float(cfe.scores(h_in[:, 1:].reshape(-1, H_))["u_ens"].mean())
    opt = torch.optim.Adam(cfe.parameters(), lr=3e-3)
    for _ in range(400):
        opt.zero_grad()
        cfe.loss(states, infos).backward()
        opt.step()
    u_in = float(cfe.scores(h_in[:, 1:].reshape(-1, H_))["u_ens"].mean())
    h_out = torch.randn(512, H_) * 4.0 + 3.0
    u_out = float(cfe.scores(h_out)["u_ens"].mean())
    check(u_in < 0.5 * u_before, "F. training lowers disagreement on the training distribution (%.4f -> %.4f)" % (u_before, u_in))
    check(u_out > 1.5 * u_in, "F. disagreement on unseen states is larger than on the training distribution (%.4f vs %.4f)" % (u_out, u_in))

    # ---- G. it trains
    for mode in ("ens", "err", "both"):
        mm = tiny(7, confidence={"mode": mode})
        met = mm.train_step(*data(4))
        met2 = mm.train_step(*data(5))
        want = {"confidence", "cf_e_mean"} | ({"cf_ens_loss", "cf_u_ens", "cf_u_ens_p90"} if mode in ("ens", "both") else set()) \
            | ({"cf_err_loss", "cf_u_err", "cf_u_err_p90"} if mode in ("err", "both") else set())
        check(all(math.isfinite(v) for v in met.values()) and all(math.isfinite(v) for v in met2.values()) and want <= set(met),
              "G. %s: finite train_steps and the metrics %s" % (mode, sorted(want)))

    # ---- H. persistence and API
    ma, mb = tiny(8, confidence={"mode": "both"}), tiny(9, confidence={"mode": "both"})
    mb.load_state_dict(ma.state_dict(), strict=True)
    check(any(k.startswith("confidence.heads") for k in ma.state_dict()) and any(k.startswith("confidence.err") for k in ma.state_dict()),
          "H. the state_dict holds the heads and the error head and loads strictly")
    rb = build_from_arch(dict(ma.init_kwargs))
    check(rb.confidence is not None and rb.confidence.mode == "both", "H. rebuilding from the recorded arch keeps the option")
    check(raises(lambda: build_from_arch(dict(ma.init_kwargs), Dims(64, 4, 4)), "confidence"), "H. growth refuses a confidence model by name")
    sc = ma.confidence_scores(torch.randn(5, 32))
    check({"u_ens", "u_err", "p_ens_mean"} <= set(sc) and all(torch.isfinite(v).all() for v in sc.values()) and sc["u_err"].shape == (5,),
          "H. confidence_scores returns finite u_ens, u_err and the ensemble-mean prior")
    check(raises(lambda: base.confidence_scores(torch.randn(2, 32)), "confidence", exc=(RuntimeError,)), "H. confidence_scores raises on a model built without the module")
    st, inf = ma.observe_sequence(*data(1)[:2])
    check(not any("conf" in k for k in inf), "H. the acting path (observe_sequence) computes and returns no confidence score")

    # ---- I. the measure C7
    from tools import wm_calibration as CAL
    x = torch.arange(100.0)
    check(abs(CAL.spearman(x, x * 2 + 1) - 1.0) < 1e-6 and abs(CAL.spearman(x, -x) + 1.0) < 1e-6 and abs(CAL.spearman(torch.randn(500), torch.randn(500))) < 0.2
          and CAL.spearman(torch.ones(10), torch.arange(10.0)) == 0.0, "I. spearman: 1 for monotone, -1 for reversed, near 0 for independent, 0 for a constant")
    e = torch.rand(400)
    check(CAL.auroc_top_quartile(e, e) > 0.99 and CAL.auroc_top_quartile(-e, e) < 0.01 and abs(CAL.auroc_top_quartile(torch.rand(400), e) - 0.5) < 0.1,
          "I. auroc: 1 for a perfect score, 0 for a reversed one, near 0.5 for a random one")

    class XS:
        @staticmethod
        def make_batch(obs, act, st_, seq_, device):
            o_ = np.stack([obs[s:s + seq_] for s in st_]).astype(np.float32) / 255.0
            a_ = np.zeros((len(st_), seq_, 6), np.float32)
            for i, s in enumerate(st_):
                a_[i, np.arange(seq_), act[s:s + seq_]] = 1.0
            B2 = len(st_)
            return (torch.from_numpy(o_.reshape(B2, seq_, -1)), torch.from_numpy(a_), torch.zeros(B2, seq_), torch.ones(B2, seq_))

    rng = np.random.default_rng(0)
    obs_np = rng.integers(0, 255, size=(80, 3 * 32 * 32), dtype=np.uint8)
    act_np = rng.integers(0, 6, size=80)
    ev_s, tr_s = np.array([0, 10, 20, 30], dtype=np.int64), np.array([40, 50, 60], dtype=np.int64)
    mq = tiny(10, confidence={"mode": "both"})
    q = CAL.confidence_quality(mq, obs_np, act_np, ev_s, tr_s, 10, torch.device("cpu"), XS, context=4, horizon=3, k=2, batch=2)
    need = {"rho_step_ens", "rho_step_err", "auroc_ens", "auroc_err", "rho_drift_ens", "rho_drift_err", "shift_ens", "shift_err", "ece_main", "ece_ens_mean"}
    check(need <= set(q) and all(math.isfinite(v) for v in q.values() if isinstance(v, float)) and mq.training,
          "I. confidence_quality runs on a real tiny model, is finite and restores the mode")
    check(CAL.confidence_quality(base, obs_np, act_np, ev_s, tr_s, 10, torch.device("cpu"), XS, context=4, horizon=3, k=2) is None,
          "I. confidence_quality returns None without the module")

    # ---- J. the pilot
    from tools import wm_pilot as P
    diff = lambda x_, y_: {k for k in set(P.ARMS[x_]["confidence"]) | set(P.ARMS[y_].get("confidence", {})) if P.ARMS[x_]["confidence"].get(k) != P.ARMS[y_].get("confidence", {}).get(k)}
    check(P.ARMS["conf_ens"] == {"confidence": {"mode": "ens"}} and P.ARMS["conf_err"] == {"confidence": {"mode": "err"}} and diff("conf_ens", "conf_err") == {"mode"}
          and all(CF.parse(P.ARMS[n]["confidence"]) is not None for n in ("conf_ens", "conf_err")), "J. the arms differ from base only in the confidence mode and parse")
    check(P.PROFILE["conf_ens"] == "wp28" and P.WP28_ARMS == ("base", "conf_ens", "conf_err") and all(not n.startswith("conf") for n in P.DEFAULT_ARMS),
          "J. the profile is wp28 and the arms are not in the default (WP-21) pilot")

    def run(profile="wp28", **kw):
        d = {"profile": profile, "params": 100, "s_per_step": 1.0, "act_ms_2_streams": 1.0, "peak_vram_mb": 100.0,
             "curve": [{"step": 0, "z_info": 5.0, "open_loop_mse": 1.0, "recon": 1.0}, {"step": 100, "z_info": 5.0, "open_loop_mse": 0.5, "recon": 0.5}],
             "calibration": {"C2_sampled_mse": 1.0, "C3_best_of_n_mse": 1.0, "C4_dispersion": 1.0, "C5_drift_kl": {"1": 1.0, "4": 1.0, "12": 1.0}}}
        d.update(kw)
        return d

    from tools import wm_calibration as CAL2
    g = P.gate_arm(run("wp21"), run(confidence_quality={"rho_step_err": 0.4}), CAL2)
    check(g["passed"] is None and g["passed_gates"] is True and g["confidence"]["rho_step_err"] == 0.4, "J. a confidence arm is reported with its C7 numbers and never counted as passing")
    check(P.gate_arm(run("wp21"), run(params=115), CAL2)["passed_gates"] is False, "J. its gates are still computed for information (parameters <= 1.10 x base: 115 fails)")
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
