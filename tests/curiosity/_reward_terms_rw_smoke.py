"""RW-E3B, RW-EMO and RW-CTRL: three reward terms for the quick reward A/B (ASS-038; owner, 2026-11-27: "follow through with
this control progress for Q3 ... make sure these tests are quick, changes are flexible, direct, and solid"; for the main reward
signal "do both": E3B-style novelty AND emotion as reward, as A/B arms).

    PYTHONPATH=. python tests/curiosity/_reward_terms_rw_smoke.py

BUILT, NOT RUN when written (owner: "don't run any local tests (use the homelab)"): this suite runs on the cluster first. CPU,
well under a minute.

WHY. ASS-037: the default reward pays random play as much as good play (AU-01: episodic novelty at its ceiling under random play,
~0.27 for any non-repeating frames; AU-02: imagination reads the policy's indecision), and section 3.4 tests whether that reward
teaches a learner that can learn. The three terms are the candidates of ASS-038, each in its own module and block:
  curiosity.e3b              Henaff et al. 2022: b = lam phi^T C^-1 phi, C over this life, phi by inverse dynamics; no running-mean
                             division (the cause of AU-01's ceiling).
  affect.pay                 ADR-012 clause 16: the appraisal's VALIDATED channels as pay (C only, ASS-034 Results 4-5).
  curiosity.control_progress the owner's Q3 form: the RISE of the action's latent influence per learned kind of effect, habituated,
                             confidence-weighted, capped per life; `shift` is its time-shifted falsifier.

Contracts (a falsifier in each group):
  A  Off is unchanged: the shipped blocks are off; the reward fingerprint with the new keys off equals the fingerprint without
     them (an existing brain's policy still resumes), and differs once a term is on; the helper with every term off leaves
     `intrinsic` bit-identical and builds nothing; it is called exactly once in EACH stepping body (CLAUDE.md 4.2); E3B's
     replace mode gates episodic novelty's pay at its single pay line.
  B  E3B: a repeated view pays 1, lam/(1+lam), lam/(2+lam) (falls exactly as the ellipse fills); a new direction pays more than
     the repeat (the falsifier); a life boundary resets it to 1 on that stream only; the Sherman-Morrison inverse equals the
     direct inverse; phi learns inverse dynamics (its loss falls).
  C  Control progress: a mastered effect (flat influence) pays exactly 0; an effect the action does not change (flicker,
     influence 0) pays 0; a rising influence pays, habituated by 1/sqrt(visits) exactly; a new kind reopens pay after mastery
     (no latch); the per-life budget caps and reopens at a life boundary; `shift: K` pays the same values K decisions late (the
     falsifier's definition); confidence is continuous (higher surprise, lower but nonzero pay); the action-free prior learns
     an action-independent target (influence -> ~0) and cannot for an action-dependent one (influence stays high).
  D  Emotion pay: an unvalidated channel with a nonzero weight is refused (naming it) unless allow_unvalidated; C pays w x C
     exactly, None and non-finite pay 0; a held predicted life pays 0 and a fall-and-recovery sums to 0 (plain difference,
     CLAUDE.md 4.3); affect.pay without affect.appraisal is refused; the loop pays a step's channels once.
"""
import os
import re
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from developmental_ai.curiosity.e3b import E3B  # noqa: E402
from developmental_ai.curiosity.control_progress import ActionFreePrior, ControlProgress, categorical_kl  # noqa: E402
from developmental_ai.affect.pay import AppraisalPay  # noqa: E402
from developmental_ai.affect.appraisal import Appraisal  # noqa: E402

NAME = "reward_terms_rw"
FAILS = []
LOOP = os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def stub(config):
    from developmental_ai.core.developmental_loop import DevelopmentalAI
    me = DevelopmentalAI.__new__(DevelopmentalAI)
    me.config = config
    me.action_dim = 5
    me.total_timesteps = 0
    return me


def universal():
    with open(os.path.join(ROOT, "configs", "universal.yaml")) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------------------------------------------ A
def contract_a():
    print("A  off is unchanged")
    cfg = universal()
    cur, aff = cfg["curiosity"], cfg["affect"]
    check(cur["e3b"]["enabled"] is False and cur["control_progress"]["enabled"] is False and aff["pay"]["enabled"] is False
          and cur["control_progress"]["shift"] == 0, "A1 universal.yaml ships e3b, control_progress and affect.pay OFF")
    from developmental_ai.core.developmental_loop import DevelopmentalAI
    fp = lambda c: DevelopmentalAI._reward_fingerprint(stub(c))[0]  # noqa: E731
    bare = universal()
    del bare["curiosity"]["e3b"], bare["curiosity"]["control_progress"], bare["affect"]["pay"]
    check(fp(cfg) == fp(bare), "A2 the reward fingerprint with the new keys OFF equals the fingerprint without them")
    on = universal()
    on["curiosity"]["e3b"]["enabled"] = True
    emo = universal()
    emo["affect"]["pay"]["enabled"] = True
    check(fp(on) != fp(cfg) and fp(emo) != fp(cfg), "A3 FALSIFIER: turning a term on changes the fingerprint")
    me = stub(cfg)
    x = torch.tensor([0.25, -0.5])
    x0 = x.clone()
    me._reward_terms_step(None, None, F.one_hot(torch.tensor([1, 2]), 5).float(), None, None, x, [False, True], [False, False],
                          [{}, {}])
    check(torch.equal(x, x0) and me._rw_e3b is None and me._rw_ctrl is None and not me._e3b_replace,
          "A4 all off: intrinsic bit-identical, nothing built, episodic not replaced")
    src = open(LOOP).read()
    a = src.index("    def _run_episode_parallel(")
    b = src.index("\n    def ", a + 10)
    c = src.index("    def _collect_segment(")
    d = src.index("\n    def ", c + 10)
    idx = [m.start() for m in re.finditer(re.escape("self._reward_terms_step(latent, _rssm_prev"), src)]
    check(len(idx) == 2 and sum(a <= i < b for i in idx) == 1 and sum(c <= i < d for i in idx) == 1,
          "A5 `_reward_terms_step` is called exactly once in EACH stepping body")
    check(src.count('if b and not getattr(self, "_e3b_replace", False):') == 1,
          "A6 E3B replace gates episodic novelty's single pay line")


# ------------------------------------------------------------------------------------------------------------------ B
def contract_b():
    print("B  RW-E3B elliptical episodic bonus")
    lam = 0.1
    e = E3B(action_dim=4, feat_dim=8, hidden=16, lam=lam, seed=0)
    g = torch.Generator().manual_seed(1)
    k = torch.randn(12, generator=g)
    bs = [e.bonus(0, k, None) for _ in range(3)]
    check(abs(bs[0] - 1.0) < 1e-4 and abs(bs[1] - lam / (1 + lam)) < 1e-4 and abs(bs[2] - lam / (2 + lam)) < 1e-4,
          f"B1 a repeated view pays 1, lam/(1+lam), lam/(2+lam) (read {[round(v, 4) for v in bs]})")
    fresh = None
    for _ in range(20):                      # a direction far from the repeated one
        k2 = torch.randn(12, generator=g)
        f1, f2 = e.features(k), e.features(k2)
        if abs(float(f1 @ f2)) < 0.5:
            fresh = k2
            break
    bn = e.bonus(0, fresh, None) if fresh is not None else 0.0
    check(fresh is not None and bn > bs[2] * 3, f"B2 FALSIFIER: a new direction pays more than the repeat ({bn:.3f} vs {bs[2]:.3f})")
    b1_other = e.bonus(1, k, None)
    e.reset(0)
    check(abs(e.bonus(0, k, None) - 1.0) < 1e-4 and abs(b1_other - 1.0) < 1e-4 and abs(e.bonus(1, k, None) - lam / (1 + lam)) < 1e-4,
          "B3 a life boundary resets stream 0 to 1; stream 1 keeps its own ellipse")
    e2 = E3B(action_dim=4, feat_dim=8, hidden=16, lam=lam, seed=0)
    ks = [torch.randn(12, generator=g) for _ in range(20)]
    for kk in ks:
        e2.bonus(0, kk, None)
    with torch.no_grad():
        Fm = torch.stack([e2.features(kk) for kk in ks])
        direct = torch.linalg.inv(lam * torch.eye(8) + Fm.T @ Fm)
    check(torch.allclose(e2._cinv[0], direct, atol=1e-3, rtol=1e-3), "B4 the Sherman-Morrison inverse equals the direct inverse")
    e3 = E3B(action_dim=4, feat_dim=8, hidden=32, lam=lam, lr=3e-3, train_every=1, batch=32, seed=0)
    E = torch.randn(4, 12, generator=g) * 2.0
    rng = np.random.default_rng(0)
    first = None
    for t in range(1500):
        k0 = torch.randn(12, generator=g)
        a = int(rng.integers(0, 4))
        e3.reset(0)
        e3.bonus(0, k0, None)
        e3.bonus(0, k0 + E[a], a)
        e3.maybe_train()
        if first is None and e3.stats["train_steps"] == 1:
            first = e3.stats["inv_loss"]
    last = e3.stats["inv_loss"]
    check(first is not None and last < 0.7 * first, f"B5 phi learns inverse dynamics (loss {first} -> {last:.3f})")
    sm = e3.summary()
    check(sm["scored"] == 3000 and sm["resets"] > 0 and sm["train_steps"] > 0, "B6 the counter counts views, resets and train steps")


# ------------------------------------------------------------------------------------------------------------------ C
def feed(cp, infl, eff, s=0, surprise=None):
    return [cp.step(s, v, eff, surprise) for v in infl]


def contract_c():
    print("C  RW-CTRL progress in control")
    eA, eB = np.zeros(4), np.array([5.0, 0.0, 0.0, 0.0])
    cp = ControlProgress(2, window=4)
    pays = feed(cp, [0.5] * 200, eA)
    check(all(p == 0.0 for p in pays), "C1 a mastered effect (flat influence) pays exactly 0")
    cf = ControlProgress(2, window=4)
    rng = np.random.default_rng(0)
    pf = [cf.step(0, 0.0, rng.normal(size=4)) for _ in range(300)]
    check(all(p == 0.0 for p in pf), "C2 flicker (an effect the action does not change, influence 0) pays 0")
    cr = ControlProgress(2, window=4)
    pr = feed(cr, [0.01 * t for t in range(40)], eA)
    k = 0
    exp = cr.progress(k) / (cr.life_visits[0][k] ** 0.5)
    check(sum(pr[:7]) == 0.0 and pr[-1] > 0.0 and abs(pr[-1] - exp) < 1e-12,
          "C3 a rising influence pays, exactly progress / sqrt(visits this life)")
    pn = feed(cp, [0.01 * t for t in range(40)], eB)
    check(cp.stats["kinds"] == 2 and pn[-1] > 0.0, "C4 after mastery, a NEW kind of effect reopens pay (no latch)")
    cb = ControlProgress(2, window=4, budget=0.05)
    pb = feed(cb, [0.1 * t for t in range(60)], eA)
    capped = sum(pb)
    cb.life_end(0)
    after = cb.step(0, 6.5, eA)
    check(capped <= 0.05 + 1e-12 and cb.stats["capped"] > 0 and after > 0.0, "C5 the per-life budget caps pay and reopens at a life end")
    c0, c3 = ControlProgress(2, window=4), ControlProgress(2, window=4, shift=3)
    seq = [0.01 * t for t in range(40)]
    p0, p3 = feed(c0, seq, eA), feed(c3, seq, eA)
    check(p3[:3] == [0.0, 0.0, 0.0] and p3[3:] == p0[:-3], "C6 shift 3 pays exactly the same values 3 decisions late")
    ca, cb2 = ControlProgress(1, window=4), ControlProgress(1, window=4)
    feed(ca, seq[:-1], eA, surprise=1.0)
    feed(cb2, seq[:-1], eA, surprise=1.0)
    lo, hi = ca.step(0, seq[-1], eA, 0.1), cb2.step(0, seq[-1], eA, 3.0)
    check(lo > hi > 0.0, f"C7 confidence is continuous: low surprise pays more, high surprise less but not 0 ({lo:.4g} > {hi:.4g})")
    torch.manual_seed(0)
    Ws = torch.randn(8, 6)
    offs = torch.tensor([[3.0, 0, 0, 3.0, 0, 0], [0, 3.0, 0, 0, 3.0, 0]])
    res = {}
    for dep in (False, True):
        h = ActionFreePrior(8, 6, hidden=64, lr=5e-3, seed=0)
        tail = []
        for t in range(400):
            x = torch.randn(64, 8)
            a = torch.randint(0, 2, (64,))
            tgt = x @ Ws + (offs[a] if dep else 0.0)
            v = h.influence_and_learn(x, tgt, 2, 3)
            if t >= 380:
                tail.append(float(np.mean(v)))
        res[dep] = float(np.mean(tail))
    check(res[True] > 0.1 and res[True] > 5 * res[False],
          f"C8 the action-free prior: action-independent influence -> ~0 ({res[False]:.4f}), action-dependent stays ({res[True]:.4f})")
    z = torch.zeros(3, 6)
    check(float(categorical_kl(z, z, 2, 3).abs().max()) < 1e-6, "C9 KL of a prior with itself is 0")
    cr.step(0, 0.5, eA, None, action=3)
    sm = cr.summary()
    check(sm["kinds"] == 1 and "3:1" in sm["action_hist"] and 0.0 <= sm["top_kind_share"] <= 1.0,
          "C10 the counter reports kinds, top-kind share and the action histogram (ids only, no game names)")


# ------------------------------------------------------------------------------------------------------------------ D
def contract_d():
    print("D  RW-EMO emotion as reward")
    try:
        AppraisalPay({"S": 0.1, "C": 0.5})
        check(False, "D1 an unvalidated channel (S) with a nonzero weight is refused")
    except ValueError as ex:
        check("'S'" in str(ex), "D1 an unvalidated channel (S) with a nonzero weight is refused, naming it")
    AppraisalPay({"S": 0.1}, allow_unvalidated=True)
    try:
        AppraisalPay({"Q": 1.0})
        check(False, "D2 an unknown channel is refused")
    except ValueError:
        check(True, "D2 an unknown channel is refused")
    ap = AppraisalPay({"C": 0.5})
    out = ap.pay({"C": [-0.2, None, float("nan"), 0.4], "S": [9.0, 9.0, 9.0, 9.0]}, 4)
    check(out == [-0.1, 0.0, 0.0, 0.2] and ap.stats["C"]["steps"] == 2 and ap.stats["S"]["steps"] == 0,
          "D3 pays w x C exactly; None and NaN pay 0; a zero-weight channel (S) pays nothing")
    apr = Appraisal(1)
    logv = [-1.0, -1.0, -1.0, -2.0, -1.5, -1.0, -1.0]
    cs = [apr.consequence(0, v, False) for v in logv]
    paid = AppraisalPay({"C": 0.5}).pay({"C": cs}, len(cs))
    check(paid[1] == 0.0 and paid[2] == 0.0 and abs(sum(paid)) < 1e-12,
          "D4 plain difference: a held predicted life pays 0 and a fall-and-recovery sums to 0")
    try:
        stub({"affect": {"appraisal": False, "pay": {"enabled": True, "weights": {"C": 0.5}}}})._rw_setup()
        check(False, "D5 affect.pay without affect.appraisal is refused")
    except ValueError:
        check(True, "D5 affect.pay without affect.appraisal is refused")
    me = stub({"affect": {"appraisal": True, "pay": {"enabled": True, "weights": {"C": 0.5}}}})
    x = torch.zeros(2)
    me._aff_last_vals = {"C": [-0.2, None]}
    me._reward_terms_step(None, None, None, None, None, x, [False, False], [False, False], [{}, {}])
    first = x.clone()
    me._reward_terms_step(None, None, None, None, None, x, [False, False], [False, False], [{}, {}])
    check(torch.allclose(first, torch.tensor([-0.1, 0.0])) and torch.equal(x, first) and me._rw_tel["emo"] == -0.1,
          "D6 the loop pays a step's channels once, into intrinsic, and counts it")
    check(any(ln.startswith("  rw/affect_pay:") for ln in me._rw_segment_lines()), "D7 the effect line prints while it is on")


def main():
    print(f"[{NAME}] RW-E3B / RW-CTRL / RW-EMO contracts (ASS-038)")
    for c in (contract_a, contract_b, contract_c, contract_d):
        try:
            c()
        except Exception as ex:
            import traceback
            traceback.print_exc()
            check(False, f"{c.__name__} raised {type(ex).__name__}: {ex}")
    if FAILS:
        print(f"[{NAME}] {len(FAILS)} FAILED")
        sys.exit(1)
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
