"""RF-0, the reward defect fixes of the cold audit (ASS-037 section 2.4; owner, 2026-11-27: "Fixing the known defects should
come first so they don't mess with results from any runs").

    PYTHONPATH=. python tests/curiosity/_reward_fixes_rf0_smoke.py

BUILT, NOT RUN when written (owner, 2026-11-27: "don't run any local tests (use the homelab)"): this suite runs on the cluster
first. CPU only, about a minute.

WHAT THE AUDIT FOUND (ASS-037 section 2.1, all CONFIRMED):
  AU-01  episodic novelty (85 % of pay) divides neighbour distances by their own ~100-view running mean, so any non-repeating
         frames pay ~0.27 and uniform random play is already at the ceiling (real Doom: random 0.25-0.27, walk+turn 0.27).
  AU-02  the imagination bonus (13 %) reads the policy's own indecision: argmax latents, rollouts differ only by sampled
         actions. WP-36's outcome source exists, but its past-state baseline stays U_action.
  LP     the learning-progress gate pays FAST learning at 0 % at every history length (GOV-024 7.10); L3 met its criteria
         offline (7.12: tau-2 learning 95-99 % at 20-30 visits, nulls <= L1's).
  AU-05  a stuck-watch rewind is not a PPO boundary: GAE bootstraps the last row before it from the restored earlier state.
  AU-06  a learning-progress event is divided by the std of mostly zeros and clipped at 5: ~125 steps of episodic pay.
  AU-03  the continue head never sees a 0 target (0 of 24,000 windows, even at terminal_fraction 1.0); the death step's
         reward is dropped too.
  AU-04  integer quotas round to zero at one window per stream: int(1 x 0.05) terminal, int(1 x 0.15) reward.
  2.1    persistence (weight 1.0) is dead through an info-key mismatch; empowerment shaping pays the CLAUDE.md 4.3 discount
         wage and is not reset at life boundaries.

Contracts (each fix has a FALSIFIER: the same check fails on the old behaviour):
  A  Switches: universal.yaml ships every key OFF; `rf0` turns all seven on; each turns on alone; an unknown key is refused;
     the reward fingerprint is unchanged while all are off; the per-segment effect lines print only for fixes that are on.
  B  AU-01: scale_horizon 0 is bit-identical to a frozen copy of the old bonus; with the lifetime scale a sustained rise in
     view spread pays > 1.3 x the earlier level, while the old scale pays < 1.15 x (the falsifier); the counter counts.
  C  AU-02: the off instance equals the default one; with the fix, U_outcome reads the same for a decided and an indecisive
     policy while U_action does not; a decided policy's disagreement stays < 0.35 with the matched baseline and is 1.0 (the
     clip) with the old U_action baseline (the falsifier).
  D  L3: the live gate equals the offline `lp_variant(..., "L3")` on 3,000 histories; tau-2 learning at 20 visits is paid
     >= 85 % by L3 and <= 5 % by L1 (the falsifier, GOV-024 7.10's witness); worst stationary null <= 3 %; gate "l1" equals
     the unswitched gate exactly.
  E  AU-06: rare equal LP events pay 1.0 with the paid-mean scale and 5.0 (the clip) without (the falsifier); zero progress
     pays 0 either way; the counter records both.
  F  AU-05: a rewind marks the stream's last stored row done and touches no other stream; off leaves it (the falsifier); GAE
     on the cut row no longer carries the restored state's value; both stepping bodies call the cut and the step note
     exactly once (CLAUDE.md 4.2).
  G  AU-03/04: at batch 1 the stochastic quota draws terminal windows at ~5 % and reward windows at +15 %, off draws 0
     terminal windows (the falsifier); the world model with the switch off or on-without-terminals gives identical losses;
     with terminals it trains one extra step per terminal window, and after training the continue head on terminal windows
     the imagined post-death logit falls below the off model's by > 0.5 (off: the head can only learn "continue").
  H  Shaping: empowerment at a held potential pays exactly 0 with the plain difference and -w(1-gamma)Phi without (the
     falsifier); empowerment_reset re-adopts with no delta; the loop resets a stream's potential on the step AFTER its
     boundary, never on the boundary step; persistence reads attack_run where the adapter puts it, with gamma 1.
"""
import contextlib
import os
import re
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from developmental_ai.core import reward_fixes as RF  # noqa: E402
from developmental_ai.curiosity.episodic_novelty import EpisodicNovelty  # noqa: E402
from developmental_ai.curiosity.imagination_curiosity import ImaginationCuriosity  # noqa: E402
from developmental_ai.curiosity.learning_progress import LearningProgressCuriosity  # noqa: E402
from developmental_ai.world_model.replay_buffer import ReplayBuffer  # noqa: E402
from developmental_ai.world_model.rssm import WorldModel  # noqa: E402
from developmental_ai.policy.actor_critic import StandaloneActorCritic as ActorCritic  # noqa: E402  (the PPO class; there is no ActorCritic)
from developmental_ai.infra.stack import InfraStack  # noqa: E402

NAME = "reward_fixes_rf0"
FAILS = []
LOOP = os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------------------------ A
def contract_a():
    print("A  switches, umbrella, fingerprint, effect lines")
    with open(os.path.join(ROOT, "configs", "universal.yaml")) as f:
        cfg = yaml.safe_load(f)
    sec = cfg.get("reward_fixes") or {}
    want = set(RF.FIXES) | {"rf0", "episodic_scale_horizon"}
    check(set(sec) == want, f"A1 universal.yaml reward_fixes has exactly {sorted(want)}")
    check(all(sec[k] is False for k in set(RF.FIXES) | {"rf0"}), "A2 every switch ships OFF")
    check(not RF.any_on(RF.resolve(cfg)), "A3 resolve(universal.yaml) = all off")
    check(all(RF.resolve({"reward_fixes": {"rf0": True}}).values()), "A4 rf0 turns all seven on")
    ok = True
    for k in RF.FIXES:
        r = RF.resolve({"reward_fixes": {k: True}})
        ok &= r[k] and sum(r.values()) == 1
    check(ok, "A5 each switch turns on alone")
    try:
        RF.resolve({"reward_fixes": {"episodic_scal": True}})
        check(False, "A6 an unknown key is refused")
    except ValueError:
        check(True, "A6 an unknown key is refused")
    check(RF.fingerprint_part(RF.resolve(cfg)) is None and RF.fingerprint_part(RF.resolve({"reward_fixes": {"rf0": True}})),
          "A7 the fingerprint adds nothing while all are off, the flags once any is on")
    stub = types.SimpleNamespace(_rf0_flags={k: False for k in RF.FIXES})
    check(RF.segment_lines(stub) == [], "A8 no effect line while all are off")
    stub = types.SimpleNamespace(_rf0_flags={k: True for k in RF.FIXES})
    lines = RF.segment_lines(stub)
    check(len(lines) == 7 and all(ln.startswith("  rf0/") for ln in lines), "A9 one rf0/ line per fix when all are on")


# ------------------------------------------------------------------------------------------------------------------ B
def old_bonus_reference(k, capacity, eps, c, dm_decay):
    """The bonus as it was before RF-0 (non-persistent path), frozen here as the witness of contract B1."""
    mem, dms = {}, {}

    def bonus(s, emb):
        e = emb.reshape(1, -1).float()
        e = e / (e.norm(dim=1, keepdim=True) + 1e-6)
        m = mem.get(s)
        out = 0.0
        if m is not None and m.shape[0] >= k:
            d = ((m - e) ** 2).sum(1)
            kn = torch.topk(d, k, largest=False).values
            km = float(kn.mean())
            dm = dms.get(s)
            dm = km if dm is None else dm_decay * dm + (1.0 - dm_decay) * km
            dms[s] = dm
            dn = kn / (dm + 1e-8)
            K = eps / (dn + eps)
            out = float(c ** 0.5 / torch.sqrt(K.sum() + c))
        m = e if m is None else torch.cat([m, e], 0)[-capacity:]
        mem[s] = m
        return out

    def reset(s):
        mem.pop(s, None)
    return bonus, reset


def views(seed, n, sigma, D=16):
    g = torch.Generator().manual_seed(seed)
    c = torch.zeros(D)
    c[0] = 1.0
    return [c + sigma * torch.randn(D, generator=g) for _ in range(n)]


def run_phases(en, life=100):
    out = []
    seq = views(1, 3000, 0.02) + views(2, 1000, 0.12)
    for i, v in enumerate(seq):
        if i % life == 0:
            en.reset(0)
        out.append(en.bonus(0, v))
    return np.array(out[2700:3000]), np.array(out[3700:4000])


def contract_b():
    print("B  AU-01 episodic novelty, lifetime scale")
    ref_b, ref_r = old_bonus_reference(10, 2000, 1e-3, 1e-3, 0.99)
    en = EpisodicNovelty(scale_horizon=0)
    g = torch.Generator().manual_seed(7)
    same = True
    for i in range(600):
        v = torch.randn(12, generator=g)
        if i % 150 == 0:
            ref_r(i % 2)
            en.reset(i % 2)
        same &= ref_b(i % 2, v) == en.bonus(i % 2, v)
    check(same, "B1 off (scale_horizon 0): bit-identical to the frozen pre-RF-0 bonus over 600 views, two streams, resets")
    p1o, p2o = run_phases(EpisodicNovelty(scale_horizon=0))
    en_new = EpisodicNovelty(scale_horizon=100_000)
    p1n, p2n = run_phases(en_new)
    ro, rn = p2o.mean() / max(p1o.mean(), 1e-12), p2n.mean() / max(p1n.mean(), 1e-12)
    print(f"        sustained 6x wider views: old scale pays {ro:.3f}x, lifetime scale {rn:.3f}x")
    check(ro < 1.15, "B2 FALSIFIER: the old ~100-view scale cancels a sustained rise in view spread (< 1.15x)")
    check(rn > 1.3, "B3 the lifetime scale pays a sustained rise in view spread (> 1.3x)")
    st = en_new.rf_stats
    check(st["n"] > 3000 and st["sum_old"] > 0 and st["sum_new"] > st["sum_old"],
          "B4 the counter counts scored views and shows paid > old-scale pay in this run")


# ------------------------------------------------------------------------------------------------------------------ C
class FakeRSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = "default"

    @contextlib.contextmanager
    def sampling(self, mode=None):
        old, self.mode = self.mode, mode
        try:
            yield self
        finally:
            self.mode = old


class FakeWM(nn.Module):
    """Latent += action x W, plus N(0, sigma) per step ONLY when the latent is sampled (stochastic)."""

    def __init__(self, D=6, A=4, sigma=0.3):
        super().__init__()
        self.rssm = FakeRSSM()
        self.W = torch.randn(A, D, generator=torch.Generator().manual_seed(0))
        self.sigma = sigma

    def imagine_trajectory(self, s0, policy_fn, horizon, knowledge=None):
        lat, L, As = s0["h"].clone(), [], []
        for _ in range(horizon):
            a = policy_fn(lat)
            lat = lat + a @ self.W
            if self.rssm.mode == "stochastic":
                lat = lat + self.sigma * torch.randn_like(lat)
            L.append(lat)
            As.append(a)
        return {"latents": torch.stack(L, 1), "actions": torch.stack(As, 1), "rewards": None}


def decided(lat):
    return F.one_hot(torch.zeros(lat.shape[0], dtype=torch.long), 4).float()


def indecisive(lat):
    return F.one_hot(torch.randint(0, 4, (lat.shape[0],)), 4).float()


def probes(ic, policy, n=10, seed=3):
    torch.manual_seed(seed)
    wm = FakeWM()
    st = {"h": torch.zeros(1, 6), "z": torch.zeros(1, 6)}
    dis, unc = [], []
    for t in range(n):
        ic.bonus(wm, st, policy, timestep=t, global_lp=0.0)
        dis.append(ic._last.get("disagreement", 0.0))
        unc.append(dict(ic.last_uncertainty))
    return dis, unc


def new_ic(**kw):
    d = dict(enabled=True, every=1, rollouts=8, horizon=5, past_states=8, baseline_every=1, baseline_samples=2)
    d.update(kw)
    return ImaginationCuriosity(**d)


def contract_c():
    print("C  AU-02 imagination bonus: U_outcome against a U_outcome baseline")
    a, _ = probes(new_ic(), indecisive)
    b, _ = probes(new_ic(baseline_source="action"), indecisive)
    check(a == b, "C1 off: baseline_source 'action' equals the default instance exactly")
    _, ud = probes(new_ic(bonus_source="outcome", baseline_source="match"), decided)
    _, ui = probes(new_ic(bonus_source="outcome", baseline_source="match"), indecisive)
    uo_d, uo_i = np.mean([u["U_outcome"] for u in ud]), np.mean([u["U_outcome"] for u in ui])
    ua_d, ua_i = np.mean([u["U_action"] for u in ud]), np.mean([u["U_action"] for u in ui])
    print(f"        U_outcome decided {uo_d:.4f} indecisive {uo_i:.4f}; U_action decided {ua_d:.4f} indecisive {ua_i:.4f}")
    check(ua_d < 1e-9 < ua_i, "C2 witness: U_action (today's source) is 0 for a decided policy and > 0 for an indecisive one")
    check(0.7 < uo_d / max(uo_i, 1e-12) < 1.4, "C3 U_outcome reads the same for both policies (within 0.7-1.4x)")
    ic_new = new_ic(bonus_source="outcome", baseline_source="match")
    dn, _ = probes(ic_new, decided)
    do, _ = probes(new_ic(bonus_source="outcome", baseline_source="action"), decided)
    print(f"        decided policy, late disagreement: matched {np.mean(dn[4:]):.3f}, U_action baseline {np.mean(do[4:]):.3f}")
    check(np.mean(dn[4:]) < 0.35, "C4 matched baseline: a decided policy in a homogeneous world is not paid as novel (< 0.35)")
    check(min(do[4:]) == 1.0, "C5 FALSIFIER: with the U_action baseline the same probes pay the clip (1.0) every time")
    st = ic_new.rf_stats
    check(st["probes"] == 10 and st["baselines_matched"] > 0, "C6 the counter counts probes and matched baselines")


# ------------------------------------------------------------------------------------------------------------------ D
def lp_stub(gate):
    me = types.SimpleNamespace(lp_sig_z=2.33, lp_rho_max=0.9, lp_abs_frac=0.05, lp_sig_k=0.5, lp_detrend=False,
                               rf_l3_stats={"decided": 0, "paid": 0, "drift_refused": 0, "deferred": 0})
    if gate is not None:
        me.lp_gate = gate
    me._lp_l3 = lambda h: LearningProgressCuriosity._lp_l3(me, h)
    return me, (lambda h: LearningProgressCuriosity._lp_from_history(me, np.asarray(h, dtype=np.float64)))


def contract_d():
    print("D  learning-progress gate L3 (GOV-024 7.12)")
    import lp_gate_power as P
    _, l1 = lp_stub(None)
    _, l1b = lp_stub("l1")
    me3, l3 = lp_stub("l3")
    rng = np.random.default_rng(0)
    agree, same = True, True
    for i in range(3000):
        n = int(rng.integers(4, 31))
        tau = [np.inf, 2.0, 4.0, 8.0, 30.0][i % 5]
        h = P.history(rng, n, tau, float(rng.choice([0.05, 0.2])), float(rng.choice([0.0, 0.5])))
        ref = P.lp_variant(h, "L3", l1, 5.0, 0.9, 0.05, 3.09)
        agree &= abs(l3(h) - ref) <= 1e-12
        same &= l1(h) == l1b(h)
    check(agree, "D1 the live L3 equals tools/lp_gate_power.lp_variant(..., 'L3') on 3,000 histories")
    check(same, "D2 off: lp_gate 'l1' equals the unswitched gate exactly")
    fast = [P.history(rng, 20, 2.0, 0.05, 0.0) for _ in range(400)]
    p1 = np.mean([l1(h) > 0 for h in fast])
    p3 = np.mean([l3(h) > 0 for h in fast])
    print(f"        tau 2 at 20 visits: L1 pays {p1:.1%}, L3 {p3:.1%}")
    check(p1 <= 0.05, "D3 FALSIFIER: the live gate L1 pays fast learning almost never (GOV-024 7.10: 0 %)")
    check(p3 >= 0.85, "D4 L3 pays fast learning (GOV-024 7.12: 95 %)")
    worst = 0.0
    for nh in (20, 30):
        for cv in (0.05, 0.2, 0.4):
            for rho in (0.0, 0.5, 0.8):
                worst = max(worst, np.mean([l3(P.history(rng, nh, np.inf, cv, rho)) > 0 for _ in range(300)]))
    check(worst <= 0.03, f"D5 L3's worst stationary null at 20 and 30 visits is <= 3 % (read {worst:.1%})")
    check(me3.rf_l3_stats["decided"] > 0 and me3.rf_l3_stats["paid"] > 0, "D6 the counter counts decided and paid histories")


# ------------------------------------------------------------------------------------------------------------------ E
def lp_rewards(paid_scale):
    torch.manual_seed(0)
    lp = LearningProgressCuriosity(obs_dim=6, action_dim=3, feature_dim=16, hidden_dim=16, discrete_actions=True,
                                   lp_min_samples=2, lp_history=30, lp_visit_collapse=False, lp_paid_scale=paid_scale)
    sched = {"i": 0}

    def fake(h):
        i = sched["i"]
        lp._lp_gate_stage = 2
        return 0.01 if i % 200 == 199 else 0.0
    lp._lp_from_history = fake
    obs, act = torch.zeros(1, 6), F.one_hot(torch.tensor([1]), 3).float()
    out = []
    for i in range(1000):
        sched["i"] = i
        out.append(float(lp.compute_intrinsic_reward(obs, act, obs)[0]))
    return np.array(out), lp


def contract_e():
    print("E  AU-06 learning-progress scale")
    old, _ = lp_rewards(False)
    new, lp = lp_rewards(True)
    spikes = np.array([i % 200 == 199 for i in range(1000)])
    print(f"        a rare equal LP event pays: old {old[spikes].round(3).tolist()}, new {new[spikes].round(3).tolist()}")
    check(np.allclose(old[spikes], 5.0), "E1 FALSIFIER: the old normaliser pays every rare event the clip, 5.0")
    check(np.allclose(new[spikes], 1.0, atol=1e-6), "E2 the paid-mean scale pays a typical event 1.0")
    check(np.all(old[~spikes] == 0.0) and np.all(new[~spikes] == 0.0), "E3 zero progress pays exactly 0 either way")
    st = lp.rf_scale_stats
    check(st["paid"] == int(spikes.sum()) and abs(st["sum_new"] - spikes.sum()) < 1e-4,
          "E4 the counter counts paid events and their new pay")


# ------------------------------------------------------------------------------------------------------------------ F
def loop_stub(fixes):
    from developmental_ai.core.developmental_loop import DevelopmentalAI
    me = DevelopmentalAI.__new__(DevelopmentalAI)
    me.config = {"reward_fixes": {k: True for k in fixes}}
    return me


def body_ranges(src):
    def rng(name):
        a = src.index(f"    def {name}(")
        b = src.index("\n    def ", a + 10)
        return a, b
    return rng("_run_episode_parallel"), rng("_collect_segment")


def contract_f():
    print("F  AU-05 rewind is a PPO boundary")
    for on in (True, False):
        me = loop_stub(["rewind_boundary"] if on else [])
        me.policy = types.SimpleNamespace(rollout_dones=[False, False, False, False], rollout_stream=[0, 1, 0, 1], _ta_age={1: 5})
        infos = [{}, {"rewind": True, "env_restarted": True}]
        me._rf0_cut_rewinds(infos, 2)
        if on:
            check(me.policy.rollout_dones == [False, False, False, True] and me.policy._ta_age[1] == 0,
                  "F1 on: the rewound stream's LAST stored row is done; other streams untouched")
            check(me._rf0_rewind_stats == {"rewinds": 1, "rows_cut": 1}, "F2 the counter counts the rewind and the cut row")
        else:
            check(me.policy.rollout_dones == [False] * 4, "F3 FALSIFIER: off, the row stays done False (today)")
    pol = types.SimpleNamespace(gamma=0.99, gae_lambda=0.0)     # TD(0): the advantage is the one-step delta
    r, v = np.array([0.1, 0.2, 0.0], np.float32), np.array([1.0, 1.0, 10.0], np.float32)
    a_old = ActorCritic._compute_gae(pol, r, v, np.array([0, 0, 0], np.float32))
    a_new = ActorCritic._compute_gae(pol, r, v, np.array([0, 1, 0], np.float32))
    check(abs(a_new[1] - (0.2 - 1.0)) < 1e-6 and abs((a_old[1] - a_new[1]) - 0.99 * 10.0) < 1e-4,
          "F4 GAE: the cut row's delta is r - V; uncut it carried gamma x the restored state's value 10")
    src = open(LOOP).read()
    (pa, pb), (la, lb) = body_ranges(src)
    for call in ("self._rf0_cut_rewinds(step_infos, n)", "self._rf0_note_step(step_infos, dones, restarted, n)"):
        idx = [m.start() for m in re.finditer(re.escape(call), src)]
        check(len(idx) == 2 and sum(pa <= i < pb for i in idx) == 1 and sum(la <= i < lb for i in idx) == 1,
              f"F5 `{call.split('(')[0]}` is called exactly once in EACH stepping body (CLAUDE.md 4.2)")


# ------------------------------------------------------------------------------------------------------------------ G
IMG = 16


def wm(seed=3):
    torch.manual_seed(seed)
    return WorldModel(obs_dim=3 * IMG * IMG, action_dim=4, stochastic_size=4, stochastic_classes=4, deterministic_size=32,
                      hidden_dim=32, pixel_obs=True, image_size=IMG, film_conditioning=True, min_grid=4, coord_channels=True,
                      readout_channels=8, flow_head=True, flow_size=8, flow_photo_size=IMG, flow_automask=True,
                      recon_residual_lambda=2.0, inverse_dynamics=True, latent_horizons=[2, 4])


def wbatch(B=4, L=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(B, L, 3 * IMG * IMG, generator=g)
    act = F.one_hot(torch.randint(0, 4, (B, L), generator=g), 4).float()
    return obs, act


def wlosses(m, obs, act, cont, seed=11):
    torch.manual_seed(seed)
    with torch.no_grad():
        out = m.compute_loss(obs, act, torch.zeros(obs.shape[:2]), cont)
    return {k: float(v) for k, v in out.items() if torch.is_tensor(v) and v.numel() == 1}


def filled(n, done_every=20, reward_every=0):
    b = ReplayBuffer(capacity=5000, obs_dim=4, action_dim=3)
    for i in range(n):
        rew = 1.0 if (reward_every and i % reward_every == reward_every // 2) else 0.0
        b.add(np.full(4, i / 1000.0, np.float32), i % 3, rew, (i % done_every == done_every - 1))
    return b


def contract_g():
    print("G  AU-03/04 terminal and reward windows, the continue head")
    draws = 3000
    for on in (False, True):
        b = filled(3000)
        if on:
            b.set_stochastic_quota(True)
        np.random.seed(0)
        ends = sum(float(b.sample_sequences(1, 8, terminal_fraction=0.05)["continues"][0, -1]) < 0.5 for _ in range(draws))
        if on:
            q = b.quota_stats
            check(0.03 <= ends / draws <= 0.08 and q["terminal_drawn"] == ends,
                  f"G1 on, batch 1: terminal windows drawn at ~5 % ({ends / draws:.1%}); the counter equals them exactly")
        else:
            check(ends == 0, "G2 FALSIFIER: off, int(1 x 0.05) = 0 and no window ever ends on a death (AU-04)")
    rates = {}
    for on in (False, True):
        b = filled(3000, done_every=10 ** 9, reward_every=200)
        if on:
            b.set_stochastic_quota(True)
        np.random.seed(1)
        rates[on] = np.mean([float(b.sample_sequences(1, 8, terminal_fraction=0.0, reward_fraction=0.15)["rewards"].abs().max())
                             > 0.5 for _ in range(draws)])
    check(rates[True] - rates[False] > 0.08, f"G3 the reward stratum is drawn at batch 1 (off {rates[False]:.1%}, on {rates[True]:.1%})")

    obs, act = wbatch()
    cont_end = torch.ones(4, 8)
    cont_end[:, -1] = 0.0
    m0, m1 = wm(), wm()
    m1.set_terminal_step(False)
    check(wlosses(m0, obs, act, cont_end) == wlosses(m1, obs, act, cont_end), "G4 off: set_terminal_step(False) = never set")
    m2 = wm()
    m2.set_terminal_step(True)
    check(wlosses(wm(), obs, act, torch.ones(4, 8)) == wlosses(m2, obs, act, torch.ones(4, 8)),
          "G5 on, no window ends on a death: every loss equals the off model's exactly")
    wlosses(m2, obs, act, cont_end)
    check(m2.terminal_stats["trained"] == 4 and m2.terminal_stats["errors"] == 0,
          "G6 on: one extra prior step per terminal window, no errors")

    def train(on):
        m = wm()
        if on:
            m.set_terminal_step(True)
        opt = torch.optim.Adam(m.continue_predictor.parameters(), lr=1e-2)
        torch.manual_seed(0)
        for _ in range(40):
            m.zero_grad()
            m.compute_loss(obs, act, torch.zeros(4, 8), cont_end)["continue"].backward()
            opt.step()
        m.eval()
        with torch.no_grad(), m.rssm.sampling("mode"):
            st, _ = m.observe_sequence(obs, act, None)
            nxt = m.rssm.imagine_step({"h": st["h"][:, -1], "z": st["z"][:, -1]}, act[:, -1])
            return float(m.continue_predictor(torch.cat([nxt["h"], nxt["z"]], -1)).mean())
    off_l, on_l = train(False), train(True)
    print(f"        imagined post-death continue logit after 40 steps: off {off_l:+.2f}, on {on_l:+.2f}")
    check(on_l < off_l - 0.5, "G7 the continue head learns death where a dream reaches it; off it can only learn 'continue'")


# ------------------------------------------------------------------------------------------------------------------ H
class Pot:
    def update(self, score):
        return 0.5


def emp_stack(plain):
    s = InfraStack.__new__(InfraStack)
    s._empowerment_fn = lambda wm, start, ad: 0.3
    s.empowerment_weight, s.empowerment_interval = 1.0, 1
    s._emp_kw = {}                                       # as InfraStack.__init__ leaves it for buttons
    s._emp_last_step, s._emp_phi_prev, s._emp_last_score = -1, None, 0.0
    s._emp_streams, s._empowerment_pot = {}, Pot()
    s._new_emp_pot = lambda: Pot()
    s.record_reward = lambda *a, **k: None
    s.empowerment_plain = plain
    s.rf_emp_stats = {"plain_readings": 0, "resets": 0}
    return s


def contract_h():
    print("H  shaping: plain differences and boundary resets")
    st = {"h": torch.zeros(2, 3), "z": torch.zeros(2, 3)}
    for plain in (False, True):
        s = emp_stack(plain)
        f0 = [s.empowerment_shaping(None, st, 3, t, 0.99, stream=0) for t in range(4)]
        f1 = [s.empowerment_shaping(None, st, 3, t, 0.99, stream=1) for t in range(4)]
        if plain:
            check(f0 == [0.0] * 4 and f1 == [0.0] * 4 and s.rf_emp_stats["plain_readings"] == 6,
                  "H1 plain: a held potential pays exactly 0 on stream 0 and on a scout; the counter counts readings")
            s.empowerment_reset(0)
            s.empowerment_reset(1)
            check(s._emp_phi_prev is None and s._emp_streams[1]["phi"] is None and s.rf_emp_stats["resets"] == 2
                  and s.empowerment_shaping(None, st, 3, 9, 0.99) == 0.0,
                  "H2 empowerment_reset re-adopts the potential with no delta on both kinds of stream")
        else:
            check(abs(f0[1] - (0.99 * 0.5 - 0.5)) < 1e-12 and abs(f1[1] - (0.99 * 0.5 - 0.5)) < 1e-12,
                  "H3 FALSIFIER: gamma 0.99 pays -w(1-gamma)Phi every held reading (the CLAUDE.md 4.3 wage/tax)")
    calls = []
    me = loop_stub(["shaping_plain"])
    me.infra = types.SimpleNamespace(empowerment_reset=lambda e: calls.append(e))
    me._rf0_note_step([{}, {}], [False, True], [False, False], 2)
    first = list(calls)
    me._rf0_note_step([{}, {}], [False, False], [False, False], 2)
    check(first == [] and calls == [1], "H4 the loop resets a stream's potential on the step AFTER its boundary, not on it")
    off = loop_stub([])
    off.infra = types.SimpleNamespace(empowerment_reset=lambda e: calls.append(("off", e)))
    off._rf0_note_step([{}], [True], [False], 1)
    off._rf0_note_step([{}], [False], [False], 1)
    check(("off", 0) not in calls, "H5 off: no reset is ever called")
    src = open(LOOP).read()
    (_, _), (la, lb) = body_ranges(src)
    body = src[la:lb]
    check('(getattr(self, "_last_world_info", None) or {}).get("attack_run"' in body and "_g = 1.0" in body,
          "H6 persistence (lifelong body): reads attack_run under info['world'] and uses gamma 1 when on")
    check('(info.get("world") or {}).get("attack_run"' in src and "_gp = 1.0" in src,
          "H7 persistence (scouts): the same key and gamma 1 when on")
    g, w = 0.99, 1.0
    check(abs(w * (g * 1.0 - 1.0) + 0.01) < 1e-12 and w * (1.0 * 1.0 - 1.0) == 0.0,
          "H8 arithmetic witness: held at Phi = 1, gamma 0.99 charges 0.01 per step, the plain difference 0")


def main():
    print(f"[{NAME}] RF-0 contracts (ASS-037 section 2.4)")
    for c in (contract_a, contract_b, contract_c, contract_d, contract_e, contract_f, contract_g, contract_h):
        try:
            c()
        except Exception as ex:          # a crashing contract is a failure, and the rest still run
            import traceback
            traceback.print_exc()
            check(False, f"{c.__name__} raised {type(ex).__name__}: {ex}")
    if FAILS:
        print(f"[{NAME}] {len(FAILS)} FAILED")
        sys.exit(1)
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
