"""GOV-025 MEM-1b, world-model windows across episode ends (owner decision M5, 2026-11-08: "Approve M5, build and queue it").
Mac-ok, a few seconds.

    PYTHONPATH=. python tests/world_model/_cross_episode_smoke.py

WHY. GOV-025 step 1 on `main` found that after a tour FrozenLake was 0.7 % of what the world model trained on, and the reason
was not proportion but USABILITY: `ReplayBuffer._scan_valid_starts` refuses any 32-step window with an episode end before its
last step (rolling the GRU through a reset would teach a "teleport"), and FrozenLake's episodes (median 7 to 9 steps) are
shorter than the window, so with any long-episode data present its rows are almost never chosen. DreamerV3's answer is to keep
such windows and reset the recurrent state where a new episode starts (`is_first`). MEM-1b does that behind
world_model.cross_episode_windows (default OFF): the sampler admits the windows, and the world model reads the starts from the
window's own done flags (no game label), resets h and z there, zeroes the carried action, and masks every term that pairs two
steps across the start.

Contracts:
  A  Off is byte-identical: the sampler without the argument and with cross_episode=False draws the same starts from the same
     RNG state; a model with the switch off gives the same losses whatever the done flags inside the window; with the switch
     on and no episode start inside the window, the losses equal the off model's exactly.
  B  The sampler: in a buffer of long episodes then short ones (an end every 5 rows) with seq_len 16, the short rows start no
     ordinary window when off and do when on; restart rows still refuse a window when on; the newest-rows pool (MEM-1) and the
     reward pool follow the same rule; MEM-1b's counters count the windows that hold a start; the start cache keeps the two
     modes apart.
  C  The reset is right: observing a window with an episode start at row k gives, from k on, the same h and z as observing
     the rows from k alone (eval mode, within 1e-5: the encoder rounds differently by batch shape); without the reset they
     differ by more than 1e-3.
  D  THE FALSIFIER: with the switch on, the last action of an episode that ends inside the window reaches NO loss term (flow,
     smoothness, residual weights, inverse dynamics, the k-step horizons, the dynamics); with the switch off, changing it
     changes the loss (so the contract can fail).
  E  Refusals at build time, naming the combination: the latent target; a plain model accepts the switch and the class
     default stays off. Slots are ACCEPTED since GOV-029 PR-5 (2026-11-11: reset and masks, `_cross_episode_objects_smoke.py`).
  F  RSSM.prior_divergence: mask None equals an all-ones mask; an all-zero mask gives 0.
  G  Wiring: the trainer passes cross_episode at exactly the two world-model training paths and turns the model's switch on
     from world_model.cross_episode_windows; configs/universal.yaml ships it OFF.
  H  The harness: the held-out batch still unpacks as (obs, act) and carries its episode ends; for a model without the switch
     the reconstruction read is the same with and without them; the `xep` wave is 10 jobs; the arms are specified.
  I  Training: a real train_step on a buffer of short episodes with the switch on is finite and the windows hold starts.
  J  Scoring (tools/xep_report.py) on synthetic waves: a planted FrozenLake effect makes P-XE-1 claim and opens the MEM-1b
     candidate gate; no effect makes no claim; an empty wave exits 1.
  K  GOV-029 IP-1 (ASS-033 A-01; added 2026-11-10, NOT RUN when written): fresh_both_ways scores one window holding a done
     the SAME both ways in a control model and a MEM-1b model with the same weights, while the old single reading differs
     between them (the falsifier: that difference is the confound). `roll` is the control's single reading exactly; the
     reset is an ARGUMENT (episode_reset), so training with the default is unchanged; the global RNG and the cached
     statistics are left as found; a window with no episode start reads reset == roll.
"""
import json
import math
import os
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from developmental_ai.world_model.replay_buffer import ReplayBuffer  # noqa: E402
from developmental_ai.world_model.rssm import WorldModel  # noqa: E402

FAILS = []
IMG = 16


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def wm(seed=3, **kw):
    torch.manual_seed(seed)
    d = dict(obs_dim=3 * IMG * IMG, action_dim=4, stochastic_size=4, stochastic_classes=4, deterministic_size=32, hidden_dim=32,
             pixel_obs=True, image_size=IMG, film_conditioning=True, min_grid=4, coord_channels=True, readout_channels=8,
             flow_head=True, flow_size=8, flow_photo_size=IMG, flow_automask=True, recon_residual_lambda=2.0,
             inverse_dynamics=True, latent_horizons=[2, 4])
    d.update(kw)
    return WorldModel(**d)


def losses(m, obs, act, cont, seed=11):
    torch.manual_seed(seed)
    with torch.no_grad():
        out = m.compute_loss(obs, act, torch.zeros(obs.shape[:2]), cont)
    return {k: float(v) for k, v in out.items()}


def batch(B=2, L=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(B, L, 3 * IMG * IMG, generator=g)
    act = F.one_hot(torch.randint(0, 4, (B, L), generator=g), 4).float()
    return obs, act


def filled(n_long, n_short, short_every=5, cap=4000, restart_at=()):
    b = ReplayBuffer(capacity=cap, obs_dim=4, action_dim=3)
    for i in range(n_long + n_short):
        done = i >= n_long and ((i - n_long) % short_every == short_every - 1)
        b.add(np.full(4, i / 1000.0, np.float32), i % 3, (1.0 if i % 7 == 0 else 0.0), bool(done), restart=(i in restart_at))
    return b


def main():
    print("[cross-episode] GOV-025 MEM-1b contracts")
    L = 16
    # ---------------------------------------------------------------- A
    b = filled(400, 300)
    np.random.seed(1)
    x1 = b.sample_sequences(16, L)["start_indices"]
    np.random.seed(1)
    x2 = b.sample_sequences(16, L, cross_episode=False)["start_indices"]
    check(np.array_equal(x1, x2) and getattr(b, "cross_episode_stats", None) is None,
          "A1 sampler: cross_episode=False draws the same starts as no argument; no counters created")
    obs, act = batch()
    m_off = wm()
    c_end = torch.ones(2, 8)
    c_end[0, 3] = 0.0
    l_off_a, l_off_b = losses(m_off, obs, act, torch.ones(2, 8)), losses(m_off, obs, act, c_end)
    check(all(abs(l_off_a[k] - l_off_b[k]) < 1e-12 for k in ("reconstruction", "kl", "flow", "inverse", "horizon")),
          "A2 off: the done flags inside a window do not touch reconstruction, KL, flow, inverse or horizon (as before)")
    m_on = wm()
    m_on.set_cross_episode(True)
    l_on = losses(m_on, obs, act, torch.ones(2, 8))
    check(all(l_off_a[k] == l_on[k] for k in l_off_a),
          "A3 on, no episode start inside the window: every loss equals the off model's exactly")

    # ---------------------------------------------------------------- B
    b = filled(400, 300)
    off_n, _ = b._scan_valid_starts(L)
    on_n, _ = b._scan_valid_starts(L, cross_episode=True)
    short_off = int(np.sum(off_n >= 400))
    short_on = int(np.sum(on_n >= 400))
    check(short_off == 0 and short_on > 250, f"B1 short-episode rows start {short_off} ordinary windows off, {short_on} on")
    br = filled(400, 300, restart_at=(550,))
    on_r, _ = br._scan_valid_starts(L, cross_episode=True)
    check(not any(s <= 550 < s + L for s in on_r), "B2 on: a window holding a restart row is still refused")
    rc_off = b._scan_recent_starts(L, 200)
    rc_on = b._scan_recent_starts(L, 200, cross_episode=True)
    check(len(rc_off) == 0 and len(rc_on) > 150, f"B3 newest-rows pool (MEM-1): {len(rc_off)} off, {len(rc_on)} on")
    rw_off = b._scan_reward_starts(L, 0.5)
    rw_on = b._scan_reward_starts(L, 0.5, cross_episode=True)
    check(int(np.sum(rw_on >= 400)) > int(np.sum(rw_off >= 400)),
          f"B4 the reward pool follows the same rule ({int(np.sum(rw_off >= 400))} off, {int(np.sum(rw_on >= 400))} on)")
    np.random.seed(2)
    bt = b.sample_sequences(32, L, cross_episode=True, recent_fraction=0.5, recent_window=200)
    xs = b.cross_episode_stats
    cont = bt["continues"].numpy()
    check(xs["windows"] == 32 and xs["crossing"] == int((cont[:, :-1] < 0.5).any(axis=1).sum()) and xs["crossing"] > 0,
          f"B5 counters: {xs['crossing']} of {xs['windows']} sampled windows hold an episode start")
    b2 = filled(400, 300)
    _ = b2._find_valid_starts(L)                       # warm the default cache; the cross-episode key must not reuse it
    v_on, _ = b2._find_valid_starts(L, cross_episode=True)
    v_off, _ = b2._find_valid_starts(L)
    check(int(np.sum(v_on >= 400)) > 250 and int(np.sum(v_off >= 400)) == 0, "B6 the start cache keeps the two modes apart")

    # ---------------------------------------------------------------- C
    m = wm()
    m.set_cross_episode(True)
    m.eval()
    obs, act = batch(B=2, L=10, seed=9)
    k = 4
    first = torch.zeros(2, 10)
    first[:, k] = 1.0
    with torch.no_grad():
        st_full, _ = m.observe_sequence(obs, act, is_first=first)
        st_suf, _ = m.observe_sequence(obs[:, k:], act[:, k:])
        st_plain, _ = m.observe_sequence(obs, act)
    dh = float((st_full["h"][:, k:] - st_suf["h"]).abs().max())
    dz = float((st_full["z"][:, k:] - st_suf["z"]).abs().max())
    # NOT BIT-EXACT, and why (first local run, 2026-11-08): the two calls encode 20 and 12 frames in one batch, and the
    # convolution rounds differently by batch shape (7e-7 measured). The reset itself is exact (contract D reads 0.0).
    dp = float((st_plain["h"][:, k:] - st_suf["h"]).abs().max())
    check(dh < 1e-5 and dz < 1e-5 and dp > 1e-3,
          f"C  reset at row {k}: h, z equal a fresh observation of the suffix (max diff {dh:.1e}, {dz:.1e}); "
          f"without the reset they differ by {dp:.1e}")

    # ---------------------------------------------------------------- D
    obs, act = batch(B=2, L=10, seed=21)
    cont = torch.ones(2, 10)
    d = 5
    cont[0, d] = 0.0                                   # episode ends at row d of sample 0: row d+1 starts a new one
    act2 = act.clone()
    act2[0, d] = torch.roll(act2[0, d], 1)             # a different last action of that episode
    keys = ("total", "reconstruction", "kl", "flow", "flow_smooth", "inverse", "horizon", "reward", "continue")
    for on in (True, False):
        mm = wm(seed=4)
        mm.set_cross_episode(on)
        mm.eval()
        la, lb = losses(mm, obs, act, cont), losses(mm, obs, act2, cont)
        diff = {kk: abs(la[kk] - lb[kk]) for kk in keys}
        if on:
            worst = max(diff, key=diff.get)
            check(all(v < 1e-6 for v in diff.values()),
                  "D1 on: the episode's last action reaches no loss term (max |diff| %.1e in %s)" % (diff[worst], worst))
        else:
            check(diff["total"] > 1e-6, "D2 off (falsifier): the same change moves the loss (|diff| %.1e)" % diff["total"])

    # ---------------------------------------------------------------- E
    refused = []
    for name, kw in (("latent_target", dict(latent_target={"mode": "aux"})),):
        try:
            mm = wm(**kw)
        except Exception as e:                         # noqa: BLE001 - the package itself may not build at this size
            refused.append((name, f"(package did not build here: {type(e).__name__}: {e})"))
            continue
        try:
            mm.set_cross_episode(True)
            refused.append((name, "ACCEPTED"))
        except ValueError as e:
            refused.append((name, "refused" if name in str(e) else f"refused without naming it: {e}"))
    check(all(r[1] == "refused" for r in refused), "E1 refusals: " + "; ".join(f"{n} {r}" for n, r in refused))
    mm = wm()
    mm.set_cross_episode(True)
    check(mm.cross_episode and not WorldModel.cross_episode, "E2 a plain model accepts it; the class default stays off")
    try:
        ms = wm(slots=True)
        ms.set_cross_episode(True)
        check(ms.cross_episode, "E3 GOV-029 PR-5: a slot model accepts it (reset and masks in place)")
    except ValueError as e:
        check(False, f"E3 GOV-029 PR-5: a slot model was refused: {e}")

    # ---------------------------------------------------------------- F
    r = m.rssm
    torch.manual_seed(0)
    p, q = torch.randn(6, r.stoch_dim), torch.randn(6, r.stoch_dim)
    a0 = r.prior_divergence(p, q)
    a1 = r.prior_divergence(p, q, mask=torch.ones(6))
    a2 = r.prior_divergence(p, q, mask=torch.zeros(6))
    check(abs(float(a0) - float(a1)) < 1e-6 and float(a2) == 0.0, "F  prior_divergence: none == all-ones mask; all-zero mask = 0")

    # ---------------------------------------------------------------- G
    src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    # GOV-030 AF-17 (2026-11-18): the same two paths now also pass it when carry_across_death is on (sampling across deaths)
    n_pass = src.count('cross_episode=bool(getattr(self, "_cross_episode", False) or getattr(self, "_carry_death", False))')
    cfg = open(os.path.join(ROOT, "configs/universal.yaml")).read()
    check(n_pass == 2 and "self.world_model.set_cross_episode(True)" in src and "cross_episode_windows: false" in cfg,
          f"G  the two world-model training paths pass it ({n_pass}); the model's switch follows the key; shipped OFF")

    # ---------------------------------------------------------------- H
    import brain_portability as BP
    ho = BP.HeldOut((np.zeros((2, 4, 3 * IMG * IMG), np.float32), np.zeros((2, 4, 48), np.float32)))
    ho.cont = np.array([[1, 0, 1, 1], [1, 1, 1, 1]], np.float32)
    o_, a_ = ho
    check(o_.shape == (2, 4, 3 * IMG * IMG) and ho.cont is not None, "H1 the held-out batch unpacks as (obs, act) and carries .cont")

    class AI:
        pass
    ai = AI()
    ai.world_model, ai.action_dim = wm(seed=8), 4
    g = torch.Generator().manual_seed(4)
    obs_np = torch.rand(3, 6, 3 * IMG * IMG, generator=g).numpy()
    act_np = np.zeros((3, 6, 48), np.float32)
    act_np[..., 1] = 1.0
    hb = BP.HeldOut((obs_np, act_np))
    hb.cont = np.ones((3, 6), np.float32)
    hb.cont[1, 2] = 0.0
    torch.manual_seed(1)
    e_reset = BP.wm_error(ai, hb)
    torch.manual_seed(1)
    e_plain = BP.wm_error(ai, hb, reset=False)
    check(e_reset == e_plain, "H2 a model without the switch reads the same reconstruction with and without the episode ends")
    import portability_wave as PW
    jobs = PW.jobs("xep")
    check(len(jobs) == 10 and all(j[1][0] == "xep" for j in jobs), f"H3 the xep wave is {len(jobs)} jobs")
    check(BP.XEP_ARMS[0] == "toured_full" and all(a in BP.ARM_SPECS for a in BP.XEP_ARMS)
          and BP.ARM_SPECS["toured_xep"].get("xep") and not BP.ARM_SPECS["toured_full"].get("xep"),
          "H4 arms: the control without the switch, the MEM-1b arms with it, all specified")

    # ---------------------------------------------------------------- I
    bb = ReplayBuffer(capacity=2000, obs_dim=3 * IMG * IMG, action_dim=4)
    rng = np.random.default_rng(0)
    for i in range(300):
        bb.add(rng.random(3 * IMG * IMG, dtype=np.float32), int(i % 4), 0.0, bool(i % 6 == 5))
    mt = wm(seed=12)
    mt.set_cross_episode(True)
    np.random.seed(3)
    tb = bb.sample_sequences(4, 12, cross_episode=True)
    met = mt.train_step(tb["observations"], tb["actions"], tb["rewards"], tb["continues"])
    vals = [v for v in (met.values() if isinstance(met, dict) else []) if isinstance(v, (int, float))]
    check(bool(vals) and all(math.isfinite(float(v)) for v in vals) and bb.cross_episode_stats["crossing"] == 4,
          f"I  train_step on short episodes with the switch on: finite; {bb.cross_episode_stats['crossing']}/4 windows hold a start")

    # ---------------------------------------------------------------- J
    import xep_report as XR

    def write(td, held, seed, ends, old=None):
        rr = {"held": held, "seed": seed}
        for a in XR.ARMS:
            rr[a] = {"curve": [1.0, ends[a]], "old_end_over_learned": {"cartpole": (old or {}).get(a, 1.5)},
                     "end_noreset": ends[a] * 1.05 if "xep" in a else None,
                     "replay_mix": {"new_share": 0.1, "usable": {"new_usable_share": 0.25 if "xep" in a else 0.01},
                                    "cross_episode": {"windows": 10, "crossing": 6} if "xep" in a else None}}
        os.makedirs(os.path.join(td, f"{held}_std", f"xe_s{seed}"), exist_ok=True)
        json.dump(rr, open(os.path.join(td, f"{held}_std", f"xe_s{seed}", "result.json"), "w"))

    with tempfile.TemporaryDirectory() as td:
        rnd = random.Random(0)
        for s in range(1, 6):
            base = 0.06 * math.exp(rnd.gauss(0, 0.05))
            write(td, "frozenlake", s, {"toured_full": base, "toured_full_aa": base * math.exp(rnd.gauss(0, 0.05)),
                                        "toured_xep": base / 8, "toured_xep_nds50_w256": base / 9, "toured_noreplay": base / 12,
                                        "toured_noreplay_xep": base / 12},
                  old={"toured_full": 1.2, "toured_xep": 1.3, "toured_xep_nds50_w256": 1.4, "toured_noreplay": 8.0})
            cb = 0.02 * math.exp(rnd.gauss(0, 0.05))
            write(td, "cliffwalking", s, {a: cb * math.exp(rnd.gauss(0, 0.03)) for a in XR.ARMS})
        rep = XR.score(XR.load(td))
        check(bool(rep["P-XE-1"].get("claim")) and rep["MEM1b_candidate"]["met"] and rep["P-XE-3"]["met"]
              and rep["P-XE-6"]["met"] and rep["P-XE-7"]["met"],
              "J1 a planted FrozenLake effect claims P-XE-1 and opens the gate; P-XE-3, 6, 7 met")
    with tempfile.TemporaryDirectory() as td:
        for s in range(1, 6):
            for held in ("frozenlake", "cliffwalking"):
                ends = {a: 0.05 * math.exp(random.Random(s * 7 + len(a) + len(held)).gauss(0, 0.05)) for a in XR.ARMS}
                write(td, held, s, ends)
        rep = XR.score(XR.load(td))
        check(not rep["P-XE-1"].get("claim") and not rep["MEM1b_candidate"]["met"], "J2 no effect: no claim, gate closed")
    with tempfile.TemporaryDirectory() as td:
        check(XR.main([td, "--out", os.path.join(td, "r")]) == 1, "J3 an empty wave exits 1")

    # ---------------------------------------------------------------- K  (GOV-029 IP-1)
    ko, ka = batch()
    kr, kc = torch.zeros(2, 8), torch.ones(2, 8)
    kc[0, 3] = 0.0                                       # row 4 of window 0 starts an episode
    k_off, k_on = wm(), wm()
    k_on.set_cross_episode(True)
    single_off, single_on = losses(k_off, ko, ka, kc, seed=21), losses(k_on, ko, ka, kc, seed=21)
    stats_before = getattr(k_off, "_stats_logits", None)
    torch.manual_seed(21)
    f_off = k_off.fresh_both_ways(ko, ka, kr, kc)
    after_off = float(torch.rand(1))
    torch.manual_seed(21)
    f_on = k_on.fresh_both_ways(ko, ka, kr, kc)
    torch.manual_seed(21)
    untouched = float(torch.rand(1))
    check(f_off["starts"] == 1 and f_off["windows"] == 2, "K1 one episode start in two windows is counted")
    check(all(f_off[k] == f_on[k] for k in ("reset", "roll", "z_reset", "z_roll")),
          "K2 control and MEM-1b models with the same weights read the SAME reset, roll, z_reset and z_roll")
    check(single_off["reconstruction"] != single_on["reconstruction"],
          "K3 falsifier: the old single reading differs between the two arms on the same window (ASS-033 A-01)")
    check(f_off["reset"] != f_off["roll"] and f_off["z_reset"] != f_off["z_roll"],
          "K4 the two ways differ when the window holds an episode start")
    check(f_off["roll"] == single_off["reconstruction"], "K5 roll is exactly the control arm's single reading (same RNG state)")
    check(after_off == untouched, "K6 the global RNG is left as found (the measurement draws from a fork)")
    check(getattr(k_off, "_stats_logits", None) is stats_before and getattr(k_off, "_experimental_objectives", None) is None,
          "K7 the cached statistics are restored")
    again_off, again_on = losses(k_off, ko, ka, kc, seed=21), losses(k_on, ko, ka, kc, seed=21)
    check(all(again_off[k] == single_off[k] for k in single_off) and all(again_on[k] == single_on[k] for k in single_on),
          "K8 the training loss with the default argument is unchanged by the measurement, in both models")
    torch.manual_seed(21)
    with torch.no_grad():
        forced_on = k_off.compute_loss(ko, ka, kr, kc, episode_reset=True)
    torch.manual_seed(21)
    with torch.no_grad():
        forced_off = k_on.compute_loss(ko, ka, kr, kc, episode_reset=False)
    check(float(forced_on["reconstruction"]) == single_on["reconstruction"]
          and float(forced_off["reconstruction"]) == single_off["reconstruction"],
          "K9 the reset is an argument: forced on in the control it equals MEM-1b's loss, forced off in MEM-1b the control's")
    f_none = k_off.fresh_both_ways(ko, ka, kr, torch.ones(2, 8))
    check(f_none["starts"] == 0 and f_none["reset"] == f_none["roll"] and f_none["z_reset"] == f_none["z_roll"],
          "K10 no episode start in the window: reset == roll")

    print(f"[cross-episode] {'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
