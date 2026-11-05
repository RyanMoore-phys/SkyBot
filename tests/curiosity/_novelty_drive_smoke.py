"""RES-015 IMP-39 to IMP-43 (owner, 2026-11-02): lives that build on each other. Persistent episodic memory, a lifelong novelty
multiplier that slowly turns familiar places down, an explore drive that acts closer to random when interest falls (boredom) or
imagination spikes (surprise), its time-shifted control, and the evaluator's per-life line. Every switch is off by default.

The owner's words: "Normally if a human gets stuck, their interest does get turned down, but their curiosity should increase as to how
to increase novelty again. Think of getting stuck in a room, not giving up, but getting curious and attempting to escape."

CONTRACTS
  A. PERSISTENT MEMORY: a life boundary keeps the views; the ring keeps the newest `capacity`; before any boundary it pays exactly what
     the life memory pays. Life memory still clears.
  B. LIFELONG: 1.0 in warm-up; afterwards a view seen many times is paid less than one never seen; within [m_min, m_max]; building
     it does not move the run's global RNG.
  C. BOREDOM: interest falling far below its own baseline raises eps toward eps_max, more the longer it lasts; novelty returning
     lowers it to 0 by itself (no latch); a new life starts calm.
  D. SURPRISE: a probe far above the stream's own history starts a burst of exactly `burst` decisions at eps_max; ordinary probes do not.
  E. SHIFTED CONTROL: acts on its own shadow's eps from `shift` decisions earlier: same randomness, unrelated timing.
  F. HELD ACTION: a random action is kept for several decisions ("pick a direction and try it").
  G. POLICY: eps 1 acts the held action; the row carries pi's own log-probability and min(1, pi/mu); a held action the mask forbids
     maps to an allowed one; no explore kwarg = the old path, draw for draw.
  H. PPO: rows with weight 1 train exactly as before; weighted rows change the update.
  I. LOOP: off = no kwarg and every row weight 1; on = the drive reaches select_action through the real loop and its rows carry weights.
  J. ENGINE: real ViZDoom writes one `doom life:` line per finished life with the fields the reader needs; off writes none.
  K. TELEMETRY: the summary lines are counted on their own counter, so the progress printer resetting `_epi_n` every segment
     cannot silence them (the defect nov_dryrun_check found on `main`, 2026-11-02).
  L. PROBE SIGNAL: the surprise rule reads the probe's UNCLIPPED uncertainty ratio, not the bonus, which is clipped (an 8x surprise reads
     like a 2x one) and starts crowded under its cap (nov_dryrun_v4 on `main`: 0 spikes in about 1,000 probes, 2026-11-02); the reward
     is unchanged.

Run: PYTHONPATH=. python tests/curiosity/_novelty_drive_smoke.py
"""
import ast
import logging
import os
import shutil
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
import yaml

from developmental_ai.core.explore_drive import ExploreDrive
from developmental_ai.curiosity.episodic_novelty import EpisodicNovelty
from developmental_ai.curiosity.lifelong_novelty import LifelongNovelty

NAME = "novelty-drive"
N = [0]


def check(cond, msg):
    N[0] += 1
    if not cond:
        print(f"  {N[0]}. FAIL  {msg}")
        raise SystemExit(f"[{NAME}] FAIL: {msg}")
    print(f"  {N[0]}. ok    {msg}")


def a_persistent():
    g = torch.Generator().manual_seed(1)
    views = [torch.randn(16, generator=g) for _ in range(60)]
    life, pers = EpisodicNovelty(k=5, capacity=100), EpisodicNovelty(k=5, capacity=100, persistent=True)
    same = [abs(life.bonus(0, v) - pers.bonus(0, v)) < 1e-5 for v in views]
    check(all(same), "A. before any life boundary, persistent memory pays what life memory pays (to float rounding: distances by one matrix product)")
    life.reset(0)
    pers.reset(0)
    check(life.size(0) == 0 and pers.size(0) == 60 and pers.resets_kept == 1, "A. a death clears life memory and keeps the persistent one")
    seen_again = pers.bonus(0, views[3])
    check(seen_again < 0.5, f"A. after the death a view from the last life is already familiar (bonus {seen_again:.3f})")
    small = EpisodicNovelty(k=2, capacity=10, persistent=True)
    for v in views[:25]:
        small.bonus(0, v)
    newest = torch.stack([v / (v.norm() + 1e-6) for v in views[15:25]])
    kept = small._remembered(0)
    match = all(bool(torch.isclose(kept, r, atol=1e-6).all(1).any()) for r in newest)
    check(small.size(0) == 10 and match, "A. the ring holds exactly the newest `capacity` views")


def b_lifelong():
    torch.manual_seed(5)
    ref = torch.rand(3)
    torch.manual_seed(5)
    ll = LifelongNovelty(hidden=32, out=16, lr=3e-3, warmup=50, seed=7)
    g = torch.Generator().manual_seed(2)
    home = [torch.randn(24, generator=g) for _ in range(4)]
    first = ll.multipliers([home[0], None])
    check(first == [1.0, 1.0], "B. 1.0 during warm-up and for a missing view")
    check(torch.equal(torch.rand(3), ref), "B. building the networks did not move the run's global RNG")
    for _ in range(400):
        ll.multipliers(home)
    novel = torch.randn(24, generator=g)
    a = ll.multipliers([home[1], novel])
    check(a[0] < a[1], f"B. a view seen hundreds of times is paid less than one never seen ({a[0]:.3f} < {a[1]:.3f})")
    check(all(ll.m_min <= x <= ll.m_max for x in a), "B. multipliers stay within [m_min, m_max]")
    s = ll.summary()
    check(s["seen"] > 1000 and "alpha_mean" in s, f"B. telemetry: {sorted(s)}")


def c_boredom():
    d = ExploreDrive(16, mode="boredom", warmup=50, short=10, long=200, ramp=20, eps_max=0.9)
    eps = []
    for _ in range(300):
        d.observe_interest(0, 1.0)
        eps.append(d.decide(0)[0])
    check(max(eps) == 0.0, "C. steady interest: no exploration")
    rising = []
    for _ in range(40):
        d.observe_interest(0, 0.0)
        rising.append(d.decide(0)[0])
    check(rising[-1] > 0.8 and rising[10] < rising[25] < rising[-1] + 1e-9, f"C. stuck: eps rises the longer it lasts ({rising[10]:.2f}, {rising[25]:.2f}, {rising[-1]:.2f})")
    falling = []
    for _ in range(120):
        d.observe_interest(0, 3.0)
        falling.append(d.decide(0)[0])
    check(falling[-1] == 0.0, "C. novelty returns: eps falls to 0 by itself (no latch)")
    for _ in range(40):
        d.observe_interest(0, 0.0)
        d.decide(0)
    d.life_end(0)
    d.observe_interest(0, 0.0)
    check(d.decide(0)[0] < 0.1, "C. a new life starts calm")


def d_surprise():
    d = ExploreDrive(16, mode="surprise", burst=7, z=2.5, probe_warmup=20)
    rng = np.random.default_rng(0)
    quiet = []
    for _ in range(100):
        d.observe_imagination(0, float(rng.uniform(0.9, 1.1)))      # bounded: at most about 1.7 sd from its mean
        quiet.append(d.decide(0)[0])
    check(max(quiet) == 0.0, "D. ordinary probes start no burst")
    d.observe_imagination(0, 5.0)
    burst = [d.decide(0)[0] for _ in range(10)]
    check(burst[:7] == [0.9] * 7 and burst[7:] == [0.0] * 3, f"D. a spike starts a burst of exactly 7 decisions at eps_max: {burst}")


def e_shifted():
    d = ExploreDrive(16, mode="surprise", trigger="shifted", burst=5, shift_min=30, shift_max=30, probe_warmup=5)
    for i in range(10):
        d.observe_imagination(0, 1.0 + 0.01 * i)
    d.observe_imagination(0, 50.0)
    acts = [d.decide(0)[0] for _ in range(45)]
    check(acts[:5] == [0.0] * 5 and acts[30:35] == [0.9] * 5 and sum(a > 0 for a in acts) == 5,
          "E. the control acts the same burst 30 decisions later, and not when it happened")


def f_held():
    d = ExploreDrive(16, mode="surprise", burst=400, hold_mean=6.0, probe_warmup=3)
    for v in (1.0, 1.1, 0.9, 1.0):
        d.observe_imagination(0, v)
    d.observe_imagination(0, 99.0)
    held = [d.decide(0)[1] for _ in range(400)]
    runs = sum(1 for i in range(1, 400) if held[i] != held[i - 1]) + 1
    check(30 < runs < 140 and len(set(held)) == 16, f"F. held actions last about hold_mean decisions ({400 / runs:.1f}) and cover every action")


def g_policy():
    from developmental_ai.policy.actor_critic import StandaloneActorCritic
    torch.manual_seed(0)
    p = StandaloneActorCritic(obs_dim=8, action_dim=6, hidden_dim=32, device="cpu")
    o = np.random.default_rng(0).normal(size=8).astype(np.float32)
    torch.manual_seed(3)
    plain = [p.select_action(o)[0] for _ in range(20)]
    torch.manual_seed(3)
    none = [p.select_action(o, explore=None)[0] for _ in range(20)]
    torch.manual_seed(3)
    zero = [p.select_action(o, explore=(0.0, None))[0] for _ in range(20)]
    check(plain == none == zero, "G. no explore kwarg, None and eps 0 are the old path, draw for draw")
    a, info = p.select_action(o, explore=(1.0, 4))
    with torch.no_grad():
        pi = torch.softmax(p.actor.action_head(p.actor.shared(p._augment(p._encode(torch.as_tensor(o).reshape(1, -1)), None, None))), -1)[0]
    check(a == 4 and abs(info["log_prob"] - float(torch.log(pi[4]))) < 1e-5, "G. eps 1 acts the held action; the row carries pi's own log-probability")
    check(abs(info["is_weight"] - min(1.0, float(pi[4]))) < 1e-5, f"G. is_weight = min(1, pi/mu) = {info['is_weight']:.4f}")
    mask = np.array([1, 1, 0, 0, 0, 0], bool)
    acts = {p.select_action(o, action_mask=mask, explore=(1.0, 5))[0] for _ in range(10)}
    check(acts <= {0, 1}, f"G. a held action the mask forbids maps to an allowed one: {acts}")


def h_ppo():
    from developmental_ai.policy.actor_critic import StandaloneActorCritic

    def run(weights):
        torch.manual_seed(0)
        np.random.seed(0)
        p = StandaloneActorCritic(obs_dim=6, action_dim=4, hidden_dim=16, device="cpu", entropy_coef=0.0, learning_rate=3e-3)
        rng = np.random.default_rng(1)
        for t in range(32):
            o = rng.normal(size=6).astype(np.float32)
            a, info = p.select_action(o)
            p.store_transition(o, a, float(rng.normal()), t == 31, info["log_prob"], info["value"],
                               **({} if weights is None else {"is_weight": weights[t]}))
        torch.manual_seed(9)
        p.train_step(n_epochs=1, last_value=0.0)
        return [v.detach().clone() for v in p.actor.parameters()]
    base, ones, half = run(None), run([1.0] * 32), run([0.5] * 16 + [1.0] * 16)
    check(all(torch.equal(a, b) for a, b in zip(base, ones)), "H. rows of weight 1 train exactly as rows with no weight")
    check(any(not torch.equal(a, b) for a, b in zip(base, half)), "H. weighted rows change the update")


def i_loop():
    sys.path.insert(0, os.path.join(ROOT, "tests", "policy"))
    import _policy_bench_loop_smoke as L
    import developmental_ai.core.developmental_loop as dl
    tmp = tempfile.mkdtemp(prefix="novelty_loop_")
    try:
        ai = L.make(os.path.join(tmp, "off"))
        seen = []
        real = ai.policy.select_action

        def spy(*a, **k):
            seen.append("explore" in k)
            return real(*a, **k)
        ai.policy.select_action = spy
        ai._collect_segment()
        check(ai._explore is None and getattr(ai, "_lifelong_novelty", None) is None and seen and not any(seen),
              f"I. off: no drive, no lifelong, no kwarg over {len(seen)} decisions")
        orig = dl.DevelopmentalAI.__init__

        def init(self, config=None, config_path=None):
            orig(self, config=dict(config, explore={"mode": "surprise", "burst": 3}), config_path=config_path)
        dl.DevelopmentalAI.__init__ = init
        try:
            ai = L.make(os.path.join(tmp, "on"))
        finally:
            dl.DevelopmentalAI.__init__ = orig
        check(ai._explore is not None and ai._explore.mode == "surprise", "I. on: the config built the drive")
        ai._explore.decide = lambda e: (1.0, 0)          # every decision explores, held action 0
        if ai.option_executor is not None:
            ai.option_executor.explore_provider = ai._explore.decide
        rows = []
        real_store = ai.policy.store_transition

        def store(*a, **k):
            rows.append(k.get("is_weight"))
            return real_store(*a, **k)
        ai.policy.store_transition = store
        ai._collect_segment()
        w = [r for r in rows if r is not None]
        check(len(w) > 10 and all(0.0 < x <= 1.0 for x in w), f"I. on: {len(w)} of {len(rows)} PPO rows carry an importance weight through the real loop")
        # K. The summary lines outlive the progress printer's per-segment reset of `_epi_n`. Keyed on `_epi_n` they never printed on
        # `main` (nov_dryrun_check, 2026-11-02): a segment is ~128 loop steps, the period 2048. Here the period is set just longer than
        # one segment and `_epi_n` is reset between segments exactly as the printer does; the old code prints nothing.
        lines = []

        class _H(logging.Handler):
            def emit(self, r):
                lines.append(r.getMessage())
        h = _H()
        lg = logging.getLogger("developmental_ai.core.developmental_loop")
        lg.addHandler(h)
        old_level = lg.level
        lg.setLevel(logging.INFO)
        ai._episodic_weight = 0.07                           # this harness runs with episodic off; the universal config pays it
        try:
            n0 = getattr(ai, "_nov_tel_n", 0)
            ai._epi_n = 0
            ai._collect_segment()
            per_seg = ai._nov_tel_n - n0
            ai._nov_tel_every = per_seg + 1
            for _ in range(3):
                ai._epi_n = 0                                # the progress printer's reset
                ai._collect_segment()
        finally:
            lg.removeHandler(h)
            lg.setLevel(old_level)
        drive = [l for l in lines if l.startswith("explore/drive:")]
        mem = [l for l in lines if l.startswith("curiosity/episodic_memory:")]
        check(per_seg > 0 and len(drive) >= 2 and len(mem) == len(drive),
              f"K. summary lines survive the per-segment reset: {len(drive)} drive and {len(mem)} memory lines over 3 segments of {per_seg} steps")
    finally:
        logging.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


def j_engine():
    rom = os.path.join(ROOT, "roms/doom/freedoom2.wad")
    try:
        import vizdoom  # noqa: F401
    except ImportError:
        print("  -. skip  J. no vizdoom here")
        return
    if not os.path.exists(rom):
        print("  -. skip  J. no wad here")
        return
    from developmental_ai.environments.vizdoom_env import ViZDoomEnvAdapter
    lines = []

    class H(logging.Handler):
        def emit(self, r):
            m = r.getMessage()
            if m.startswith("doom life: "):
                lines.append(ast.literal_eval(m[len("doom life: "):]))
    lg = logging.getLogger("developmental_ai.environments.vizdoom_env")
    h = H()
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    cwd, td = os.getcwd(), tempfile.mkdtemp()
    os.chdir(td)
    try:
        for on in (False, True):
            cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/games/doom.yaml")))["game"]
            cfg = dict(cfg, rom=rom, realtime=False, maps=["MAP32"], checkpoint={"enabled": False}, stuck={"enabled": False},
                       audio={"enabled": False}, evaluator_life_summary=on)
            env = ViZDoomEnvAdapter(cfg, image_size=64, seed=3)
            rng = np.random.default_rng(1)
            env.reset()
            n0 = len(lines)
            for _ in range(2500):
                _, _, te, tr, _ = env.step(int(rng.integers(16)))
                if te or tr:
                    env.reset()
            env.close()
            if not on:
                check(len(lines) == n0, "J. off: no life line")
    finally:
        os.chdir(cwd)
        shutil.rmtree(td, ignore_errors=True)
        lg.removeHandler(h)
    need = {"stream", "life", "map", "ended", "life_s", "far", "cells", "new_cells", "run_cells", "stuck_spells", "escaped", "died_stuck", "escape_s"}
    check(len(lines) >= 3 and all(need <= set(l) for l in lines), f"J. on: {len(lines)} finished lives, each with every field")
    check([l["life"] for l in lines] == list(range(1, len(lines) + 1)) and all(l["far"] >= 0 and l["cells"] >= 1 for l in lines),
          "J. lives are numbered in order and each was somewhere")
    rc = [l["run_cells"] for l in lines]
    check(rc == sorted(rc) and sum(l["new_cells"] for l in lines) <= rc[-1], "J. new places never exceed the run's places")


def l_probe_signal():
    """The drive must read a signal in which a big surprise stands out. The bonus is 0.3 x clip(raw/base - 1, 0, 1), so an 8x surprise
    reads the same 0.3 as a 2x one, and for a stream's first ~40 probes (no baseline yet) it is raw / running max, crowded under the
    cap. nov_dryrun_v4 on `main`: 0 spikes in about 1,000 probes, at most ~80 per stream. The real class on log-normal spreads (sd 0.6,
    8 streams, 2026-11-02): clipped bonus 0 spikes in the first 80 probes and 9 of 80 injected 8x surprises caught; the ratio 21 and 63."""
    from developmental_ai.curiosity.imagination_curiosity import ImaginationCuriosity
    st = {"h": torch.zeros(1, 4), "z": torch.zeros(1, 4)}
    tied, injected, caught, early = True, 0, {"old": 0, "new": 0}, {"old": 0, "new": 0}
    for seed in range(4):                                   # four streams
        ic = ImaginationCuriosity(enabled=True, max_bonus=0.5)
        rng = np.random.default_rng(seed)
        spikes_at = set(range(57, 6000, 97))
        t = [0]

        def spread(_imagined, rng=rng, t=t, spikes_at=spikes_at):    # one imagined spread per call: log-normal, every 97th call 8x
            t[0] += 1
            return float(np.exp(rng.normal(0.0, 0.6))) * (8.0 if t[0] in spikes_at else 1.0)
        ic._imagine = lambda *a, **k: {"latents": None}
        ic._spread = spread
        drives = {"old": ExploreDrive(16, mode="surprise"), "new": ExploreDrive(16, mode="surprise")}
        for p in range(1000):
            here = t[0] + 1 in spikes_at                    # the probe's own spread is the first call inside bonus()
            b = ic.bonus(None, st, None, 0, 0.0)
            vals = {"old": b, "new": ic.last_surprise}      # revision 4 fed the clipped bonus, revision 5 the unclipped ratio
            if ic.last_surprise is not None:
                tied &= abs(b - min(0.5, 0.3 * min(1.0, max(0.0, ic.last_surprise - 1.0)))) < 1e-6
            injected += int(here and ic.last_surprise is not None)
            for k, d in drives.items():
                s0 = d.tel["spikes"]
                if vals[k] is not None:
                    d.observe_imagination(0, vals[k])
                hit = d.tel["spikes"] - s0
                caught[k] += hit * int(here and ic.last_surprise is not None)
                early[k] += hit * int(p < 80)
    check(tied, "L. the reward is unchanged: the bonus is still 0.3 x clip(ratio - 1, 0, 1) of the same ratio the drive now reads")
    check(caught["new"] >= 0.6 * injected and caught["new"] >= 3 * caught["old"], f"L. the unclipped ratio catches big surprises: {caught['new']} of {injected} "
          f"injected 8x surprises, the clipped bonus {caught['old']}")
    check(early["new"] > 0 and early["old"] == 0, f"L. in each stream's first 80 probes (a 14-minute dry run) the ratio fires {early['new']} times, "
          f"the clipped bonus {early['old']}")
    ic2 = ImaginationCuriosity(enabled=True, lp_reference=0.05)
    ic2.last_surprise = 2.0
    ic2.bonus(None, st, None, 0, 1.0)                       # healthy learning progress: no probe
    check(ic2.last_surprise is None, "L. no probe, no surprise value: a stale ratio is never fed twice")
    src = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    check(src.count("observe_imagination(") == 2 and src.count("last_surprise") == 2 and "observe_imagination(0, float(_ib" not in src
          and "observe_imagination(e_i, _v)" not in src, "L. both probe sites (stream 0 and the scouts) feed the unclipped ratio")


def main():
    a_persistent()
    b_lifelong()
    c_boredom()
    d_surprise()
    e_shifted()
    f_held()
    g_policy()
    h_ppo()
    i_loop()
    j_engine()
    l_probe_signal()
    print(f"[{NAME}] ALL PASS")


if __name__ == "__main__":
    main()
