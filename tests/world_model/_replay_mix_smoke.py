"""Contracts for GOV-033 IMP-50, the smallest learned replay mix (developmental_ai/world_model/replay_mix.py; ASS-040).

Owner, 2026-11-30: "go with the small IMP-50, build it". Each contract names what would break it (a falsifier).
  A  default off: no config, mode fixed and the shipped universal.yaml build NOTHING; an unknown mode is refused.
  B  every level is played once, in a seeded SHUFFLED order, before any choice is made from the record (no level is written
     off unseen; a fixed order would hand the first level the fastest-falling early loss: review 2026-11-30).
  C  the floor is the escape (CLAUDE.md 4.1, guard becomes latch): a level with a terrible record keeps p >= min_share.
     Falsifier: the same record with min_share 0 drops it below 0.05.
  D  the record steers: with synthetic gains where 0.5 is best, `bandit` plays 0.5 at least twice as often as any other
     level. Falsifier (GOV-033 P-TM-6 in
     miniature): `bandit_shuffled` on the same gains does not concentrate on 0.5.
  E  unusable readings (None, 0, nan) are skipped and counted, never credited.
  F  the loop refuses a bandit mode without an integer heldout_reserve (the outcome window must be untrainable).
  G  a REAL leg (harness, minimal game, CPU): the bandit trains blocks, uses >= 2 levels, MEM-1 draws rows, and the counter
     reaches result's `mix_bandit`. Falsifier: the same leg with no overlay has no bandit (`mix_bandit` None).

Run:
    PYTHONPATH=. python tests/world_model/_replay_mix_smoke.py
"""
import math
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from developmental_ai.world_model import replay_mix as RM  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def play(b, best=0.5, n=1000, noise=0.02, seed=0):
    """Synthetic gains: the level nearest `best` gains 0.05 per block, others 0.01; Gaussian noise. Returns picks per level."""
    r = random.Random(seed)
    for _ in range(n):
        i = b.choose()
        g = (0.05 if abs(b.levels[i] - best) < 1e-9 else 0.01) + r.gauss(0.0, noise)
        before = 1.0
        b.observe(i, before, before * math.exp(-g))
    return list(b.picked)


def main():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "universal.yaml")))
    shipped = (cfg.get("world_model") or {}).get("replay_mix")
    try:
        RM.build({"mode": "nonsense"})
        refused = False
    except ValueError:
        refused = True
    check("A", RM.build(None) is None and RM.build({"mode": "fixed"}) is None and RM.build(shipped) is None
          and shipped.get("mode") == "fixed" and refused,
          f"off by default (shipped mode {shipped.get('mode')!r}); unknown mode refused {refused}")

    b = RM.ReplayMixBandit(seed=1)
    first = [b.choose() for _ in range(4)]
    orders = {tuple(RM.ReplayMixBandit(seed=sd).choose() for _ in range(4)) for sd in range(8)}
    check("B", sorted(first) == [0, 1, 2, 3] and b.probabilities() == [0.25] * 4 and len(orders) > 1,
          f"first four choices {first}; uniform until every level is credited; {len(orders)} distinct first rounds over 8 seeds")

    def record(min_share):
        x = RM.ReplayMixBandit(min_share=min_share, explore=0.0, seed=2)
        for i in range(4):
            x.picked[i] += 1
        for _ in range(20):
            x.observe(0, 1.0, math.exp(1.0))    # level 0: a large LOSS every time
            for i in (1, 2, 3):
                x.observe(i, 1.0, math.exp(-0.05))
        return x.probabilities()
    p_floor, p_none = record(0.05), record(0.0)
    check("C", p_floor[0] >= 0.05 - 1e-12 and abs(sum(p_floor) - 1) < 1e-9 and p_none[0] < 0.05,
          f"worst level p={p_floor[0]:.4f} with floor 0.05; falsifier without floor p={p_none[0]:.2e}")

    picks = play(RM.ReplayMixBandit(seed=3))
    picks_sh = play(RM.ReplayMixBandit(mode="bandit_shuffled", seed=3))
    share = picks[2] / sum(picks)
    share_sh = picks_sh[2] / sum(picks_sh)
    others, others_sh = [c for i, c in enumerate(picks) if i != 2], [c for i, c in enumerate(picks_sh) if i != 2]
    check("D", picks.index(max(picks)) == 2 and picks[2] >= 2 * max(others) and picks_sh[2] < 1.5 * min(others_sh),
          f"bandit plays 0.5 in {share:.2f} of blocks {picks} (>= 2 x any other); shuffled {share_sh:.2f} {picks_sh} (no preference)")

    e = RM.ReplayMixBandit(seed=4)
    got = [e.observe(0, None, 1.0), e.observe(0, 1.0, 0.0), e.observe(0, float("nan"), 1.0), e.observe(0, 2.0, 1.0)]
    check("E", got[:3] == [None, None, None] and abs(got[3] - math.log(2)) < 1e-12 and e.skipped == 3 and e.n[0] == 1,
          f"skipped {e.skipped}, credited {e.n[0]}, gain {got[3]}")

    loop = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    i_res, i_mix = loop.find("_hres = wm_cfg.get(\"heldout_reserve\")"), loop.find("_RMX.build(_rmx_cfg")
    check("F", 0 < i_res < i_mix and "replay_mix in a bandit mode needs world_model.heldout_reserve" in loop
          and loop.count("_rmx.observe(self._replay_mix_idx") == 1 and loop.count("_rmx.choose()") == 1,
          "the reserve is read before the bandit is built; refusal message present; one choose and one observe")

    # G: a real leg through the harness (CPU, minimal game, tiny sizes)
    os.environ.update(PORT_SEG="64", PORT_SEGS="2", PORT_STREAMS="2", PORT_TRAIN_ITERS="2", PORT_WM_EVERY="8",
                      PORT_ASYNC_WM="0", PORT_THREADS="2", PORT_DEVICE="cpu")
    os.environ.setdefault("PORT_GAMES_DIR", "configs/games/minimal")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        import importlib
        import brain_portability as bp
        importlib.reload(bp)
        with tempfile.TemporaryDirectory() as td:
            bp.WMO = dict(bp.ARM_SPECS["mixr_bandit"]["wm"])
            info = bp.leg("hazard", os.path.join(td, "a"), "tiny", 7, 2)
            bp.WMO = None
            info0 = bp.leg("hazard", os.path.join(td, "b"), "tiny", 7, 2)
            bp.WMO = {"replay_mix": dict(bp.ARM_SPECS["mixr_bandit"]["wm"]["replay_mix"])}   # no reserve: must refuse
            try:
                bp.leg("hazard", os.path.join(td, "c"), "tiny", 7, 1)
                refused_live = False
            except ValueError as exc:
                refused_live = "heldout_reserve" in str(exc)
            bp.WMO = None
    finally:
        os.chdir(cwd)
    s = info.get("mix_bandit") or {}
    nds = ((info.get("replay_mix") or {}).get("new_data_share") or {})
    check("G", s.get("blocks", 0) >= 2 and s.get("levels_used", 0) >= 2 and sum(s.get("credited", [])) >= 1
          and nds.get("drawn", 0) > 0 and info0.get("mix_bandit") is None and refused_live,
          f"live leg: blocks {s.get('blocks')}, levels used {s.get('levels_used')}, credited {s.get('credited')}, "
          f"MEM-1 drawn {nds.get('drawn')} of asked {nds.get('asked')}, "
          f"skipped {s.get('skipped')}; reserve counter {info.get('heldout_reserve')}; control leg mix_bandit="
          f"{info0.get('mix_bandit')}; no reserve refused with the reserve message {refused_live}")
    print(f"[replay-mix] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
