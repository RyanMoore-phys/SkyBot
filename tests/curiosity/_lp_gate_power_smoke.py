"""Learning progress must PAY for learning: the gate's power, offline (IMP-21, RES-015 PF-19). Mac-ok, ~1 min CPU.

    PYTHONPATH=. python tests/curiosity/_lp_gate_power_smoke.py

THE FINDING (2026-11-06, tools/lp_gate_power.py on the live gate)
    Live, learning progress paid on about 1 % of evaluations (91 of 80,577, three baseline seeds). Read offline against
    PLANTED improvements, the live significance test was not merely strict, it was INVERTED: the clearer the learning,
    the less it paid.
        error falls 68 % over a 30-visit history, 5 % noise   ->  0 % of histories paid
        error falls  9 %,                         5 % noise   -> 67 % paid
    Cause: `_lp_from_history` estimates the noise (within-half variance) and the lag-1 autocorrelation r from deviations
    about each half's MEAN. A learning trend inside a half is read as noise, and a smooth trend as near-perfect
    autocorrelation (tiny first differences against a large variance), so r hits `lp_rho_max` 0.9 and the threshold
    inflates about 19 x. A guard the best evidence cannot open: CLAUDE.md 4.1.

THE FIX (default OFF, `curiosity.lp_detrend`)
    When the plain estimate's r exceeds 0.5 (`_DETREND_SWITCH`, the symptom), the variance and r are re-estimated
    from residuals about ONE quadratic fitted over the whole history (3 dof), with a larger small-sample correction for
    r (`_DETREND_BIAS` (6, 9)), chosen offline so that AR(1) nulls stay at the old gate's false-positive rate and slow
    noisy learning keeps the old test. Per-half lines, one straight line, a hybrid and an always-on quadratic were
    tried and lost (RES-015, IMP-21 result).

CONTRACTS (the production `_lp_from_history`, through `tools/lp_gate_power.py`)
    A  WITNESS: with lp_detrend off (the live default) fast, clean learning (tau 8 visits, 5 % noise) pays < 10 %.
       If this goes green-to-red, the default changed or the harness lost its teeth.
    B  NULLS with lp_detrend on (4,000 histories a cell): no learning, AR(1) rho 0..0.8, noise 5..40 %: every cell
       within 0.5 point of the old gate on the same draws and <= 2.5 %; rho 0.95 (beyond lp_rho_max 0.9)
       within 0.5 point of the old gate.
    B3 PARTIAL HISTORIES AND DRIFT (independent review, 2026-11-06: correction (4, 6) leaked 2.4-3.8 % here): AR(1) rho
       0.95 at 12 and 20 visits, and a random walk at 12, 20 and 30 visits, each within 0.5 point of the old gate.
    C  POWER with lp_detrend on: tau 8, 15 and 30 at 5 and 10 % iid noise pay >= 60 % (the old gate: 0 to 24 %). LOWERED
       from 70 % on 2026-11-06 after the review's stricter correction (6, 9) brought every null down to the old gate's rate:
       false positives are held equal first, and power is what that leaves (measured lowest 63 %); and in
       no cell with tau <= 30 does it pay more than 5 points LESS than the old gate.
    D  OFF IS THE OLD GATE: with lp_detrend False the result on 300 random histories is bit-identical to a stand-in
       without the attribute at all (the code path of every existing config), and the module default is False.
    E  The whole correlated-gate suite (tests/curiosity/_lp_correlated_gate_smoke.py, contracts A..I: the micro-turn
       farm, A/B oscillation, pinned dwell, mastered bucket, noop, read-only calls, legacy witness) passes with
       lp_detrend ON through the real LearningProgressCuriosity.
    F  Wiring: the loop passes `curiosity.lp_detrend` into the module, and the base config declares it false.
    G  WITNESS of today's gate: tau-2 learning pays <= 5 % at every length (GOV-024 7.10).
    H  CANDIDATES, offline only (GOV-024 7.12): L3 pays tau-2 learning >= 80 % at 20-30 visits where L1 pays <= 5 % (the
       falsifier); its nulls and random walks stay at or below L1's at every length; L2's power and nulls; the tool's
       default is the live function bit for bit; L2/L3 defer to L1 below 8 visits.
"""
import importlib
import inspect
import math
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import lp_gate_power as G  # noqa: E402
from developmental_ai.curiosity import learning_progress as LPM  # noqa: E402

FAILS = []
N = 800


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def rate(detrend, tau, cv, rho, seed=0, n=N):
    fn = G.gate(dict(G.LIVE, lp_detrend=detrend))
    return G.cell(fn, np.random.default_rng(seed), 30, tau, cv, rho, n)["pay_rate"]


def main():
    print("[lp-gate-power] A: witness, the live gate on fast clean learning")
    r = rate(False, 8.0, 0.05, 0.0)
    check(r < 0.10, f"A detrend off, tau 8, cv 0.05: pays {r:.1%} < 10 %")

    print("[lp-gate-power] B: nulls with lp_detrend on")
    gaps, worst = [], 0.0
    for i, (cv, rho) in enumerate((c, r) for c in (0.05, 0.2, 0.4) for r in (0.0, 0.5, 0.8)):
        new, old = rate(True, math.inf, cv, rho, seed=i, n=4000), rate(False, math.inf, cv, rho, seed=i, n=4000)
        gaps.append(new - old)
        worst = max(worst, new)
    check(max(gaps) <= 0.005 and worst <= 0.025,
          f"B1 nulls rho <= 0.8: worst {worst:.1%} <= 2.5 %, at most {max(gaps):+.2%} over the old gate (<= 0.5 pt)")
    w95 = max(rate(True, math.inf, cv, 0.95, seed=20 + i, n=4000) for i, cv in enumerate((0.05, 0.2, 0.4)))
    o95 = max(rate(False, math.inf, cv, 0.95, seed=20 + i, n=4000) for i, cv in enumerate((0.05, 0.2, 0.4)))
    check(w95 <= o95 + 0.005, f"B2 null at rho 0.95 (beyond lp_rho_max 0.9): {w95:.1%} vs old {o95:.1%} (+0.5 pt allowed)")

    def walk(rng, n):
        u = np.cumsum(rng.standard_normal(n)) / math.sqrt(n)
        return np.clip(1.0 + 0.3 * u, 1e-9, None)
    gaps = []
    for n_hist in (12, 20, 30):
        for kind in ("ar95", "walk"):
            rates = []
            for det in (True, False):
                fn, rng, paid = G.gate(dict(G.LIVE, lp_detrend=det)), np.random.default_rng(n_hist), 0
                for _ in range(4000):
                    h = walk(rng, n_hist) if kind == "walk" else G.history(rng, n_hist, math.inf, 0.1, 0.95)
                    paid += fn(h) > 0
                rates.append(paid / 4000)
            if kind == "walk" or n_hist < 30:
                gaps.append((kind, n_hist, rates[0], rates[1]))
    worst = max(g[2] - g[3] for g in gaps)
    check(worst <= 0.005, "B3 partial / drifting nulls, new vs old: " +
          ", ".join(f"{k} n{n} {a:.1%}/{b:.1%}" for k, n, a, b in gaps))

    print("[lp-gate-power] C: power with lp_detrend on")
    low = min(rate(True, t, cv, 0.0, seed=40) for t in (8.0, 15.0, 30.0) for cv in (0.05, 0.1))
    check(low >= 0.60, f"C1 tau 8..30, noise 5-10 %: lowest pay rate {low:.1%} >= 60 % (old gate 0-24 %)")
    worse = []
    for t in (8.0, 15.0, 30.0):
        for cv in (0.05, 0.1, 0.2, 0.4):
            for rho in (0.0, 0.5, 0.8):
                new, old = rate(True, t, cv, rho, seed=60, n=500), rate(False, t, cv, rho, seed=60, n=500)
                if new < old - 0.05:
                    worse.append((t, cv, rho, old, new))
    check(not worse, f"C2 no tau <= 30 cell loses > 5 points to the old gate ({worse[:3]})")

    print("[lp-gate-power] D: off is the old gate")
    rng = np.random.default_rng(7)
    on_attr = types.SimpleNamespace(lp_sig_z=2.33, lp_rho_max=0.9, lp_abs_frac=0.05, lp_detrend=False)
    no_attr = types.SimpleNamespace(lp_sig_z=2.33, lp_rho_max=0.9, lp_abs_frac=0.05)
    same = all(LPM.LearningProgressCuriosity._lp_from_history(on_attr, h) ==
               LPM.LearningProgressCuriosity._lp_from_history(no_attr, h)
               for h in (G.history(rng, 30, rng.choice([math.inf, 10.0, 60.0]), 0.2, 0.5) for _ in range(300)))
    default = inspect.signature(LPM.LearningProgressCuriosity.__init__).parameters["lp_detrend"].default
    check(same and default is False, f"D bit-identical when off ({same}); module default {default}")

    print("[lp-gate-power] E: the correlated-gate suite, detrend ON")
    try:                                   # grouped layout (the repo); the flat one in the campaign's older snapshots
        smoke = importlib.import_module("tests.curiosity._lp_correlated_gate_smoke")
    except ModuleNotFoundError:
        smoke = importlib.import_module("tests._lp_correlated_gate_smoke")
    real = smoke.LearningProgressCuriosity

    class Detrended(real):
        def __init__(self, *a, **kw):
            if kw.get("lp_sig_z", 2.33) != 0.0:       # the legacy witness (contract I) stays legacy
                kw.setdefault("lp_detrend", True)
            super().__init__(*a, **kw)
    smoke.LearningProgressCuriosity = Detrended
    try:
        smoke.main()
        ok = not smoke.FAILS
    except SystemExit as e:
        ok = e.code in (0, None)
    finally:
        smoke.LearningProgressCuriosity = real
    check(ok, "E _lp_correlated_gate_smoke A..I pass with lp_detrend on")

    print("[lp-gate-power] F: wiring")
    loop = open(os.path.join(ROOT, "developmental_ai/core/developmental_loop.py")).read()
    cfg = open(os.path.join(ROOT, "configs/minecraft_skybot.yaml")).read()
    check(loop.count('lp_detrend=bool(cur_cfg.get("lp_detrend", False))') == 1 and "lp_detrend: false" in cfg,
          "F loop reads curiosity.lp_detrend once; base config declares it false")

    # G (2026-11-08, GOV-024 section 7.10): WHY THE GATE IS SILENT LIVE. A REGRESSION WITNESS of the current gate, like the
    # flawed potential kept in _gui_farm_smoke: the gate is blind to FAST learning. An error that falls to its floor within a
    # few visits puts the whole drop inside the older half, which the test then reads as within-half noise; it pays about 0 %
    # at EVERY history length, with or without IMP-21's detrend, while stationary nulls stay at or below about 2.5 %. A gate
    # change that makes this witness go red is the point of the change: update the witness in the same edit, with its numbers.
    print("[lp-gate-power] G: by history length and learning speed (the silence witness)")
    for det in (False, True):
        rows = G.by_length({"lp_detrend": det}, n=N, seed=3)
        # the detrend's quadratic catches a tau-2 curve only at 6 visits (about 17 %); from 8 visits on it is blind again
        fast = max(r["learn"]["tau2_cv0.05_rho0"] for r in rows if (r["n_hist"] >= 8 or not det))
        null = max(r["null_max"] for r in rows)
        check(fast <= 0.05, f"G detrend={det}: tau-2 learning pays at most {fast:.3f} (witness: <= 0.05)")
        check(null <= 0.045, f"G detrend={det}: worst stationary null pays {null:.3f} (<= 0.045 at {N} histories a cell)")
        check([r["n_hist"] for r in rows] == list(G.BY_LENGTH_NS), "G every length is reported")

    # H (2026-11-23, GOV-024 section 7.12, PG-4, OFFLINE ONLY): the candidate gates in tools/lp_gate_power.py. L2 takes the noise
    # from the RECENT half's residuals about its own line (z 5.0); L3 adds a drift test (refuse while that line still falls,
    # one-sided t > 3.09). Neither is in developmental_ai/; the live gate is L1 and G above stays its witness.
    print("[lp-gate-power] H: candidate gates L2 / L3 (offline)")
    by = {v: {r["n_hist"]: r for r in G.by_length({"variant": v}, n=N, seed=5)} for v in ("L1", "L2", "L3")}
    fast = "tau2_cv0.05_rho0"
    l3 = min(by["L3"][n]["learn"][fast] for n in (20, 30))
    l1 = max(by["L1"][n]["learn"][fast] for n in (20, 30))
    check(l3 >= 0.80, f"H1 L3 pays tau-2 learning at 20-30 visits: lowest {l3:.1%} >= 80 %")
    check(l1 <= 0.05, f"H1 FALSIFIER: L1 (live) on the same histories pays at most {l1:.1%} (<= 5 %), so H1 has teeth")
    bad = [(n, by["L3"][n]["null_max"], by["L1"][n]["null_max"]) for n in G.BY_LENGTH_NS
           if by["L3"][n]["null_max"] > max(by["L1"][n]["null_max"] + 0.01, 0.0) or by["L3"][n]["null_max"] > 0.035]
    check(not bad, f"H2 L3 stationary nulls at or below L1's (+1 pt sampling) at every length and <= 3.5 % ({bad})")
    badw = [(n, by["L3"][n]["walk"], by["L1"][n]["walk"]) for n in G.BY_LENGTH_NS if by["L3"][n]["walk"] > by["L1"][n]["walk"] + 0.01]
    check(not badw, f"H3 L3 random walks paid at or below L1's (+1 pt) at every length ({badw})")
    l2f = min(by["L2"][30]["learn"][k] for k in (fast, "tau4_cv0.1_rho0"))
    l2n = max(r["null_max"] for r in by["L2"].values())
    check(l2f >= 0.80 and l2n <= 0.035, f"H4 L2 pays tau 2-4 at 30 visits {l2f:.1%} >= 80 %, nulls {l2n:.1%} <= 3.5 %")
    rng = np.random.default_rng(11)
    hs = [G.history(rng, 30, rng.choice([math.inf, 4.0, 30.0]), 0.1, 0.5) for _ in range(200)]
    live = G.gate(dict(G.LIVE))
    me = types.SimpleNamespace(lp_sig_z=2.33, lp_rho_max=0.9, lp_abs_frac=0.05, lp_sig_k=0.5, lp_detrend=False)
    check(all(live(h) == LPM.LearningProgressCuriosity._lp_from_history(me, h) for h in hs),
          "H5 the tool's default gate (L1) is the live function, bit-identical")
    short = G.gate(dict(G.LIVE, variant="L3"))
    check(all(short(h[:6]) == live(h[:6]) for h in hs), "H6 L2/L3 defer to L1 below 8 visits (bit-identical at 6)")

    if FAILS:
        print(f"[lp-gate-power] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[lp-gate-power] ALL PASS")


if __name__ == "__main__":
    main()
