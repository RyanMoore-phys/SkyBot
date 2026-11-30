"""Power planning for seed-replicated comparisons (tools/power_plan.py; GOV-024 item 3). Mac-ok, a few seconds.

    PYTHONPATH=. python tests/campaign/_power_plan_smoke.py

The finding this pins (2026-11-06): the program's unanimity rule ("every seed favourable, each beyond the A/A floor",
CLAUDE.md section 0, ASS-025) loses power as seeds are added; at 80 % power it sees about 2.7 A/A SD at 5 seeds and
3.0 at 10, while a one-sided paired t-test at the same alpha sees 2.5 and 1.4 (Bonferroni family 15).

Contracts:
  A  Numerics: phi_inv(0.975) = 1.95996, exact t(0.05, 9) = 1.8331 and t(0.05, 4) = 2.1318 (tables), within 2e-3.
  B  Every rule's analytic power agrees with a 20,000-draw Monte Carlo of the rule itself within 2 points
     (n 10, d 1 A/A SD, alpha 0.05; unanimity with floor 0.5); the paired t also at n 5 for d 0.8 and 1.5, where the
     form without the variance term was off by up to 6 points (review, 2026-11-06).
  C  Monotonicity: unanimity power falls with n at fixed d; paired-t and sign power rise.
  D  Exact sign test: n 10, alpha 0.05 -> 9 of 10 needed; n 5 at alpha 0.05/15 -> impossible (None).
  E  mde() inverts power(): power at the returned MDE is the target within 1e-6.
  F  CUPED: on synthetic A/A pairs whose covariate correlates 0.8 with the outcome difference, the adjusted variance
     ratio is 1 - rho^2 = 0.36 within 0.1; with an unrelated covariate it is about 1. On TEN pairs with an unrelated
     covariate the leave-one-out ratio is not below the in-sample one (the in-sample figure flatters a small pool).
  G  The command line prints the table, including the unanimity "never" row for a small effect.
  H  The claim rule adopted by the owner on 2026-11-07 (GOV-024 D3; at least 80 % of seeds beyond a calibrated floor):
     H1 under NO effect a 50,000-draw simulation of the rule passes at most alpha (+0.5 pt) at n 5, 10, 20, alpha 0.05 and
        0.05/15, and the floor is never below 0; H2 its analytic power matches a simulation within 2 points (n 5 and 10,
        d 1.5); H3 its power RISES with seeds (unanimity's falls) and at 5 seeds, family 15, its 80 %-power MDE is below
        unanimity's; H4 kofn_verdict: 4 of 5 clear wins with one loss -> claim; 3 of 5 -> none; 5 tiny wins under the floor
        -> none; a negative mean -> none.
"""
import io
import math
import os
import sys
from contextlib import redirect_stdout

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import power_plan as P  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def mc(rule, d, n, alpha, floor_sd, draws=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(d, 1.0, size=(draws, n))
    if rule == "unanimity":
        return float((x > floor_sd).all(1).mean())
    if rule == "paired_t":
        t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(n))
        return float((t > P.t_exact(alpha, n - 1)).mean())
    return float(((x > 0).sum(1) >= P.sign_k(n, alpha)).mean())


def main():
    print("[power-plan] A: numerics")
    check(abs(P.phi_inv(0.975) - 1.959964) < 2e-3 and abs(P.t_exact(0.05, 9) - 1.8331) < 2e-3
          and abs(P.t_exact(0.05, 4) - 2.1318) < 2e-3,
          f"A phi_inv(0.975) {P.phi_inv(0.975):.5f}, t(0.05, 9) {P.t_exact(0.05, 9):.4f}, t(0.05, 4) {P.t_exact(0.05, 4):.4f}")

    print("[power-plan] B: analytic power against Monte Carlo")
    for rule, fl in (("unanimity", 0.5), ("paired_t", 0.0), ("sign", 0.0)):
        a, m = P.power(rule, 1.0, 10, 0.05, fl), mc(rule, 1.0, 10, 0.05, fl)
        check(abs(a - m) < 0.02, f"B {rule}: analytic {a:.3f} vs simulated {m:.3f}")
    for d_ in (0.8, 1.5):
        a, m = P.power("paired_t", d_, 5, 0.05), mc("paired_t", d_, 5, 0.05, 0.0)
        check(abs(a - m) < 0.02, f"B paired_t n 5, d {d_}: analytic {a:.3f} vs simulated {m:.3f}")

    print("[power-plan] C: monotonicity in seeds")
    u = [P.power("unanimity", 2.0, n, floor_sd=1.0) for n in (5, 10, 20)]
    t = [P.power("paired_t", 0.8, n, 0.05) for n in (5, 10, 20)]
    s = [P.power("sign", 0.8, n, 0.05) for n in (5, 10, 20)]
    check(u[0] > u[1] > u[2] and t[0] < t[1] < t[2] and s[0] <= s[1] < s[2],
          f"C unanimity {[round(x, 3) for x in u]} falls; paired_t {[round(x, 3) for x in t]} and sign "
          f"{[round(x, 3) for x in s]} rise")

    print("[power-plan] D: exact sign test")
    check(P.sign_k(10, 0.05) == 9 and P.sign_k(5, 0.05 / 15) is None,
          f"D n 10 -> {P.sign_k(10, 0.05)} of 10; n 5 at 0.05/15 -> {P.sign_k(5, 0.05 / 15)}")

    print("[power-plan] E: mde inverts power")
    errs = [abs(P.power(r, P.mde(r, n, 0.8, 0.01, fl), n, 0.01, fl) - 0.8)
            for r, fl in (("unanimity", 1.0), ("paired_t", 0.0)) for n in (5, 10, 20)]
    check(max(errs) < 1e-6, f"E power at the MDE is 0.8 (max error {max(errs):.1e})")

    print("[power-plan] F: CUPED")
    rng = np.random.default_rng(3)
    n = 400
    dx = rng.normal(size=n)
    d = 0.8 * dx + 0.6 * rng.normal(size=n)          # corr(d, dx) = 0.8
    c = P.cuped([{"y_a": float(v), "y_b": 0.0, "x_a": float(w), "x_b": 0.0} for v, w in zip(d, dx)])
    junk = P.cuped([{"y_a": float(v), "y_b": 0.0, "x_a": float(w), "x_b": 0.0} for v, w in zip(d, rng.normal(size=n))])
    check(abs(c["var_ratio"] - 0.36) < 0.1 and junk["var_ratio"] > 0.95,
          f"F correlated covariate: ratio {c['var_ratio']:.3f} (rho {c['rho']:.2f}); unrelated: {junk['var_ratio']:.3f}")
    small = [P.cuped([{"y_a": float(v), "y_b": 0.0, "x_a": float(w), "x_b": 0.0}
                      for v, w in zip(rng.normal(size=10), rng.normal(size=10))]) for _ in range(200)]
    ins, loo = np.mean([c_["var_ratio"] for c_ in small]), np.mean([c_["var_ratio_loo"] for c_ in small])
    check(ins < 1.0 and loo >= ins, f"F2 ten unrelated pairs: in-sample ratio {ins:.3f} flatters; leave-one-out {loo:.3f}")

    print("[power-plan] G: command line")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = P.main(["table", "--sd", "6", "--unit", "%", "--effects", "5,20"])
    out = buf.getvalue()
    check(rc == 0 and "| paired_t | 10 |" in out and "never at >= 5" in out, "G table printed, with the unanimity 'never' row")

    print("[power-plan] H: the 80 % claim rule")
    rng = np.random.default_rng(11)
    worst = 0.0
    for n_ in (5, 10, 20):
        for a_ in (0.05, 0.05 / 15):
            k, f = P.kofn_k(n_), P.kofn_floor(n_, a_)
            x = rng.normal(0.0, 1.0, size=(50000, n_))
            fp = float(((x > f).sum(1) >= k).mean())
            worst = max(worst, fp - a_)
            check(f >= 0.0, f"H1 floor n {n_} alpha {a_:.4f}: {f:.3f} SD >= 0")
    check(worst <= 0.005, f"H1 chance pass rate never more than alpha + 0.5 pt (worst excess {worst:+.4f})")
    for n_ in (5, 10):
        k, f = P.kofn_k(n_), P.kofn_floor(n_, 0.05)
        x = rng.normal(1.5, 1.0, size=(20000, n_))
        m = float(((x > f).sum(1) >= k).mean())
        a = P.power("kofn", 1.5, n_, 0.05)
        check(abs(a - m) < 0.02, f"H2 kofn n {n_}, d 1.5: analytic {a:.3f} vs simulated {m:.3f}")
    kp = [P.power("kofn", 1.5, n_, 0.05 / 15) for n_ in (5, 10, 20)]
    up = [P.power("unanimity", 1.5, n_, 0.05 / 15, 1.0) for n_ in (5, 10, 20)]
    check(kp[0] < kp[1] < kp[2] and up[0] > up[1] > up[2]
          and P.mde("kofn", 5, 0.8, 0.05 / 15) < P.mde("unanimity", 5, 0.8, 0.05 / 15, 1.0),
          f"H3 kofn power rises {[round(v, 3) for v in kp]}, unanimity falls {[round(v, 3) for v in up]}")
    v1 = P.kofn_verdict([3, 2.5, 4, 2, -1], 1.0)
    v2 = P.kofn_verdict([3, 2.5, 4, -2, -1], 1.0)
    v3 = P.kofn_verdict([0.1, 0.2, 0.1, 0.3, 0.2], 1.0)
    v4 = P.kofn_verdict([3, 3, 3, 3, -40], 1.0)
    check(v1["claim"] and not v2["claim"] and not v3["claim"] and not v4["claim"],
          f"H4 verdicts {v1['claim']}, {v2['claim']}, {v3['claim']}, {v4['claim']} (want True, False, False, False)")

    # ---------------------------------------------------------------- S  GOV-029 ST-1 / ST-2 / IP-4 (added 2026-11-10, NOT RUN)
    sd, df = P.pooled_sd([[1.0, -1.0, 1.0, -1.0], [2.0, 0.0], [5.0]])
    check(df == 4 and abs(sd - math.sqrt((4 * 1 + 2) / 4)) < 1e-12, "S1 pooled SD and df by hand (a single value is skipped)")
    rng = np.random.default_rng(7)
    n, alpha, T = 5, 0.05, 40000
    aa = rng.standard_normal((T, 5)) * math.sqrt(2.0)           # A/A paired differences, sigma_diff = sqrt(2)
    s_hat = aa.std(axis=1, ddof=1)                               # 4 df, as in a 5-seed A/A
    arm = rng.standard_normal((T, n)) * math.sqrt(2.0)           # a null arm: no effect
    f_plug, f_t = P.kofn_floor(n, alpha), P.kofn_floor_t(n, alpha, 4)
    k = P.kofn_k(n)
    rate_plug = float(((arm > (f_plug * s_hat)[:, None]).sum(axis=1) >= k).mean())
    rate_t = float(((arm > (f_t * s_hat)[:, None]).sum(axis=1) >= k).mean())
    se = math.sqrt(alpha * (1 - alpha) / T)
    check(rate_t <= alpha + 3 * se, f"S2 ST-2: simulated nulls pass the t-adjusted floor at {rate_t:.4f} <= alpha")
    check(rate_plug > alpha + 3 * se, f"S3 falsifier: the plug-in floor with a 4-df A/A SD passes nulls at {rate_plug:.4f} > alpha")
    check(f_t > f_plug and abs(P.kofn_floor_t(n, alpha, 100000) - f_plug) < 0.02,
          "S4 the t floor is higher at small df and tends to the plug-in floor as df grows")
    v0 = P.kofn_verdict([1.0, 1.0, 1.0, 1.0, -1.0], 0.5)
    v1 = P.kofn_verdict([1.0, 1.0, 1.0, 1.0, -1.0], 0.5, floor_rule="t", aa_df=4)
    check("floor_rule" not in v0 and v1["floor_rule"] == "t" and v1["floor_sd"] > v0["floor_sd"],
          "S5 the default verdict is unchanged in keys; the t rule is selectable and reports itself")
    check(not P.kofn_verdict([1.0] * 5, 0.5, floor_rule="t")["claim"], "S6 the t rule without aa_df makes no claim")
    check(abs(P.mde_pct(2.0, math.log(1.1) / 2) - 10.0) < 1e-9 and P.mde_pct(math.inf, 0.1) == math.inf,
          "S7 IP-4: MDE in A/A SDs of a log ratio converts to a percent")

    if FAILS:
        print(f"[power-plan] {len(FAILS)} FAILED")
        sys.exit(1)
    print("[power-plan] ALL PASS")


if __name__ == "__main__":
    main()
