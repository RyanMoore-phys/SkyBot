"""Statistical power for SkyBot's seed-replicated comparisons (GOV-024 item 3). Pure Python + numpy, no host access.

WHY. Five seeds can only see effects above about 10 to 46 % (ASS-024 section 11); the real effects of single changes are
probably smaller. A design must say BEFORE it runs what it can see, and how much a cheaper noise reduction would buy before
more compute is spent. This tool answers that for the decision rules the protocols already use:

  unanimity    every one of n paired seeds favourable, each beyond an A/A floor of `floor_sd` A/A standard deviations
               (CLAUDE.md section 0; ASS-025: all ten favourable, exact sign-test p = 2^-n). Power = Phi((d - c)/s)^n,
               d the true mean paired difference, s the SD of a paired difference, c = floor_sd * s.
  paired_t     one-sided paired t-test at alpha (alpha_family / family for a Bonferroni family). Power is the EXACT
               noncentral-t tail (numerical integration over the chi-square of the sample variance; critical value by
               bisection on the exact central tail). Normal approximations were off by 2 to 6 points at n = 5
               (independent review, 2026-11-06); contract B checks against a simulation of the rule at n 5 and 10.
  kofn         THE PROGRAM'S CLAIM RULE SINCE 2026-11-07 (owner, GOV-024 D3): at least k = ceil(0.8 n) of n paired seeds
               favourable, each beyond a floor c = max(0, f*) A/A SDs, f* the smallest floor whose chance pass rate under
               no effect, P(Binomial(n, 1 - Phi(f)) >= k), is <= alpha. The floor is CALIBRATED, not chosen: "within
               reasonable doubt" means a change with no effect passes at most alpha of the time; and never below 0, so
               every counted seed is itself an improvement. Unlike unanimity its power RISES with seeds.
               Power = P(Binomial(n, Phi(d - c)) >= k). `kofn_verdict` scores real differences with it.
  sign         one-sided exact sign test at alpha: power = P(Binomial(n, Phi(d/s)) >= k*), k* the smallest count whose
               tail under p = 1/2 is <= alpha.

and reports, for each rule: the minimum detectable effect (MDE) at 50 % and 80 % power for n seeds, and the seeds needed for
a given effect. Effects are in units of the A/A SD of a paired difference, or in the measure's units (relative %) when the A/A
SD is given in them.

VARIANCE REDUCTION (CUPED, Deng et al. 2013). With a pre-change covariate x for each arm of each pair (the same seed's score
before the arms diverge, e.g. its source phase, or its own A/A history), the adjusted paired difference
d' = d - theta (x_a - x_b), theta = cov(d, dx) / var(dx), has variance (1 - rho^2) var(d). `cuped(pairs)` estimates rho and
the reduction from KEPT A/A pairs only (never from the comparison being judged), so the adjustment is pre-registered.

Run:
  ./venv/bin/python tools/power_plan.py table --sd 0.14 --unit % [--effects 5,10,20,30] [--seeds 5,10,20]
  ./venv/bin/python tools/power_plan.py aa FILE.json     # {"measure", "aa_diffs": [...], "pairs": [{y_a,y_b,x_a,x_b}, ...]}
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Dict, List, Optional

import numpy as np

RULES = ("unanimity", "kofn", "paired_t", "sign")
KOFN_FRAC = 0.8


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def phi_inv(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > hi:
        return -phi_inv(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def t_crit(alpha: float, dof: int) -> float:
    z = phi_inv(1 - alpha)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    return z + g1 / dof + g2 / dof ** 2


def _phi_vec(x: np.ndarray) -> np.ndarray:
    """Standard normal CDF on an array (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7)."""
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    erf = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def _t_tail(t: float, dof: int, ncp: float = 0.0) -> float:
    """P(T > t) for a (noncentral) t with `dof` degrees of freedom: T = (Z + ncp) / sqrt(V / dof), V ~ chi2(dof).
    Exact up to quadrature: integrates Phi(ncp - t sqrt(v / dof)) against the chi-square density on a fine grid."""
    k = dof / 2.0
    hi = dof + 40.0 * math.sqrt(2.0 * dof) + 40.0
    m = 4000
    h = hi / m
    v = (np.arange(1, m + 1) - 0.5) * h
    dens = np.exp((k - 1) * np.log(v) - v / 2.0 - k * math.log(2.0) - math.lgamma(k))
    return float((_phi_vec(ncp - t * np.sqrt(v / dof)) * dens).sum() * h)


def t_exact(alpha: float, dof: int) -> float:
    """The one-sided t critical value, by bisection on the exact central t tail."""
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _t_tail(mid, dof) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def power(rule: str, d: float, n: int, alpha: float = 0.05, floor_sd: float = 0.0) -> float:
    """Probability that `rule` declares a positive effect when the true mean paired difference is d A/A SDs."""
    if n < 1:
        raise ValueError("n >= 1")
    if rule == "unanimity":
        return phi(d - floor_sd) ** n
    if rule == "kofn":
        k, c = kofn_k(n), kofn_floor(n, alpha)
        return _binom_tail(n, k, phi(d - c))
    if rule == "paired_t":
        if n < 2:
            return 0.0
        return _t_tail(t_exact(alpha, n - 1), n - 1, d * math.sqrt(n))
    if rule == "sign":
        k = sign_k(n, alpha)
        if k is None:
            return 0.0
        p = phi(d)
        return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))
    raise ValueError(f"rule must be one of {RULES}")


def _binom_tail(n: int, k: int, p: float) -> float:
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def kofn_k(n: int, frac: float = KOFN_FRAC) -> int:
    """Seeds that must be favourable: ceil(frac * n) (4 of 5, 8 of 10, 16 of 20)."""
    return max(1, math.ceil(frac * n - 1e-9))


def kofn_floor(n: int, alpha: float, frac: float = KOFN_FRAC) -> float:
    """Floor in A/A SDs: the smallest f >= 0 with P(Binomial(n, 1 - Phi(f)) >= k) <= alpha (chance passes <= alpha)."""
    k = kofn_k(n, frac)
    if _binom_tail(n, k, 0.5) <= alpha:
        return 0.0
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_tail(n, k, 1 - phi(mid)) <= alpha:
            hi = mid
        else:
            lo = mid
    return hi


def pooled_sd(groups) -> tuple:
    """GOV-029 ST-1 (ASS-033 A-04): the pooled A/A SD over several designs that share a measure. groups: lists of A/A paired
    differences (one list per design). Returns (sd, df) with df = sum(n_i - 1); groups with fewer than 2 values are skipped."""
    ss, df = 0.0, 0
    for g in groups:
        g = [float(x) for x in g]
        if len(g) < 2:
            continue
        m = sum(g) / len(g)
        ss += sum((x - m) ** 2 for x in g)
        df += len(g) - 1
    return (math.sqrt(ss / df) if df else None), df


def _chi2_grid(df: int, points: int = 4000):
    """Midpoints and weights of the chi-square(df) density on a grid; used to average over an ESTIMATED A/A SD."""
    hi = df + 20.0 * math.sqrt(2.0 * df) + 20.0
    x = (np.arange(points) + 0.5) * (hi / points)
    logpdf = (df / 2 - 1) * np.log(x) - x / 2 - (df / 2) * math.log(2.0) - math.lgamma(df / 2)
    w = np.exp(logpdf) * (hi / points)
    return x, w / w.sum()


def kofn_floor_t(n: int, alpha: float, df: int, frac: float = KOFN_FRAC) -> float:
    """GOV-029 ST-2: the floor (in ESTIMATED A/A SDs) that keeps chance passes <= alpha when the A/A SD is itself estimated
    with df degrees of freedom (df * s^2 / sigma^2 ~ chi-square(df)), averaging the binomial tail over that distribution.
    The plug-in floor treats s as sigma and is liberal at small df (about 1.5 x at df = 4, ASS-033 A-04). Assumes the arm's
    differences are independent of the A/A estimate; in reports that share the base arm they are not (a limitation)."""
    k = kofn_k(n, frac)
    if _binom_tail(n, k, 0.5) <= alpha:
        return 0.0
    x, w = _chi2_grid(df)
    ratio = np.sqrt(x / df)                                 # s / sigma

    def chance(f):
        p = 1.0 - _phi_vec(f * ratio)
        tail = sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))
        return float((tail * w).sum())
    lo, hi = 0.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if chance(mid) <= alpha:
            hi = mid
        else:
            lo = mid
    return hi


def mde_pct(mde_sds: float, aa_sd_log: float) -> float:
    """IP-4: an MDE in A/A SDs of a log-ratio measure, as a percent change of the measure."""
    return (math.exp(mde_sds * aa_sd_log) - 1.0) * 100.0 if math.isfinite(mde_sds) else math.inf


def kofn_verdict(diffs, aa_sd: float, alpha: float = 0.05, family: int = 1, frac: float = KOFN_FRAC,
                 floor_rule: str = "plugin", aa_df: Optional[int] = None) -> dict:
    """Score a comparison under the claim rule. diffs: one paired difference per seed, oriented so positive = better;
    aa_sd: the SD of a paired difference between two IDENTICAL arms (the A/A), in the same units; alpha is split over the
    registered family (Bonferroni). A claim needs: at least k seeds beyond the calibrated floor AND a positive mean."""
    d = [float(x) for x in diffs]
    n = len(d)
    if n < 2 or not aa_sd or aa_sd <= 0:
        return {"claim": False, "reason": "need >= 2 seeds and a positive A/A SD", "n": n}
    a = alpha / max(family, 1)
    if floor_rule == "t":                               # ST-2, selectable; the default "plugin" is the rule in force
        if not aa_df or aa_df < 1:
            return {"claim": False, "reason": "floor_rule 't' needs the A/A SD's degrees of freedom (aa_df)", "n": n}
        k, f = kofn_k(n, frac), kofn_floor_t(n, a, int(aa_df), frac)
    elif floor_rule == "plugin":
        k, f = kofn_k(n, frac), kofn_floor(n, a, frac)
    else:
        raise ValueError(f"unknown floor_rule {floor_rule!r}")
    beyond = sum(1 for x in d if x > f * aa_sd)
    mean = sum(d) / n
    return {"claim": bool(beyond >= k and mean > 0), "n": n, "k": k, "beyond": beyond, "floor_sd": f,
            "floor": f * aa_sd, "mean": mean, "alpha": a,
            "chance_pass": _binom_tail(n, k, 1 - phi(f)),
            **({"floor_rule": floor_rule, "aa_df": aa_df} if floor_rule != "plugin" else {})}


def sign_k(n: int, alpha: float) -> Optional[int]:
    """Smallest k with P(Binomial(n, 1/2) >= k) <= alpha, or None if even n of n is not significant."""
    for k in range(n + 1):
        if sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n <= alpha:
            return k
    return None


def mde(rule: str, n: int, target: float = 0.8, alpha: float = 0.05, floor_sd: float = 0.0) -> float:
    """Smallest d (in A/A SDs) with power >= target; inf if none below 20 SD."""
    if power(rule, 20.0, n, alpha, floor_sd) < target:
        return math.inf
    lo, hi = -5.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if power(rule, mid, n, alpha, floor_sd) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def seeds_needed(rule: str, d: float, target: float = 0.8, alpha: float = 0.05, floor_sd: float = 0.0,
                 n_min: int = 5, n_max: int = 200) -> Optional[int]:
    """Fewest seeds >= n_min giving power >= target at true effect d (A/A SDs); None if not reached by n_max. Unanimity
    power FALLS as seeds are added (every seed is one more chance to miss), so for it only n_min can be the answer."""
    for n in range(max(n_min, 2), n_max + 1):
        if power(rule, d, n, alpha, floor_sd) >= target:
            return n
        if rule == "unanimity":
            return None
    return None


def cuped(pairs: List[Dict[str, float]]) -> dict:
    """Pre-registered variance reduction from KEPT A/A pairs: theta, rho and the variance ratio of the adjusted difference."""
    d = np.array([p["y_a"] - p["y_b"] for p in pairs], dtype=float)
    dx = np.array([p["x_a"] - p["x_b"] for p in pairs], dtype=float)
    if len(d) < 4 or float(dx.var()) <= 0:
        return {"n": int(len(d)), "theta": None, "rho": None, "var_ratio": 1.0, "var_ratio_loo": 1.0}
    theta = float(np.cov(d, dx, ddof=1)[0, 1] / dx.var(ddof=1))
    rho = float(np.corrcoef(d, dx)[0, 1])
    adj = d - theta * dx
    # Leave-one-out: theta fitted without pair i adjusts pair i, so a small pool cannot overstate the saving by fitting its
    # own noise (independent review, 2026-11-06). This is the figure to plan with.
    loo = []
    for i in range(len(d)):
        m = np.arange(len(d)) != i
        th = float(np.cov(d[m], dx[m], ddof=1)[0, 1] / max(dx[m].var(ddof=1), 1e-12))
        loo.append(d[i] - th * dx[i])
    loo = np.asarray(loo)
    return {"n": int(len(d)), "theta": theta, "rho": rho, "var_ratio": float(adj.var(ddof=1) / d.var(ddof=1)),
            "var_ratio_loo": float(loo.var(ddof=1) / d.var(ddof=1)),
            "sd_raw": float(d.std(ddof=1)), "sd_adjusted": float(adj.std(ddof=1))}


def table(sd: float = 1.0, unit: str = "SD", seeds=(5, 10, 20), effects=(), alpha_family: float = 0.05, family: int = 1,
          floor_sd: float = 1.0) -> str:
    """Markdown: MDE at 50/80 % power per rule and seed count, and seeds needed per effect, in the measure's units."""
    alpha = alpha_family / max(family, 1)
    rows = [f"A/A SD of a paired difference: {sd:g} {unit}; alpha {alpha:.4g} (family {family}); unanimity floor "
            f"{floor_sd:g} A/A SD", ""]
    leaky = [n for n in seeds if power("unanimity", 0.0, n, alpha, floor_sd) > alpha]
    if leaky:
        rows += [f"WARNING: unanimity's own false-positive rate exceeds alpha at {leaky} seeds with this floor "
                 f"(e.g. {power('unanimity', 0.0, leaky[0], alpha, floor_sd):.3g} at {leaky[0]}).", ""]
    rows += ["kofn: at least " + ", ".join(f"{kofn_k(n)} of {n}" for n in seeds) + " seeds beyond a calibrated floor of "
             + ", ".join(f"{kofn_floor(n, alpha):.2f}" for n in seeds) + " A/A SD (chance passes <= alpha)", ""]
    rows += [
            "| rule | seeds | MDE 50 % power | MDE 80 % power |", "|---|---|---|---|"]
    for rule in RULES:
        for n in seeds:
            fl = floor_sd if rule == "unanimity" else 0.0
            m50 = mde(rule, n, 0.5, alpha, fl) * sd
            m80 = mde(rule, n, 0.8, alpha, fl) * sd
            rows.append(f"| {rule} | {n} | {m50:.3g} {unit} | {m80:.3g} {unit} |")
    if effects:
        rows += ["", "| effect | " + " | ".join(f"{r}: seeds for 80 %" for r in RULES) + " |", "|---" * (1 + len(RULES)) + "|"]
        for e in effects:
            cells = []
            for rule in RULES:
                n = seeds_needed(rule, e / sd, 0.8, alpha, floor_sd if rule == "unanimity" else 0.0)
                cells.append("never at >= 5 (power falls with n)" if (n is None and rule == "unanimity")
                             else ("> 200" if n is None else str(n)))
            rows.append(f"| {e:g} {unit} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--sd", type=float, default=1.0, help="A/A SD of a paired difference, in the measure's units")
    t.add_argument("--unit", default="SD")
    t.add_argument("--seeds", default="5,10,20")
    t.add_argument("--effects", default="")
    t.add_argument("--alpha", type=float, default=0.05)
    t.add_argument("--family", type=int, default=1)
    t.add_argument("--floor-sd", type=float, default=1.0)
    a_ = sub.add_parser("aa")
    a_.add_argument("file")
    a_.add_argument("--seeds", default="5,10,20")
    a = ap.parse_args(argv)
    if a.cmd == "table":
        print(table(a.sd, a.unit, [int(x) for x in a.seeds.split(",")],
                    [float(x) for x in a.effects.split(",") if x], a.alpha, a.family, a.floor_sd))
        return 0
    data = json.load(open(a.file))
    diffs = np.asarray(data.get("aa_diffs") or [p["y_a"] - p["y_b"] for p in data.get("pairs", [])], dtype=float)
    if len(diffs) < 3:
        print("need >= 3 A/A paired differences", file=sys.stderr)
        return 2
    sd = float(diffs.std(ddof=1))
    print(f"measure {data.get('measure', '?')}: {len(diffs)} A/A pairs, mean {diffs.mean():+.4g}, SD {sd:.4g}")
    print(table(sd, data.get("unit", ""), [int(x) for x in a.seeds.split(",")]))
    if data.get("pairs"):
        c = cuped(data["pairs"])
        print(f"\nCUPED from {c['n']} A/A pairs: rho {c['rho']}, variance ratio {c['var_ratio']:.3f} in-sample, "
              f"{c['var_ratio_loo']:.3f} leave-one-out (plan with this: effects {math.sqrt(c['var_ratio_loo']):.2f} x as large)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
