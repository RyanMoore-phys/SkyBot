"""IMP-21 (RES-015 PF-19): does the learning-progress gate open on a PLANTED improvement?

Learning progress paid on about 1 % of evaluations live (91 of 80,577 across three baseline seeds, 122 of 98,779 under a
uniform policy). Two readings: the gate is honest and little is improving, or the gate is too strict to open (the guard-
becomes-latch class, CLAUDE.md 4.1). This tool reads the gate itself, offline, by feeding the live function
`LearningProgressCuriosity._lp_from_history` synthetic visit histories with a known improvement and known noise.

History model (one entry per VISIT, as the live module keeps it, `lp_history` entries, oldest first):
    e_k = base * (floor + (1 - floor) * exp(-(k + offset) / tau)) * (1 + cv * u_k),   u_k AR(1) with lag-1 rho, unit sd
`tau` is visits per e-fold of learning (inf = no learning: the null); `offset` places the window on the learning curve
(0 = the window starts when learning starts). The noise is multiplicative, the way a squared error scales with its level.

Outputs, per (tau, cv, rho): the share of histories the gate pays (power; false positives when tau = inf), and the relative
drop between the halves that the gate saw. Live gate settings (configs/minecraft_skybot.yaml curiosity block, inherited by
the universal brain): `lp_sig_z` 2.33, `lp_rho_max` 0.9, `lp_abs_frac` 0.05, `lp_history` 30.

Run:  PYTHONPATH=. ./venv/bin/python tools/lp_gate_power.py [--n 2000] [--offset 0 --offset 30] [--out file.json]
"""
from __future__ import annotations

import argparse
import json
import math
import types

import numpy as np

from developmental_ai.curiosity.learning_progress import LearningProgressCuriosity

LIVE = {"lp_sig_z": 2.33, "lp_rho_max": 0.9, "lp_abs_frac": 0.05, "lp_history": 30, "lp_detrend": False}
TAUS = (math.inf, 120.0, 60.0, 30.0, 15.0, 8.0)
CVS = (0.05, 0.1, 0.2, 0.4)
RHOS = (0.0, 0.5, 0.8)


# GOV-024 section 7.12 (2026-11-23, PG-4, OFFLINE ONLY): candidate gates. L1 is the live function, unchanged and the default.
#   L2  noise (variance and lag-1 r) from the RECENT half only: the noise around what has been learned, so a drop that lies
#       wholly in the older half is no longer read as within-half noise.
#   L3  L2, and the recent half must have NO further significant downward trend (one-sided slope t <= `lp_drift_z`): pays
#       once a fall has finished, not while an error is still drifting down (the random-walk cost of L2).
# A recent half shorter than `L_MIN_RECENT` (a line needs 2 points of residual) cannot estimate its own noise; L2/L3 then
# defer to L1 (histories of fewer than 8 visits).
L_MIN_RECENT = 4
VARIANT_Z = {"L2": 5.0, "L3": 5.0}       # chosen in section 7.12: worst stationary null at or below L1's
DRIFT_Z = 3.09                           # L3: one-sided drift test on the recent half's slope (section 7.12)


def _t_crit(z, dof_eff):
    return z * (1.0 + (z * z + 1.0) / (4.0 * max(dof_eff, 1.0)))


def lp_variant(h, variant, live, z, rho_max=0.9, abs_frac=0.05, drift_z=DRIFT_Z):
    """L2 / L3 (offline). Same sign test and absolute floor as the live gate. The noise (variance and lag-1 r) comes from the
    RECENT half's residuals about its own straight line, so neither the older half's fall nor the tail of a fall still in the
    recent half is read as noise. L3 also refuses while that line still falls significantly (one-sided slope t > drift_z)."""
    h = np.asarray(h, dtype=np.float64)
    half = len(h) // 2
    a, b = h[:half], h[half:]
    older, recent = float(a.mean()), float(b.mean())
    drop = older - recent
    if not drop > 0.0 or not drop > abs_frac * max(recent, 1e-12):
        return 0.0
    nb = len(b)
    if nb < L_MIN_RECENT:
        return live(h)
    k = np.arange(nb, dtype=np.float64) - (nb - 1) / 2.0
    kk = float((k * k).sum())
    slope = float((k * (b - recent)).sum() / kk)
    res = b - recent - slope * k
    dof = nb - 2
    var = float((res * res).sum()) / dof
    if var <= 0.0:
        return 0.0 if (variant == "L3" and slope < 0.0) else drop
    d = np.diff(res)
    r = 1.0 - float((d * d).mean()) / (2.0 * var)
    r = r + (1.0 + 3.0 * max(r, 0.0)) / nb
    r = min(max(r, 0.0), rho_max)
    infl = (1.0 + r) / (1.0 - r)
    se = (var * (1.0 / len(a) + 1.0 / nb) * infl) ** 0.5
    if not drop > _t_crit(z, dof / infl) * se:
        return 0.0
    if variant == "L3" and -slope / (var * infl / kk) ** 0.5 > drift_z:
        return 0.0                         # still falling: not finished
    return drop


def gate(settings: dict):
    """The live gate, bound to a stand-in that holds only the attributes it reads; or an offline candidate (`variant`)."""
    me = types.SimpleNamespace(lp_sig_z=settings["lp_sig_z"], lp_rho_max=settings["lp_rho_max"],
                               lp_abs_frac=settings["lp_abs_frac"], lp_sig_k=0.5,
                               lp_detrend=bool(settings.get("lp_detrend", False)))
    live = lambda h: LearningProgressCuriosity._lp_from_history(me, h)  # noqa: E731
    v = settings.get("variant", "L1")
    if v == "L1":
        return live
    z = float(settings.get("variant_z", VARIANT_Z[v]))
    dz = float(settings.get("drift_z", DRIFT_Z))
    return lambda h: lp_variant(h, v, live, z, settings["lp_rho_max"], settings["lp_abs_frac"], dz)


def ar1(rng, n, rho):
    u = np.empty(n)
    u[0] = rng.standard_normal()
    s = math.sqrt(max(1.0 - rho * rho, 0.0))
    for k in range(1, n):
        u[k] = rho * u[k - 1] + s * rng.standard_normal()
    return u


def history(rng, n, tau, cv, rho, floor=0.1, offset=0.0, base=1.0):
    k = np.arange(n, dtype=np.float64)
    trend = np.ones(n) if math.isinf(tau) else floor + (1.0 - floor) * np.exp(-(k + offset) / tau)
    return np.clip(base * trend * (1.0 + cv * ar1(rng, n, rho)), 1e-9, None)


def cell(fn, rng, n_hist, tau, cv, rho, n, offset=0.0):
    paid, drops = 0, []
    half = n_hist // 2
    for _ in range(n):
        h = history(rng, n_hist, tau, cv, rho, offset=offset)
        drops.append((h[:half].mean() - h[half:].mean()) / max(h[:half].mean(), 1e-12))
        paid += fn(h) > 0.0
    return {"tau": None if math.isinf(tau) else tau, "cv": cv, "rho": rho, "offset": offset,
            "pay_rate": paid / n, "mean_rel_drop": float(np.mean(drops))}


def grid(settings=None, n=2000, seed=0, offsets=(0.0,), taus=TAUS, cvs=CVS, rhos=RHOS):
    settings = dict(LIVE, **(settings or {}))
    fn, rng = gate(settings), np.random.default_rng(seed)
    rows = [cell(fn, rng, settings["lp_history"], t, c, r, n, o)
            for o in offsets for t in taus for c in cvs for r in rhos]
    return {"settings": settings, "n_per_cell": n, "seed": seed, "rows": rows}


def table(res) -> str:
    combos = sorted({(r["cv"], r["rho"]) for r in res["rows"]})
    out = ["| tau (visits per e-fold) | rel. drop seen | " + " | ".join(f"cv {c} rho {r}" for c, r in combos) + " |",
           "|" + "---|" * (2 + len(combos))]
    keys = []
    for r in res["rows"]:
        if (r["offset"], r["tau"]) not in keys:
            keys.append((r["offset"], r["tau"]))
    for o, t in keys:
        rs = {(r["cv"], r["rho"]): r for r in res["rows"] if r["offset"] == o and r["tau"] == t}
        drop = np.mean([r["mean_rel_drop"] for r in rs.values()])
        label = ("inf (null)" if t is None else f"{t:g}") + (f", offset {o:g}" if o else "")
        out.append(f"| {label} | {drop:.0%} | " + " | ".join(f"{rs[k]['pay_rate']:.0%}" for k in combos) + " |")
    return "\n".join(out)


def random_walk(rng, n):
    """A drifting null (no learning; the error wanders), the same as `_lp_gate_power_smoke` B3: pays only when it went down."""
    u = np.cumsum(rng.standard_normal(n)) / math.sqrt(n)
    return np.clip(1.0 + 0.3 * u, 1e-9, None)


BY_LENGTH_NS = (4, 6, 8, 12, 20, 30)
# (tau, cv, rho): fast learning first (an error that falls to its floor within a few visits), then slower curves
BY_LENGTH_CURVES = ((2.0, 0.05, 0.0), (4.0, 0.1, 0.0), (4.0, 0.2, 0.5), (8.0, 0.2, 0.5), (15.0, 0.1, 0.5), (30.0, 0.1, 0.5))


def by_length(settings=None, n=1500, seed=0, ns=BY_LENGTH_NS, curves=BY_LENGTH_CURVES):
    """GOV-024 section 7.10 (2026-11-08): the gate's pay rate by HISTORY LENGTH and by learning SPEED. Live, a history gains
    one entry per visit (`lp_visit_collapse`) and is scored from `lp_min_samples` (4) entries, so short histories are common.
    Per length: the worst stationary null (cv 0.05 / 0.2 / 0.4 x rho 0 / 0.5 / 0.8 / 0.95) and each learning curve."""
    fn = gate(dict(LIVE, **(settings or {})))
    rng = np.random.default_rng(seed)
    out = []
    for nh in ns:
        nulls = [cell(fn, rng, nh, math.inf, cv, rho, n)["pay_rate"] for cv in (0.05, 0.2, 0.4) for rho in (0.0, 0.5, 0.8, 0.95)]
        learn = {f"tau{t:g}_cv{cv:g}_rho{r:g}": cell(fn, rng, nh, t, cv, r, n)["pay_rate"] for (t, cv, r) in curves}
        walk = sum(fn(random_walk(rng, nh)) > 0.0 for _ in range(n)) / n
        out.append({"n_hist": nh, "null_max": max(nulls), "null_mean": float(np.mean(nulls)), "learn": learn, "walk": walk})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-length", action="store_true", help="pay rate by history length and learning speed (GOV-024 7.10)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=float, action="append", default=None,
                    help="visits already learned before the window starts (repeatable); default 0")
    ap.add_argument("--detrend", action="store_true", help="read the gate with lp_detrend on (IMP-21)")
    ap.add_argument("--variant", default="L1", choices=("L1", "L2", "L3"), help="offline candidate gate (GOV-024 7.12)")
    ap.add_argument("--variant-z", type=float, default=None)
    ap.add_argument("--drift-z", type=float, default=None)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.by_length:
        st = {"lp_detrend": a.detrend, "variant": a.variant}
        if a.variant_z is not None:
            st["variant_z"] = a.variant_z
        if a.drift_z is not None:
            st["drift_z"] = a.drift_z
        res = by_length(st, n=a.n, seed=a.seed)
        for row in res:
            print(f"n={row['n_hist']:2d} null max {row['null_max'] * 100:5.2f}% walk {row['walk'] * 100:5.1f}% | "
                  + " ".join(f"{k} {v * 100:5.1f}%" for k, v in row["learn"].items()))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
        return 0
    res = grid({"lp_detrend": a.detrend}, n=a.n, seed=a.seed, offsets=tuple(a.offset or [0.0]))
    print(table(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
