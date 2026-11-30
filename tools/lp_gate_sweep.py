#!/usr/bin/env python3
"""Block B of GOV-027 section 4 (owner, 2026-11-09: "Build all four node2 blocks and queue them"): an OFFLINE sweep of candidate
significance tests for the learning-progress gate, against nulls and learning curves, by history length. Nothing here changes the
live gate (`LearningProgressCuriosity._lp_from_history`); choosing a test is the owner's decision (GOV-024 section 7.10).

WHY. GOV-024 7.10 found the live gate pays FAST learning at 0 % at every history length (the whole drop lands in the older half
and is read as noise), and that a candidate which estimates the noise from the recent half alone pays fast learning but also pays
a downward-drifting random walk. This sweep measures each candidate on the same synthetic histories, at a size that leaves little
Monte-Carlo error (default 20,000 histories a cell; a pay rate's standard error is then at most 0.35 points).

CANDIDATES (each behind the same absolute floor as live: the drop must exceed lp_abs_frac x the recent mean, and be > 0):
  live            the live function, lp_detrend off (the shipped gate)
  live_detrend    the live function, lp_detrend on (IMP-21)
  recent_p99 / recent_p995 / recent_p999
                  noise and lag-1 correlation from the RECENT half only (the noise around what has been learned); the drop must
                  exceed t_q x se, se = sqrt(var_recent (1/na + 1/nb) (1+r)/(1-r)), t_q one-sided at q, dof = nb - 1 (GOV-024 7.10)
  slope_p99       OLS slope of log error on visit index, se from the residuals inflated by their lag-1 correlation; pays when the
                  slope is below -t_0.99 x se
  mk_p99          Mann-Kendall trend statistic on the history, variance inflated by the lag-1 correlation of the detrended
                  ranks (a rank test: blind to the size of each drop, only its direction)
HISTORIES (lp_gate_power.history: multiplicative AR(1) noise around a learning curve; one entry per visit):
  nulls     stationary (cv 0.05 / 0.2 / 0.4 x rho 0 / 0.5 / 0.8 / 0.9 / 0.95); a random walk (drift 0); a random walk drifting
            DOWN (0.5 % and 2 % a visit) and UP (2 %); a finished curve (learning ended before the window: offset 6 tau)
  learning  tau 1 / 2 / 4 / 8 / 15 / 30 visits per e-fold (floor 10 %), cv 0.05 / 0.2, rho 0 / 0.5
  lengths   4, 6, 8, 12, 16, 20, 30 entries (live scores from 4)
OUTPUT: --out DIR/sweep.json (every cell) and DIR/sweep.md (per candidate: worst stationary null, the random walks, the finished
curve, and the pay rate of each learning speed, by length). A downward drift is reported separately: whether it should count as
progress is the open design question.

    PYTHONPATH=. python tools/lp_gate_sweep.py --out DIR [--n 20000] [--par 2] [--lengths 4,6,8,12,16,20,30]

RESUMABLE: every finished cell is appended to DIR/rows.jsonl at once; a restarted sweep with the same settings computes only the
cells that are missing (review of 2026-11-09, GOV-027 section 7.2). Every lag-1 estimate carries the live gate's small-sample
correction, and the recent-half test's degrees of freedom are reduced by its autocorrelation, as the slope test's are.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

ABS_FRAC = 0.05
LENGTHS = (4, 6, 8, 12, 16, 20, 30)
STAT = [(cv, rho) for cv in (0.05, 0.2, 0.4) for rho in (0.0, 0.5, 0.8, 0.9, 0.95)]
WALKS = {"walk": 0.0, "walk_down_0.5pct": -0.005, "walk_down_2pct": -0.02, "walk_up_2pct": 0.02}
CURVES = [(t, cv, rho) for t in (1.0, 2.0, 4.0, 8.0, 15.0, 30.0) for cv in (0.05, 0.2) for rho in (0.0, 0.5)]
CANDIDATES = ("live", "live_detrend", "recent_p99", "recent_p995", "recent_p999", "slope_p99", "mk_p99")


def t_quantile(q, dof):
    from scipy import stats
    return float(stats.t.ppf(q, max(1.0, dof)))


def _r1(x):
    """Lag-1 correlation of x about its mean, with the small-sample correction the live gate uses (an AR(1) estimate from m
    points reads low by about (1 + 3 r) / m, Kendall); 0 when undefined. Clipped to [0, 0.9] by the callers, as live."""
    x = np.asarray(x, float) - np.mean(x)
    v = float((x * x).sum())
    if not (v > 0 and len(x) > 2):
        return 0.0
    r = float((x[1:] * x[:-1]).sum() / v)
    return r + (1.0 + 3.0 * max(r, 0.0)) / len(x)


def floor_ok(h):
    half = len(h) // 2
    a, b = h[:half], h[half:]
    drop = float(a.mean() - b.mean())
    return drop > 0.0 and drop > ABS_FRAC * max(float(b.mean()), 1e-12), drop, a, b


def recent(q):
    def fn(h):
        ok, drop, a, b = floor_ok(h)
        if not ok or len(b) < 3:
            return 0.0
        var = float(b.var(ddof=1))
        if var <= 0:
            return drop
        r = min(max(_r1(b), 0.0), 0.9)
        infl = (1 + r) / (1 - r)
        se = math.sqrt(var * (1.0 / len(a) + 1.0 / len(b)) * infl)
        return drop if drop > t_quantile(q, (len(b) - 1) / infl) * se else 0.0
    return fn


def slope(q):
    def fn(h):
        ok, drop, _, _ = floor_ok(h)
        n = len(h)
        if not ok or n < 4:
            return 0.0
        k = np.arange(n, dtype=float)
        y = np.log(np.asarray(h, float))
        kc = k - k.mean()
        b1 = float((kc * (y - y.mean())).sum() / (kc * kc).sum())
        res = y - y.mean() - b1 * kc
        s2 = float((res * res).sum() / (n - 2))
        if s2 <= 0:
            return drop if b1 < 0 else 0.0
        r = min(max(_r1(res), 0.0), 0.9)
        se = math.sqrt(s2 / float((kc * kc).sum()) * (1 + r) / (1 - r))
        return drop if b1 < -t_quantile(q, (n - 2) * (1 - r) / (1 + r)) * se else 0.0
    return fn


def mann_kendall(q):
    from scipy import stats

    def fn(h):
        ok, drop, _, _ = floor_ok(h)
        n = len(h)
        if not ok or n < 4:
            return 0.0
        x = np.asarray(h, float)
        s = float(np.sign(x[None, :] - x[:, None])[np.triu_indices(n, 1)].sum())
        var = n * (n - 1) * (2 * n + 5) / 18.0
        rk = stats.rankdata(x)
        k = np.arange(n, dtype=float)
        rr = rk - np.polyval(np.polyfit(k, rk, 1), k)
        r = min(max(_r1(rr), 0.0), 0.9)
        var *= (1 + r) / (1 - r)
        z = (s + 1.0) / math.sqrt(var) if s < 0 else 0.0
        return drop if z < -float(stats.norm.ppf(q)) else 0.0
    return fn


def candidate(name):
    import lp_gate_power as G
    if name == "live":
        return G.gate(dict(G.LIVE, lp_detrend=False))
    if name == "live_detrend":
        return G.gate(dict(G.LIVE, lp_detrend=True))
    if name.startswith("recent_p"):
        return recent(float("0." + name.split("_p")[1]))
    if name == "slope_p99":
        return slope(0.99)
    if name == "mk_p99":
        return mann_kendall(0.99)
    raise ValueError(name)


def walk(rng, n, drift):
    u = np.cumsum(rng.standard_normal(n)) / math.sqrt(n)
    return np.clip((1.0 + 0.3 * u) * np.exp(drift * np.arange(n)), 1e-9, None)


def cells(lengths):
    out = []
    for n in lengths:
        for cv, rho in STAT:
            out.append({"n": n, "kind": "null_stationary", "cv": cv, "rho": rho})
        for k, d in WALKS.items():
            out.append({"n": n, "kind": k, "drift": d})
        out.append({"n": n, "kind": "null_finished", "tau": 2.0, "offset": 12.0, "cv": 0.1, "rho": 0.5})
        for t, cv, rho in CURVES:
            out.append({"n": n, "kind": "learn", "tau": t, "cv": cv, "rho": rho})
    return out


def run_cell(args):
    name, cell, n_hist, seed = args
    import lp_gate_power as G
    fn = candidate(name)
    rng = np.random.default_rng(seed)
    paid = 0
    for _ in range(n_hist):
        k = cell["kind"]
        if k.startswith("walk"):
            h = walk(rng, cell["n"], cell["drift"])
        elif k == "null_stationary":
            h = G.history(rng, cell["n"], math.inf, cell["cv"], cell["rho"])
        else:
            h = G.history(rng, cell["n"], cell["tau"], cell["cv"], cell["rho"], offset=cell.get("offset", 0.0))
        paid += fn(np.asarray(h, float)) > 0.0
    return dict(cell, candidate=name, pay_rate=paid / n_hist, n_hist=n_hist)


def summarise(rows, lengths, names=CANDIDATES):
    out = {}
    for c in names:
        rc = [r for r in rows if r["candidate"] == c]
        per = {}
        for n in lengths:
            rn = [r for r in rc if r["n"] == n]
            if not rn:
                continue
            g = lambda kind: [r["pay_rate"] for r in rn if r["kind"] == kind]   # noqa: E731
            learn = {}
            for r in rn:
                if r["kind"] == "learn":
                    learn.setdefault(r["tau"], []).append(r["pay_rate"])
            per[n] = {"null_stationary_max": max(g("null_stationary")), "walk": g("walk")[0],
                      "walk_down_0.5pct": g("walk_down_0.5pct")[0], "walk_down_2pct": g("walk_down_2pct")[0],
                      "walk_up_2pct": g("walk_up_2pct")[0], "null_finished": g("null_finished")[0],
                      "learn_by_tau": {str(t): float(np.mean(v)) for t, v in sorted(learn.items())}}
        out[c] = per
    return out


def markdown(summary, meta):
    L = [f"# Learning-progress gate: candidate tests (GOV-027 block B)", "",
         f"{meta['n']} histories a cell; seed {meta['seed']}; {meta['seconds']} s. Offline only: the live gate is unchanged.", ""]
    for c, per in summary.items():
        taus = sorted({t for v in per.values() for t in v["learn_by_tau"]}, key=float)
        L += [f"## {c}", "", "| length | worst stationary null | walk | walk down 0.5 %/visit | walk down 2 %/visit | walk up | finished curve | "
              + " | ".join(f"tau {float(t):g}" for t in taus) + " |", "|" + "---|" * (7 + len(taus))]
        for n, v in per.items():
            L.append(f"| {n} | {v['null_stationary_max']:.1%} | {v['walk']:.1%} | {v['walk_down_0.5pct']:.1%} | {v['walk_down_2pct']:.1%} | "
                     f"{v['walk_up_2pct']:.1%} | {v['null_finished']:.1%} | " + " | ".join(f"{v['learn_by_tau'][t]:.1%}" for t in taus) + " |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--candidates", default=",".join(CANDIDATES))
    a = ap.parse_args(argv)
    lengths = tuple(int(x) for x in a.lengths.split(","))
    names = [c for c in a.candidates.split(",") if c]
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, cell, a.n, a.seed + i) for i, cell in enumerate(cells(lengths)) for c in names]   # same seed per cell: paired
    key = lambda c, cell, n, seed: json.dumps([c, cell, n, seed], sort_keys=True)   # noqa: E731
    store = os.path.join(a.out, "rows.jsonl")
    rows, done = [], set()
    if os.path.isfile(store):
        for ln in open(store):
            try:
                r = json.loads(ln)
            except ValueError:
                continue                  # a line cut by a restart
            if r.get("_key") not in done:
                done.add(r["_key"])
                rows.append(r)
    todo = [j for j in jobs if key(*j) not in done]
    print(f"lp_gate_sweep: {len(jobs)} cells, {len(jobs) - len(todo)} kept from an earlier run, {len(todo)} to compute", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max(1, a.par)) as ex, open(store, "a") as fh:
        futs = {ex.submit(run_cell, j): j for j in todo}
        for f in as_completed(futs):
            r = dict(f.result(), _key=key(*futs[f]))
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.append(r)
    wanted = {key(*j) for j in jobs}
    rows = [r for r in rows if r["_key"] in wanted]
    meta = {"n": a.n, "seed": a.seed, "lengths": lengths, "candidates": names, "abs_frac": ABS_FRAC,
            "seconds": round(time.time() - t0, 1)}
    summary = summarise(rows, lengths, names)
    with open(os.path.join(a.out, "sweep.json.tmp"), "w") as f:
        json.dump({"meta": meta, "summary": summary, "rows": rows}, f, indent=1)
    os.replace(os.path.join(a.out, "sweep.json.tmp"), os.path.join(a.out, "sweep.json"))
    with open(os.path.join(a.out, "sweep.md"), "w") as f:
        f.write(markdown(summary, meta) + "\n")
    print(markdown(summary, meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
