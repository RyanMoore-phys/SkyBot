#!/usr/bin/env python3
"""GOV-030 Phase 2 step 3 (AF-07): do the appraisal channels pick out what really happened? Scores a dump written by the loop
(`affect.dump`, one JSON row per stream per step: t, s, g = game, ev = truth label, S, K, C, N) against the truth, per world.

For each world, event and channel: AUROC of the channel at the event step (lag 0) and one step after (lag 1) against quiet steps
of the same world (no event within 2 steps), with a SHUFFLED-LABEL control that must read about 0.5 or the reading is invalid (the first form, kept); since ASS-034
Amendment 6 also a null of circular shifts of each stream's labels: its mean checks the instrument's bias, its 95 % band
says whether a reading is beyond chance.
C is scored as -C (a drop of predicted life). The predictions of ASS-034 Amendment 4 are scored as written.

    python3 tools/appraisal_validate.py --dump DUMP.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

PRED = {   # ASS-034 Amendment 4, written before the host run
    "P-AF07-1": "S rises at a death: AUROC of S one step after `died` >= 0.75 in hazard AND chaser",
    "P-AF07-2": "S rises while stuck: AUROC of S at `stuck` steps >= 0.65 in the stuck world",
    "P-AF07-3": "S rises at the caused happenings: AUROC of S at lag 0 >= 0.65 for each of door_open, gift_appears, pickup with >= 10 events",
    "P-AF07-4": "C falls at a death: AUROC of -C at `died` >= 0.70 in hazard AND chaser (unmeasurable if the life-value head never read)",
}
SHUF_BAND = (0.4, 0.6)      # the first form's check, kept as written (ASS-034 Amendment 4)
NULL_SHIFTS = 200
NULL_BAND = (0.45, 0.55)     # Amendment 6: the MEAN of the circular-shift null must sit here (the instrument's bias)


def auroc(pos: List[float], neg: List[float]) -> Optional[float]:
    if not pos or not neg:
        return None
    x = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    ranks = np.empty(len(x))
    order = np.argsort(x, kind="mergesort")
    ranks[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)       # average ranks for ties
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    n1 = len(pos)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def load(path: str) -> Dict[str, Dict[int, List[dict]]]:
    """world -> stream -> rows in time order."""
    out: Dict[str, Dict[int, List[dict]]] = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for ln in fh:
            r = json.loads(ln)
            out[r.get("g", "?")][int(r["s"])].append(r)
    for w in out:
        for s in out[w]:
            out[w][s].sort(key=lambda r: r["t"])
    return out


def _masks(evs: np.ndarray, e: str, lag: int):
    """Positive (the event `lag` steps earlier) and quiet (no event within 2 steps) masks for one stream's labels."""
    n = len(evs)
    hit = evs == e
    pos = np.zeros(n, bool)
    if lag < n:
        pos[lag:] = hit[:n - lag]
    anyev = evs != ""
    near = np.zeros(n, bool)
    for d in range(-2, 3):
        if d >= 0:
            near[:n - d] |= anyev[d:]
        else:
            near[-d:] |= anyev[:n + d]
    return pos, ~near & ~pos


def table(data, seed: int = 0, n_null: int = None) -> List[dict]:
    """One row per world x event x channel x lag. `shuffled` is the single label shuffle of the first form (kept as written);
    `null_*` come from `n_null` CIRCULAR SHIFTS of each stream's truth labels against its channel (ASS-034 Amendment 6): a shift
    keeps how events cluster in time and how the channel drifts, so the shifts give the chance level of THIS reading (their mean
    checks the instrument's bias) and its own noise band (2.5 to 97.5 %)."""
    n_null = NULL_SHIFTS if n_null is None else n_null
    rng = np.random.default_rng(seed)
    rows = []
    for w, streams in sorted(data.items()):
        events = sorted({r["ev"] for rs in streams.values() for r in rs if r.get("ev")})
        S = []
        for rs in streams.values():
            evs = np.asarray([r.get("ev", "") or "" for r in rs], dtype=object)
            vals = {c: np.asarray([(-r[c] if c == "C" else r[c]) if c in r else np.nan for r in rs], float)
                    for c in ("S", "K", "C", "N")}
            S.append((evs, vals))
        for e in events:
            for c in ("S", "K", "C", "N"):
                for lag in (0, 1):
                    def collect(shifts):
                        pos, neg = [], []
                        for (evs, vals), k in zip(S, shifts):
                            pm, qm = _masks(np.roll(evs, k) if k else evs, e, lag)
                            v = vals[c]
                            ok = ~np.isnan(v)
                            pos.append(v[pm & ok])
                            neg.append(v[qm & ok])
                        return np.concatenate(pos), np.concatenate(neg)
                    pos, neg = collect([0] * len(S))
                    if len(pos) < 3 or len(neg) < 3:
                        continue
                    lab = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
                    vv = np.r_[pos, neg]
                    sh = rng.permutation(lab)
                    null = []
                    for _ in range(n_null):
                        ks = [int(rng.integers(3, max(4, len(ev) - 3))) for ev, _ in S]
                        p2, n2 = collect(ks)
                        x = auroc(list(p2), list(n2))
                        if x is not None:
                            null.append(x)
                    nl = np.asarray(null) if null else np.asarray([np.nan])
                    a0 = auroc(list(pos), list(neg))
                    lo, hi = float(np.nanpercentile(nl, 2.5)), float(np.nanpercentile(nl, 97.5))
                    rows.append({"world": w, "event": e, "channel": c, "lag": lag, "n_pos": len(pos), "n_neg": len(neg),
                                 "auroc": a0, "shuffled": auroc(list(vv[sh]), list(vv[~sh])),
                                 "null_mean": float(np.nanmean(nl)), "null_lo": lo, "null_hi": hi,
                                 "beyond_chance": bool(a0 > hi or a0 < lo)})
    return rows


def _get(rows, w, e, c, lag):
    for r in rows:
        if (r["world"], r["event"], r["channel"], r["lag"]) == (w, e, c, lag):
            return r
    return None


def score(rows) -> Dict:
    def need(w, e, c, lag, thr, min_n=3):
        r = _get(rows, w, e, c, lag)
        if r is None or r["n_pos"] < min_n:
            return None, r
        return r["auroc"] >= thr, r
    out = {}
    a1 = [need(w, "died", "S", 1, 0.75) for w in ("hazard", "chaser")]
    out["P-AF07-1"] = {"met": all(m is True for m, _ in a1) if all(m is not None for m, _ in a1) else None,
                       "readings": [r for _, r in a1]}
    m2, r2 = need("stuck", "stuck", "S", 0, 0.65)
    out["P-AF07-2"] = {"met": m2, "readings": [r2]}
    a3 = [need(w, e, "S", 0, 0.65, 10) for w, e in (("door", "door_open"), ("gift", "gift_appears"), ("gift", "pickup"))]
    out["P-AF07-3"] = {"met": all(m is True for m, _ in a3) if all(m is not None for m, _ in a3) else None,
                       "readings": [r for _, r in a3]}
    a4 = [need(w, "died", "C", 0, 0.70) for w in ("hazard", "chaser")]
    out["P-AF07-4"] = {"met": all(m is True for m, _ in a4) if all(m is not None for m, _ in a4) else None,
                       "readings": [r for _, r in a4]}
    shuf = [r["shuffled"] for r in rows if r["shuffled"] is not None and r["n_pos"] >= 10]     # small samples swing by chance
    out["instrument_valid"] = bool(shuf) and all(SHUF_BAND[0] <= x <= SHUF_BAND[1] for x in shuf)
    out["shuffled_range"] = [min(shuf), max(shuf)] if shuf else None
    nm = [r["null_mean"] for r in rows if r["n_pos"] >= 10 and r.get("null_mean") == r.get("null_mean")]
    out["instrument_valid_v2"] = bool(nm) and all(NULL_BAND[0] <= x <= NULL_BAND[1] for x in nm)      # Amendment 6
    out["null_mean_range"] = [min(nm), max(nm)] if nm else None
    for k, v in PRED.items():
        out[k]["statement"] = v
    return out


def describe(data) -> Dict:
    """Per world: each channel's mean, and its first-third and last-third means (habituation, learned control)."""
    d = {}
    for w, streams in sorted(data.items()):
        d[w] = {}
        for c in ("S", "K", "C", "N"):
            seq = [r[c] for rs in streams.values() for r in rs if c in r]
            if seq:
                k = max(1, len(seq) // 3)
                d[w][c] = {"mean": float(np.mean(seq)), "first_third": float(np.mean(seq[:k])), "last_third": float(np.mean(seq[-k:])),
                           "n": len(seq)}
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not os.path.exists(a.dump) or os.path.getsize(a.dump) == 0:
        print(f"VALIDATE FAIL: no dump at {a.dump}")
        return 1
    data = load(a.dump)
    rows = table(data)
    rep = {"rows": rows, "scores": score(rows), "describe": describe(data)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "validate.json"), "w"), indent=1)
    L = ["| world | event | channel | lag | events | AUROC | shuffled | null mean | null 95 % | beyond chance |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['world']} | {r['event']} | {r['channel']} | {r['lag']} | {r['n_pos']} | {r['auroc']:.3f} | {r['shuffled']:.3f} "
                 f"| {r['null_mean']:.3f} | {r['null_lo']:.2f}-{r['null_hi']:.2f} | {'yes' if r['beyond_chance'] else 'no'} |")
    L += ["", "## Predictions (ASS-034 Amendment 4), scored as written", ""]
    for k in PRED:
        L.append(f"- **{k}: {rep['scores'][k]['met']}.** {PRED[k]}")
    L.append(f"- instrument valid (every shuffled AUROC with >= 10 events in {SHUF_BAND}): {rep['scores']['instrument_valid']} {rep['scores']['shuffled_range']}")
    L.append(f"- instrument valid, Amendment 6 (mean of {NULL_SHIFTS} circular shifts in {NULL_BAND} for every reading with >= 10 "
             f"events): {rep['scores']['instrument_valid_v2']} {rep['scores']['null_mean_range']}")
    open(os.path.join(a.out, "validate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
