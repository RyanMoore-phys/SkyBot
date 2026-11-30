#!/usr/bin/env python3
"""GOV-030 Phase 2 steps 2.3 and 2.4 (AF-08, AF-09), MEASURED OFFLINE from an appraisal dump; nothing here pays or acts.

Reads the dump the loop writes (`affect.dump`: one JSON row per stream per step, t, s, g = game, ev = truth label, S, K, C, N).
Every rule below is CAUSAL: a reading at step t uses only steps up to t, so the same rule can later run live. The truth is used
only to score.

  segment    AF-08, event boundaries from surprise: a boundary at t when S is at least Z_SEG standard deviations above its mean
             over the BASE steps before t. Scored against the true discrete events (every label except the ongoing state
             `stuck`): recall = events with a boundary within TOL steps; precision = boundaries within TOL steps of an event.
             Chance level: N_NULL circular shifts of each stream's truth labels (a shift keeps how events cluster in time).
             The design also segments on object change (GOV-030 2.3); slots are not in the dump, so this is the S-only form.
  helpless   AF-09, the helplessness detector: at t, over the last W steps, control K is low (z <= -Z_K against the BASE steps
             before the window), novelty N is not above its baseline (z <= 0) and predicted life is not rising (sum of C <= 0).
             Truth: the stuck world's frozen-controls steps (`stuck_on`, `stuck`). Step precision and recall, the share of stuck
             spells flagged at least once, and the flag rate in every other world (false alarms where nobody is stuck), with
             the same circular-shift chance level. Learning progress is not in the dump, so it is left out of this form.

The thresholds are fixed here, before any host read (ASS-034 Amendment 7); they are never tuned on the scored data.

    python3 tools/appraisal_events.py segment  --dump D.jsonl [--dump D2.jsonl] --out DIR
    python3 tools/appraisal_events.py helpless --dump D.jsonl [--dump D2.jsonl] --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from appraisal_validate import load  # noqa: E402

BASE = 256          # causal baseline length (steps)
Z_SEG = 3.0         # AF-08 boundary threshold on S
TOL = 1             # AF-08 match tolerance (steps)
W = 16              # AF-09 window (a stuck spell lasts 20 steps)
Z_K = 1.0           # AF-09: K at least this many SD below its baseline
N_NULL = 200
STATE_LABELS = {"stuck"}            # ongoing states, not events
STUCK_TRUTH = {"stuck_on", "stuck"}


def _causal_z(x: np.ndarray, base: int = BASE, win: int = 1) -> np.ndarray:
    """z of the mean over the last `win` steps ending at t, against the mean and sd of the `base` steps before that window.
    NaN until a full baseline exists. Uses only steps <= t."""
    n = len(x)
    v = np.where(np.isfinite(x), x, 0.0)
    ok = np.isfinite(x).astype(float)
    cs, cq, cn = np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v * v)], np.r_[0, np.cumsum(ok)]
    z = np.full(n, np.nan)
    for t in range(win + base - 1, n):
        a, b = t - win + 1, t + 1                       # the window
        ba, bb = a - base, a                            # its baseline
        k = cn[bb] - cn[ba]
        kw = cn[b] - cn[a]
        if k < base // 2 or kw < 1:
            continue
        m = (cs[bb] - cs[ba]) / k
        sd = np.sqrt(max((cq[bb] - cq[ba]) / k - m * m, 1e-12))
        z[t] = ((cs[b] - cs[a]) / kw - m) / sd
    return z


def _streams(data) -> Dict[str, List[dict]]:
    out = {}
    for w, streams in sorted(data.items()):
        S = []
        for rs in streams.values():
            ev = np.asarray([r.get("ev", "") or "" for r in rs], dtype=object)
            vals = {c: np.asarray([r.get(c, np.nan) for r in rs], float) for c in ("S", "K", "C", "N")}
            S.append({"ev": ev, **vals})
        out[w] = S
    return out


def _near(mask: np.ndarray, tol: int) -> np.ndarray:
    out = mask.copy()
    for d in range(1, tol + 1):
        out[d:] |= mask[:-d]
        out[:-d] |= mask[d:]
    return out


def _band(xs):
    return [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else None


def segment(data, seed: int = 0, n_null: int = N_NULL) -> Dict:
    rng = np.random.default_rng(seed)
    res = {}
    for w, S in _streams(data).items():
        zs = [_causal_z(s["S"]) for s in S]
        bnd = [z >= Z_SEG for z in zs]
        valid = [np.isfinite(z) for z in zs]

        def score(shifts):
            tp_e = n_e = tp_b = n_b = 0
            for s, b, ok, k in zip(S, bnd, valid, shifts):
                ev = np.roll(s["ev"], k) if k else s["ev"]
                is_ev = np.asarray([(e != "" and e not in STATE_LABELS) for e in ev], bool) & ok
                bb = b & ok
                tp_e += int((is_ev & _near(bb, TOL)).sum())
                n_e += int(is_ev.sum())
                tp_b += int((bb & _near(is_ev, TOL)).sum())
                n_b += int(bb.sum())
            return (tp_e / n_e if n_e else None), (tp_b / n_b if n_b else None), n_e, n_b

        rec, prec, n_e, n_b = score([0] * len(S))
        steps = sum(int(v.sum()) for v in valid)
        if not n_e:
            res[w] = {"events": 0, "boundaries": n_b, "boundary_rate": n_b / max(1, steps)}
            continue
        nr, npr = [], []
        for _ in range(n_null):
            r2, p2, _, _ = score([int(rng.integers(BASE, max(BASE + 1, len(s["ev"]) - BASE))) for s in S])
            if r2 is not None:
                nr.append(r2)
            if p2 is not None:
                npr.append(p2)
        res[w] = {"events": n_e, "boundaries": n_b, "boundary_rate": n_b / max(1, steps), "recall": rec, "precision": prec,
                  "null_recall_95": _band(nr), "null_precision_95": _band(npr),
                  "recall_beyond_chance": bool(bool(nr) and rec is not None and rec > np.percentile(nr, 97.5)),
                  "precision_beyond_chance": bool(bool(npr) and prec is not None and prec > np.percentile(npr, 97.5))}
    return res


def _flags(s) -> np.ndarray:
    zk = _causal_z(s["K"], win=W)
    zn = _causal_z(s["N"], win=W)
    c = np.where(np.isfinite(s["C"]), s["C"], 0.0)
    cs = np.r_[0.0, np.cumsum(c)]
    csum = np.asarray([cs[t + 1] - cs[max(0, t + 1 - W)] for t in range(len(c))])
    return (zk <= -Z_K) & (zn <= 0.0) & (csum <= 0.0) & np.isfinite(zk) & np.isfinite(zn)


def helpless(data, seed: int = 0, n_null: int = N_NULL) -> Dict:
    rng = np.random.default_rng(seed)
    res = {}
    for w, S in _streams(data).items():
        F = [_flags(s) for s in S]
        valid = [np.isfinite(_causal_z(s["K"], win=W)) for s in S]
        has_truth = any(any(e in STUCK_TRUTH for e in s["ev"]) for s in S)

        def score(shifts):
            tp = nf = nt = spells = hit = 0
            for s, f, ok, k in zip(S, F, valid, shifts):
                ev = np.roll(s["ev"], k) if k else s["ev"]
                truth = np.asarray([e in STUCK_TRUTH for e in ev], bool) & ok
                ff = f & ok
                tp += int((ff & truth).sum())
                nf += int(ff.sum())
                nt += int(truth.sum())
                for a in np.flatnonzero(truth & ~np.r_[False, truth[:-1]]):
                    b = a
                    while b < len(truth) and truth[b]:
                        b += 1
                    spells += 1
                    hit += int(ff[a:b].any())
            return (tp / nf if nf else None), (tp / nt if nt else None), (hit / spells if spells else None), nf, nt, spells

        steps = sum(int(v.sum()) for v in valid)
        prec, rec, spell, nf, nt, spells = score([0] * len(S))
        row = {"steps": steps, "flags": nf, "flag_rate": nf / max(1, steps)}
        if has_truth:
            npr, nr = [], []
            for _ in range(n_null):
                p2, r2, *_ = score([int(rng.integers(BASE, max(BASE + 1, len(s["ev"]) - BASE))) for s in S])
                if p2 is not None:
                    npr.append(p2)
                if r2 is not None:
                    nr.append(r2)
            row.update({"stuck_steps": nt, "base_rate": nt / max(1, steps), "precision": prec, "recall": rec,
                        "spells": spells, "spells_flagged": spell, "null_precision_95": _band(npr), "null_recall_95": _band(nr),
                        "precision_beyond_chance": bool(bool(npr) and prec is not None and prec > np.percentile(npr, 97.5))})
        res[w] = row
    return res


TRUTH_EVENT_WORLDS = ("hazard", "chaser", "door", "gift")


def records(data, recs: List[dict], seed: int = 0, n_null: int = N_NULL) -> Dict:
    """AF-10 (GOV-030 Phase 3 step 3.1): the event records written LIVE by affect/events.py, scored against the appraisal dump
    of the same run (rows matched by world, stream and step). Per world: records, their rate, the share within TOL steps of a
    discrete truth event (precision) with its circular-shift chance band, the share of truth events with a record within TOL
    (recall), AGREEMENT with the offline AF-08 rule on the same dump (live and offline use one rule, so they must agree), and
    the mean consequence C carried by records at deaths against the rest."""
    rng = np.random.default_rng(seed)
    by_w: Dict[str, Dict[int, set]] = {}
    for r in recs:
        by_w.setdefault(r.get("game", "?"), {}).setdefault(int(r["stream"]), set()).add(int(r["step"]))
    out = {}
    for w, streams in sorted(data.items()):
        sids = list(streams.keys())
        S = _streams({w: streams})[w]
        live, offline, evs = [], [], []
        for sid, s in zip(sids, S):
            ts = np.asarray([int(r["t"]) for r in streams[sid]])
            have = by_w.get(w, {}).get(int(sid), set())
            live.append(np.asarray([t in have for t in ts], bool))
            offline.append(_causal_z(s["S"]) >= Z_SEG)
            evs.append(s["ev"])
        n_live = int(sum(x.sum() for x in live))
        n_off = int(sum(x.sum() for x in offline))
        agree = int(sum((a & b).sum() for a, b in zip(live, offline)))

        def score(shifts):
            tp_b = n_b = tp_e = n_e = 0
            for L, ev, k in zip(live, evs, shifts):
                e2 = np.roll(ev, k) if k else ev
                is_ev = np.asarray([(x != "" and x not in STATE_LABELS) for x in e2], bool)
                tp_b += int((L & _near(is_ev, TOL)).sum())
                n_b += int(L.sum())
                tp_e += int((is_ev & _near(L, TOL)).sum())
                n_e += int(is_ev.sum())
            return (tp_b / n_b if n_b else None), (tp_e / n_e if n_e else None)

        prec, rec = score([0] * len(S))
        nulls = [score([int(rng.integers(BASE, max(BASE + 1, len(e) - BASE))) for e in evs])[0] for _ in range(n_null)]
        nulls = [x for x in nulls if x is not None]
        died_c = [r["effect"]["consequence"] for r in recs if r.get("game") == w and (r.get("truth") or {}).get("ev") == "died"
                  and r["effect"].get("consequence") is not None]
        rest_c = [r["effect"]["consequence"] for r in recs if r.get("game") == w and (r.get("truth") or {}).get("ev") != "died"
                  and r["effect"].get("consequence") is not None]
        steps = sum(len(e) for e in evs)
        out[w] = {"records": n_live, "rate_per_1000_steps": 1000.0 * n_live / max(1, steps), "precision": prec, "recall": rec,
                  "null_precision_95": _band(nulls),
                  "precision_beyond_chance": bool(bool(nulls) and prec is not None and prec > np.percentile(nulls, 97.5)),
                  "offline_boundaries": n_off, "agree": agree,
                  "agreement": agree / max(1, max(n_live, n_off)),
                  "consequence_at_death_records": float(np.mean(died_c)) if died_c else None,
                  "consequence_other_records": float(np.mean(rest_c)) if rest_c else None}
    return out


def gate2(validate: Dict, seg: Dict, hel: Dict) -> Dict:
    """ASS-034 Amendment 7 scored as written from the three reports (validate.json, segment.json, helpless.json)."""
    sc = validate.get("scores", {})
    out = {"P-AF07-3": sc.get("P-AF07-3", {}).get("met"), "instrument_valid_v2": sc.get("instrument_valid_v2")}
    sw = seg.get("worlds", {})
    hits = [w for w in TRUTH_EVENT_WORLDS if sw.get(w, {}).get("recall_beyond_chance") and sw.get(w, {}).get("precision_beyond_chance")]
    out["P-AF08-1"] = len(hits) >= 3 if all(w in sw for w in TRUTH_EVENT_WORLDS) else None
    out["P-AF08-1_worlds"] = hits
    hw = hel.get("worlds", {})
    st = hw.get("stuck")
    out["P-AF09-1"] = None if not st or st.get("precision") is None else bool(st["precision_beyond_chance"] and st["spells_flagged"] >= 0.5)
    others = [w for w in hw if w != "stuck" and "@" not in w]
    out["P-AF09-2"] = None if not st or not others else all(hw[w]["flag_rate"] < st["flag_rate"] for w in others)
    out["flag_rates"] = {w: hw[w]["flag_rate"] for w in hw}
    out["G2_detector_floor"] = out["P-AF09-1"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("segment", "helpless", "gate2", "records"))
    ap.add_argument("--dump", action="append", default=[])
    ap.add_argument("--records", help="records: the event-record dump (affect.events_dump)")
    ap.add_argument("--validate", help="gate2: validate.json")
    ap.add_argument("--segment", help="gate2: segment.json")
    ap.add_argument("--helpless", help="gate2: helpless.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "gate2":
        try:
            g = gate2(*(json.load(open(x)) for x in (a.validate, a.segment, a.helpless)))
        except (TypeError, OSError, ValueError) as e:
            print(f"EVENTS FAIL: gate2 needs the three reports ({e})")
            return 1
        os.makedirs(a.out, exist_ok=True)
        json.dump(g, open(os.path.join(a.out, "gate2.json"), "w"), indent=1)
        print(json.dumps(g, indent=1))
        return 0
    if not a.dump:
        print("EVENTS FAIL: no --dump")
        return 1
    data = {}
    for d in a.dump:
        if not os.path.exists(d) or os.path.getsize(d) == 0:
            print(f"EVENTS FAIL: no dump at {d}")
            return 1
        for w, streams in load(d).items():
            key = w if w not in data else f"{w}@{os.path.basename(os.path.dirname(os.path.abspath(d)))}"
            data[key] = streams
    if a.cmd == "records":
        if not a.records or not os.path.exists(a.records):
            print(f"EVENTS FAIL: no record dump at {a.records}")
            return 1
        rep = records(data, [json.loads(ln) for ln in open(a.records) if ln.strip()])
    else:
        rep = (segment if a.cmd == "segment" else helpless)(data)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"rule": {"BASE": BASE, "Z_SEG": Z_SEG, "TOL": TOL, "W": W, "Z_K": Z_K, "N_NULL": N_NULL}, "worlds": rep},
              open(os.path.join(a.out, f"{a.cmd}.json"), "w"), indent=1)
    for w, r in rep.items():
        print(w, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
