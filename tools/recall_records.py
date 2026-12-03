#!/usr/bin/env python3
"""GOV-030 Phase 3 step 3.3 (AF-12), offline: does recall by situation return a memory of the SAME KIND of event?

Each record is labelled with the discrete truth event within 1 step of its spike (from the run's appraisal dump), else "".
For every labelled record, in the order written, the query is its own context and the candidates are the EARLIER records of the
same world (causal: nothing from the future). Hit = the top recalled record carries the same label. Compared with:

  recency   the most recent earlier record (no similarity at all)
  chance    200 random permutations of the candidates' labels (the band of hit rates a recall blind to labels would give)

Scored per world and pooled (ASS-034 Amendment 10).

    python3 tools/recall_records.py --dump appraisal.jsonl --records events.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from developmental_ai.memory.recall import rank  # noqa: E402

STATE_LABELS = {"stuck"}


def labels_near(dump_path: str):
    """(world, stream) -> {step: label} for steps within 1 of a discrete truth event (the event's own step wins)."""
    out = {}
    with open(dump_path) as fh:
        for ln in fh:
            r = json.loads(ln)
            ev = r.get("ev") or ""
            if ev and ev not in STATE_LABELS:
                d = out.setdefault((r.get("g", "?"), int(r["s"])), {})
                t = int(r["t"])
                for u in (t - 1, t + 1):
                    d.setdefault(u, ev)
                d[t] = ev
    return out


def evaluate(recs, labs, n_perm: int = 200, seed: int = 0, min_candidates: int = 5):
    rng = np.random.default_rng(seed)
    by_w = {}
    for k, r in enumerate(recs):
        by_w.setdefault(r.get("game", "?"), []).append(k)
    out, pooled = {}, {"queries": 0, "hit": 0, "recency": 0, "null": np.zeros(n_perm)}
    for w, idx in sorted(by_w.items()):
        C = np.asarray([recs[k]["context"] for k in idx], float)
        Z = np.asarray([recs[k].get("z", 0.0) for k in idx], float)
        T = np.asarray([recs[k]["step"] for k in idx], float)
        L = np.asarray([labs[k] for k in idx], dtype=object)
        q = hit = recn = 0
        null = np.zeros(n_perm)
        for i in range(len(idx)):
            if not L[i] or i < min_candidates:
                continue
            sc = rank(C[i], C[:i], Z[:i], T[:i], int(T[i]))
            top = int(np.argmax(sc))
            q += 1
            hit += int(L[top] == L[i])
            recn += int(L[i - 1] == L[i])
            # chance: a recall blind to the labels returns a uniformly random earlier record (= the top slot under a permutation)
            null += (L[rng.integers(0, i, size=n_perm)] == L[i]).astype(float)
        if q:
            out[w] = {"queries": q, "hit_rate": hit / q, "recency_rate": recn / q,
                      "null_95": [float(np.percentile(null / q, 2.5)), float(np.percentile(null / q, 97.5))],
                      "beyond_chance": bool(hit / q > np.percentile(null / q, 97.5)), "beats_recency": bool(hit > recn)}
            pooled["queries"] += q
            pooled["hit"] += hit
            pooled["recency"] += recn
            pooled["null"] += null
    if pooled["queries"]:
        Q = pooled["queries"]
        nl = pooled["null"] / Q
        out["_pooled"] = {"queries": Q, "hit_rate": pooled["hit"] / Q, "recency_rate": pooled["recency"] / Q,
                          "null_95": [float(np.percentile(nl, 2.5)), float(np.percentile(nl, 97.5))],
                          "beyond_chance": bool(pooled["hit"] / Q > np.percentile(nl, 97.5)),
                          "beats_recency": bool(pooled["hit"] > pooled["recency"])}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for p in (a.dump, a.records):
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            print(f"RECALL FAIL: no file at {p}")
            return 1
    recs = [json.loads(ln) for ln in open(a.records) if ln.strip()]
    near = labels_near(a.dump)
    labs = [near.get((r.get("game", "?"), int(r["stream"])), {}).get(int(r["step"]), "") for r in recs]
    rep = {"records": len(recs), "labelled": sum(1 for x in labs if x), "worlds": evaluate(recs, labs)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "recall.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
