#!/usr/bin/env python3
"""GOV-030 Phase 3 step 3.2 (AF-11), offline: run the consolidator (developmental_ai/memory/consolidate.py) over a run's event
records in the order they were written, one consolidation pass every --pass-every records, and score it against the truth.

Truth: a record is AT AN EVENT when a discrete truth label (not the ongoing `stuck`) lies within 1 step of its spike, read from
the run's appraisal dump (same world, stream and step). Scored (ASS-034 Amendment 9):

  kept_share     share of records AT AN EVENT among the records of memories that end `active`
  dropped_share  the same among records of memories that end `kind`, `demoted` or `faded`
  chance band    the difference kept - dropped under 200 random reassignments of the final statuses across memories
  deterministic  two runs over the same records end in the same memories

    python3 tools/consolidate_records.py --dump appraisal.jsonl --records events.jsonl --out DIR [--pass-every 64]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from developmental_ai.memory.consolidate import Consolidator  # noqa: E402

STATE_LABELS = {"stuck"}


def event_steps(dump_path: str):
    """(world, stream) -> set of steps within 1 of a discrete truth event."""
    out = {}
    with open(dump_path) as fh:
        for ln in fh:
            r = json.loads(ln)
            ev = r.get("ev") or ""
            if ev and ev not in STATE_LABELS:
                t = int(r["t"])
                out.setdefault((r.get("g", "?"), int(r["s"])), set()).update((t - 1, t, t + 1))
    return out


def run(recs, pass_every: int):
    c = Consolidator()
    owner = []
    for k, r in enumerate(recs):
        owner.append(c.add(k, r["context"], r["effect"]["latent_change"]))
        if (k + 1) % pass_every == 0:
            c.consolidate()
    c.consolidate()
    return c, owner


def score(at_event, c, owner, n_perm: int = 200, seed: int = 0):
    status = [m["status"] for m in c.memories]
    ev = np.asarray(at_event, bool)
    own = np.asarray(owner, int)

    def diff(st):
        kept = np.asarray([st[o] == "active" for o in own], bool)
        if kept.sum() == 0 or (~kept).sum() == 0:
            return None, None, None
        a, b = float(ev[kept].mean()), float(ev[~kept].mean())
        return a, b, a - b

    kept_share, dropped_share, d = diff(status)
    rng = np.random.default_rng(seed)
    null = [x for x in (diff(list(rng.permutation(status)))[2] for _ in range(n_perm)) if x is not None]
    band = [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))] if null else None
    return {"records": int(len(ev)), "records_at_event": int(ev.sum()), "kept_share": kept_share, "dropped_share": dropped_share,
            "difference": d, "null_95": band, "beyond_chance": bool(d is not None and band is not None and d > band[1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pass-every", type=int, default=64)
    a = ap.parse_args(argv)
    for p in (a.dump, a.records):
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            print(f"CONSOLIDATE FAIL: no file at {p}")
            return 1
    recs = [json.loads(ln) for ln in open(a.records) if ln.strip()]
    evs = event_steps(a.dump)
    at_event = [int(r["step"]) in evs.get((r.get("game", "?"), int(r["stream"])), ()) for r in recs]
    c, owner = run(recs, a.pass_every)
    c2, owner2 = run(recs, a.pass_every)
    rep = {"rule": {k: getattr(c, k) for k in ("merge", "agree", "disagree", "min_seen", "kind_rate", "min_contra", "decay", "floor", "consistent")},
           "pass_every": a.pass_every, "passes": c.passes, "counts": c.counts(),
           "deterministic": bool(owner == owner2 and [m["status"] for m in c.memories] == [m["status"] for m in c2.memories]),
           "score": score(at_event, c, owner), "by_world": {}, "memories": [c.summary(m) for m in c.memories],
           "no_instances_outside_active": all(not m["instances"] for m in c.memories if m["status"] != "active")}
    for w in sorted({r.get("game", "?") for r in recs}):
        idx = [k for k, r in enumerate(recs) if r.get("game", "?") == w]
        st = [c.memories[owner[k]]["status"] for k in idx]
        rep["by_world"][w] = {"records": len(idx), "at_event": int(sum(at_event[k] for k in idx)),
                              "status_of_records": {s: st.count(s) for s in ("active", "kind", "demoted", "faded")}}
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "consolidate.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("passes", "counts", "deterministic", "no_instances_outside_active", "score", "by_world")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
