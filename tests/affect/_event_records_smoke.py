"""Contracts for GOV-030 Phase 3 step 3.1 (AF-10): event records with fading tags (developmental_ai/affect/events.py) and the
event store (developmental_ai/memory/event_store.py). Measurement only.

  A  NO FRAMES: the store refuses a 2-D array, a nested list and a flat list longer than max_vector; it accepts a real record.
  B  BACKWARD WEIGHTING: a spike at t captures the moments t-k..t-1 with weights in proportion to decay**age (summing to 1).
     FALSIFIER: with tags off only the spike moment is kept.
  C  SPIKES ONLY, LIVES APART: a flat S makes no record; a planted spike makes exactly one; a boundary (death) clears the tagged
     past, so a record just after it holds no moment from the previous life.
  D  WIRING: the hook sits inside _appraisal_step (called from both stepping bodies, count 2), behind affect.events (false in
     configs/universal.yaml), and touches no reward.
  E  LATENT SUMMARY: a long row becomes exactly `dim` block means; a short row is kept whole.

Run:
    PYTHONPATH=. python tests/affect/_event_records_smoke.py
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
from developmental_ai.affect.events import EventTagger, latent_summary  # noqa: E402
from developmental_ai.memory.event_store import EventStore, PixelPayloadError  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def run(tagger, T=400, spike_at=(), boundary_at=(), seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for t in range(T):
        # bounded noise: uniform +-0.1 has sd 0.058, so it can never reach z = 3 (Gaussian noise crossed it by chance on the
        # first run of this suite, a test defect, 2026-11-16)
        s = 50.0 if t in spike_at else 1.0 + rng.uniform(-0.1, 0.1)
        r = tagger.observe(0, t, [float(t), 1.0], t % 3, {"S": s, "K": 0.1, "C": 0.0, "N": 0.1}, "door", boundary=t in boundary_at)
        if r is not None:
            recs.append(r)
    return recs


def main() -> int:
    print("[event-records] GOV-030 AF-10")
    st = EventStore(max_vector=512)
    refused = 0
    for bad in ({"context": np.zeros((8, 8))}, {"context": [[1.0, 2.0]]}, {"context": [0.0] * 600}):
        try:
            st.add(bad)
        except PixelPayloadError:
            refused += 1
    good = run(EventTagger(1, base=64), spike_at={300})
    ok_add = st.add(good[0]) if good else False
    check("A", refused == 3 and ok_add and len(st) == 1, f"refused {refused}/3 image-like payloads; a real record stored: {ok_add}")

    tg = EventTagger(1, span=6, decay=0.5, base=64)
    r = run(tg, spike_at={300})[0]
    ms = [m for m in r["moments"] if m["age"] > 0]
    w = [m["weight"] for m in ms]
    expect = [0.5 ** m["age"] for m in ms]
    expect = [x / sum(expect) for x in expect]
    r_off = run(EventTagger(1, span=6, decay=0.5, base=64, tags=False), spike_at={300})[0]
    check("B", [m["age"] for m in ms] == [5, 4, 3, 2, 1] and np.allclose(w, expect, atol=1e-6) and abs(sum(w) - 1) < 1e-5
          and len(r_off["moments"]) == 1 and r_off["moments"][0]["age"] == 0,
          f"ages {[m['age'] for m in ms]} weights {w}; tags off keeps {len(r_off['moments'])} moment")

    none = run(EventTagger(1, base=64))
    one = run(EventTagger(1, base=64), spike_at={300})
    after = run(EventTagger(1, span=6, base=64), spike_at={301}, boundary_at={300})
    steps_after = [m["step"] for m in after[0]["moments"]] if after else []
    check("C", len(none) == 0 and len(one) == 1 and steps_after == [301],
          f"flat S {len(none)} records; one spike {len(one)}; spike right after a death holds steps {steps_after}")

    src = open(os.path.join(ROOT, "developmental_ai", "core", "developmental_loop.py")).read()
    body = src[src.index("def _appraisal_step"):]
    body = body[:body.index("\n    def ", 10)]
    hook = body[body.index("GOV-030 AF-10"):]
    cfg = open(os.path.join(ROOT, "configs", "universal.yaml")).read()
    aff = cfg[cfg.index("\naffect:"):]
    check("D", "EventTagger" in hook and src.count("self._appraisal_step(") == 2 and re.search(r"\n  events: false", aff) is not None
          and "reward" not in hook.lower(),
          f"hook in _appraisal_step; call sites {src.count('self._appraisal_step(')}; default off; no reward touched")

    row = np.arange(128, dtype=float)
    s = latent_summary(row, 64)
    check("E", len(s) == 64 and s[0] == 0.5 and s[63] == 126.5 and latent_summary([1.0, 2.0], 64) == [1.0, 2.0],
          f"128 -> {len(s)} block means ({s[0]}, ..., {s[63]}); a short row kept whole")
    print(f"[event-records] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
