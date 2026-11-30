"""Contracts for GOV-030 Phase 3 step 3.3 (AF-12): developmental_ai/memory/recall.py and tools/recall_records.py.
Synthetic records with KNOWN structure; ASS-034 Amendment 10.

  A  SAME KIND RECALLED: three event kinds, each with its own situation, interleaved in time -> recall's hit rate is near 1,
     beyond the chance band, and beats recalling the most recent record. FALSIFIER: situations carry no information about the
     kind -> hit rate inside the chance band.
  B  CAUSAL: the tool only ever offers EARLIER records as candidates (the first record has none, so it is never a query).
  C  RANKING: among equally similar records, the more salient and the more recent come first; the opposite situation is last.
  D  SLOT SETS: slot_sim is the Jaccard overlap and None when a side has no slots.
  E  THE TOOL: writes recall.json that loads back; a missing file exits 1.

Run:
    PYTHONPATH=. python tests/affect/_recall_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402
from developmental_ai.memory.recall import recall, slot_sim  # noqa: E402
import recall_records as RR  # noqa: E402

FAILS = []
D = 16
KINDS = ["door_open", "gift_appears", "pickup"]


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def make(td, informative, seed=0, n=240):
    rng = np.random.default_rng(seed)
    proto = [rng.standard_normal(D) * 3 for _ in KINDS]
    dp, rp = os.path.join(td, "a.jsonl"), os.path.join(td, "r.jsonl")
    with open(dp, "w") as fa, open(rp, "w") as fr:
        for k in range(n):
            j = int(rng.integers(0, 3))
            ctx = (proto[j] if informative else rng.standard_normal(D) * 3) + 0.3 * rng.standard_normal(D)
            fa.write(json.dumps({"t": k * 5, "s": 0, "g": "gift", "ev": KINDS[j]}) + "\n")
            fr.write(json.dumps({"stream": 0, "step": k * 5, "game": "gift", "z": 4.0, "context": list(ctx)}) + "\n")
    return dp, rp


def main() -> int:
    print("[recall] GOV-030 AF-12")
    with tempfile.TemporaryDirectory() as td:
        dp, rp = make(td, True)
        RR.main(["--dump", dp, "--records", rp, "--out", td])
        good = json.load(open(os.path.join(td, "recall.json")))["worlds"]["_pooled"]
        dp, rp = make(td, False, seed=1)
        rc = RR.main(["--dump", dp, "--records", rp, "--out", td])
        blind = json.load(open(os.path.join(td, "recall.json")))["worlds"]["_pooled"]
        check("A", good["hit_rate"] > 0.9 and good["beyond_chance"] and good["beats_recency"] and not blind["beyond_chance"],
              f"informative: hit {good['hit_rate']:.2f} (recency {good['recency_rate']:.2f}, chance {good['null_95']}); "
              f"uninformative: hit {blind['hit_rate']:.2f} band {blind['null_95']}")
        recs = [json.loads(x) for x in open(rp)]
        res = RR.evaluate(recs[:11], ["pickup"] * 11, min_candidates=1)
        check("B", res.get("gift", {}).get("queries") == 10, f"11 records -> {res.get('gift', {}).get('queries')} queries (the first has no past)")
        missing = RR.main(["--dump", os.path.join(td, "x"), "--records", rp, "--out", td])
        loads = isinstance(json.load(open(os.path.join(td, "recall.json"))), dict)
        check("E", rc == 0 and missing == 1 and loads, "the report loads back; a missing file exits 1")
    rng = np.random.default_rng(3)
    base = rng.standard_normal(D)
    near = lambda: list(base + 0.01 * rng.standard_normal(D))  # noqa: E731
    rec = [{"context": near(), "z": 1.0, "step": 0}, {"context": near(), "z": 9.0, "step": 0},
           {"context": near(), "z": 1.0, "step": 900}, {"context": list(-base), "z": 9.0, "step": 900}]
    rec += [{"context": list(rng.standard_normal(D)), "z": 1.0, "step": 0} for _ in range(8)]
    order = recall(list(base), rec, now=1000, k=len(rec))
    check("C", order.index(1) < order.index(0) and order.index(2) < order.index(0) and order[-1] == 3,
          f"order {order[:4]}...{order[-1]}: salient and recent before plain; the opposite situation last")
    check("D", slot_sim(["a", "b"], ["b", "c"]) == 1 / 3 and slot_sim([], ["a"]) is None, "Jaccard 1/3; empty side -> None")
    print(f"[recall] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
