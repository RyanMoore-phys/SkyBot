"""Contracts for the curriculum runner's rung logic (GOV-030 Phase 1, AF-05; tools/curriculum.py run()). No torch: stub
train and score functions stand for the world model, so these check the DECISIONS only (the instrument is checked in
tests/world_model/_graduation_smoke.py).

  A  MOVE ON ONLY ON A PASS: a rung that passes after its 3rd chunk records 3 x every steps, and the next rung starts only then.
  B  HOLD WITH A RECORD (falsifier for a silent loop): a rung that never passes stops the run at the budget, marked held,
     with no later rung trained or scored.
  C  RETENTION: after each pass every earlier rung is re-scored, and only those.
  D  TRANSFER IS COUNTED: a rung that already passes before training records 0 steps and trains nothing.
  E  THE DEFAULT LADDER: L0 then L1, without the truth-only worlds `stuck` and `static`.
  F  THE REPORT: one row per seed with steps per rung; an empty glob fails (a missing reading fails the check).
  G  AN UNMEASURABLE RUNG holds at once with its reason, and is never trained against (ASS-034 Result 1).
  H  A HELD SEED's report reads retention after its last PASSED rung (the first report read the held one).

Run:
    PYTHONPATH=. python tests/campaign/_curriculum_smoke.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import curriculum as CU  # noqa: E402

FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


class Stub:
    """Each world passes after `need[w]` chunks of training on it."""
    def __init__(self, need):
        self.need, self.done, self.trained, self.scored = dict(need), {w: 0 for w in need}, [], []

    def train(self, w, steps):
        self.done[w] += 1
        self.trained.append((w, steps))

    def score(self, w):
        self.scored.append(w)
        return {"graduated": self.done[w] >= self.need[w]}


def main() -> int:
    print("[curriculum] GOV-030 AF-05")
    s = Stub({"a": 3, "b": 1, "c": 2})
    r = CU.run(["a", "b", "c"], s.train, s.score, every=100, budget=1000, log=lambda *_: None)
    first_b = next(i for i, (w, _) in enumerate(s.trained) if w == "b")
    check("A", r["status"] == "complete" and [st["steps_to_graduate"] for st in r["stages"]] == [300, 100, 200]
          and all(w == "a" for w, _ in s.trained[:first_b]) and first_b == 3, f"steps {[st['steps_to_graduate'] for st in r['stages']]}")
    s = Stub({"a": 1, "b": 99, "c": 1})
    r = CU.run(["a", "b", "c"], s.train, s.score, every=100, budget=500, log=lambda *_: None)
    check("B", r["status"] == "held at b" and r["stages"][-1].get("held") and len(r["stages"]) == 2
          and sum(st for w, st in s.trained if w == "b") == 500 and "c" not in s.trained and "c" not in s.scored,
          f"status {r['status']}; b trained {sum(st for w, st in s.trained if w == 'b')} steps; c untouched")
    s = Stub({"a": 1, "b": 1, "c": 1})
    r = CU.run(["a", "b", "c"], s.train, s.score, every=100, budget=500, log=lambda *_: None)
    check("C", [sorted(st["retention"]) for st in r["stages"]] == [[], ["a"], ["a", "b"]], "retention re-scores exactly the earlier rungs")
    s = Stub({"a": 1, "b": 0})
    r = CU.run(["a", "b"], s.train, s.score, every=100, budget=500, log=lambda *_: None)
    check("D", r["stages"][1]["steps_to_graduate"] == 0 and not any(w == "b" for w, _ in s.trained), "a rung passed by transfer: 0 steps, no training")
    import json, tempfile
    with tempfile.TemporaryDirectory() as td:
        s = Stub({"dot": 1, "walls": 1})
        r = CU.run(["dot", "walls"], s.train, s.score, every=100, budget=500, log=lambda *_: None)
        r["seed"] = 0
        json.dump(r, open(os.path.join(td, "s0.json"), "w"))
        rc = CU.main(["report", "--glob", os.path.join(td, "*.json"), "--out", os.path.join(td, "r.md")])
        rc_empty = CU.main(["report", "--glob", os.path.join(td, "none*.json"), "--out", os.path.join(td, "x.md")])
        txt = open(os.path.join(td, "r.md")).read()
    check("F", rc == 0 and rc_empty == 1 and "| 0 | complete | 100 | 100 |" in txt, "report: a table per seed; nothing to read fails")
    s = Stub({"a": 1, "b": 1})
    s.score_orig = s.score
    s.score = lambda w: ({"graduated": False, "unmeasurable": True, "why_not": ["no windows"]} if w == "b" else s.score_orig(w))
    r = CU.run(["a", "b"], s.train, s.score, every=100, budget=500, log=lambda *_: None)
    check("G", r["status"] == "held at b (unmeasurable)" and r["stages"][-1].get("unmeasurable") and not any(w == "b" for w, _ in s.trained),
          f"unmeasurable rung holds at once, untrained: {r['status']}")
    with tempfile.TemporaryDirectory() as td:
        s = Stub({"dot": 1, "walls": 1, "push": 99})
        r = CU.run(["dot", "walls", "push"], s.train, s.score, every=100, budget=200, log=lambda *_: None)
        r["seed"] = 7
        json.dump(r, open(os.path.join(td, "s7.json"), "w"))
        CU.main(["report", "--glob", os.path.join(td, "*.json"), "--out", os.path.join(td, "r.md")])
        txt = open(os.path.join(td, "r.md")).read()
    check("H", "kept ['dot']" in txt and "held at push" in txt, "a held seed's report reads retention after its last PASSED rung")
    check("E", CU.LADDER == ("dot", "walls", "push", "hazard", "door", "chaser", "gift"), f"ladder {CU.LADDER}")
    print(f"[curriculum] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
