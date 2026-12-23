"""The reader of the see-it-and-reach test (GOV-038 3.9) says PASS only for what it should.

  A  a life that ends on the ball beside a blind one passes; 2 of 3 seeds meet the test.
  B  FALSIFIERS: ending far; ending near when the blind life does too; too few exams; a life that did not study; one that never felt a touch.
  C  exams before the start episode, and episodes that were not exams, are not read.
Run: PYTHONPATH=. python tests/devworld/_reach_seen_score_smoke.py
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def life(d, final, told=5, learned=81408, touched=500, early=0.9):
    os.makedirs(d + "/out")
    with open(d + "/returns.jsonl", "w") as f:
        for i in range(204):
            ask = i % told == told - 1
            v = (early if i < 80 else final) if ask else 0.7
            f.write(json.dumps({"t": 60.0 * i, "told": ask, "final": v, "touches": int(v <= 0.06), "touching": v <= 0.06}) + "\n")
    line = f"body planner: planned 7301, random 2939, told 1960, goals 234, learned {learned}, lived 10240, reader_unseen_rad 0.0393, " \
           f"told_end_rad None, touched {touched}, touch_seen 0.95"
    json.dump({"legs": [{"counters": [line, "next"]}]}, open(d + "/out/result.json", "w"))


def score(*seeds):
    with tempfile.TemporaryDirectory() as d:
        for i, (seen, glass) in enumerate(seeds):
            life(f"{d}/seen_s{i}", **seen)
            life(f"{d}/glass_s{i}", **glass)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools/devworld/reach_seen_score.py"), d, "--seeds", *map(str, range(len(seeds)))],
                       check=True, stdout=subprocess.DEVNULL)
        return json.load(open(d + "/score.json"))


def main() -> int:
    good, blind = dict(final=0.05), dict(final=0.2)
    r = score((good, blind), (good, blind), (dict(final=0.15), blind))
    assert r["met"] and r["0"]["passes"] and not r["2"]["passes"] and r["0"]["seen"]["touch_seen"] == 0.95, r
    print("[A] 2 of 3 seeds on the ball beside blind lives: met: PASS")
    for bad in ((dict(final=0.12), blind), (good, dict(final=0.09))):
        x = score((bad), (bad), (good, blind))
        assert x["valid"] and not x["met"], x
    for bad in ((dict(good, told=9), blind), (dict(good, learned=636), blind), (good, dict(blind, touched=0))):
        x = score(bad, (good, blind), (good, blind))
        assert not x["valid"] and not x["met"], x
    print("[B] far, no better than blind, too few exams, no study, never touched: none passes: PASS")
    s = r["0"]["seen"]
    assert s["told"] == 24 and abs(s["mean_m"] - 0.05) < 1e-9 and s["ends_touching"] == 24, s
    print("[C] only the exams from the start episode on are read: PASS")
    print("[reach_seen_score] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
