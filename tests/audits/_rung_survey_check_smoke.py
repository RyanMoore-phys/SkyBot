"""Contracts for the reward-rung survey reader (tools/reftest/rung_survey_check.py; ASS-038 section 4.11; owner 2026-12-05:
"yes go ahead with both, M-1b first"). Each contract names its falsifier.

  A  A map whose paid arm beats base in 3 of 3 seeds, rises in 3 of 3 and has a gap >= 3 pooled SDs PASSES, and
     `next` names it. Falsifier: paid above base in only 2 of 3 seeds fails the map and is counted as 2.
     NOTE (cold review 2026-12-05 asked for a fixture where only the 3-of-3 rule fails): none exists. With 3 seeds, a
     gap d3 <= 0 forces sd(gaps) >= 0.866 x mean gap, and sd(gaps) <= 2 x the pooled SD, so gap_in_sd <= 2.31 < 3.
     The 3-of-3 rule is implied by the 3-SD bar; contract A' checks that bound on the reader's own numbers.
  B  The 3-SD bar: planted gaps of known size give gap_in_sd = mean(gap) / sqrt((var(paid) + var(base)) / 2) exactly.
     Falsifier: the same gaps with wider spread (gap_in_sd below 3) fail the map although paid wins 3 of 3.
  C  Learning: a paid arm whose last tenth is BELOW its first in 2 of 3 seeds fails the map; one rising in EXACTLY 2 of
     3, every other condition met, passes (the boundary: a reader requiring 3 of 3 fails this).
  D  Completeness: a tour with the wrong step count, or returns from one stream only, is incomplete (exit 1, named in
     `incomplete`, no `maps` reading). Falsifier: the complete set reads exit 0.
  E  Signs: paid_vs_base_better is paid minus base (positive when paid is higher).
  F  Malformed runs (empty legs, a null return) are named incomplete, not a crash; zero spread with a positive gap
     passes the SD bar (gap_in_sd inf), zero spread with no gap does not.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_rung_survey_check_smoke.py
"""
import contextlib
import io
import json
import os
import statistics as st
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import rung_survey_check as RS  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, arm, scen, seed, first, last, n=40, steps=None, streams=(0, 1), segs=64):
    d = os.path.join(root, f"rs_{arm}_{scen}_s{seed}")
    os.makedirs(os.path.join(d, "tour"), exist_ok=True)
    with open(os.path.join(d, "tour", "result.json"), "w") as f:
        json.dump({"pass": True, "order": [f"ref_{scen}"], "seed": seed, "streams": 2, "seg": 256, "segs": segs,
                   "legs": [{"steps": steps if steps is not None else 2 * segs * 256}]}, f)
    with open(os.path.join(d, "returns.jsonl"), "w") as f:
        for e in range(n):
            v = first if e < n // 10 else (last if e >= n - n // 10 else (first + last) / 2)
            f.write(json.dumps({"stream": streams[e % len(streams)], "episode": e, "return": v, "len": 50,
                                "steps": e * 100}) + "\n")


def build(root, tc, dl):
    """tc / dl: {arm: [(first, last) per seed]}."""
    for scen, spec in (("take_cover", tc), ("defend_the_line", dl)):
        for arm in ("paid", "base"):
            for s, (fi, la) in enumerate(spec[arm], start=1):
                plant(root, arm, scen, s, fi, la)


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = RS.main(root, "survey")
    return rc, json.loads(buf.getvalue())


GOOD = {"paid": [(1, 10), (1, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}
WEAK = {"paid": [(1, 5), (1, 3), (1, 7)], "base": [(1, 4), (1, 1), (1, 2)]}


def main():
    # A, B, E
    r = tempfile.mkdtemp()
    build(r, GOOD, WEAK)
    rc, out = run(r)
    tc = out["maps"]["take_cover"]
    want_sd = ((st.variance([10, 11, 12]) + st.variance([2, 3, 4])) / 2) ** 0.5
    check("A", rc == 0 and tc["passes"] and out["passing_maps"] == ["take_cover"]
          and out["next"] == "A/A floor wave on take_cover",
          f"good map passes ({tc['passes']}), next: {out.get('next')}")
    check("B", abs(tc["gap_in_sd"] - 8 / want_sd) < 1e-9 and abs(tc["pooled_within_arm_sd"] - want_sd) < 1e-9,
          f"gap_in_sd {tc['gap_in_sd']:.3f} (want {8 / want_sd:.3f})")
    dl = out["maps"]["defend_the_line"]
    check("B-falsifier", dl["paid_above_base"] == 3 and dl["gap_in_sd"] < 3 and not dl["passes"],
          f"paid wins 3 of 3 but gap {dl['gap_in_sd']:.2f} SDs < 3: fails")
    check("E", tc["paid_vs_base_better"] == [8.0, 8.0, 8.0], f"paid minus base {tc['paid_vs_base_better']}")
    # A falsifier
    r2 = tempfile.mkdtemp()
    # base seed 3 at 61 sits above paid seed 3 (60); the other seeds win by 100
    build(r2, {"paid": [(1, 100), (1, 101), (1, 60)], "base": [(1, 0), (1, 1), (1, 61)]}, WEAK)
    _, o2 = run(r2)
    m2 = o2["maps"]["take_cover"]
    check("A-falsifier", m2["paid_above_base"] == 2 and m2["paid_last_above_first"] == 3 and not m2["passes"]
          and o2["next"].startswith("neither"),
          f"paid above base 2 of 3 (counted {m2['paid_above_base']}): map fails, next is the pixel rung")
    import random
    rng, worst = random.Random(7), 0.0
    for _ in range(20000):
        p_ = [rng.uniform(-50, 50) for _ in range(3)]
        b_ = [rng.uniform(-50, 50) for _ in range(3)]
        if p_[2] <= b_[2]:
            g = RS.read_map({"paid": [{"score_last": x, "score_first": 0} for x in p_],
                             "base": [{"score_last": x, "score_first": 0} for x in b_]})["gap_in_sd"]
            worst = max(worst, g or 0.0)
    check("A'", worst <= 2.31, f"any seed lost: gap_in_sd never above {worst:.3f} (bound 2.31 < 3) over 20,000 draws")
    # C
    r3 = tempfile.mkdtemp()
    build(r3, {"paid": [(20, 10), (20, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}, WEAK)
    _, o3 = run(r3)
    m3 = o3["maps"]["take_cover"]
    check("C", m3["paid_last_above_first"] == 1 and not m3["passes"],
          f"paid falls in 2 of 3 seeds: rises {m3['paid_last_above_first']}, passes {m3['passes']}")
    r3b = tempfile.mkdtemp()
    build(r3b, {"paid": [(20, 10), (1, 11), (1, 12)], "base": [(1, 2), (1, 3), (1, 4)]}, WEAK)
    _, o3b = run(r3b)
    m3b = o3b["maps"]["take_cover"]
    check("C-boundary", m3b["paid_last_above_first"] == 2 and m3b["passes"],
          f"paid rises in exactly 2 of 3: passes ({m3b['passes']})")
    # D
    r4 = tempfile.mkdtemp()
    build(r4, GOOD, WEAK)
    plant(r4, "base", "take_cover", 2, 1, 3, steps=1000)
    plant(r4, "paid", "defend_the_line", 3, 1, 7, streams=(0,))
    rc4, o4 = run(r4)
    check("D", rc4 == 1 and sorted(o4["incomplete"]) == ["base_take_cover_s2", "paid_defend_the_line_s3"]
          and "maps" not in o4, f"incomplete runs named {o4['incomplete']}; falsifier (complete set) rc {rc}")
    # F
    r5 = tempfile.mkdtemp()
    build(r5, GOOD, WEAK)
    d = os.path.join(r5, "rs_paid_take_cover_s1")
    res = json.load(open(os.path.join(d, "tour", "result.json")))
    res["legs"] = []
    json.dump(res, open(os.path.join(d, "tour", "result.json"), "w"))
    with open(os.path.join(r5, "rs_base_defend_the_line_s1", "returns.jsonl"), "a") as f:
        f.write(json.dumps({"stream": 0, "episode": 99, "return": None, "len": 5, "steps": 1}) + "\n")
    rc5, o5 = run(r5)
    flat = RS.read_map({"paid": [{"score_last": 5, "score_first": 1}] * 3, "base": [{"score_last": 2, "score_first": 1}] * 3})
    tie = RS.read_map({"paid": [{"score_last": 2, "score_first": 1}] * 3, "base": [{"score_last": 2, "score_first": 1}] * 3})
    check("F", rc5 == 1 and sorted(o5["incomplete"]) == ["base_defend_the_line_s1", "paid_take_cover_s1"]
          and flat["passes"] and flat["gap_in_sd"] == float("inf") and not tie["passes"],
          f"malformed named {o5['incomplete']}; zero spread: gap>0 passes {flat['passes']}, no gap passes {tie['passes']}")
    print(f"[rung-survey-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
