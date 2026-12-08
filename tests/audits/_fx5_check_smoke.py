"""Contracts for the 5-seed confirmation reader (tools/reftest/fx5_check.py; RES-019 section 8.4; owner 2026-12-07:
"go ahead with the 5-seed confirmation of the fix").

  A  5 of 5 seeds pass and posctl passes -> confirmed; the reference's basic mean in the last 10 % is read.
  B  Exactly 4 of 5 pass (seed 3 loses the maze after learning it) -> still confirmed; seed 3 fails on C1 alone.
  C  Falsifiers: 3 of 5 pass -> NOT confirmed; 5 of 5 but posctl fails -> NOT confirmed; one seed whose basic ends at
     -80 fails on C2 alone.
  D  A missing seed makes the reading incomplete (exit 1).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_fx5_check_smoke.py
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import fx5_check as F  # noqa: E402

FAILS = []
GOOD_MAZE = [-0.2] * 10 + [0.9] * 90
LOST = [-0.2] * 10 + [0.9] * 60 + [0.1] * 30


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def log(path, values):
    path.write_text("".join(json.dumps({"stream": i % 2, "episode": i // 2 + 1, "return": v}) + "\n"
                            for i, v in enumerate(values)))


def plant(root, bad=None, posctl=True, missing=None):
    """bad: {seed: {"maze_a"|"basic"|"maze_b": values}} overrides."""
    R = Path(root)
    for s in range(1, 6):
        if s == missing:
            continue
        run = R / f"fx5_tour_s{s}"
        run.mkdir(parents=True)
        legs = {"maze_a": GOOD_MAZE, "basic": [-200.0] * 30 + [40.0] * 70, "maze_b": [0.6] * 100}
        legs.update((bad or {}).get(s, {}))
        for k, v in legs.items():
            log(run / f"returns_{k}.jsonl", v)
    p = R / "posctl_fx_20261207b_code_s1"
    p.mkdir()
    (p / "posctl.json").write_text(json.dumps({"pass": posctl, "last_tenth": 70.0 if posctl else -90.0}))
    rb = R / "ppo_ref_basic_s1"
    rb.mkdir()
    (rb / "episodes.csv").write_text("timesteps,return\n8000,-150\n30000,40\n32000,60\n33000,90\n")


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = F.main(root)
    return rc, json.loads(buf.getvalue())


def main():
    r = tempfile.mkdtemp(); plant(r)
    rc, o = run(r)
    check("A", rc == 0 and o["fix_confirmed"] and o["passing_seeds"] == 5 and o["reference_basic_at_budget"] == [50.0],
          f"5 of 5: confirmed {o['fix_confirmed']}, reference {o['reference_basic_at_budget']}")
    r = tempfile.mkdtemp(); plant(r, bad={3: {"maze_a": LOST}})
    rc, o = run(r)
    s3 = o["seeds"]["3"]
    check("B", rc == 0 and o["fix_confirmed"] and o["passing_seeds"] == 4 and not s3["C1"] and s3["C2"] and s3["C3"],
          f"4 of 5 confirmed; seed 3 C1/C2/C3 {s3['C1']}/{s3['C2']}/{s3['C3']}")
    r1 = tempfile.mkdtemp(); plant(r1, bad={2: {"maze_b": [0.3] * 100}, 4: {"maze_a": LOST}})
    rc1, o1 = run(r1)
    r2 = tempfile.mkdtemp(); plant(r2, posctl=False)
    rc2, o2 = run(r2)
    r3 = tempfile.mkdtemp(); plant(r3, bad={5: {"basic": [-80.0] * 100}})
    rc3, o3 = run(r3)
    s5 = o3["seeds"]["5"]
    check("C", rc1 == 0 and not o1["fix_confirmed"] and o1["passing_seeds"] == 3
          and rc2 == 0 and not o2["fix_confirmed"]
          and s5["C1"] and not s5["C2"] and s5["C3"] and not s5["pass"],
          f"3 of 5 -> {o1['fix_confirmed']}; posctl fail -> {o2['fix_confirmed']}; basic -80 fails C2 only")
    r4 = tempfile.mkdtemp(); plant(r4, missing=4)
    rc4, o4 = run(r4)
    check("D", rc4 == 1 and not o4["complete"], "a missing seed is incomplete")
    print(f"[fx5-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
