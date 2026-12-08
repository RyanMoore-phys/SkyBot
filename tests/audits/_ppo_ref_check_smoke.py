"""Contracts for GOV-034 rung R0's reader (tools/reftest/ppo_ref_check.py; owner 2026-12-06: "Use benchmarks using a known
cheap model for comparison to make sure our learning is on the right track not broken").

  A  Planted runs that meet both bars (maze last tenth > +0.5 and basic 90k-100k mean > +50, 2 of 3 each) validate the
     reference; the SB3 runs are read for comparison only (their absence does not block).
  B  Falsifiers, each on its own: basic at +40 in two seeds; maze at +0.5 exactly in two seeds (not above); a run whose
     summary stops short of its budget (incomplete, exit 1, not validated).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_ppo_ref_check_smoke.py
"""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import ppo_ref_check as C  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, maze_last=(1.0, 1.0, 1.0), basic=(80.0, 80.0, 80.0), short=None):
    for s in (1, 2, 3):
        for kind, steps in (("maze", C.MAZE_STEPS), ("basic", C.BASIC_STEPS)):
            d = Path(root) / f"ppo_ref_{kind}_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            n = steps - (1000 if short == (kind, s) else 0)
            (d / "summary.json").write_text(json.dumps({"steps": n}))
            with open(d / "episodes.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["timesteps", "return"])
                if kind == "maze":
                    for t in range(steps):
                        w.writerow((t + 1, maze_last[s - 1] if t >= steps - steps // 10 else -1.0))
                else:
                    for t in range(0, steps, 100):
                        w.writerow((t + 100, basic[s - 1] if t >= 90000 else -100.0))


def run(root):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = C.main(root)
    return rc, json.loads(buf.getvalue())


def main():
    r = tempfile.mkdtemp(); plant(r)
    rc, o = run(r)
    check("A", rc == 0 and o["validated"] and o["maze_passing"] == 3 and o["basic_passing"] == 3,
          f"validated {o['validated']} (maze {o['maze_passing']}, basic {o['basic_passing']}; SB3 absent is fine)")
    f = {}
    for name, kw in (("basic_40", {"basic": (40.0, 40.0, 80.0)}), ("maze_0.5", {"maze_last": (0.5, 0.5, 1.0)}),
                     ("short", {"short": ("basic", 2)})):
        rr = tempfile.mkdtemp(); plant(rr, **kw)
        f[name] = run(rr)
    check("B", f["basic_40"][0] == 0 and not f["basic_40"][1]["validated"]
          and f["maze_0.5"][0] == 0 and not f["maze_0.5"][1]["validated"]
          and f["short"][0] == 1 and not f["short"][1]["validated"],
          f"basic +40 x2 validated {f['basic_40'][1]['validated']}; maze +0.5 x2 {f['maze_0.5'][1]['validated']}; "
          f"short run rc {f['short'][0]}")
    print(f"[ppo-ref-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
