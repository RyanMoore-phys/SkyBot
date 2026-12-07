"""Contracts for the fix check's reader (tools/reftest/fx_check.py; RES-019 section 8; owner 2026-12-07: "Please fix
SkyBot first. After you have fixed it, please confirm there are no more issues with the learning").

  A  All four checks hold on planted logs (maze learned and kept, basic above -50, maze relearned, posctl pass) -> no
     learning issue found; the reference's basic mean in decisions 7,372-8,192 is read.
  B  Falsifiers, each on its own: the maze learned then lost (a later tenth back below +0.5) fails C1; basic at -80
     fails C2; the second maze ending at +0.3 fails C3; posctl "pass" false fails C4. Each leaves the verdict false.
  C  Held-out random-play rows at the head of a log are dropped before the tenths (the trained-rows rule).
  D  A missing log makes the reading incomplete (exit 1).
  E  RES-019 8.2 re-run: --tour/--posctl name other folders and --decisions 32768 moves the reference window to
     29,490-32,768; the 8,192 folders are not read (falsifier: the default names on the same root find nothing).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_fx_check_smoke.py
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
import fx_check as F  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def log(path, values, heldout=0):
    rows = [{"stream": 0, "episode": i + 1, "return": -1.0} for i in range(heldout)]
    for i, v in enumerate(values):
        rows.append({"stream": i % 2, "episode": i // 2 + 1, "return": v})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def plant(root, maze_a=None, basic=None, maze_b=None, posctl=True, heldout=0, missing=None,
          tour="fx_tour_s1", pname="posctl_fx_20261207_code_s1"):
    R = Path(root)
    run = R / tour
    run.mkdir(parents=True, exist_ok=True)
    good_maze = [-0.2] * 10 + [0.9] * 90
    for k, v in (("maze_a", maze_a or good_maze), ("basic", basic or [-200.0] * 30 + [40.0] * 70),
                 ("maze_b", maze_b or [0.6] * 100)):
        if k != missing:
            log(run / f"returns_{k}.jsonl", v, heldout)
    p = R / pname
    p.mkdir(parents=True, exist_ok=True)
    (p / "posctl.json").write_text(json.dumps({"pass": posctl, "last_tenth": 60.0}))
    rb = R / "ppo_ref_basic_s1"
    rb.mkdir(parents=True, exist_ok=True)
    (rb / "episodes.csv").write_text("timesteps,return\n7400,-100\n8000,-50\n9000,80\n30000,60\n33000,90\n")


def run(root, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = F.main(root, *args)
    return rc, json.loads(buf.getvalue())


def main():
    r = tempfile.mkdtemp(); plant(r)
    rc, o = run(r)
    check("A", rc == 0 and o["no_learning_issue_found"] and o["reference_basic_at_8192"] == [-75.0],
          f"all hold: {o['no_learning_issue_found']}; reference basic at 8k {o['reference_basic_at_8192']}")
    lost = [-0.2] * 10 + [0.9] * 60 + [0.1] * 30
    f = {}
    for name, kw, key in (("lost", {"maze_a": lost}, "C1_maze_learns_and_keeps"),
                          ("basic_-80", {"basic": [-80.0] * 100}, "C2_basic_learns_after_maze"),
                          ("relearn_0.3", {"maze_b": [0.3] * 100}, "C3_maze_relearned"),
                          ("posctl_fail", {"posctl": False}, "C4_posctl_pass")):
        rr = tempfile.mkdtemp(); plant(rr, **kw)
        rc_, o_ = run(rr)
        f[name] = (rc_ == 0 and not o_[key] and not o_["no_learning_issue_found"])
    check("B", all(f.values()), f"each falsifier fails its check and the verdict: {f}")
    r3 = tempfile.mkdtemp(); plant(r3, maze_a=[0.9] * 100, heldout=5)
    rc3, o3 = run(r3)
    check("C", rc3 == 0 and o3["maze_a_tenths"][0] == 0.9, f"held-out rows dropped: first tenth {o3['maze_a_tenths'][0]}")
    r4 = tempfile.mkdtemp(); plant(r4, missing="basic")
    rc4, o4 = run(r4)
    check("D", rc4 == 1 and not o4["complete"], "a missing log is incomplete")
    r5 = tempfile.mkdtemp(); plant(r5, tour="fx_tour32k_s1", pname="posctl32k")
    rc5, o5 = run(r5, "fx_tour32k_s1", "posctl32k", 32768)
    rc5f, _ = run(r5)
    check("E", rc5 == 0 and o5["no_learning_issue_found"] and o5["reference_window"] == [29490, 32768]
          and o5["reference_basic_at_budget"] == [60.0] and rc5f == 1,
          f"named folders and 32k window: {o5.get('reference_window')} {o5.get('reference_basic_at_budget')}; defaults rc {rc5f}")
    print(f"[fx-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
