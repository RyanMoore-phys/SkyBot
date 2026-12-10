"""Contracts for the LSTM-reference reader (tools/reftest/lstm_ref_check.py; ASS-043 section 9; owner 2026-12-10: "yes, go
ahead with the LSTM reference after 3.15"), on synthetic run folders shaped as ppo_ref.py writes them.

  A  Controls pass and 2 of 3 hidden seeds end above +0.5: verdict LEARNS, hidden_learned 2.
  B  Falsifier for the leak guard: the no-memory control ending at +0.6 makes the wave INVALID, whatever the hidden runs do.
  C  Only 1 of 3 hidden seeds above +0.5 (controls fine): DOES NOT LEARN.
  D  A run whose summary names the wrong memory (a feed-forward run under an LSTM name) or too few frames makes the wave
     incomplete (exit 1), never a verdict.
  E  The matched-budget mean reads trials 4,915-5,460 exactly (a run that is +1 there and -1 elsewhere reads +1.0).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_lstm_ref_check_smoke.py
"""
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "reftest"))
import lstm_ref_check as L  # noqa: E402

FAILS = []
N = 32768


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def write(root, name, memory, last, frames=L.FRAMES, matched=None):
    d = Path(root) / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"memory": memory, "steps": frames}))
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timesteps", "return"])
        for i in range(N):
            if matched is not None:
                r = matched if L.MATCHED[0] <= i < L.MATCHED[1] else -1.0
            else:
                r = last if i >= N - N // 10 else 0.0
            w.writerow((6 * (i + 1), r))


def wave(root, hid=(0.9, 0.9, 0.0), vis=0.95, none=0.0):
    for s, v in zip((1, 2, 3), hid):
        write(root, f"ppo_lstm_hid_s{s}", "lstm", v)
    write(root, "ppo_lstm_vis_s1", "lstm", vis)
    write(root, "ppo_stack_hid_s1", "stack", none)


with tempfile.TemporaryDirectory() as r:
    wave(r)
    o = L.score(Path(r))
check("A", o.get("verdict") == "LEARNS" and o.get("hidden_learned") == 2, f"2 of 3 with good controls: {o.get('verdict')}")

with tempfile.TemporaryDirectory() as r:
    wave(r, hid=(0.9, 0.9, 0.9), none=0.6)
    o = L.score(Path(r))
check("B", o.get("verdict") == "INVALID (controls)", f"a leaking no-memory control: {o.get('verdict')}")

with tempfile.TemporaryDirectory() as r:
    wave(r, hid=(0.9, 0.1, -0.1))
    o = L.score(Path(r))
check("C", o.get("verdict") == "DOES NOT LEARN", f"1 of 3: {o.get('verdict')}")

with tempfile.TemporaryDirectory() as r:
    wave(r)
    (Path(r) / "ppo_lstm_hid_s2" / "summary.json").write_text(json.dumps({"memory": "none", "steps": L.FRAMES}))
    o1 = L.score(Path(r))
    rc = L.main([r])
with tempfile.TemporaryDirectory() as r:
    wave(r)
    (Path(r) / "ppo_lstm_vis_s1" / "summary.json").write_text(json.dumps({"memory": "lstm", "steps": 1000}))
    o2 = L.score(Path(r))
check("D", not o1["complete"] and "verdict" not in o1 and rc == 1 and not o2["complete"],
      f"wrong memory / short run -> incomplete ({o1['missing']}, {o2['missing']})")

with tempfile.TemporaryDirectory() as r:
    wave(r)
    import shutil
    shutil.rmtree(Path(r) / "ppo_lstm_hid_s3")
    write(r, "ppo_lstm_hid_s3", "lstm", 0.0, matched=1.0)
    o = L.score(Path(r))
check("E", o["runs"]["hid3"]["matched"] == 1.0, f"matched window reads {o['runs']['hid3']['matched']}")

print(f"[lstm_ref_check] {'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
