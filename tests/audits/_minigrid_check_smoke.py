"""Contracts for tools/reftest/minigrid_check.py (GOV-036 L5a reader), on synthetic run folders shaped as ppo_ref writes them.

  A  lstm learns (last tenth 1.0) in 3 of 3, none at chance (0.5): complete, valid, LEARNS, first learned tenth found
  B  FALSIFIER: a `none` run at 0.9 (the cue leaks) makes the reading INVALID, whatever lstm does
  C  lstm learns in 1 of 3: DOES NOT LEARN
  D  a run short of the registered steps, or with the wrong memory, is incomplete: exit 1
  E  success is return > 0: a run whose episodes all return 0 scores 0.0 (MiniGrid pays 0 on the wrong object)
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "reftest"))
import minigrid_check as mc  # noqa: E402

STEPS = 1000


def make(root: Path, name: str, memory: str, rates, steps=STEPS, per=50):
    d = root / name
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"memory": memory, "steps": steps}))
    with open(d / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timesteps", "return"])
        t = 0
        for rate in rates:
            k = round(rate * per)
            for i in range(per):
                t += 10
                w.writerow((t, 0.7 if i < k else 0.0))


def run(root: Path, steps=STEPS):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mc.main([str(root), "--prefix", "t", "--steps", str(steps)])
    return rc, json.loads(buf.getvalue())


def build(root, lstm_last, none_last):
    for s, last in enumerate(lstm_last, 1):
        make(root, f"t_lstm_s{s}", "lstm", [0.5] * 5 + [0.8, 0.9, 1.0, 1.0, last])
    for s, last in enumerate(none_last, 1):
        make(root, f"t_none_s{s}", "none", [0.5] * 9 + [last])


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp) / "a"
        build(r, [1.0, 1.0, 1.0], [0.5, 0.5, 0.5])
        rc, o = run(r)
        assert rc == 0 and o["valid"] and o["verdict"] == "LEARNS" and o["lstm_learned"] == 3, o
        assert o["lstm"]["1"]["first_learned_tenth"] == 6 and o["lstm"]["1"]["learned_by_step"] == 3500, o["lstm"]["1"]
        print("[A] learns 3 of 3, none at chance: LEARNS: PASS")

        r = Path(tmp) / "b"
        build(r, [1.0, 1.0, 1.0], [0.5, 0.9, 0.5])
        rc, o = run(r)
        assert rc == 0 and not o["valid"] and o["verdict"] == "INVALID", o
        print("[B] falsifier: a leaking none run makes it INVALID: PASS")

        r = Path(tmp) / "c"
        build(r, [1.0, 0.6, 0.5], [0.5, 0.5, 0.5])
        rc, o = run(r)
        assert rc == 0 and o["verdict"] == "DOES NOT LEARN" and o["lstm_learned"] == 1, o
        print("[C] 1 of 3: DOES NOT LEARN: PASS")

        rc, o = run(Path(tmp) / "a", steps=STEPS + 1)
        assert rc == 1 and not o["complete"], o
        r = Path(tmp) / "d"
        build(r, [1.0, 1.0, 1.0], [0.5, 0.5, 0.5])
        (r / "t_none_s2" / "summary.json").write_text(json.dumps({"memory": "lstm", "steps": STEPS}))
        rc, o = run(r)
        assert rc == 1 and "wrong memory" in o["error"], o
        print("[D] short or mislabelled run: incomplete, exit 1: PASS")

        r = Path(tmp) / "e"
        make(r, "z", "none", [0.0] * 10)
        assert mc.read_run(r / "z", "none", STEPS)["last"] == 0.0
        print("[E] return 0 is a failure: PASS")

        # F: ppo_ref's memory-less summary has NO "memory" key (dry run 685, 2026-12-15): absent reads as none, and an
        # absent key is still refused where lstm is expected
        (r / "z" / "summary.json").write_text(json.dumps({"steps": STEPS}))
        assert mc.read_run(r / "z", "none", STEPS)["last"] == 0.0
        try:
            mc.read_run(r / "z", "lstm", STEPS)
            raise AssertionError("a memory-less summary was accepted as lstm")
        except ValueError:
            pass
        print("[F] absent memory key = none, never lstm: PASS")
    print("[minigrid-check] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
