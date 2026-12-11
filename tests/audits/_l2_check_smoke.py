"""Contracts for the GOV-036 L2 reader (tools/reftest/l2_check.py; owner 2026-12-10: "Follow through with the L0-L4
plan"). forced_check.read_run (its own contracts) is replaced by a stub returning planted last tenths; tested here: the
memory EFFECT check and the reading.

  A  visible: memory lstm with chunks in every record, last +0.51 -> exit 0; last +0.50 -> exit 1 (bar strictly above).
  B  Falsifier: ONE record with memory "none" (the switch silently ignored), a record with mem_chunks 0, or an empty
     probe.jsonl -> ValueError.
  C  screen: hidden +0.9 / +0.6 / +0.1 -> 2 favourable, PASS; +0.9 / +0.5 / +0.2 -> 1, FAIL (+0.50 is not above the bar).

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_l2_check_smoke.py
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
import l2_check as L  # noqa: E402

FAILS = []
LAST = {}


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def stub(directory, budget, seed, replace=False, visible=False):
    return {"last": LAST[Path(directory).name], "first": 0.0}, [-1, 1]


L.read_run = stub


def plant(root, name, last=0.0, memory="lstm", chunks=86, records=3):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {"arch": "hybrid", "memory": memory, "mem_chunks": chunks}
    (d / "probe.jsonl").write_text("".join(json.dumps(rec) + "\n" for _ in range(records)))
    LAST[name] = last
    return d


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = L.main(argv)
    return rc, json.loads(buf.getvalue())


def main():
    rcs = []
    for v in (0.51, 0.5):
        r = tempfile.mkdtemp()
        plant(r, "t_vis_lat_lstm_s1", last=v)
        rcs.append(run([r, "visible", "--prefix", "t"])[0])
    check("A", rcs == [0, 1], f"visible +0.51 -> {rcs[0]}, +0.50 -> {rcs[1]}")

    caught = []
    for bad in ("none", "nochunks", "empty"):
        r = tempfile.mkdtemp()
        d = plant(r, "t_vis_lat_lstm_s1", last=0.9)
        with open(d / "probe.jsonl", "a") as f:
            if bad == "none":
                f.write(json.dumps({"arch": "hybrid", "memory": "none"}) + "\n")
            elif bad == "nochunks":
                f.write(json.dumps({"arch": "hybrid", "memory": "lstm", "mem_chunks": 0}) + "\n")
        if bad == "empty":
            (d / "probe.jsonl").write_text("")
        try:
            run([r, "visible", "--prefix", "t"])
            caught.append(False)
        except ValueError:
            caught.append(True)
    check("B", caught == [True, True, True], f"memory none / no chunks / empty log rejected: {caught}")

    def screen(vals):
        r = tempfile.mkdtemp()
        for s, v in enumerate(vals, start=1):
            plant(r, f"t_hid_lat_lstm_s{s}", last=v)
        return run([r, "screen", "--prefix", "t"])[1]
    o1, o2 = screen([0.9, 0.6, 0.1]), screen([0.9, 0.5, 0.2])
    check("C", o1["favourable_seeds"] == 2 and o1["verdict"] == "PASS" and o2["favourable_seeds"] == 1
          and o2["verdict"] == "FAIL", f"{o1['favourable_seeds']} -> {o1['verdict']}; {o2['favourable_seeds']} -> {o2['verdict']}")
    print(f"[l2-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
