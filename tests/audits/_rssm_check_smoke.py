"""Contracts for the latent-only diagnostic's reader (tools/reftest/rssm_check.py; ASS-043 section 8; owner 2026-12-08:
"go ahead with the one-switch diagnostic after the python check"). forced_check.read_run (its own contracts) is replaced by
a stub that returns planted last tenths; what is tested here is the new part: the arch EFFECT check and the reading.

  A  dry: both rssm arms complete with arch "rssm" in every PPO record -> exit 0, arch_effective.
  B  Falsifier: ONE record saying "hybrid" (the switch silently ignored) -> ValueError; an empty probe.jsonl too.
  C  screen: rssm +0.6/+0.5/+0.1 against hybrid ~0 and twin spread 0.128 -> 2 favourable; rssm +0.35 with hybrid +0.30
     is NOT favourable (gap 0.05 < spread); rssm +0.25 is not (below +0.3).
  D  visible: last +0.5 exactly -> exit 1 (bar is strictly above); +0.51 -> exit 0.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_rssm_check_smoke.py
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
import rssm_check as R  # noqa: E402

FAILS = []
LAST = {}


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def stub(directory, budget, seed, replace=False, visible=False):
    return {"last": LAST[Path(directory).name]}, [-1, 1, 1]


R.read_run = stub


def plant(root, name, arch="rssm", records=3, last=0.0):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "probe.jsonl").write_text("".join(json.dumps({"arch": arch, "feat_dim": 9}) + "\n" for _ in range(records)))
    LAST[name] = last
    return d


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = R.main(argv)
    return rc, json.loads(buf.getvalue())


def main():
    r = tempfile.mkdtemp()
    plant(r, "t_vis_lat_fpreplace_rssm_s1"); plant(r, "t_hid_lat_fpreplace_rssm_s1")
    rc, o = run([r, "dry", "--prefix", "t"])
    check("A", rc == 0 and o["arch_effective"] and o["results"][R.HID]["ppo_records"] == 3, "dry passes with arch rssm")

    r = tempfile.mkdtemp()
    d = plant(r, "t_vis_lat_fpreplace_rssm_s1"); plant(r, "t_hid_lat_fpreplace_rssm_s1")
    with open(d / "probe.jsonl", "a") as f:
        f.write(json.dumps({"arch": "hybrid"}) + "\n")
    caught = []
    for bad in ("mixed", "empty"):
        if bad == "empty":
            (d / "probe.jsonl").write_text("")
        try:
            run([r, "dry", "--prefix", "t"])
            caught.append(False)
        except ValueError:
            caught.append(True)
    check("B", caught == [True, True], f"one hybrid record / empty log rejected: {caught}")

    def screen(vals):
        r = tempfile.mkdtemp()
        for s, (rs, hy) in enumerate(vals, start=1):
            plant(r, f"t_hid_lat_fpreplace_rssm_s{s}", last=rs)
            plant(r, f"m1fx_hid_lat_fpreplace_s{s}", arch="hybrid", last=hy)
            plant(r, f"m1fx_hid_lat_s{s}", arch="hybrid", last=0.0)
            plant(r, f"m1fx_hid_lat_aa_s{s + 1000}", arch="hybrid", last=0.128 if s == 2 else 0.05)
        return run([r, "screen", "--prefix", "t"])[1]
    o1 = screen([(0.6, -0.05), (0.5, 0.04), (0.1, 0.01)])
    o2 = screen([(0.35, 0.30), (0.25, -0.2), (0.0, 0.0)])
    check("C", o1["favourable_seeds"] == 2 and o1["spread"] == 0.128 and o2["favourable_seeds"] == 0,
          f"2 favourable ({o1['favourable_seeds']}); gap under spread / below +0.3 not favourable ({o2['favourable_seeds']})")

    rcs = []
    for v in (0.5, 0.51):
        r = tempfile.mkdtemp()
        plant(r, "t_vis_lat_fpreplace_rssm_s1", last=v)
        rcs.append(run([r, "visible", "--prefix", "t"])[0])
    check("D", rcs == [1, 0], f"visible +0.50 -> {rcs[0]}, +0.51 -> {rcs[1]}")
    print(f"[rssm-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
