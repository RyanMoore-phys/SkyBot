"""Contracts for the D0c solidity scorer (tools/devworld/wm_bench_d0c.py; ASS-046 9.7). CPU, synthetic.

A  a just-trained run scores validly on a solidity-only set: the A/A (novel against itself) gives no positive gap, the
   share is a fraction of the 20 pairs, and the plain D0 solidity rates are carried from bench.json
B  FALSIFIER: with the impossible slot set to the novel clip (no violation at all) the share is 0 and nothing passes
C  the command line refuses a set holding any event other than solidity, and refuses to overwrite its output
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools", "devworld")
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import wm_bench as W  # noqa: E402
import wm_bench_d0c as D  # noqa: E402
from _wm_bench_smoke import tiny_data  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    data = tiny_data(rng)
    n = 20
    with tempfile.TemporaryDirectory() as td:
        clips, novel, pos = (os.path.join(td, f) for f in ("c.npz", "n.npz", "p.npz"))
        np.savez(clips, **{k: data[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible",
                                                 "probe_event", "probe_onset")})
        np.savez(novel, probe_possible=data["novel_possible"], probe_impossible=data["novel_impossible"],
                 probe_event=data["novel_event"], probe_onset=data["novel_onset"])
        np.savez(pos, **{f"{sp}_{k}": data[f"{sp}_{k}"] for sp in ("train", "probe") for k in ("x", "col", "vx")})
        run = os.path.join(td, "wmbc_slots_s1")
        ns = types.SimpleNamespace(model="slots", seed=1, clips=clips, novel=novel, pos=pos, steps=2, evals="0",
                                   batch=2, window=20, K=8, lr=3e-4, cpu=True, stream=None, target="colour", out=run)
        assert W.train(ns) == 0
        T = data["probe_possible"].shape[1]
        fr = rng.integers(0, 255, (n, T, 64, 64, 3), dtype=np.uint8)
        imp = fr.copy()
        imp[:, 12:, 20:40, 20:40] = 255 - imp[:, 12:, 20:40, 20:40]
        onset = np.full(n, 12)
        cl = {"possible": fr, "impossible": imp, "onset": onset}
        out = D.score_run(run, cl, "cpu")
        assert out["valid"] and out["trained"]["aa_positive"] == 0 and out["untrained"]["aa_positive"] == 0, out
        assert 0.0 <= out["trained"]["share"] <= 1.0 and out["trained"]["pairs"] == n, out["trained"]
        assert set(out["plain_d0_solidity"]) == {"untrained", "trained"}, out["plain_d0_solidity"]
        print(f"[A] valid read: share {out['trained']['share']}, untrained {out['untrained']['share']}, A/A 0 positive")

        same = D.score_run(run, {"possible": fr, "impossible": fr.copy(), "onset": onset}, "cpu")
        assert same["trained"]["share"] == 0.0 and not same["passes"], same
        print("[B] falsifier: no violation -> share 0, no pass")

        bad = os.path.join(td, "bad.npz")
        np.savez(bad, probe_possible=fr, probe_impossible=imp, probe_event=np.array(["support"] * n), probe_onset=onset)
        good = os.path.join(td, "good.npz")
        np.savez(good, probe_possible=fr, probe_impossible=imp, probe_event=np.array(["solidity"] * n),
                 probe_onset=onset)
        cmd = [sys.executable, os.path.join(TOOLS, "wm_bench_d0c.py"), td, "--prefixes", "wmbc", "--cpu"]
        r = subprocess.run(cmd + ["--clips", bad, "--out", os.path.join(td, "o1.json")], capture_output=True, text=True)
        assert r.returncode != 0, r.stdout
        o2 = os.path.join(td, "o2.json")
        r = subprocess.run(cmd + ["--clips", good, "--out", o2], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res = json.load(open(o2))
        assert res["summary"]["wmbc"]["valid"] == 1 and "verdict_P_D0c" in res, res.get("summary")
        r = subprocess.run(cmd + ["--clips", good, "--out", o2], capture_output=True, text=True)
        assert r.returncode != 0
        print("[C] refuses non-solidity sets and overwriting; writes the summary")
    print("[wm-bench-d0c] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
