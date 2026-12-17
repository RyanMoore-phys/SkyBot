"""Contracts for the gap-size permanence re-read (tools/devworld/wm_bench_reread.py; ASS-046 section 8.2). CPU, synthetic.

A  exact ties (identical surprise) give 0 positive gaps and do not pass
B  consistent but TINY gaps (rel < 0.10) do not pass, although the old share rule reads 1.00 (falsifier of the old rule)
C  consistent and large gaps pass; 14 of 20 positive does not
D  a saved model reloads: the re-read of a just-trained run is valid (A/A all ties; shares match its own final readout),
   and the untrained rebuild of the same seed equals the model train() starts from
E  a run trained with --target motion is rebuilt with that target (trained and untrained) and re-reads validly
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "devworld"))
sys.path.insert(0, HERE)
import wm_bench as W  # noqa: E402
import wm_bench_reread as R  # noqa: E402
import torch  # noqa: E402
from _wm_bench_smoke import tiny_data  # noqa: E402


def pairs(gaps, base=1.0):
    n = len(gaps)
    nov = np.full((n, 40), base)
    imp = nov + np.asarray(gaps)[:, None]
    return nov, imp, np.full(n, 15), np.array(["permanence"] * n)


def main() -> int:
    nov, imp, on, ev = pairs(np.zeros(20))
    r = R.permanence_gap(nov, imp, on, ev)
    assert r["positive"] == 0 and not r["passes"], r
    print("[A] exact ties: 0 positive, no pass")

    nov, imp, on, ev = pairs(np.full(20, 1e-4))
    r = R.permanence_gap(nov, imp, on, ev)
    old = W.voe_rates(nov, imp, on, ev)["permanence"]
    assert old == 1.0 and r["positive"] == 20 and not r["passes"], (old, r)
    print(f"[B] tiny consistent gaps: old share {old}, new rule rel {r['rel']} -> no pass (falsifier)")

    nov, imp, on, ev = pairs(np.full(20, 0.5))
    assert R.permanence_gap(nov, imp, on, ev)["passes"]
    g = np.full(20, 0.5)
    g[:6] = -0.01
    nov, imp, on, ev = pairs(g)
    r = R.permanence_gap(nov, imp, on, ev)
    assert r["positive"] == 14 and not r["passes"], r
    print("[C] large consistent gaps pass; 14 of 20 positive does not")

    rng = np.random.default_rng(0)
    data = tiny_data(rng)
    with tempfile.TemporaryDirectory() as td:
        clips, novel, pos = (os.path.join(td, n) for n in ("c.npz", "n.npz", "p.npz"))
        np.savez(clips, **{k: data[k] for k in ("train_frames", "train_event", "probe_possible", "probe_impossible",
                                                 "probe_event", "probe_onset")})
        np.savez(novel, probe_possible=data["novel_possible"], probe_impossible=data["novel_impossible"],
                 probe_event=data["novel_event"], probe_onset=data["novel_onset"])
        np.savez(pos, **{f"{sp}_{k}": data[f"{sp}_{k}"] for sp in ("train", "probe") for k in ("x", "col", "vx")})
        run = os.path.join(td, "wmbt_slots_s1")
        ns = types.SimpleNamespace(model="slots", seed=1, clips=clips, novel=novel, pos=pos, steps=2, evals="0", batch=2,
                                   window=20, K=8, lr=3e-4, cpu=True, stream=None, target="colour", out=run)
        assert W.train(ns) == 0
        b = np.load(novel)
        nv = {"novel_possible": b["probe_possible"], "novel_impossible": b["probe_impossible"],
              "novel_event": b["probe_event"], "novel_onset": b["probe_onset"]}
        out = R.reread_run(run, nv, "cpu")
        assert out["instrument"]["A/A gives no positive gap"], out["instrument"]
        assert out["instrument"]["support/gravity shares match the run's final readout within 0.05"], \
            (out["trained"]["shares"], out["run_final_shares"])
        torch.manual_seed(1)
        a_ = W.build("slots")
        torch.manual_seed(1)
        b_ = W.build("slots")
        assert all(torch.equal(x, y) for x, y in zip(a_.state_dict().values(), b_.state_dict().values()))
        print("[D] saved run re-reads validly; the untrained rebuild is repeatable from the seed")
        # E: a motion-target run is rebuilt with its own target (ASS-046 section 9)
        run_m = os.path.join(td, "wmbt_slots_m_s1")
        ns.target, ns.out = "motion", run_m
        assert W.train(ns) == 0
        asked, real = [], W.build

        def spy(kind, **kw):
            asked.append(kw.get("target", "colour"))
            return real(kind, **kw)
        W.build = spy
        try:
            out_m = R.reread_run(run_m, nv, "cpu")
            R.reread_run(run, nv, "cpu")
        finally:
            W.build = real
        assert asked == ["motion", "motion", "colour", "colour"], asked
        assert out_m["valid"], out_m["instrument"]
        print("[E] a motion-target run is rebuilt (trained and untrained) with its recorded target and re-reads validly")
    print("[_wm_bench_reread_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
