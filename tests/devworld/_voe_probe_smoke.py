"""Contracts for D0's surprise probe scoring (tools/devworld/voe_probe.py; GOV-035 stage D0; owner 2026-12-06: "keep
building D0"). The pure functions only; the probe on a real kept brain is exercised by the D0 dry run on `main` (ASS-044).

  A  kl_categorical: equal logits give 0; one 2-class group with q = (0.9, 0.1), p = (0.5, 0.5) gives
     0.9 ln 1.8 + 0.1 ln 0.2 = 0.3681 nats; two groups sum. Falsifier: KL(p || q) is a different number (0.5108).
  B  pair_gap: the window starts AT the onset and spans `window` frames; the pre-onset gap covers frames 1..onset-1
     and is None for onset 1.
  C  pixel_change: 0 for a still clip, frame 0 is 0, a single changed frame shows up at that index only.
  D  summarise: per-event and overall VoE rate (share of positive gaps), mean gap, pre-onset gap, pixel rate.

Run:
    PYTHONPATH=. ./venv/bin/python tests/devworld/_voe_probe_smoke.py
"""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "devworld"))
import voe_probe as P  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def main():
    z = torch.zeros(1, 4)
    q = torch.log(torch.tensor([[0.9, 0.1]]))
    p = torch.log(torch.tensor([[0.5, 0.5]]))
    one = P.kl_categorical(q, p, 1, 2)
    two = P.kl_categorical(torch.cat([q, q], 1), torch.cat([p, p], 1), 2, 2)
    want = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    rev = P.kl_categorical(p, q, 1, 2)
    check("A", abs(P.kl_categorical(z, z, 2, 2)) < 1e-9 and abs(one - want) < 1e-5 and abs(two - 2 * want) < 1e-5
          and abs(rev - 0.5108) < 1e-3 and abs(rev - one) > 0.1,
          f"0 for equal; {one:.4f} vs hand {want:.4f}; two groups {two:.4f}; reversed {rev:.4f}")

    sp = np.zeros(40)
    si = np.zeros(40)
    si[15:25] = 1.0          # the impossible clip surprises over frames 15-24
    si[5] = 0.5              # and once before the onset
    gap, pre = P.pair_gap(sp, si, 15, 10)
    gap2, pre2 = P.pair_gap(sp, si, 1, 10)
    check("B", abs(gap - 1.0) < 1e-9 and abs(pre - 0.5 / 14) < 1e-9 and pre2 is None and abs(gap2 - 0.05) < 1e-9,
          f"window gap {gap}, pre-onset gap {pre:.4f}; onset 1: pre {pre2}, gap {gap2}")

    still = np.zeros((40, 8, 8, 3), np.uint8)
    moved = still.copy()
    moved[7] = 10
    pc_s, pc_m = P.pixel_change(still), P.pixel_change(moved)
    check("C", pc_s.sum() == 0 and pc_m[0] == 0 and pc_m[7] == 10 and pc_m[8] == 10 and pc_m[6] == 0 and pc_m[9] == 0,
          f"still clip {pc_s.sum()}; one changed frame shows at its two edges {pc_m[6:10].tolist()}")

    rows = [{"event": "a", "gap": 1.0, "pre": 0.0, "pix_gap": -1}, {"event": "a", "gap": -1.0, "pre": None, "pix_gap": 1},
            {"event": "b", "gap": 2.0, "pre": None, "pix_gap": 1}]
    s = P.summarise(rows)
    check("D", s["a"]["voe_rate"] == 0.5 and s["b"]["voe_rate"] == 1.0 and abs(s["all"]["voe_rate"] - 0.667) < 1e-9
          and s["all"]["mean_gap"] == round(2 / 3, 4) and s["a"]["pre_onset_gap"] == 0.0 and s["b"]["pre_onset_gap"] is None
          and s["all"]["pixel_voe_rate"] == 0.667,
          f"summary {s}")
    print(f"[voe-probe] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
