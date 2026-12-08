"""Render D0's clip set ONCE and save it (GOV-035 stage D0; owner 2026-12-06: "keep building D0").

MuJoCo's EGL renderer is not bit-exact (at most 1 level in about 8 of 12,288 values per frame; GOV-035 section 3.4), so
every run must read the same saved clips rather than re-render them.

    TRAIN  possible clips only (what SkyBot watches): N per event, seeds TRAIN_SEED0 + i
    PROBE  matched pairs (possible and impossible), held out: M per event, seeds PROBE_SEED0 + i (never watched)

Output: one compressed .npz:
- `train_frames` [N*5, 40, 64, 64, 3] uint8, `train_event` [N*5] str;
- `probe_possible` and `probe_impossible` [M*5, 40, 64, 64, 3] uint8, `probe_event` [M*5] str, `probe_onset` [M*5] int;
- `meta`: JSON (counts, seeds, events, generator constants).

Run (on main): MUJOCO_GL=egl PYTHONPATH=tools/devworld:<pylib_bench> python make_voe_dataset.py OUT.npz --train 100 --probe 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voe_scenes as V  # noqa: E402

TRAIN_SEED0, PROBE_SEED0 = 100000, 900000


def build(train_per_event: int, probe_per_event: int):
    tf, te, pp, pi, pe, po = [], [], [], [], [], []
    for ev in V.EVENTS:
        for i in range(train_per_event):
            c = V.make_clip(ev, "possible", TRAIN_SEED0 + i)
            tf.append(c["frames"])
            te.append(ev)
        for i in range(probe_per_event):
            a, b = V.make_pair(ev, PROBE_SEED0 + i)
            if a["onset"] is None or a["onset"] != b["onset"]:
                raise RuntimeError(f"{ev} pair {i}: onset {a['onset']} vs {b['onset']}")
            pp.append(a["frames"])
            pi.append(b["frames"])
            pe.append(ev)
            po.append(int(a["onset"]))
    meta = {"events": list(V.EVENTS), "train_per_event": train_per_event, "probe_per_event": probe_per_event,
            "train_seed0": TRAIN_SEED0, "probe_seed0": PROBE_SEED0, "T": V.T, "size": V.SIZE, "dt": V.DT,
            "frame_steps": V.FRAME_STEPS, "camera": "eyes (first person)"}
    return {"train_frames": np.stack(tf), "train_event": np.array(te), "probe_possible": np.stack(pp),
            "probe_impossible": np.stack(pi), "probe_event": np.array(pe), "probe_onset": np.array(po, np.int64),
            "meta": np.array(json.dumps(meta))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=100)
    ap.add_argument("--probe", type=int, default=20)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: never overwrite a clip set")
    data = build(a.train, a.probe)
    np.savez_compressed(a.out, **data)
    print(json.dumps({"out": a.out, "train": int(len(data["train_frames"])), "probe_pairs": int(len(data["probe_event"])),
                      "bytes": os.path.getsize(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
