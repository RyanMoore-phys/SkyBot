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


def build_control(probe_per_event: int, control: str, events=None):
    """D0b (ASS-045): a PROBE-ONLY clip set for the novel events, the same held-out seeds as D0's pairs.
    control "novel": the possible slot holds the NOVEL clip, the impossible slot the impossible one (the probe's gap is
      then impossible minus novel); onset = the impossible clip's, and the novel clip must share it.
    events: default V.NOVEL_EVENTS (D0b); D0c (ASS-046 9.7) passes V.D0C_EVENTS.
    control "aa": the novel clip in BOTH slots (an A/A: any gap is the probe's own noise)."""
    pp, pi, pe, po = [], [], [], []
    events = tuple(events or V.NOVEL_EVENTS)
    for ev in events:
        for i in range(probe_per_event):
            seed = PROBE_SEED0 + i
            nov, imp = V.make_clip(ev, "novel", seed), V.make_clip(ev, "impossible", seed)
            if imp["onset"] is None or nov["onset"] != imp["onset"]:
                raise RuntimeError(f"{ev} seed {seed}: novel onset {nov['onset']} vs impossible {imp['onset']}")
            pp.append(nov["frames"])
            pi.append(nov["frames"] if control == "aa" else imp["frames"])
            pe.append(ev)
            po.append(int(imp["onset"]))
    meta = {"control": control, "events": list(events), "probe_per_event": probe_per_event,
            "probe_seed0": PROBE_SEED0, "slots": ({"possible": "novel", "impossible": "novel"} if control == "aa"
                                                    else {"possible": "novel", "impossible": "impossible"}),
            "T": V.T, "size": V.SIZE, "dt": V.DT, "frame_steps": V.FRAME_STEPS, "camera": "eyes (first person)"}
    return {"probe_possible": np.stack(pp), "probe_impossible": np.stack(pi), "probe_event": np.array(pe),
            "probe_onset": np.array(po, np.int64), "meta": np.array(json.dumps(meta))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=100)
    ap.add_argument("--probe", type=int, default=20)
    ap.add_argument("--control", choices=("novel", "aa"), default=None,
                    help="D0b: a probe-only control set (ASS-045); omit for D0's set")
    ap.add_argument("--events", default=None, help="with --control: comma-separated events (default: D0b's three; "
                    "D0c: solidity)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: never overwrite a clip set")
    if a.control:
        data = build_control(a.probe, a.control, a.events.split(",") if a.events else None)
        np.savez_compressed(a.out, **data)
        print(json.dumps({"out": a.out, "control": a.control, "probe_pairs": int(len(data["probe_event"])),
                          "bytes": os.path.getsize(a.out)}))
        return 0
    data = build(a.train, a.probe)
    np.savez_compressed(a.out, **data)
    print(json.dumps({"out": a.out, "train": int(len(data["train_frames"])), "probe_pairs": int(len(data["probe_event"])),
                      "bytes": os.path.getsize(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
