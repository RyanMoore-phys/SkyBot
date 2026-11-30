#!/usr/bin/env python3
"""Cut a FIXED evaluation frame set out of one saved replay buffer (GOV-027 section 4, block C; owner, 2026-11-09: "Build all
four node2 blocks and queue them").

The daily snapshot battery (tools/snapshot_battery.py) scores every day's world model on the SAME frames, so a change from one
day to the next is the brain's, not the data's. The frames come from another brain's saved replay (a live arm of the MEM-1 A/B on
`main`), copied to node2 once: the continuous run's brain has never seen them.

    python tools/frame_set.py RAW_REPLAY_DIR --out FILE.npz [--per-stream 16] [--T 32] [--newest 0] [--wait]

--wait (the queue runs this as a `watch` item): while RAW_REPLAY_DIR does not exist or holds no committed stream yet, exit 3
("not yet") instead of failing, so a copy that arrives later is still used (review of 2026-11-09, GOV-027 section 7.2).

RAW_REPLAY_DIR is a saved `replay_buffer` directory (`stream_<i>/` with observations.npy, actions.npy, dones.npy, restarts.npy,
proprio.npy and manifest.json, as ReplayBuffer.save writes it; rows are chronological, the first `start` rows are void).
A window is T consecutive rows of one stream with no episode end before its last row and no rebuild splice inside it. Up to
`--per-stream` non-overlapping windows per stream, spread evenly over the usable rows (deterministic: no random choice), from the
newest `--newest` rows only when it is > 0. Output (np.savez): obs uint8 [W, T, D], act float32 [W, T, A] (the executed action,
one-hot), cont float32 [W, T] (0 where an episode ends), proprio float32 [W, T, P] when saved, stream int [W], row int [W], and
`meta` (a JSON string: source, manifest, counts). Standard numpy only; nothing is trained or written anywhere else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _col(d, name):
    p = os.path.join(d, name + ".npy")
    return np.load(p, mmap_mode="r") if os.path.isfile(p) else None


def usable_starts(dones, restarts, T, lo, hi):
    """Starts s in [lo, hi - T] whose window has no episode end before its last row and no splice after its first row."""
    n = hi - lo
    if n < T:
        return np.zeros(0, np.int64)
    end = np.asarray(dones[lo:hi], bool)
    spl = np.zeros(n, bool) if restarts is None else np.asarray(restarts[lo:hi], bool)
    bad_end = np.concatenate([[0], np.cumsum(end)])          # ends in rows [s, s + T - 2]
    bad_spl = np.concatenate([[0], np.cumsum(spl)])          # splices in rows [s + 1, s + T - 1]
    s = np.arange(0, n - T + 1)
    ok = (bad_end[s + T - 1] - bad_end[s] == 0) & (bad_spl[s + T] - bad_spl[s + 1] == 0)
    return s[ok] + lo


def pick(starts, T, k):
    """Up to k non-overlapping starts, spread evenly (deterministic)."""
    out = []
    for s in starts:
        if not out or s >= out[-1] + T:
            out.append(int(s))
    if len(out) <= k:
        return out
    idx = np.linspace(0, len(out) - 1, k).round().astype(int)
    return [out[i] for i in idx]


def committed(raw):
    return os.path.isdir(raw) and any(os.path.isfile(os.path.join(raw, d, "manifest.json"))
                                      for d in os.listdir(raw) if d.startswith("stream_"))


def build(raw, per_stream=16, T=32, newest=0):
    streams = sorted((d for d in os.listdir(raw) if d.startswith("stream_")), key=lambda x: int(x.split("_")[1]))
    obs, act, cont, prop, sid, rows, mans = [], [], [], [], [], [], {}
    for name in streams:
        d = os.path.join(raw, name)
        mp = os.path.join(d, "manifest.json")
        if not os.path.isfile(mp):
            continue                                          # an uncommitted save: treated as absent, like ReplayBuffer.load
        man = json.load(open(mp))
        mans[name] = man
        O, A, D, R, P = (_col(d, k) for k in ("observations", "actions", "dones", "restarts", "proprio"))
        n = int(O.shape[0])
        lo = int(man.get("start", 0))
        if newest > 0:
            lo = max(lo, n - int(newest))
        float_obs = O.dtype != np.uint8
        for s in pick(usable_starts(D, R, T, lo, n), T, per_stream):
            w = np.asarray(O[s:s + T])
            # a float replay holds [0, 1] (ReplayBuffer stores uint8 x 255 only when obs_uint8): never cast it to black
            obs.append(np.clip(np.round(w.astype(np.float32) * 255.0), 0, 255).astype(np.uint8) if float_obs else w.astype(np.uint8))
            act.append(np.asarray(A[s:s + T], np.float32))
            cont.append(1.0 - np.asarray(D[s:s + T], np.float32))
            if P is not None:
                prop.append(np.asarray(P[s:s + T], np.float32))
            sid.append(int(name.split("_")[1]))
            rows.append(s)
    if not obs:
        raise SystemExit(f"no usable window of {T} rows in {raw}")
    out = {"obs": np.stack(obs), "act": np.stack(act), "cont": np.stack(cont), "stream": np.asarray(sid), "row": np.asarray(rows)}
    if prop and len(prop) == len(obs):
        out["proprio"] = np.stack(prop)
    out["meta"] = json.dumps({"source": os.path.abspath(raw), "T": T, "per_stream": per_stream, "newest": newest,
                              "windows": len(obs), "streams": len(mans), "manifests": mans})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-stream", type=int, default=16)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--newest", type=int, default=0, help="only the newest N rows of each stream (0 = all)")
    ap.add_argument("--wait", action="store_true", help="exit 3 while the replay copy is not there yet")
    a = ap.parse_args(argv)
    if os.path.isfile(a.out):
        print(f"{a.out} exists; kept (a frame set is fixed once made)")
        return 0
    if a.wait and not committed(a.raw):
        print(f"{a.raw}: no committed replay yet; waiting")
        return 3
    d = build(a.raw, a.per_stream, a.T, a.newest)
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, a.out)
    m = json.loads(d["meta"])
    print(f"{a.out}: {m['windows']} windows of {a.T} rows from {m['streams']} streams; obs {d['obs'].shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
