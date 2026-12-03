#!/usr/bin/env python3
"""Block C of GOV-027 section 4 (owner, 2026-11-09: "Build all four node2 blocks and queue them"): score ONE saved world model
(a daily weight snapshot of the continuous run) on FIXED frame sets, on a CPU node. Evaluation only: nothing is trained, nothing
is written into the snapshot, and no number here reaches the run.

    python tools/snapshot_battery.py --snapshot DIR --frames NAME=FILE.npz [--frames ...] --out FILE.json
                                     [--anchor DIR] [--prev DIR] [--calib-windows 64] [--plast-windows 32] [--threads 4]

DIR is a snapshot (`day_NN/`, a copy of brain_universal without its replay) or a checkpoint directory; the world model is rebuilt
from its own `world_model_arch.json` (world_model/growth.build_from_arch, the loader grow_brain uses) and loaded STRICTLY: a
snapshot that does not load whole is refused (exit 2), never read half-loaded. Frame sets come from tools/frame_set.py.

Per frame set (the same frames every day, so a change between days is the brain's):
  loss          the world model's own loss terms on the windows (eval mode, no gradient), with the saved body senses
                (`with_proprio`) and without them (`no_proprio`, the convention of the portability harness)
  calibration   tools/wm_calibration.calibration: C1 argmax open-loop MSE, C2 sampled MSE, C3 best of 8, C4 dispersion, C5 prior
                drift, C6 reliability, z_info (16 observed frames, 12 imagined), plus `copy_mse` (the last observed frame held
                still, same frames and units) and `C1_rel_copy` = C1 / copy_mse (< 1 = better than "nothing changes")
  plasticity    world_model/plasticity_keep.measure: dormant fraction, effective rank of the encoder's codes, weight RMS
Across snapshots: `rel_dist_anchor` (from --anchor, day 1) and `rel_dist_prev` (from --prev, the day before), the relative L2
distance of the learner's weights, so plasticity with age is read as how far each day still moves the model (tensors that
changed shape, as after a growth, are counted in `rel_dist_*_skipped`, never silently left out).
A measurement that raises makes the WHOLE result not final: it is written to OUT.error.json and the tool exits 1, so the watcher
tries again (review of 2026-11-09, GOV-027 section 7.2); a result file is final only when every measure of every set ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def ckpt_of(d):
    c = os.path.join(d, "logs", "checkpoints")
    return c if os.path.isfile(os.path.join(c, "world_model.pt")) else d


def load(d):
    """The world model of snapshot `d`, rebuilt from its own architecture record and loaded strictly (raises otherwise)."""
    from developmental_ai.world_model import growth
    ck = ckpt_of(d)
    m = growth.build_from_arch(growth.load_arch(ck))
    p = os.path.join(ck, "world_model.pt")
    m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False), strict=True)
    m.eval()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return m, h.hexdigest()[:16]


def learner(m):
    ids = {id(p) for p in m._optimization_groups()["learner"]}
    return {k: p.detach().float() for k, p in m.named_parameters() if id(p) in ids}


def rel_dist_full(a, b):
    """Relative L2 distance of `a` from `b` over the tensors both hold at the same shape, and how many were skipped."""
    num = den = 0.0
    skipped = 0
    for k, p in a.items():
        q = b.get(k)
        if q is not None and q.shape == p.shape:
            num += float(((p - q) ** 2).sum())
            den += float((q ** 2).sum())
        else:
            skipped += 1
    return (math.sqrt(num / den) if den > 0 else None), skipped


def rel_dist(a, b):
    return rel_dist_full(a, b)[0]


class Windows:
    """The make_batch interface wm_calibration expects, over a frame set's windows: `starts` are window indices."""

    @staticmethod
    def make_batch(obs, act, starts, seq, device):
        idx = list(starts)
        o = torch.as_tensor(np.asarray(obs[idx][:, :seq], np.float32) / 255.0, device=device)
        a = torch.as_tensor(np.asarray(act[idx][:, :seq], np.float32), device=device)
        B = len(idx)
        return o, a, torch.zeros(B, seq, device=device), torch.ones(B, seq, device=device)


def losses(m, fs, proprio, batch=8):
    obs, act, cont = fs["obs"], fs["act"], fs["cont"]
    P = fs.get("proprio") if proprio else None
    if proprio and P is None:
        return None
    sums, n = {}, 0
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            o = torch.as_tensor(obs[i:i + batch].astype(np.float32) / 255.0)
            a = torch.as_tensor(act[i:i + batch])
            c = torch.as_tensor(cont[i:i + batch])
            kw = {"proprio": torch.as_tensor(P[i:i + batch])} if P is not None else {}
            out = m.compute_loss(o, a, torch.zeros_like(c), c, **kw)
            d = out[0] if isinstance(out, tuple) else out
            B = o.shape[0]
            for k, v in d.items():
                if torch.is_tensor(v) and v.numel() == 1 and math.isfinite(float(v)):
                    sums[k] = sums.get(k, 0.0) + float(v) * B
            n += B
    return {k: v / max(n, 1) for k, v in sums.items()}


def copy_mse(obs, starts, context, horizon):
    tot, n = 0.0, 0
    for i in starts:
        w = obs[i].astype(np.float32) / 255.0
        last = w[context - 1]
        fut = w[context:context + horizon]
        tot += float(((fut - last) ** 2).mean(axis=1).mean())
        n += 1
    return tot / max(n, 1)


def score_set(m, fs, calib_windows, plast_windows, context=16, horizon=12):
    from tools import wm_calibration as WC
    from developmental_ai.world_model import plasticity_keep as pk
    W = len(fs["obs"])
    seq = int(fs["obs"].shape[1])
    starts = list(np.linspace(0, W - 1, min(calib_windows, W)).round().astype(int))
    res = {"windows": W, "T": seq}
    t0 = time.time()
    res["loss"] = {"with_proprio": losses(m, fs, True), "no_proprio": losses(m, fs, False)}
    res["loss_seconds"] = round(time.time() - t0, 1)
    t0 = time.time()
    try:
        cal = WC.calibration(m, fs["obs"], fs["act"], starts, seq, torch.device("cpu"), Windows, context=context, horizon=horizon)
        cal["copy_mse"] = copy_mse(fs["obs"], starts, context, horizon)
        cal["C1_rel_copy"] = cal["C1_mode_mse"] / max(cal["copy_mse"], 1e-12)
        res["calibration"] = cal
    except Exception as e:              # noqa: BLE001 - a reading, recorded, never fatal
        res["calibration"] = {"error": f"{type(e).__name__}: {e}"}
    res["calibration_seconds"] = round(time.time() - t0, 1)
    t0 = time.time()
    pw = list(np.linspace(0, W - 1, min(plast_windows, W)).round().astype(int))
    try:
        r = pk.measure(m, fs["obs"][pw].astype(np.float32) / 255.0, fs["act"][pw])
        r.pop("dormant_by_layer", None)
        res["plasticity"] = r
    except Exception as e:              # noqa: BLE001
        res["plasticity"] = {"error": f"{type(e).__name__}: {e}"}
    res["plasticity_seconds"] = round(time.time() - t0, 1)
    return res


def run(snapshot, frames, anchor=None, prev=None, calib_windows=64, plast_windows=32):
    torch.manual_seed(0)
    t0 = time.time()
    m, sha = load(snapshot)
    out = {"snapshot": os.path.abspath(snapshot), "weights_sha": sha, "params": int(sum(p.numel() for p in m.parameters())),
           "torch": torch.__version__, "sets": {}}
    try:
        out["scale"] = json.load(open(os.path.join(snapshot, "scale.json")))
    except (OSError, ValueError):
        out["scale"] = None
    me = learner(m)
    for tag, d in (("anchor", anchor), ("prev", prev)):
        if d and os.path.abspath(d) != os.path.abspath(snapshot):
            try:
                out[f"rel_dist_{tag}"], out[f"rel_dist_{tag}_skipped"] = rel_dist_full(me, learner(load(d)[0]))
            except Exception as e:      # noqa: BLE001
                out[f"rel_dist_{tag}"] = {"error": f"{type(e).__name__}: {e}"}
    for name, path in frames.items():
        with np.load(path) as z:
            fs = {k: z[k] for k in z.files if k != "meta"}
        out["sets"][name] = score_set(m, fs, calib_windows, plast_windows)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--frames", action="append", required=True, help="NAME=FILE.npz (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor")
    ap.add_argument("--prev")
    ap.add_argument("--calib-windows", type=int, default=64)
    ap.add_argument("--plast-windows", type=int, default=32)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    frames = dict(f.split("=", 1) for f in a.frames)
    try:
        res = run(a.snapshot, frames, a.anchor, a.prev, a.calib_windows, a.plast_windows)
    except (OSError, RuntimeError, KeyError, ValueError) as e:
        print(f"snapshot_battery: cannot score {a.snapshot}: {type(e).__name__}: {e}")
        return 2
    errors = [f"{k}.{m}" for k, s in res["sets"].items() for m in ("calibration", "plasticity")
              if isinstance(s.get(m), dict) and "error" in s[m]]
    errors += [k for k in ("rel_dist_anchor", "rel_dist_prev") if isinstance(res.get(k), dict)]
    if errors:
        res.pop("seconds", None)
        with open(a.out + ".error.json", "w") as f:
            json.dump(res, f, indent=1)
        print(f"snapshot_battery: measures raised ({errors}); not final, see {a.out}.error.json")
        return 1
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    for k, s in res["sets"].items():
        c = s.get("calibration", {})
        print(f"{k}: recon {s['loss']['no_proprio'].get('reconstruction')} C1/copy {c.get('C1_rel_copy')} "
              f"disp {c.get('C4_dispersion')} z_info {c.get('z_info')} dormant {s.get('plasticity', {}).get('dormant_frac')}")
    print(f"scored in {res['seconds']} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
