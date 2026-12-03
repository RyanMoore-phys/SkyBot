#!/usr/bin/env python3
"""Compute bench (GOV-023 CP-1): how fast the world model trains, acts and imagines under settings that should NOT change what it
learns, on the fixed pilot data. Measurement only: nothing here is a gate, a reward or a default.

Why: the live profile (`lrn_20261101_profile`, RES-015 section 6) put the GPU at 31 to 36 % with 3.35 of 8.15 GB used. Live world-model
training already runs bf16 autocast, gradient checkpointing and fused Adam (a composed run_config on `main`, 2026-11-05), so "turn on
bf16" is done; the open questions are which of the remaining knobs buy speed for the SAME learning, and how much wider imagination
costs. Same shape as tools/wm_pilot.py (same data, same batches in the same order, the real WorldModel with the composed settings);
a separate file so the pilot's arms stay untouched.

VARIANTS (one difference each against `base`; `kind` says whether the math is meant to be the same):
    base             the composed live settings                                        reference
    ckpt_off         grad_checkpoint off: the decoder's activations are stored, not recomputed       same math
    tf32             TF32 matmuls (cuDNN convolutions already default to TF32)           numerics (fp32 parts only)
    compile_step     torch.compile on the RSSM's per-step function (fewer, fused kernels) same math
    compile_step_ro  the same with mode reduce-overhead (CUDA graphs)                    same math
    fp32             bf16 autocast off: what bf16 buys today                             numerics
    batch16          16 sequences per step instead of 8                                  LEARNING CHANGE (reported, never "equivalent")

Per variant: seconds per training step after a warm-up (CUDA synchronised), frames trained per second, peak VRAM, the per-step
training losses compared with base step by step (`drift`), held-out reconstruction / open-loop / z-info at the end, acting
milliseconds for 2 and 8 streams, and imagination milliseconds for 1, 8, 64 and 256 start states (horizon 15, uniform actions).
A variant that raises is recorded with its error; the run continues. Exit: 0 = base and the run completed, 2 = base failed.

    PYTHONPATH=. python tools/compute_bench.py --data DATA.npz --out DIR [--steps 600] [--warmup 50] [--device cuda] [--variants ...]
        [--replay-rows N]      also CP-7 on N real frames: RAM held, ms per sampled batch, batches identical (exit 2 if not)
        --variants slots,slots_od,slots_od_joint   GOV-026 OC-1: the cost of slots and of object dynamics; slots_od drifts
                               against `slots` on the learner's losses only (probe mode must leave them unchanged)
    PYTHONPATH=. python tools/compute_bench.py --check-stage STAGE_DIR --arm ARM:overlap --arm ARM:compress   (the dry-run check)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VARIANTS = {
    "base": {"kind": "reference"},
    "ckpt_off": {"kind": "same_math", "wm": {"grad_checkpoint": False}},
    "tf32": {"kind": "numerics", "tf32": True},
    "compile_step": {"kind": "same_math", "compile": "default"},
    "compile_step_ro": {"kind": "same_math", "compile": "reduce-overhead"},
    "fp32": {"kind": "numerics", "wm": {"amp_dtype": None}},
    "batch16": {"kind": "learning_change", "batch": 16},
    # GOV-026 OC-1 (2026-11-07): object-centric dynamics alongside the latent. `ref` = the variant drift is measured against.
    "slots": {"kind": "learning_change", "wm": {"slots": True}},
    "slots_od": {"kind": "same_math", "ref": "slots", "wm": {"slots": True, "object_dynamics": {"enabled": True}}},
    "slots_od_joint": {"kind": "learning_change", "wm": {"slots": True, "object_dynamics": {"enabled": True, "mode": "joint"}}},
    # contract witness only (tests/infra/_compute_bench_smoke.py): a real change of learning that the drift measure must see
    "_break_lr": {"kind": "learning_change", "wm": {"learning_rate": 6e-4}},
}
DEFAULT_VARIANTS = tuple(n for n in VARIANTS if not n.startswith("_") and not n.startswith("slots"))   # the CP-1 set
OBJECT_VARIANTS = ("slots", "slots_od", "slots_od_joint")                                      # GOV-026 OC-1
# keys a same-math variant is compared on when its reference trains extra terms (the dynamics adds to `total`, never to these)
LEARNER_KEYS = ("reconstruction", "kl", "slot", "flow", "reward", "continue", "inverse")
CURVE_KEYS = ("reconstruction", "kl", "slot", "od_vs_copy", "od_slot", "od_flow", "slots_used", "slot_peak")
IMAG_WIDTHS = (1, 8, 64, 256)


def _sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()


def _set_tf32(on: bool):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = bool(on)


def drift(base_losses, losses):
    """Per-step training losses against base, key by key: mean and max relative difference, and the first step above 1e-3."""
    out = {}
    for k in sorted(set(base_losses[0]) & set(losses[0])) if base_losses and losses else []:
        rel, first = [], None
        for s, (a, b) in enumerate(zip(base_losses, losses), start=1):
            x, y = a.get(k), b.get(k)
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                continue
            r = abs(y - x) / (abs(x) + 1e-8)
            rel.append(r)
            if first is None and r > 1e-3:
                first = s
        if rel:
            out[k] = {"mean_rel": sum(rel) / len(rel), "max_rel": max(rel), "first_step_over_1e-3": first}
    return out


def imagine_ms(m, device, widths=None, horizon=15, reps=5):
    """Milliseconds per imagine_trajectory call from `w` start states (uniform one-hot actions); the cost of dreaming wider."""
    import torch
    from tools import rssm_size_experiment as X
    widths = widths or IMAG_WIDTHS            # read at call time, so the module setting applies
    out = {}
    m.eval()
    with torch.no_grad():
        for w in widths:
            g = torch.Generator(device="cpu").manual_seed(0)

            def pol(latent, _g=g):
                idx = torch.randint(X.ACTION_DIM, (latent.shape[0],), generator=_g)
                return torch.nn.functional.one_hot(idx, X.ACTION_DIM).float().to(latent.device)

            m.imagine_trajectory(m.rssm.initial_state(w, device), pol, horizon=horizon)
            _sync(device)
            t0 = time.perf_counter()
            for _ in range(reps):
                m.imagine_trajectory(m.rssm.initial_state(w, device), pol, horizon=horizon)
            _sync(device)
            ms = (time.perf_counter() - t0) / reps * 1000.0
            out[str(w)] = {"ms_per_call": ms, "us_per_imagined_state": ms * 1000.0 / (w * horizon)}
    m.train()
    return out


def run_variant(name, data, steps, warmup, device_name, seed=0, compile_backend="inductor", n_eval=32):
    import numpy as np
    import torch
    from tools import rssm_size_experiment as X
    from tools import wm_calibration as C
    v = VARIANTS[name]
    device = torch.device(device_name)
    d = np.load(data)
    obs, act, ep = d["obs"], d["act"], d["ep"]
    eps = np.unique(ep)
    n_held = max(1, int(round(len(eps) * 0.15)))
    held, tr = set(eps[-n_held:].tolist()), set(eps[:-n_held].tolist())
    _set_tf32(bool(v.get("tf32", False)))
    try:
        m, B, T = X.build("tiny", obs.shape[-1], device, core="rssm", wm=dict(v.get("wm") or {}), seed=seed)
        B = int(v.get("batch", B))
        if v.get("compile"):
            # instance attributes shadow the class methods, so observe_sequence's `self.rssm.observe_step(...)` and
            # imagine_trajectory's `self.rssm.imagine_step(...)` call the compiled ones; rssm.py itself is not edited
            m.rssm.observe_step = torch.compile(m.rssm.observe_step, mode=v["compile"], backend=compile_backend)
            m.rssm.imagine_step = torch.compile(m.rssm.imagine_step, mode=v["compile"], backend=compile_backend)
        tr_starts, ev_starts = X.windows(ep, T, tr), X.windows(ep, T, held)
        rng = np.random.default_rng(1234 + seed)          # the SAME index stream for every variant (batch16 draws more per step)
        ev = ev_starts[np.random.default_rng(99).choice(len(ev_starts), min(n_eval, len(ev_starts)), replace=False)]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        losses, t_meas, n_meas, curve = [], 0.0, 0, []
        for s in range(1, steps + 1):
            o, a, r, c = X.make_batch(obs, act, tr_starts[rng.integers(len(tr_starts), size=B)], T, device)
            _sync(device)
            t0 = time.perf_counter()
            met = m.train_step(o, a, r, c)
            _sync(device)
            if s > warmup:
                t_meas += time.perf_counter() - t0
                n_meas += 1
            losses.append({k: float(val) for k, val in met.items() if isinstance(val, (int, float))})
            if s % 250 == 0 or s == steps:               # GOV-026: how the object read-outs move over training
                curve.append({"step": s, **{k: losses[-1][k] for k in CURVE_KEYS if k in losses[-1]}})
            bad = [k for k, val in losses[-1].items() if not math.isfinite(val)]
            if bad:
                return {"kind": v["kind"], "diverged_at": s, "nonfinite": bad, "losses": losses}
        sps = t_meas / max(1, n_meas)
        tail = losses[-min(50, len(losses)):]
        last_mean = {k: sum(x.get(k, 0.0) for x in tail) / len(tail) for k in tail[-1]}
        run = {"kind": v["kind"], "batch": B, "seq": T, "steps": steps, "warmup": warmup, "last_mean": last_mean, "curve": curve,
               "params": sum(p.numel() for p in m.parameters()),
               "od_params": (sum(p.numel() for p in m.object_dynamics.parameters()) if getattr(m, "object_dynamics", None) is not None else 0),
               "s_per_step": sps, "frames_trained_per_s": B * T / max(1e-9, sps),
               "losses": losses, "eval": X.evaluate(m, obs, act, ev, T, device),
               "z_info": C.z_info_quick(m, obs, act, ev, T, device, X),
               "act_ms": {"2": X.act_ms(m, obs, act, device, streams=2, reps=30), "8": X.act_ms(m, obs, act, device, streams=8, reps=30)},
               "imagine": imagine_ms(m, device)}
        if device.type == "cuda":
            run["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        return run
    finally:
        _set_tf32(False)


def replay_bench(data, rows, out, batches=50, seq=32, batch=8):
    """GOV-023 CP-7 on real frames: the same rows in a ReplayBuffer with the frame column raw and compressed; RAM held by the
    column, ms per sample_sequences(8 x 32) batch, and whether the sampled batches are identical (they must be)."""
    import numpy as np
    from developmental_ai.world_model import replay_buffer as RB
    d = np.load(data)
    obs = d["obs"][:rows].reshape(min(rows, len(d["obs"])), -1)
    act = d["act"][:len(obs)]
    res = {}
    bufs = {}
    for mode in ("raw", "compressed"):
        RB.MEMORY_BUDGET.reserved = 0
        g = {"enabled": True, "block_transitions": 4096, "max_ram_frac": 0.9, "hard_max_gb": 64.0}
        if mode == "compressed":
            g["compress"] = {"enabled": True, "chunk_rows": 16, "level": 1, "cache_chunks": 8, "background": True}
        b = RB.ReplayBuffer(capacity=4096, obs_dim=obs.shape[1], action_dim=48, obs_uint8=True, growth=g)
        t0 = time.perf_counter()
        for i in range(len(obs)):
            a = np.zeros(48, np.float32)
            a[int(act[i]) % 48] = 1
            b.add(obs[i].astype(np.float32) / 255.0, a, 0.0, False)   # add() takes [0, 1] pixels and stores them x 255
            if b._grow_pending:
                b.maybe_grow()
        add_s = time.perf_counter() - t0
        if hasattr(b.observations, "flush"):
            b.observations.flush()
        np.random.seed(7)
        t0 = time.perf_counter()
        for _ in range(batches):
            b.sample_sequences(batch_size=batch, seq_len=seq)
        held = int(b.observations.nbytes) if mode == "compressed" else int(len(obs) * obs.shape[1])   # raw: the rows written, not the block
        res[mode] = {"rows": len(obs), "column_bytes": held, "add_us_per_row": 1e6 * add_s / len(obs),
                     "sample_ms_per_batch": 1000.0 * (time.perf_counter() - t0) / batches}
        if mode == "compressed":
            res[mode]["ratio_sealed"] = b.observations.ratio()
        bufs[mode] = b
    same = True
    for s in range(5):
        np.random.seed(100 + s)
        x = bufs["raw"].sample_sequences(batch_size=batch, seq_len=seq)
        np.random.seed(100 + s)
        y = bufs["compressed"].sample_sequences(batch_size=batch, seq_len=seq)
        same &= bool((x["observations"] == y["observations"]).all())
    res["identical_batches"] = same
    res["ram_ratio"] = res["raw"]["column_bytes"] / max(1, res["compressed"]["column_bytes"])
    json.dump(res, open(os.path.join(out, "replay_bench.json"), "w"), indent=1)
    print(f"replay: {len(obs)} rows; raw {res['raw']['column_bytes'] / 1e6:.0f} MB, compressed {res['compressed']['column_bytes'] / 1e6:.0f} MB "
          f"({res['ram_ratio']:.2f}x); sample {res['raw']['sample_ms_per_batch']:.1f} -> {res['compressed']['sample_ms_per_batch']:.1f} ms/batch; "
          f"identical {same}", flush=True)
    return res



def kept_texts(run, name):
    """Every copy of runlogs/<name> for one run, as text: the live tree (devai/runlogs/) if it is still there, else the copies
    eval_run.sh keeps in results/<phase>/ (plain or .gz). The campaign PRUNES devai/ when a run's stage finishes, before a
    check stage reads it (2026-11-07: cmp_20261105_dryrun_check and gap_20261107_lpd_dryrun_check both failed 'no run log'
    on runs whose kept logs show the switch working); a check must read what the prune keeps."""
    import glob
    import gzip
    out = []
    for f in sorted(glob.glob(os.path.join(run, "devai", "runlogs", name))):
        out.append(open(f, errors="replace").read())
    if not out:
        for f in sorted(glob.glob(os.path.join(run, "results", "*", name)) + glob.glob(os.path.join(run, "results", "*", name + ".gz"))):
            opener = gzip.open if f.endswith(".gz") else open
            with opener(f, "rt", errors="replace") as fh:
                out.append(fh.read())
    return out


def check(stage, wanted):
    """GOV-023 dry run: each arm ran without a traceback AND did what its switch asks (the effect, not only a log line).
    wanted: 'arm:key,key' with keys `overlap` (the overlap submitted and waited on training steps) and `compress` (the frame
    column was a CompressedRows holding frames at a ratio >= 1.5 while the world model trained blocks)."""
    import glob
    import re
    bad = []
    for spec in wanted:
        arm, _, keys = spec.partition(":")
        runs = sorted(glob.glob(os.path.join(stage, "runs", f"{arm}_s*")))
        if not runs:
            bad.append(f"{arm}: no run")
        for r in runs:
            text = "".join(kept_texts(r, "*_run.log"))
            if not text:
                bad.append(f"{r}: no run log")
                continue
            if "Traceback" in text:
                bad.append(f"{r}: traceback in the run log")
            blocks = [int(x) for x in re.findall(r"AsyncWM replay-ratio: (\d+)", text)]
            for key in filter(None, keys.split(",")):
                if key == "overlap":
                    sub = [(int(a), int(b)) for a, b in re.findall(r"curiosity overlap: submitted (\d+) waits (\d+)", text)]
                    if "train_overlap ON" not in text or not sub or sub[-1][0] <= 0 or sub[-1][1] <= 0:
                        bad.append(f"{r}: the overlap never submitted and waited on a training step ({sub[-1:] or 'no line'})")
                elif key == "object":
                    od = [float(x) for x in re.findall(r"object dynamics: updates \d+ mode \w+ od_vs_copy ([0-9.eE+-]+)", text)]
                    # The world model trained: either its block line (printed only on one asynchronous path) or the dynamics'
                    # own error falling across its read-outs, which only training can do (2026-11-08: the GOV-026 dry run's
                    # kept log has 0.72 -> 0.032 -> 0.013 over 600 updates and no block line; ASS-013 section 28).
                    learned = len(od) >= 2 and od[-1] < od[0]
                    if not od or not all(x == x and x < 1e6 for x in od) or not ((blocks and max(blocks) > 0) or learned):
                        bad.append(f"{r}: object dynamics lines {len(od)} (last {od[-1] if od else None}), world-model blocks {max(blocks) if blocks else None}")
                elif key == "compress":
                    ratios = []
                    for census in kept_texts(r, "memory_census.jsonl"):
                        for line in census.splitlines():
                            ratios += [float(x) for x in re.findall(r'"kind": ?"CompressedRows"[^}]*?"ratio": ?([0-9.]+)', line)]
                    if not ratios or max(ratios) < 1.5 or not blocks or max(blocks) <= 0:
                        bad.append(f"{r}: compressed column ratio {max(ratios) if ratios else None}, world-model blocks {max(blocks) if blocks else None}")
    for b in bad:
        print("CHECK FAIL", b)
    print("CHECK", "PASS" if not bad else f"FAIL ({len(bad)})")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50, help="steps excluded from timing (compilation happens here)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    ap.add_argument("--compile-backend", default="inductor", help="'eager' runs dynamo only (the CPU smoke uses it)")
    ap.add_argument("--replay-rows", type=int, default=0, help="also measure the compressed replay on this many real frames (CP-7)")
    ap.add_argument("--check-stage", default=None, help="dry-run check mode: the stage directory; with --arm specs")
    ap.add_argument("--arm", action="append", default=[], help="check mode: arm:key,key (keys: overlap, compress, object)")
    a = ap.parse_args(argv)
    if a.check_stage:
        return 1 if check(a.check_stage, a.arm) else 0
    if not (a.data and a.out):
        ap.error("--data and --out are required outside check mode")
    os.makedirs(a.out, exist_ok=True)
    if a.replay_rows > 0:
        rb = replay_bench(a.data, a.replay_rows, a.out)
        if not rb["identical_batches"]:
            print("replay: compressed batches DIFFER from raw ones", file=sys.stderr)
            return 2
    if a.variants.strip() in ("", "none"):
        return 0
    names = [n.strip() for n in a.variants.split(",") if n.strip()]
    if "base" not in names:
        names.insert(0, "base")
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        print(f"unknown variants: {unknown}", file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    runs = {}
    for n in names:
        t0 = time.time()
        try:
            runs[n] = run_variant(n, a.data, a.steps, a.warmup, a.device, a.seed, a.compile_backend)
        except Exception as e:                                  # a variant that cannot run is a finding, not a crash
            runs[n] = {"kind": VARIANTS[n]["kind"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        runs[n]["wall_s"] = round(time.time() - t0, 1)
        print(f"== {n}: " + (runs[n].get("error") or f"{runs[n].get('s_per_step', float('nan')):.4f} s/step"), flush=True)
    base = runs["base"]
    if "losses" not in base or "diverged_at" in base:
        json.dump({"runs": runs, "verdict": "base failed"}, open(os.path.join(a.out, "bench.json"), "w"), indent=1, default=str)
        return 2
    table = {}
    for n, r in runs.items():
        row = {"kind": r["kind"]}
        if "error" in r or "diverged_at" in r:
            row["status"] = "error" if "error" in r else f"diverged at {r['diverged_at']}"
        else:
            row.update(status="ok", speed_x=base["s_per_step"] / max(1e-12, r["s_per_step"]),
                       frames_per_s_x=r["frames_trained_per_s"] / max(1e-12, base["frames_trained_per_s"]),
                       vram_mb=r.get("peak_vram_mb"), act_ms_8=r["act_ms"]["8"],
                       recon_x=r["eval"]["recon"] / max(1e-12, base["eval"]["recon"]),
                       open_loop_x=r["eval"]["open_loop_mse"] / max(1e-12, base["eval"]["open_loop_mse"]),
                       z_info=r["z_info"])
            ref = runs.get(VARIANTS[n].get("ref", "base"), base)
            row["ref"] = VARIANTS[n].get("ref", "base")
            if n != "base" and "losses" in ref and r.get("batch") == ref.get("batch"):
                row["drift"] = drift(ref["losses"], r["losses"])
                if VARIANTS[n].get("ref"):                   # the learner's own losses only (total carries the dynamics' term)
                    row["drift"] = {k: v_ for k, v_ in row["drift"].items() if k in LEARNER_KEYS}
            row["speed_vs_ref_x"] = ref.get("s_per_step", r["s_per_step"]) / max(1e-12, r["s_per_step"])
            for k in ("od_vs_copy", "od_slot", "slots_used", "slot_peak", "slot"):
                if k in r.get("last_mean", {}):
                    row[k] = r["last_mean"][k]
        table[n] = row
    for r in runs.values():
        r.pop("losses", None)                                   # kept out of the file: thousands of rows, summarised by `drift`
    json.dump({"data": a.data, "device": a.device, "steps": a.steps, "warmup": a.warmup, "table": table, "runs": runs},
              open(os.path.join(a.out, "bench.json"), "w"), indent=1, default=str)
    print(f"\n{'variant':16s} {'kind':16s} {'speed':>7s} {'frames/s':>9s} {'VRAM MB':>8s} {'act8 ms':>8s} {'recon':>7s} {'open-loop':>9s}  drift(loss)")
    for n, row in table.items():
        if row["status"] != "ok":
            print(f"{n:16s} {row['kind']:16s} {row['status']}")
            continue
        dr = row.get("drift") or {}
        dl = dr.get("total") or ({"max_rel": max(v_["max_rel"] for v_ in dr.values())} if dr else {})
        vr = f"{row['vram_mb']:.0f}" if row.get("vram_mb") else "-"
        print(f"{n:16s} {row['kind']:16s} {row['speed_x']:6.2f}x {row['frames_per_s_x']:8.2f}x {vr:>8s} {row['act_ms_8']:8.2f} "
              f"{row['recon_x']:6.3f}x {row['open_loop_x']:8.3f}x  {dl.get('max_rel', float('nan')):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
