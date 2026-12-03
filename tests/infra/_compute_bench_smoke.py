#!/usr/bin/env python3
"""Contracts for tools/compute_bench.py (GOV-023 CP-1), on CPU with synthetic frames. Not a measurement of speed: CPU timings mean
nothing for the GPU question; the bench's numbers come from its stage on `main`.

What has to hold for the bench's verdicts to be readable:
  A  a SAME-MATH variant (grad checkpointing off) shows zero drift against base on CPU: the drift measure does not invent change;
  B  FALSIFIER: a real change of learning (the learning rate doubled, `_break_lr`) shows drift above 1e-3 within three steps,
     so "no drift" on a variant is evidence and not a blind measure;
  C  a variant that cannot run is recorded with its error and the run still completes with exit 0 (a finding, not a crash);
  D  a LEARNING CHANGE (batch16) is labelled so and carries no drift entry, so it can never read as "equivalent";
  E  bench.json carries the table and the imagination widths, and the per-step losses are not written out;
  F  the TF32 switch is process-global; it is restored after the tf32 variant, so it cannot leak into the variants after it.
  G  the replay mode (CP-7) fills a raw and a compressed buffer with the same frames (drifting, like play): sampled batches
     identical, RAM lower than the raw rows written.
  H  the dry-run check passes a run that shows the effects (overlap submitted and waited; a CompressedRows column at ratio >= 1.5
     while the world model trained) and FAILS a run that only logged the switch, or had a traceback.

    PYTHONPATH=. python tests/infra/_compute_bench_smoke.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools import compute_bench as CB  # noqa: E402


def _data(path, n=480, size=64):
    """Frames that drift like play (uniform noise cannot compress, so G would be testing the noise, not the column)."""
    r = np.random.default_rng(0)
    base = r.integers(0, 255, (3, size, size)).astype(np.int16)
    obs = np.empty((n, 3, size, size), np.uint8)
    for t in range(n):
        base = base + r.integers(-1, 2, base.shape)
        obs[t] = np.clip(base, 0, 255)
    np.savez(path, obs=obs, act=r.integers(0, 48, n).astype(np.int64), ep=np.repeat(np.arange(6), n // 6))


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="compute_bench_smoke_")
    data, out = os.path.join(tmp, "d.npz"), os.path.join(tmp, "out")
    _data(data)
    CB.VARIANTS["_cannot_run"] = {"kind": "same_math", "wm": {"no_such_world_model_argument": 1}}
    CB.IMAG_WIDTHS = (1, 8)
    rc = CB.main(["--data", data, "--out", out, "--device", "cpu", "--steps", "4", "--warmup", "1",
                  "--variants", "base,ckpt_off,_break_lr,_cannot_run,batch16,tf32"])
    b = json.load(open(os.path.join(out, "bench.json")))
    t = b["table"]
    fails = []

    def check(tag, ok, msg):
        print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
        if not ok:
            fails.append(tag)

    d = t["ckpt_off"].get("drift", {})
    check("A", t["ckpt_off"]["status"] == "ok" and all(d[k]["max_rel"] < 1e-6 for k in ("total", "reconstruction", "kl")),
          f"ckpt_off drift {[(k, d.get(k, {}).get('max_rel')) for k in ('total', 'reconstruction', 'kl')]}")
    db = t["_break_lr"].get("drift", {}).get("total", {})
    check("B", db.get("max_rel", 0) > 1e-3 and (db.get("first_step_over_1e-3") or 99) <= 3,
          f"_break_lr total drift max {db.get('max_rel')} first step {db.get('first_step_over_1e-3')}")
    check("C", rc == 0 and t["_cannot_run"]["status"] == "error" and "error" in b["runs"]["_cannot_run"],
          f"rc {rc}, _cannot_run status {t['_cannot_run']['status']}")
    check("D", t["batch16"]["kind"] == "learning_change" and "drift" not in t["batch16"] and b["runs"]["batch16"].get("batch") == 16,
          f"batch16 kind {t['batch16']['kind']}, drift present {'drift' in t['batch16']}")
    im = b["runs"]["base"].get("imagine", {})
    check("E", set(im) == {"1", "8"} and all(v["ms_per_call"] > 0 for v in im.values())
          and all("losses" not in r for r in b["runs"].values()) and "speed_x" in t["base"],
          f"imagination widths {sorted(im)}, losses stripped {all('losses' not in r for r in b['runs'].values())}")
    check("F", t["tf32"]["status"] == "ok" and torch.backends.cuda.matmul.allow_tf32 is False,
          f"allow_tf32 after the run: {torch.backends.cuda.matmul.allow_tf32}")
    rd = os.path.join(tmp, "rep")
    rc_r = CB.main(["--data", data, "--out", rd, "--replay-rows", "400", "--variants", "none"])
    rb = json.load(open(os.path.join(rd, "replay_bench.json")))
    check("G", rc_r == 0 and rb["identical_batches"] and rb["compressed"]["column_bytes"] < rb["raw"]["column_bytes"],
          f"identical {rb['identical_batches']}, raw {rb['raw']['column_bytes']} B vs compressed {rb['compressed']['column_bytes']} B")

    def fake(stage, arm, log, census):
        d = os.path.join(stage, "runs", f"{arm}_s1", "devai", "runlogs")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "minecraft_skybot_run.log"), "w").write(log)
        open(os.path.join(d, "memory_census.jsonl"), "w").write(census + "\n")
    good, poor = os.path.join(tmp, "good"), os.path.join(tmp, "poor")
    ok_log = ("WARNING curiosity train_overlap ON: gradient steps overlap\nINFO curiosity overlap: submitted 1024 waits 1023 mean_wait_ms 2.1\n"
              "  AsyncWM replay-ratio: 12 blocks\n")
    ok_census = '{"replay": {"observations": {"kind": "CompressedRows", "bytes": 1000, "ratio": 2.4}}}'
    fake(good, "cmp_dry_overlap", ok_log, ok_census)
    fake(good, "cmp_dry_compress", ok_log, ok_census)
    fake(poor, "cmp_dry_overlap", "WARNING curiosity train_overlap ON\n  AsyncWM replay-ratio: 3 blocks\n", ok_census)
    fake(poor, "cmp_dry_compress", ok_log + "Traceback (most recent call last):\n", '{"kind": "BlockArray", "bytes": 5}')
    specs = ["cmp_dry_overlap:overlap", "cmp_dry_compress:compress"]
    g_ok = CB.main(["--check-stage", good] + [x for s_ in specs for x in ("--arm", s_)])
    p_bad = CB.check(poor, specs)
    check("H", g_ok == 0 and len(p_bad) == 3, f"good stage rc {g_ok}; poor stage failures {len(p_bad)} (overlap line only, traceback, no compressed column)")

    # I (2026-11-08, ASS-013 section 28): the GOV-026 `object` check on a PRUNED run (only results/target/*.gz kept, as the
    # campaign leaves it). The world model trained if its block line exists OR the dynamics' error fell across read-outs;
    # flat or rising read-outs without a block line, or none at all, fail.
    import gzip

    def pruned(stage, arm, log):
        d = os.path.join(stage, "runs", f"{arm}_s1", "results", "target")
        os.makedirs(d, exist_ok=True)
        with gzip.open(os.path.join(d, "minecraft_skybot_run.log.gz"), "wt") as fh:
            fh.write(log)
        open(os.path.join(stage, "runs", f"{arm}_s1", ".pruned"), "w").write("")
    od = lambda *v: "".join(f"INFO object dynamics: updates {200 * (i + 1)} mode probe od_vs_copy {x} od_slot 0.1 od_copy 0.1 od_flow 0.07\n"  # noqa: E731
                            for i, x in enumerate(v))
    st = os.path.join(tmp, "obj")
    pruned(st, "learned", od(0.72, 0.032, 0.013))
    pruned(st, "blocks", od(0.5, 0.6) + "  AsyncWM replay-ratio: 7 blocks\n")
    pruned(st, "flat", od(0.5, 0.6))
    pruned(st, "none", "INFO nothing here\n")
    res = {a: CB.check(st, [f"{a}:object"]) for a in ("learned", "blocks", "flat", "none")}
    check("I", not res["learned"] and not res["blocks"] and res["flat"] and res["none"],
          f"object check on pruned runs: learned {res['learned'] or 'ok'}, blocks {res['blocks'] or 'ok'}, "
          f"flat {len(res['flat'])} failure(s), none {len(res['none'])} failure(s)")
    if fails:
        print(f"[compute_bench_smoke] FAILED: {', '.join(fails)}")
        return 1
    print("[compute_bench_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
