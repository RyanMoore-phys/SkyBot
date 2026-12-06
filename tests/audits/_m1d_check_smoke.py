"""Contracts for M-1d's reader (tools/reftest/m1d_check.py; ASS-043 section 6.5; owner 2026-12-06: "go ahead with both,
the floor wave first"). The run artifacts forced_check.read_run validates are stood in for by an injected reader; the
probe and overlay files are planted in the shape tools/reftest probe.py writes (numbers as floats, absent trips "None").

  A  Dry EFFECT: a KL stop at minibatch step 3 with overlay kl_check_every 1 is the effect (exit 0). Falsifiers: stops only
     at 16 and 48 (M-1's cadence) fail; the right stops with an overlay lacking the key fail; a stop at 17 on a 520-row
     rollout (a 17-step epoch: the OLD cadence's epoch-end check) fails; a stop under kl_check "minibatch" fails.
  B  Score rule: last tenth above +0.5 in exactly 2 of 3 seeds passes (boundary); 1 of 3 fails; a seed the reader
     rejects makes the reading incomplete (exit 1, no pass).
  C  Descriptive counts: updates with rollout KL above 0.3 and the largest minibatch KL are read from the probe rows.

Run:
    PYTHONPATH=. ./venv/bin/python tests/audits/_m1d_check_smoke.py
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
import m1d_check as M  # noqa: E402

FAILS = []


def check(name, cond, msg):
    print(f"[{name}] {'PASS' if cond else 'FAIL'}: {msg}")
    if not cond:
        FAILS.append(name)


def plant(root, name, trips, kle=1, kls=(0.01,), rows_n=512.0, kl_check="rollout"):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    pol = {"extrinsic_reward_weight": 1.0, "arch": "hybrid"}
    if kle is not None:
        pol["kl_check_every"] = kle
    (d / "overlay.json").write_text(json.dumps({"policy": pol}))
    rows = []
    for i, t in enumerate(trips):
        rows.append({"kl_stopped": 1.0 if t is not None else 0.0, "kl_trip_update": float(t) if t is not None else "None",
                     "rows": rows_n, "kl_check": kl_check, "minibatched": 1.0, "train_s": 0.6,
                     "approx_kl_rollout": kls[i % len(kls)], "approx_kl_mb_max": kls[i % len(kls)] * 2})
    (d / "probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(fn, root, read):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(root, read)
    return rc, json.loads(buf.getvalue())


def ok_read(d, budget, seed, visible=False):
    return ({"last": 0.0, "first": 0.0}, [])


def main():
    r = tempfile.mkdtemp()
    plant(r, "m1ddry_vis_lat_kle1_s1", [3, None, 16, None])
    rc, o = run(M.dry, r, ok_read)
    r2 = tempfile.mkdtemp()
    plant(r2, "m1ddry_vis_lat_kle1_s1", [16, None, 48, None])
    rc2, o2 = run(M.dry, r2, ok_read)
    r3 = tempfile.mkdtemp()
    plant(r3, "m1ddry_vis_lat_kle1_s1", [3, None], kle=None)
    rc3, o3 = run(M.dry, r3, ok_read)
    r3b = tempfile.mkdtemp()
    plant(r3b, "m1ddry_vis_lat_kle1_s1", [17, None, 34], rows_n=520.0)
    rc3b, o3b = run(M.dry, r3b, ok_read)
    r3c = tempfile.mkdtemp()
    plant(r3c, "m1ddry_vis_lat_kle1_s1", [3, None], kl_check="minibatch")
    rc3c, o3c = run(M.dry, r3c, ok_read)
    check("A-falsifiers", rc3b == 1 and not o3b["effect"] and rc3c == 1 and not o3c["effect"],
          f"520-row stop at 17: effect {o3b['effect']}; minibatch-mode stop: effect {o3c['effect']}")
    check("A", rc == 0 and o["effect"] and o["kl_stops_off_cadence"] == 1 and o["kl_stops"] == 2
          and rc2 == 1 and not o2["effect"] and rc3 == 1 and not o3["effect"],
          f"stop at step 3 is the effect ({o['effect']}); stops at 16/48 {o2['effect']}; no overlay key {o3['effect']}")

    def reader(lasts, reject=()):
        def read(d, budget, seed, visible=False):
            if seed in reject:
                raise ValueError("incomplete tour")
            return ({"last": lasts[seed - 1], "first": 0.9}, [])
        return read
    r4 = tempfile.mkdtemp()
    for s in (1, 2, 3):
        plant(r4, f"m1d_vis_lat_kle1_s{s}", [3, None, 20], kls=(0.05, 0.4, 0.02))
    rc4, o4 = run(M.score, r4, reader([0.51, 0.49, 0.8]))
    rc5, o5 = run(M.score, r4, reader([0.51, 0.49, 0.5]))
    rc6, o6 = run(M.score, r4, reader([0.9, 0.9, 0.9], reject=(2,)))
    check("B", rc4 == 0 and o4["control_passes"] and o4["passing_seeds"] == 2
          and rc5 == 0 and not o5["control_passes"] and o5["passing_seeds"] == 1
          and rc6 == 1 and not o6["control_passes"] and not o6["complete"],
          f"2 of 3 passes ({o4['control_passes']}); 1 of 3 (0.5 is not above) {o5['control_passes']}; "
          f"a rejected seed: complete {o6['complete']}")
    s1 = o4["seeds"]["1"]
    check("C", s1["updates_rollout_kl_above_0.3"] == 1 and abs(s1["max_minibatch_kl"] - 0.8) < 1e-9
          and s1["kl_stops_off_cadence"] == 2,
          f"KL>0.3 updates {s1['updates_rollout_kl_above_0.3']}, max mb KL {s1['max_minibatch_kl']}")
    print(f"[m1d-check] {'ALL PASS' if not FAILS else str(len(FAILS)) + ' FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
