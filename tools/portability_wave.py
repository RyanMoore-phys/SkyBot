"""Runs one wave of brain-portability and lifelong-memory jobs in parallel (ASS-029, ASS-030; queued on `main` by
tools/portability_program.py). Each job is `tools/brain_portability.py ...` with its own --out; one line per finished job goes to
OUT/progress.txt, and the wave exits non-zero if any job failed to produce a result.json.

    python tools/portability_wave.py WAVE --out DIR [--par N] [--only PREFIX,...] [--dry]

Waves:
  replicate   ASS-029 on `main`: P1/P2 shapes; P3 all 36 ordered pairs (portable) and a ring of 12 (default); P4/P5 tours and
              growth tours, seeds 1-5, both arms, with the forgetting matrix and the corrected G-1 check; P6 transfer, every
              held-out game, seeds 1-3, portable arm.
  forget      ASS-030: the forgetting tour (six games, bright and dark alternating) in eight arms x three seeds: the RAM ring
              small enough to overflow (as on `main`), the full ring (the VM's condition), and the lifelong memory with each
              retention, informative retention, the latent archive, and a budget that holds everything.
Jobs run CPU-only (CUDA_VISIBLE_DEVICES=""), two threads each; --par defaults to 4 (about 1.6 GB per job).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAMES = ["cartpole", "acrobot", "mountaincar", "frozenlake", "cliffwalking", "taxi"]
TOUR = "cartpole,cliffwalking,frozenlake,acrobot,taxi,mountaincar"     # bright and dark pictures alternate
BASE = {"PORT_SEG": "128", "PORT_SEGS": "2", "PORT_TRAIN_ITERS": "16"}
PORTABLE = {"PORT_PORTABLE": "1"}
DEFAULT = {"PORT_PORTABLE": "0"}
RING = "1000"                    # rows per stream: about two legs, so earlier games leave the ring during a tour
SMALL_GB = 0.0004                # the store holds about 40 % of a tour's chunks, so retention decides what stays
LM_BASE = {"chunk_len": 64, "min_len": 33, "min_chunks": 4, "long_fraction": 0.25, "min_free_gb": 5.0}
FORGET_ARMS = {
    "ring": {},
    "ring_full": {"PORT_RING": "0"},
    "lm_fifo": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="fifo")},
    "lm_reservoir": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir")},
    "lm_spaced": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="spaced", spaced_unit=4)},
    "lm_informative": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir", informative={"enabled": True, "candidates": 4})},
    "lm_latent": {"PORT_LM": dict(LM_BASE, max_gb=SMALL_GB, retention="reservoir",
                                  latent_archive={"enabled": True, "every": 4, "batch": 8, "probes": 4, "probe_every_blocks": 1})},
    "lm_all": {"PORT_LM": dict(LM_BASE, max_gb=1.0, retention="reservoir")},
}


def jobs(wave):
    out = []
    if wave == "replicate":
        out.append(("shapes", ["shapes"], {}))
        for a, b in itertools.product(GAMES, GAMES):
            out.append((f"portable/shift_{a}_{b}", ["shift", "--a", a, "--b", b, "--seed", "1"], PORTABLE))
        for i, a in enumerate(GAMES):
            for b in (a, GAMES[(i + 1) % len(GAMES)]):
                out.append((f"default/shift_{a}_{b}", ["shift", "--a", a, "--b", b, "--seed", "1"], DEFAULT))
        order = ",".join(GAMES)
        for arm, env in (("portable", PORTABLE), ("default", DEFAULT)):
            for s in range(1, 6):
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", order, "--seed", str(s), "--matrix"], env))
                out.append((f"{arm}/tourgrow_s{s}", ["tour", "--order", order, "--seed", str(s), "--grow-at", "3", "--matrix"], env))
        for h in GAMES:
            for s in range(1, 4):
                out.append((f"portable/transfer_{h}_s{s}", ["transfer", "--held", h, "--seed", str(s)], PORTABLE))
    elif wave == "forget":
        for arm, env in FORGET_ARMS.items():
            for s in range(1, 4):
                e = dict(PORTABLE, PORT_RING=RING)
                e.update({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in env.items()})
                out.append((f"{arm}/tour_s{s}", ["tour", "--order", TOUR, "--seed", str(s), "--matrix"], e))
    else:
        raise SystemExit(f"unknown wave {wave!r}")
    # the longest jobs first, so the wave's tail is short
    out.sort(key=lambda j: {"transfer": 0, "tour": 1}.get(j[1][0], 2))
    return out


def run(job, out_dir, py):
    name, args, extra = job
    d = os.path.join(out_dir, name)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    env = dict(os.environ, PYTHONPATH=ROOT, PORT_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", SDL_VIDEODRIVER="dummy",
               SDL_AUDIODRIVER="dummy", CUDA_VISIBLE_DEVICES="", **BASE, **extra)
    t0 = time.time()
    with open(d + ".stdout", "w") as f:
        rc = subprocess.call([py, os.path.join(ROOT, "tools/brain_portability.py")] + args + ["--out", d], cwd=ROOT, env=env,
                             stdout=f, stderr=subprocess.STDOUT)
    has = os.path.isfile(os.path.join(d, "result.json"))
    with open(os.path.join(out_dir, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {name} rc={rc} result={'yes' if has else 'NO'} {time.time() - t0:.0f}s\n")
    return has


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", choices=("replicate", "forget"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry", action="store_true", help="list the jobs and exit")
    a = ap.parse_args(argv)
    js = jobs(a.wave)
    if a.only:
        js = [j for j in js if any(j[0].startswith(p) for p in a.only.split(","))]
    if a.dry:
        for j in js:
            print(j[0], " ".join(j[1]), json.dumps(j[2]))
        print(len(js), "jobs")
        return 0
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} START {a.wave}: {len(js)} jobs, {a.par} at a time\n")
    with ThreadPoolExecutor(max(1, a.par)) as ex:
        got = list(ex.map(lambda j: run(j, a.out, sys.executable), js))
    with open(os.path.join(a.out, "progress.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} DONE results={sum(got)} missing={len(got) - sum(got)}\n")
    return 0 if all(got) else 1


if __name__ == "__main__":
    sys.exit(main())
