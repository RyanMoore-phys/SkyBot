"""Lifelong memory in the REAL trainer (owner, 2026-11-04; GOV-022, ASS-030). The unit contracts are _lifelong_memory_smoke.py;
this one builds `DevelopmentalAI` from the composed universal config (tools/brain_portability.py's runnable, a gym game played
from pixels) and checks the wiring that only the loop can show.

Contracts:
  A. Default off: the composed config builds no memory, attaches no tap and writes no memory directory.
  B. On (every part: reservoir, informative, latent archive, a budget small enough to evict), one CartPole leg through the
     real run(): every transition reached the store, chunks were written, world-model batches were mixed, evicted chunks were
     consolidated into codes and the dynamics were rehearsed on them; the brain stays finite; the report line is logged.
  C. A relaunch in another game (FrozenLake) reopens the same memory: CartPole's chunks are still resident and still drawn
     into batches while FrozenLake is played; the reservoir clock continued.

Run: PYTHONPATH=. python tests/world_model/_lifelong_memory_loop_smoke.py     (~3 to 8 minutes on CPU)
"""
import json
import logging
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.update(PORT_SEG="64", PORT_SEGS="3", PORT_TRAIN_ITERS="4", PORT_PORTABLE="1", PORT_DEVICE="cpu", CUDA_VISIBLE_DEVICES="",
                  SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")

import numpy as np
import torch

import brain_portability as B

N = [0]
TMP = tempfile.mkdtemp(prefix="lm_loop_")


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def cfg_for(game, root, on=True):
    c = B.runnable(game, root, size="tiny", seed=1)
    c["lifelong"]["wm_train_every"] = 64            # more world-model blocks in a short leg
    if on:
        c["world_model"]["lifelong_memory"] = {
            "enabled": True, "dir": os.path.join(root, "lifelong_memory"), "chunk_len": 34, "min_len": 33, "min_chunks": 2,
            "long_fraction": 0.25, "max_gb": 0.0002, "min_free_gb": 0.0, "retention": "reservoir",
            "informative": {"enabled": True, "candidates": 4},
            "latent_archive": {"enabled": True, "every": 1, "batch": 4, "probes": 2, "probe_every_blocks": 1, "consolidate_per_block": 16}}
    return c


class Grab(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, r):
        m = r.getMessage()
        if m.startswith("lifelong memory"):
            self.lines.append(m)


def run_leg(game, root, on=True):
    ai = B.build(cfg_for(game, root, on))
    ai.run(total_timesteps=B.SEGS * B.SEG * B.STREAMS, verbose=0, log_interval=10 ** 9)
    return ai


def contract_a():
    print("A. default off")
    root = os.path.join(TMP, "off")
    c = B.runnable("cartpole", root, size="tiny", seed=1)
    assert not (c["world_model"].get("lifelong_memory") or {}).get("enabled")
    ai = B.build(c)
    assert ai._lifelong_memory is None and all(getattr(s, "lifelong_tap", None) is None for s in ai.replay_buffer.streams)
    B._close(ai)
    found = [d for d, _, _ in os.walk(root) if "lifelong_memory" in d]
    assert not found, found
    ok("the composed config builds no memory, no tap, and writes no memory directory")


def contract_bc():
    print("B. on, in the real loop")
    root = os.path.join(TMP, "on")
    g = Grab()
    logging.getLogger("developmental_ai").addHandler(g)
    logging.getLogger("developmental_ai").setLevel(logging.INFO)
    ai = run_leg("cartpole", root)
    lm = ai._lifelong_memory
    lm.drain()
    s = lm.stats()
    rows = sum(int(x._n_added) for x in ai.replay_buffer.streams)
    assert s["rows"] == rows and s["rows"] > 0, (s["rows"], rows)
    ok(f"every transition the ring received reached the memory ({rows} rows)")
    assert s["store_written"] > 0 and len(lm.store) > 0 and s["mixed_rows"] > 0 and s["mixed_batches"] > 0, s
    ok(f"{s['store_written']} chunks written ({s['bytes_per_frame']:.0f} B per frame of {s['raw_bytes_per_frame']}), "
       f"{s['mixed_rows']} batch rows drawn from the store in {s['mixed_batches']} batches")
    assert s["store_evicted"] > 0 and s["consolidated"] > 0 and s["latent_steps"] > 0 and len(lm.latent) > 0, s
    ok(f"{s['store_evicted']} evicted, {s['consolidated']} consolidated into codes, {s['latent_steps']} rehearsal steps "
       f"(dynamics loss {s.get('latent_dyn', float('nan')):.2f})")
    assert B.finite_brain(ai)
    assert any("chunks" in m for m in g.lines), g.lines[:3]
    ok("the brain is finite and the per-block report line is logged")
    ai._save_checkpoint()
    first = {cid: e.birth for cid, e in lm.store.entries.items()}
    offered = lm.store.offered
    B._close(ai)
    print("C. relaunch in another game")
    ai = B.build(cfg_for("frozenlake", root))
    lm = ai._lifelong_memory
    kept = set(first) & set(lm.store.entries)
    assert kept and lm.store.offered >= offered, (len(kept), lm.store.offered, offered)
    ok(f"the memory reopened: {len(kept)} of CartPole's {len(first)} chunks resident, reservoir clock {lm.store.offered} >= {offered}")
    drawn = set()
    real = lm.mix_into

    def spy(batch, seq_len):
        out = real(batch, seq_len)
        drawn.update(out.get("_lm_ids", []))
        return out
    lm.mix_into = spy
    ai.run(total_timesteps=B.SEGS * B.SEG * B.STREAMS, verbose=0, log_interval=10 ** 9)
    old = drawn & set(first)
    assert old, (len(drawn), len(first))
    ok(f"while FrozenLake is played, {len(old)} CartPole chunks were drawn into world-model batches ({len(drawn)} drawn in all)")
    assert B.finite_brain(ai)
    B._close(ai)
    logging.getLogger("developmental_ai").removeHandler(g)


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    try:
        contract_a()
        contract_bc()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_lifelong_memory_loop_smoke] ALL PASS")
