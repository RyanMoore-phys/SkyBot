#!/usr/bin/env python3
"""Contracts for the compressed replay frame column (GOV-023 CP-7, world_model/compressed_rows.py), CPU only.

`world_model.buffer_growth.compress.enabled` keeps the uint8 frame column as time-delta + zlib chunks in RAM. The claim is that
NOTHING THE WORLD MODEL READS CHANGES while the RAM held falls. Measured on real Doom frames (main, 2026-11-05): 2.55x.

  A  LOSSLESS THROUGH THE REAL BUFFER: two ReplayBuffers, compress off and on, fed the same correlated frames through add(); the
     same sample_sequences calls (same numpy seed) return identical observations, actions and rewards.
  B  RING OVERWRITE: with growth capped, add() wraps and overwrites the oldest rows; every row reads back equal to the uncompressed
     buffer after more than two laps, including chunks reopened and resealed.
  C  RAM: on correlated frames the compressed column holds under 0.6 x the raw rows written, after flush; and the stored frames
     ARE the frames (a full range of values, equal byte for byte): add() takes [0, 1] pixels, and a first version of this suite
     fed it 0..255, which saturated every pixel to 255 and made the ratio meaningless (found by the pre-flight on `main`).
  D  BACKGROUND SEALS: reads between a seal's submission and its completion return the written rows, and a stale seal of a chunk
     reopened meanwhile is dropped (the chunk reads its newest rows).
  E  SAVE AND LOAD ACROSS MODES: a buffer saved with compression loads into one without, and the reverse; rows identical.
  F  OFF IS UNCHANGED: compress off -> the column is a BlockArray and _row_bytes equals bytes_per_row exactly.
  G  FALSIFIER: the delta codec round-trips every byte value, including wrap-around (0 -> 255 -> 0); a corrupted sealed chunk does
     NOT read back equal (the equality checks above can fail).
  H  BUDGET: with compression the per-row charge is below the raw row size, and after 32 sealed chunks it follows the measured size.

    PYTHONPATH=. python tests/world_model/_compressed_replay_smoke.py
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from developmental_ai.world_model import replay_buffer as RB  # noqa: E402
from developmental_ai.world_model.compressed_rows import CompressedRows, decode, encode  # noqa: E402

OBS = 3 * 32 * 32
ACT = 6
FAILS = []


def check(tag, ok, msg):
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(tag)


def frames(n, seed=0):
    """Correlated frames: a slowly drifting image plus a moving block, like play (not noise)."""
    r = np.random.default_rng(seed)
    base = r.integers(0, 255, OBS).astype(np.int16)
    out = np.empty((n, OBS), np.uint8)
    for t in range(n):
        f = base.copy()
        f[(t * 37) % OBS:(t * 37) % OBS + 200] = (t * 7) % 256
        base = base + r.integers(-1, 2, OBS)
        out[t] = np.clip(f, 0, 255)
    return out


def buf(compress, block=1000, hard_gb=0.0, background=True):
    RB.MEMORY_BUDGET.reserved = 0                     # each test buffer starts from an empty shared budget
    g = {"enabled": True, "block_transitions": block, "max_ram_frac": 0.9, "hard_max_gb": hard_gb}
    if compress:
        g["compress"] = {"enabled": True, "chunk_rows": 16, "level": 1, "cache_chunks": 4, "background": background}
    return RB.ReplayBuffer(capacity=block, obs_dim=OBS, action_dim=ACT, obs_uint8=True, growth=g)


def feed(b, fr):
    for t, f in enumerate(fr):
        a = np.zeros(ACT, np.float32)
        a[t % ACT] = 1
        b.add(f.astype(np.float32) / 255.0, a, float(t % 5), (t % 97) == 96)   # add() takes [0, 1] pixels (x 255 inside)


def flush(b):
    if hasattr(b.observations, "flush"):
        b.observations.flush()


def main() -> int:
    fr = frames(2600)
    # ---- A
    b0, b1 = buf(False, block=4000), buf(True, block=4000)
    feed(b0, fr), feed(b1, fr)
    flush(b1)
    same = True
    for s in range(5):
        np.random.seed(100 + s)
        x = b0.sample_sequences(batch_size=4, seq_len=16)
        np.random.seed(100 + s)
        y = b1.sample_sequences(batch_size=4, seq_len=16)
        same &= all(bool((x[k] == y[k]).all()) for k in ("observations", "actions", "rewards", "continues"))
    check("A", same and type(b1.observations).__name__ == "CompressedRows", "5 sampled batches identical with compression on and off")
    # ---- B: growth capped (hard_max_gb tiny) -> the ring wraps
    c0, c1 = buf(False, block=1008, hard_gb=1e-9), buf(True, block=1008, hard_gb=1e-9)
    fr2 = frames(2300, seed=1)
    feed(c0, fr2), feed(c1, fr2)
    flush(c1)
    idx = np.arange(c0.capacity)
    check("B", c0.capacity == c1.capacity and bool((c0.observations[idx] == c1.observations[idx]).all()),
          f"capacity {c1.capacity}, {len(fr2)} rows written (> 2 laps), every row equal after wrap")
    # ---- C
    raw = len(fr) * OBS                               # the rows written, not the allocated block
    held = b1.observations.nbytes
    stored = b1.observations[np.arange(len(fr))]
    check("C", held < 0.6 * raw and int(stored.min()) < 128 < int(stored.max()) and bool((stored == fr).all()), f"held {held / 1e6:.2f} MB vs raw {raw / 1e6:.2f} MB ({raw / max(1, held):.2f}x), ratio of sealed {b1.observations.ratio():.2f}x")
    # ---- D: pending seals and a reopened chunk
    col = CompressedRows(64, (OBS,), chunk=16, background=True)
    rows = frames(64, seed=2)
    ok = True
    for i in range(64):
        col[i] = rows[i]
        ok &= bool((col[i] == rows[i]).all())
    col[3] = rows[40]                                 # reopen chunk 0 while its seal may be pending
    col[20] = rows[41]                                # move on: chunk 0 is sealed again
    col.flush()
    expect = rows.copy()
    expect[3], expect[20] = rows[40], rows[41]
    check("D", ok and bool((col[np.arange(64)] == expect).all()), "reads during pending seals equal; reopened chunk keeps its newest rows")
    # ---- E
    with tempfile.TemporaryDirectory() as td:
        p1, p0 = os.path.join(td, "c"), os.path.join(td, "u")
        b1.save(p1)
        b0.save(p0)
        l0, l1 = buf(False, block=4000), buf(True, block=4000)
        n0, n1 = l0.load(p1), l1.load(p0)
        flush(l1)
        k = min(n0, n1)
        i0, i1 = np.arange(k), np.arange(k)
        check("E", n0 == n1 == len(fr) and bool((l0.observations[i0] == l1.observations[i1]).all())
              and bool((l0.observations[i0] == b0.observations[np.arange(k)]).all()),
              f"loaded {n0} and {n1} rows across modes, identical")
    # ---- F
    bf = buf(False)
    check("F", type(bf.observations).__name__ == "BlockArray"
          and bf._row_bytes() == RB.bytes_per_row(OBS, ACT, 0, True, False), f"off: {type(bf.observations).__name__}, row bytes {bf._row_bytes()}")
    # ---- G
    allb = np.stack([np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8)[::-1], np.zeros(256, np.uint8),
                     np.full(256, 255, np.uint8)])
    rt = bool((decode(encode(allb), 4, (256,)) == allb).all())
    col2 = CompressedRows(32, (OBS,), chunk=16, background=False)
    for i in range(32):
        col2[i] = rows[i]
    col2.flush()
    data = bytearray(col2._sealed[0])
    import zlib
    raw0 = bytearray(zlib.decompress(bytes(data)))
    raw0[5] ^= 0xFF
    col2._sealed[0] = zlib.compress(bytes(raw0), 1)
    col2._cache.clear()
    check("G", rt and not bool((col2[np.arange(16)] == rows[:16]).all()), "every byte value round-trips; a corrupted chunk is detected as unequal")
    # ---- H
    bh = buf(True, block=4000, background=False)
    before = bh._row_bytes()
    feed(bh, fr[:16 * 40])
    flush(bh)
    est = bh.observations.bytes_per_row_estimate()
    measured = bh.observations._sealed_bytes / (bh.observations._sealed_count * 16)
    check("H", before < RB.bytes_per_row(OBS, ACT, 0, True, False) and bh.observations._sealed_count >= 32
          and abs(est - measured * 1.15) < 1e-6,
          f"charge {before} B/row before (raw {RB.bytes_per_row(OBS, ACT, 0, True, False)}), estimate {est:.0f} = measured {measured:.0f} x 1.15")
    if FAILS:
        print(f"[compressed_replay_smoke] FAILED: {', '.join(FAILS)}")
        return 1
    print("[compressed_replay_smoke] ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
