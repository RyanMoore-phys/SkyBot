"""Lifelong memory contracts (owner, 2026-11-04; world_model/lifelong_memory.py; GOV-022, ASS-030).

THE PROBLEM THIS ANSWERS. The world model's replay is a RAM ring: about 14,000 frames per stream on `main` (5.5 GB at 128 px),
about 45 minutes of play, overwritten oldest-first. ASS-029's portability tours forgot their first game by 1.9 to 3.5 x, and
on `main` an old game is gone from the replay entirely within the hour. The owner asked for five ways to keep the whole life;
each is a default-off part of `world_model.lifelong_memory`, and each has a contract here that would fail if it did nothing.

Contracts:
  A. (1) the codec is lossless (random frames, real gym frames) and compresses real frames >= 3 x.
  B. (1) the store survives a reopen; after a crash (no index, a half-written .tmp, a file deleted) it rebuilds from the files.
  C. (1) the byte budget holds after many chunks.
  D. (3) FIFO keeps no old chunk (the control); reservoir keeps the life evenly (first half ~ half of residents, oldest
     quarter present); (2) spaced keeps old AND is densest in the recent past.
  E. (4) informative retention keeps fewer duplicates than the base policy, evicts unlearnable noise before learnable chunks,
     and does not change the base policy's age profile beyond 0.2 (the guard).
  F. (2) the batch mix: a restart ends a chunk; short chunks are dropped; the last round(f x B) rows of a batch come from the
     store bit-exact, weights 1, ring rows untouched, ids returned; nothing mixes before min_chunks.
  G. (guard) a stalled writer never blocks the acting thread: chunks are dropped and counted.
  H. (guard) a low disk stops writing, counted, and writing resumes when space returns (not a latch).
  I. (5) latent archive on a real tiny world model (FiLM on, as live): eviction -> pending -> consolidated codes equal the
     model's own posterior argmax; the teacher-forced recursion reproduces observe_sequence's h exactly; rehearsal lowers its
     loss and moves no encoder or decoder weight; drifted codes are weighted down and retired; a dims change retires all.
  J. Default off: a buffer with no memory attached has no tap; attach_lifelong(None) detaches.

Run: PYTHONPATH=. python tests/world_model/_lifelong_memory_smoke.py
"""
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from developmental_ai.world_model import lifelong_memory as LM
from developmental_ai.world_model.lifelong_memory import ChunkStore, LifelongMemory, decode_chunk, encode_chunk, latent_rehearsal_loss

N = [0]
TMP = tempfile.mkdtemp(prefix="lm_smoke_")


def ok(msg):
    N[0] += 1
    print(f"  {N[0]}. ok    {msg}")


def cols_for(obs, A=6):
    T = len(obs)
    act = np.zeros((T, A), np.float32)
    act[np.arange(T), np.arange(T) % A] = 1.0
    return {"observations": obs, "actions": act, "rewards": np.zeros(T, np.float32), "dones": np.zeros(T, np.float32)}


def frames(rng, T=40, D=3 * 16 * 16, moving=True):
    base = (rng.random(D) * 255).astype(np.uint8)
    out = np.repeat(base[None], T, 0)
    if moving:
        for t in range(T):
            out[t, (t * 7) % D: (t * 7) % D + 20] = 255
    return out


def store(name, mb, **kw):
    return ChunkStore(os.path.join(TMP, name), mb * 1e6, seed=kw.pop("seed", 0), min_free_gb=0.0, **kw)


def contract_a():
    print("A. codec")
    rng = np.random.default_rng(0)
    c = cols_for((rng.random((40, 3 * 16 * 16)) * 255).astype(np.uint8))
    c["proprio"] = rng.standard_normal((40, 5)).astype(np.float32)
    d, meta = decode_chunk(encode_chunk(c, {"id": 1}))
    assert all(np.array_equal(c[k], d[k]) and c[k].dtype == d[k].dtype for k in c) and meta["id"] == 1
    ok("random frames and every column round-trip bit-exact")
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import brain_portability as B
        for g in ("cartpole", "cliffwalking"):
            obs, act = B.heldout(g, n=2, T=64)
            u8 = np.clip(np.round(obs[0] * 255), 0, 255).astype(np.uint8)
            blob = encode_chunk(cols_for(u8, act.shape[-1]), {})
            assert np.array_equal(decode_chunk(blob)[0]["observations"], u8)
            ratio = u8.nbytes / len(blob)
            assert ratio >= 3.0, (g, ratio)
            ok(f"{g}: 64 real frames lossless, compressed {ratio:.1f} x")
    except ImportError as e:
        ok(f"real gym frames skipped ({e}); the random-frame round trip above stands")


def contract_b():
    print("B. persistence and crash recovery")
    s = store("b", 10)
    rng = np.random.default_rng(1)
    ids = [s.add(cols_for(frames(rng)), i % 2) for i in range(6) if s.admit()]
    s.update_scores([ids[0]], [0.7])
    s.save_index()
    s2 = store("b", 10)
    assert sorted(s2.entries) == sorted(s.entries) and s2.offered == s.offered
    assert abs(s2.entries[ids[0]].err_last - 0.7) < 1e-6
    ok("a reopened store has the same chunks, clock and scores")
    for f in ("index.npz", "index.json"):
        os.remove(os.path.join(TMP, "b", f))
    with open(s.path(ids[1]) + ".tmp", "wb") as f:
        f.write(b"half")
    os.remove(s.path(ids[2]))
    s3 = store("b", 10)
    assert sorted(s3.entries) == sorted(set(ids) - {ids[2]}) and s3.counters["rebuilt"] == 5, (sorted(s3.entries), s3.counters)
    assert not os.path.exists(s.path(ids[1]) + ".tmp")
    assert s3.next_id > max(ids)
    ok("no index + a .tmp + a deleted file: rebuilt from the 5 headers, .tmp removed, ids never reused")
    assert s3.read(ids[3])[0]["observations"].shape == (40, 768)
    ok("a rebuilt chunk reads back")


def contract_c():
    print("C. byte budget")
    s = store("c", 0.2)
    rng = np.random.default_rng(2)
    for _ in range(80):
        if s.admit():
            s.add(cols_for(frames(rng)), 0)
    largest = max(e.nbytes for e in s.entries.values())
    assert s.bytes <= s.max_bytes + largest, (s.bytes, s.max_bytes)
    ok(f"80 chunks into 0.2 MB: {len(s)} kept, {s.bytes} bytes (budget {int(s.max_bytes)})")


def stream_ages(retention, n=400, informative=None, payload=None, seed=0, scores=None, tag=""):
    rng = np.random.default_rng(seed)
    one = len(encode_chunk(cols_for(frames(rng, moving=False)), {"sig": [0.0] * 96}))
    s = store(f"d_{retention}_{seed}_{bool(informative)}_{tag}", 40 * one / 1e6, retention=retention, informative=informative, seed=seed)
    kinds = {}
    for i in range(n):
        fr, kind = payload(i, rng) if payload else (frames(rng, moving=False), "x")
        if not s.admit():
            continue
        cid = s.add(cols_for(fr), 0)
        kinds[cid] = kind
        if scores:
            scores(s, cid, kind)
    return s, kinds


def contract_d():
    print("D. retention: fifo, reservoir, spaced")
    out = {}
    for r in ("fifo", "reservoir", "spaced"):
        s, _ = stream_ages(r)
        out[r] = (np.asarray([e.birth for e in s.entries.values()]), len(s))
    fb, k = out["fifo"]
    assert fb.min() > 400 - k - 3, (fb.min(), k)
    ok(f"fifo (the control): {k} kept, oldest birth {fb.min()} of 400: nothing old survives")
    rb, _ = out["reservoir"]
    first_half = float(np.mean(rb <= 200))
    assert 0.3 <= first_half <= 0.7 and (rb <= 100).any(), first_half
    ok(f"reservoir: {first_half:.2f} of residents from the first half of the life, oldest quarter present (oldest birth {rb.min()})")
    sb, _ = out["spaced"]
    recent, rrecent = float(np.mean(sb > 360)), float(np.mean(rb > 360))
    assert (sb <= 200).any() and recent > 2 * rrecent, (recent, rrecent)
    ok(f"spaced: keeps the first half (oldest birth {sb.min()}) and is densest recently ({recent:.2f} of residents in the newest 10 %, "
       f"reservoir {rrecent:.2f})")


def contract_e():
    print("E. informative retention")
    dup = frames(np.random.default_rng(99), moving=False)

    def payload(i, rng):
        f = frames(rng, moving=False)
        return (dup.copy(), "dup") if i % 2 == 0 else (f, "uniq")
    # Half of all offers are copies of one chunk. Once the store is full a copy is refused at the door (repeat_radius), and
    # evictions choose among same-age candidates, so copies admitted while it filled are culled as well.
    shares = {}
    for inf in (None, {"enabled": True, "candidates": 8}):
        s, kinds = stream_ages("reservoir", n=800, payload=payload, informative=inf, seed=3, tag="dup")
        shares[bool(inf)] = float(np.mean([kinds[c] == "dup" for c in s.entries]))
    assert shares[True] <= 0.2 and shares[False] >= 0.3, shares
    ok(f"duplicates among residents: {shares[False]:.2f} without, {shares[True]:.2f} with informative retention (half of offers are copies)")

    def payload2(i, rng):
        return frames(rng, moving=False), ("noise" if i % 2 else "learn")

    def scores(s, cid, kind):       # the trainer's per-sequence error: noise stays high, learnable falls
        for k in range(4):
            s.update_scores([cid], [1.0 if kind == "noise" else 1.0 / (1 + k)])
    s, kinds = stream_ages("reservoir", n=800, payload=payload2, informative={"enabled": True, "candidates": 8}, seed=4, scores=scores, tag="noise")
    noise = float(np.mean([kinds[c] == "noise" for c in s.entries]))
    assert noise < 0.4, noise
    ok(f"unlearnable noise is evicted first: {noise:.2f} of residents are noise (offered half and half)")
    # The guard: informativeness reorders only among the base policy's candidates, so where chunks are equally informative
    # the age profile is the base policy's. (With copies, the copies die young, so residents skew old; that is content, not
    # policy, and the unique chunks' own age profile still matches.)
    base, _ = stream_ages("reservoir", n=800, seed=5, tag="g0")
    inf, _ = stream_ages("reservoir", n=800, seed=5, informative={"enabled": True, "candidates": 8}, tag="g1")
    dup_s, dup_k = stream_ages("reservoir", n=800, payload=payload, informative={"enabled": True, "candidates": 8}, seed=3, tag="dup2")
    fb = float(np.mean([e.birth <= 400 for e in base.entries.values()]))
    fi = float(np.mean([e.birth <= 400 for e in inf.entries.values()]))
    fu = float(np.mean([e.birth <= 400 for c, e in dup_s.entries.items() if dup_k[c] == "uniq"]))
    assert abs(fb - fi) <= 0.2 and abs(fb - fu) <= 0.25, (fb, fi, fu)
    ok(f"the guard: first-half share {fi:.2f} with informative, {fb:.2f} without; unique chunks among copies {fu:.2f} (age profile kept)")


def memory(name, **cfg):
    c = {"dir": os.path.join(TMP, name), "chunk_len": 40, "min_len": 33, "min_chunks": 2, "long_fraction": 0.25, "max_gb": 1.0,
         "min_free_gb": 0.0}
    c.update(cfg)
    return LifelongMemory(c, num_streams=2, obs_dim=768, action_dim=6, proprio_dim=0)


def contract_f():
    print("F. the batch mix")
    m = memory("f")
    rng = np.random.default_rng(6)
    for t in range(85):
        for s in (0, 1):
            m.observe(s, (rng.random(768) * 255).astype(np.uint8), np.eye(6, dtype=np.float32)[t % 6], 0.0, False,
                      restart=(s == 1 and t == 50))
    m.drain()
    assert len(m.store) == 3 and m.counters["short_dropped"] == 1, (len(m.store), m.counters)
    ok("stream 0: two 40-row chunks; stream 1: one 40-row chunk, then the restart at row 50 ended an 11-row chunk (dropped)")
    B, T = 8, 32
    batch = {"observations": torch.zeros(B, T, 768), "actions": torch.zeros(B, T, 6), "rewards": torch.zeros(B, T),
             "continues": torch.ones(B, T), "weights": torch.full((B, T), 0.5), "start_indices": np.zeros((B, 2), np.int64)}
    out = m.mix_into(batch, T)
    assert out["_lm_n_hot"] == 6 and len(out["_lm_ids"]) == 2 and out["observations"].shape == (B, T, 768)
    assert torch.equal(out["observations"][:6], batch["observations"][:6]) and torch.all(out["weights"][6:] == 1)
    assert torch.all(out["weights"][:6] == 0.5)
    stored = m.store.read(out["_lm_ids"][0])[0]["observations"].astype(np.float32) / 255.0
    row = out["observations"][6].numpy()
    assert any(np.array_equal(row, stored[i:i + T]) for i in range(len(stored) - T + 1))
    ok("2 of 8 rows replaced by store windows bit-exact; 6 ring rows and their weights untouched; store rows weight 1")
    m2 = memory("f2", min_chunks=99)
    assert m2.mix_into(batch, T) is batch
    ok("below min_chunks the batch is returned unchanged")
    m.close()
    m2.close()


def contract_g():
    print("G. a stalled writer never blocks the acting thread")
    m = memory("g", writer_queue=1, chunk_len=33)
    real = m.store.add

    def slow(*a, **k):
        time.sleep(0.5)
        return real(*a, **k)
    m.store.add = slow
    rng = np.random.default_rng(7)
    t0 = time.perf_counter()
    for t in range(33 * 6):
        m.observe(0, (rng.random(768) * 255).astype(np.uint8), np.eye(6, dtype=np.float32)[t % 6], 0.0, False)
    dt = time.perf_counter() - t0
    assert m.counters["queue_dropped"] >= 3 and dt < 0.5, (m.counters, dt)
    ok(f"6 chunks offered to a writer taking 0.5 s each: {m.counters['queue_dropped']} dropped and counted, acting took {dt:.2f} s")
    m.close()


def contract_h():
    print("H. low disk: stop, count, resume")
    s = store("h", 10)
    s.min_free_gb = 1e9
    rng = np.random.default_rng(8)
    assert s.add(cols_for(frames(rng)), 0) is None and s.counters["disk_low"] == 1 and len(s) == 0
    s.min_free_gb = 0.0
    assert s.add(cols_for(frames(rng)), 0) is not None and len(s) == 1
    ok("refused while the disk is 'low', counted, and the next chunk is written once space returns")


def tiny_wm(det=32, stoch=4, classes=4):
    from developmental_ai.world_model.rssm import WorldModel
    torch.manual_seed(0)
    return WorldModel(obs_dim=768, action_dim=6, stochastic_size=stoch, stochastic_classes=classes, deterministic_size=det, hidden_dim=32,
                      pixel_obs=True, image_size=16, film_conditioning=True, recon_reduction="sum", inverse_input="embed")


def contract_i():
    print("I. latent archive (part 5)")
    rng = np.random.default_rng(9)
    one = len(encode_chunk(cols_for((rng.random((40, 768)) * 255).astype(np.uint8)), {"sig": [0.0] * 96}))
    m = memory("i", max_gb=6 * one / 1e9, latent_archive={"enabled": True, "every": 1, "batch": 4, "probes": 2, "probe_every_blocks": 1,
                                                         "consolidate_per_block": 50})
    for t in range(40 * 14):
        m.observe(t % 2, (rng.random(768) * 255).astype(np.uint8), np.eye(6, dtype=np.float32)[t % 6], 0.0, t % 97 == 96)
    m.drain()
    assert len(m.store.pending) > 0 and m.store.bytes <= m.store.max_bytes + one
    ok(f"evicted chunks wait for encoding: {len(m.store.pending)} pending, {len(m.store)} resident")
    wm = tiny_wm()
    first_pending = list(m.store.pending)[0]
    raw = m.store.read(first_pending)[0]
    n = m.consolidate(wm)
    assert n > 0 and len(m.latent) > 0 and not os.path.exists(m.store.path(first_pending))
    first = m.latent.read(min(m.latent.entries))[0]["codes"]
    with torch.no_grad():
        wm.eval()
        st, info = wm.observe_sequence(torch.from_numpy(raw["observations"].astype(np.float32) / 255)[None], torch.from_numpy(raw["actions"])[None])
    want = info["posterior_logits"].view(40, 4, 4).argmax(-1).numpy().astype(np.uint8)
    assert first.dtype == np.uint8 and first.shape == (40, 4) and np.array_equal(first, want)
    ok(f"{n} chunks consolidated: pixels deleted, codes uint8 (40 x 4) equal the model's own posterior argmax")
    _, mm = latent_rehearsal_loss(wm, torch.from_numpy(want).long()[None], torch.from_numpy(raw["actions"])[None], torch.ones(1, 40),
                                  return_h=True)
    assert torch.allclose(mm["h"], st["h"], atol=1e-5), float((mm["h"] - st["h"]).abs().max())
    ok("the teacher-forced recursion reproduces observe_sequence's h exactly (FiLM on, as live)")
    wm.train()
    enc = [p.detach().clone() for p in wm.encoder.parameters()]
    dec = [p.detach().clone() for p in wm.decoder.parameters()]
    losses = [m.latent_step(wm, 32)["latent_dyn"] for _ in range(40)]
    assert np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5]), (losses[:5], losses[-5:])
    assert all(torch.equal(a, b) for a, b in zip(enc, wm.encoder.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(dec, wm.decoder.parameters()))
    ok(f"40 rehearsal steps: dynamics loss {np.mean(losses[:5]):.2f} -> {np.mean(losses[-5:]):.2f}; encoder and decoder unchanged")
    lid = min(m.latent.entries)
    e = m.latent.entries[lid]
    pins = list(m.probe_hist[-1]["codes"])
    assert pins
    m.probe_hist.appendleft({"step": -1, "dims": e.dims, "codes": {c: (m.probe_hist[-1]["codes"][c] + 1) % 4 for c in pins}})
    e.tag = -1
    assert m.entry_weight(e) == 0.0
    for _ in range(60):
        m.latent_step(wm, 32)
        if lid not in m.latent.entries:
            break
    assert lid not in m.latent.entries and m.latent.counters["retired"] >= 1
    ok("an entry from before a total code drift weighs 0 and is retired when drawn")
    big = tiny_wm(det=64)
    m.consolidate(big)
    assert all(x.dims == LM.pack_dims(64, 4, 4) for x in m.latent.entries.values())
    assert len(m.probe_hist) == 1 and m.probe_hist[0]["dims"] == LM.pack_dims(64, 4, 4)
    ok("a growth (det 32 -> 64): every older archive entry retired, the probe history restarted")
    m.close()


def contract_j():
    print("J. default off")
    from developmental_ai.world_model.replay_buffer import MultiStreamReplayBuffer
    rb = MultiStreamReplayBuffer(num_streams=2, capacity=2000, obs_dim=768, action_dim=6, obs_uint8=True)
    assert all(getattr(s, "lifelong_tap", None) is None for s in rb.streams)
    rb.add(np.zeros(768, np.float32), 0, 0.0, False, stream=0)
    ok("a buffer with no memory has no tap and adds as before")
    m = memory("j")
    rb.attach_lifelong(m)
    for t in range(40):
        rb.add(np.full(768, 0.5, np.float32), t % 6, 0.0, False, stream=1)
    m.drain()
    assert len(m.store) == 1 and m.counters["rows"] == 40
    rb.attach_lifelong(None)
    rb.add(np.zeros(768, np.float32), 0, 0.0, False, stream=0)
    assert m.counters["rows"] == 40
    ok("attach_lifelong feeds every add (40 rows -> 1 chunk); attach_lifelong(None) detaches")
    m.close()


if __name__ == "__main__":
    try:
        for c in (contract_a, contract_b, contract_c, contract_d, contract_e, contract_f, contract_g, contract_h, contract_i, contract_j):
            c()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("[_lifelong_memory_smoke] ALL PASS")
