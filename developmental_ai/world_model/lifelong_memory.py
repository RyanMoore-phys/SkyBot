"""Lifelong memory: a replay that keeps the whole life, not the last hour (2026-11-04, owner request; RES-016, GOV-022, ASS-030).

WHY. The world model's replay is a RAM ring of about 14,000 frames per stream on `main` (5.5 GB at 128 px), about 45 minutes of
play, overwritten oldest-first. So everything older than the hour is gone, and nothing can rehearse it: the portability tours of
ASS-029 forgot their first game by 1.9 to 3.5 x even with every game still in the (unfilled) replay. This module adds a memory
beside that ring, behind `world_model.lifelong_memory.enabled` (default off: nothing here is built, no file is written).

FIVE PARTS, each its own switch so each can be A/B tested alone (the owner's five, 2026-11-04):
  1. STORE ON DISK, COMPRESSED (always, when enabled). Every transition the ring receives is also cut into chunks of
     `chunk_len` consecutive rows of one stream and written to disk, frames delta-coded along time and zlib-compressed
     (LOSSLESS: a lossy codec would teach the decoder its artefacts). Writing runs on a background thread; the acting
     thread only appends a row and, once per chunk, stacks it.
  2. TIERS. hot = the RAM ring (unchanged), warm = this store, cold = the latent archive (5). Each world-model batch takes
     `long_fraction` of its rows from the warm store and the rest from the ring as before: the balance of recent and
     lifetime that keeps a new game learnable and an old one rehearsed. `retention: spaced` thins the warm store with age
     (equal numbers per doubling of age: recent dense, old sparse, never zero).
  3. RESERVOIR (`retention: reservoir`). Once full, the n-th chunk offered is kept with probability K/n and replaces a
     uniform resident (Vitter's algorithm R), so every moment of the life is equally likely to be in the store. FIFO is
     kept as `retention: fifo`, the control.
  4. INFORMATIVE (`informative.enabled`). The base retention proposes `candidates` victims; the least informative goes.
     Value = uniqueness x surprise, with a noise guard: uniqueness is the distance of a chunk's thumbnail signature to its
     nearest resident (self-normalised), surprise is the world model's own per-sequence error the last time the chunk was
     trained on, and a chunk whose high error never falls (unlearnable noise) is halved. It only reorders among the base
     policy's candidates, so the base policy keeps the age profile (the guard: it cannot fill the store with noise).
  5. LATENT ARCHIVE (`latent_archive.enabled`). A chunk evicted from the warm store is not lost: on the trainer thread it is
     encoded by the CURRENT world model into its posterior codes (one class index per categorical per step: 16 bytes a
     step at tiny against ~5 KB of compressed pixels) and kept in a second store. Every `every` world-model steps the
     dynamics (GRU, prior, continue head) are rehearsed on archived code sequences, teacher-forced; the encoder and
     decoder get no gradient (they cannot: there are no pixels). STALE CODES: pinned probe chunks are re-encoded every
     `probe_every_blocks` blocks; an archived entry is weighted by the code agreement between now and the probe snapshot
     of its own time, and retired once that agreement falls below `agreement_floor`. A growth changes the code shape, so
     older entries are retired (the pixel store survives a growth: pixels are model-independent).

Guards (CLAUDE.md 4.1, each with its escape): a full writer queue drops the chunk and counts it (the ring still has it); a disk
below `min_free_gb` stops writing and re-checks every chunk; too many chunks waiting for consolidation drops the oldest; a
retired archive entry is replaced by every new consolidation. Universal: nothing here reads a game's identity or engine.
Contracts: tests/world_model/_lifelong_memory_smoke.py.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import shutil
import struct
import threading
import time
import zlib
from collections import OrderedDict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MAGIC = b"SKLM1"
SIG_DIM = 96            # thumbnail signature: 4 x 4 x 3 time-mean + 4 x 4 x 3 time-std (or 48 + 48 evenly spaced pixels)
RETENTIONS = ("fifo", "reservoir", "spaced")


# ---------------------------------------------------------------- codec (part 1)
def encode_chunk(cols: Dict[str, np.ndarray], meta: Dict[str, Any], level: int = 3) -> bytes:
    """Lossless: `observations` (uint8, T x D) delta-coded along time, every column zlib-compressed. The header carries the
    meta (so an index can be rebuilt from the files alone) and each column's dtype, shape and blob length."""
    blobs, layout = [], []
    for name, a in cols.items():
        a = np.ascontiguousarray(a)
        delta = name == "observations" and a.dtype == np.uint8 and a.ndim == 2 and len(a) > 1
        raw = a
        if delta:
            raw = a.copy()
            raw[1:] = a[1:] - a[:-1]          # uint8 wraps: the exact inverse is a cumulative sum mod 256
        b = zlib.compress(raw.tobytes(), level)
        blobs.append(b)
        layout.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "len": len(b), "delta": bool(delta)})
    head = json.dumps(dict(meta, cols=layout), separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(head)) + head + b"".join(blobs)


def read_header(data_or_path) -> Dict[str, Any]:
    if isinstance(data_or_path, (bytes, bytearray)):
        data = bytes(data_or_path)
    else:
        with open(data_or_path, "rb") as f:
            data = f.read(9)
            if data[:5] != MAGIC or len(data) < 9:
                raise ValueError("not a lifelong-memory chunk")
            (n,) = struct.unpack("<I", data[5:9])
            data = data + f.read(n)
    if data[:5] != MAGIC:
        raise ValueError("not a lifelong-memory chunk")
    (n,) = struct.unpack("<I", data[5:9])
    return json.loads(data[9:9 + n].decode())


def decode_chunk(data: bytes) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    meta = read_header(data)
    (n,) = struct.unpack("<I", data[5:9])
    off = 9 + n
    cols = {}
    for c in meta["cols"]:
        raw = zlib.decompress(data[off:off + c["len"]])
        off += c["len"]
        a = np.frombuffer(raw, dtype=np.dtype(c["dtype"])).reshape(c["shape"]).copy()
        if c["delta"]:
            a = np.cumsum(a, axis=0, dtype=np.uint8)
        cols[c["name"]] = a
    return cols, meta


def signature(obs_u8: np.ndarray) -> np.ndarray:
    """A chunk's thumbnail (part 4): 4 x 4 per-channel means of the time-mean and time-std frames, in [0, 1]."""
    x = obs_u8.astype(np.float32) / 255.0
    T, D = x.shape
    s = int(round(math.sqrt(D / 3))) if D % 3 == 0 else 0
    if s >= 4 and 3 * s * s == D:
        k = s // 4
        img = x.reshape(T, 3, s, s)[:, :, : 4 * k, : 4 * k].reshape(T, 3, 4, k, 4, k).mean(axis=(3, 5))
        out = np.concatenate([img.mean(0).ravel(), img.std(0).ravel()])
    else:
        idx = np.linspace(0, D - 1, SIG_DIM // 2).astype(int)
        out = np.concatenate([x[:, idx].mean(0), x[:, idx].std(0)])
    return out.astype(np.float32)


# ---------------------------------------------------------------- one store on disk (parts 1, 3, 4)
class _Entry:
    __slots__ = ("id", "birth", "stream", "n", "nbytes", "pinned", "pending", "err_first", "err_last", "n_meas", "tag", "dims")

    def __init__(self, id, birth, stream, n, nbytes, pinned=False, pending=False, err_first=float("nan"), err_last=float("nan"),
                 n_meas=0, tag=0, dims=0):
        self.id, self.birth, self.stream, self.n, self.nbytes = int(id), int(birth), int(stream), int(n), int(nbytes)
        self.pinned, self.pending = bool(pinned), bool(pending)
        self.err_first, self.err_last, self.n_meas = float(err_first), float(err_last), int(n_meas)
        self.tag, self.dims = int(tag), int(dims)


def pack_dims(det: int, stoch: int, classes: int) -> int:
    return (int(det) << 32) | (int(stoch) << 16) | int(classes)


class ChunkStore:
    """Chunks on disk under `root`, an index in RAM (saved as index.npz + index.json), and a retention policy.
    Thread-safe: every index change holds `lock`; file reads happen outside it and tolerate a chunk evicted meanwhile."""

    def __init__(self, root: str, max_bytes: float, retention: str = "reservoir", spaced_unit: int = 8,
                 informative: Optional[Dict[str, Any]] = None, seed: int = 0, min_free_gb: float = 20.0, level: int = 3,
                 keep_evicted: bool = False):
        if retention not in RETENTIONS:
            raise ValueError(f"retention must be one of {RETENTIONS}, got {retention!r}")
        self.root = root
        self.max_bytes = float(max_bytes)
        self.retention = retention
        self.spaced_unit = max(1, int(spaced_unit))
        inf = dict(informative or {})
        self.informative = bool(inf.get("enabled", False))
        self.candidates = max(1, int(inf.get("candidates", 4)))
        self.dedup_sample = max(8, int(inf.get("dedup_sample", 256)))
        self.repeat_radius = max(0.0, float(inf.get("repeat_radius", 0.05)))
        self.min_free_gb = float(min_free_gb)
        self.level = int(level)
        self.keep_evicted = bool(keep_evicted)       # part 5: an evicted chunk waits for consolidation instead of being deleted
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self.entries: Dict[int, _Entry] = {}
        self.sigs: Dict[int, np.ndarray] = {}
        self._ids: List[int] = []                    # residents that can be sampled (not pending), for O(1) uniform draws
        self._pos: Dict[int, int] = {}
        self.pending: "OrderedDict[int, _Entry]" = OrderedDict()
        self.bytes = 0
        self.next_id = 0
        self.offered = 0                             # chunks ever offered (the n of K/n, and the age clock)
        self.counters = {"written": 0, "rejected": 0, "rejected_repeat": 0, "evicted": 0, "evicted_informative": 0, "disk_low": 0, "missing": 0,
                         "rebuilt": 0, "pending_dropped": 0, "retired": 0}
        os.makedirs(root, exist_ok=True)
        self._open()

    # -- files
    def path(self, cid: int) -> str:
        return os.path.join(self.root, f"{cid // 1000:06d}", f"{cid:09d}.lm")

    def _open(self) -> None:
        idx, js = os.path.join(self.root, "index.npz"), os.path.join(self.root, "index.json")
        try:
            with open(js) as f:
                meta = json.load(f)
            z = np.load(idx)
            self.next_id, self.offered = int(meta["next_id"]), int(meta["offered"])
            self.counters.update(meta.get("counters", {}))
            for i in range(len(z["id"])):
                e = _Entry(z["id"][i], z["birth"][i], z["stream"][i], z["n"][i], z["nbytes"][i], z["pinned"][i], z["pending"][i],
                           z["err_first"][i], z["err_last"][i], z["n_meas"][i], z["tag"][i], z["dims"][i])
                self._insert(e, z["sig"][i].astype(np.float32))
        except (OSError, ValueError, KeyError):
            pass
        self._reconcile()

    def _reconcile(self) -> None:
        """Files the index does not know (a crash after a write, before an index save) are re-read from their headers;
        index entries whose file is gone are dropped; half-written .tmp files are removed."""
        on_disk = {}
        for d, _, files in os.walk(self.root):
            for fn in files:
                p = os.path.join(d, fn)
                if fn.endswith(".lm.tmp"):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                elif fn.endswith(".lm"):
                    try:
                        on_disk[int(fn[:-3])] = p
                    except ValueError:
                        pass
        with self.lock:
            for cid in [c for c in list(self.entries) + list(self.pending) if c not in on_disk]:
                self._remove(cid, unlink=False)
                self.counters["missing"] += 1
            for cid, p in on_disk.items():
                if cid in self.entries or cid in self.pending:
                    continue
                try:
                    h = read_header(p)
                    e = _Entry(cid, h.get("birth", cid), h.get("stream", 0), h.get("n", 0), os.path.getsize(p),
                               tag=h.get("tag", 0), dims=h.get("dims", 0))
                    self._insert(e, np.asarray(h.get("sig", [0.0] * SIG_DIM), np.float32))
                    self.counters["rebuilt"] += 1
                except (OSError, ValueError, KeyError):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                self.next_id = max(self.next_id, cid + 1)
                self.offered = max(self.offered, self.next_id)

    def save_index(self) -> None:
        with self.lock:
            es = list(self.entries.values()) + list(self.pending.values())
            arr = lambda f, dt: np.asarray([getattr(e, f) for e in es], dt)  # noqa: E731
            sig = (np.stack([self.sigs.get(e.id, np.zeros(SIG_DIM, np.float32)) for e in es]).astype(np.float16) if es
                   else np.zeros((0, SIG_DIM), np.float16))
            tmp = os.path.join(self.root, "index.npz.tmp")
            with open(tmp, "wb") as f:
                np.savez(f, id=arr("id", np.int64), birth=arr("birth", np.int64), stream=arr("stream", np.int32), n=arr("n", np.int32),
                         nbytes=arr("nbytes", np.int64), pinned=arr("pinned", bool), pending=arr("pending", bool),
                         err_first=arr("err_first", np.float32), err_last=arr("err_last", np.float32), n_meas=arr("n_meas", np.int32),
                         tag=arr("tag", np.int64), dims=arr("dims", np.int64), sig=sig)
            os.replace(tmp, os.path.join(self.root, "index.npz"))
            with open(os.path.join(self.root, "index.json.tmp"), "w") as f:
                json.dump({"next_id": self.next_id, "offered": self.offered, "counters": self.counters, "retention": self.retention,
                           "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
            os.replace(os.path.join(self.root, "index.json.tmp"), os.path.join(self.root, "index.json"))

    # -- index bookkeeping
    def _insert(self, e: _Entry, sig: np.ndarray) -> None:
        if e.pending:
            self.pending[e.id] = e
        else:
            self.entries[e.id] = e
            self._pos[e.id] = len(self._ids)
            self._ids.append(e.id)
            self.bytes += e.nbytes
        self.sigs[e.id] = sig

    def _detach(self, cid: int) -> Optional[_Entry]:
        e = self.entries.pop(cid, None)
        if e is None:
            return None
        i = self._pos.pop(cid)
        last = self._ids.pop()
        if last != cid:
            self._ids[i] = last
            self._pos[last] = i
        self.bytes -= e.nbytes
        return e

    def _remove(self, cid: int, unlink: bool = True) -> None:
        e = self._detach(cid)
        if e is None:
            e = self.pending.pop(cid, None)
        if e is None:
            return
        self.sigs.pop(cid, None)
        if unlink:
            try:
                os.remove(self.path(cid))
            except OSError:
                pass

    def __len__(self) -> int:
        return len(self._ids)

    # -- admission and retention
    def admit(self) -> bool:
        """Called before a chunk is written. Reservoir: once the store is full, the n-th chunk is kept with probability K/n."""
        with self.lock:
            self.offered += 1
            # "full" = the next chunk would need an eviction. Comparing bytes < max_bytes was wrong (found by contract D): each
            # eviction leaves the store just under budget, so every chunk was admitted and old chunks decayed away.
            mean = self.bytes / max(1, len(self._ids))
            if self.retention != "reservoir" or not self._ids or self.bytes + mean <= self.max_bytes:
                return True
            if self.rng.random() < len(self._ids) / float(self.offered):
                return True
            self.counters["rejected"] += 1
            return False

    def add(self, cols: Dict[str, np.ndarray], stream: int, tag: int = 0, dims: int = 0, sig: Optional[np.ndarray] = None,
            extra: Optional[Dict[str, Any]] = None) -> Optional[int]:
        """Write one chunk (already admitted) and evict until the store fits. Returns the chunk id, or None if refused."""
        if self.min_free_gb > 0:
            try:
                if shutil.disk_usage(self.root).free < self.min_free_gb * 1e9:
                    self.counters["disk_low"] += 1
                    return None
            except OSError:
                pass
        n = int(len(next(iter(cols.values()))))
        if sig is None:
            sig = signature(cols["observations"]) if "observations" in cols else np.zeros(SIG_DIM, np.float32)
        if self.informative and self._is_repeat(sig):
            with self.lock:
                self.counters["rejected_repeat"] = self.counters.get("rejected_repeat", 0) + 1
                # a repeat is not part of the life the reservoir samples: it neither ages the store nor counts toward K/n
                # (counting it skewed the unique chunks old, 0.63 against 0.36; contract E)
                self.offered = max(0, self.offered - 1)
            return None
        with self.lock:
            cid = self.next_id
            self.next_id += 1
            birth = self.offered
        data = encode_chunk(cols, dict(extra or {}, id=cid, birth=birth, stream=int(stream), n=n, tag=int(tag), dims=int(dims),
                                       sig=[round(float(v), 4) for v in sig]), self.level)
        p = self.path(cid)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "wb") as f:
            f.write(data)
        os.replace(p + ".tmp", p)
        with self.lock:
            self._insert(_Entry(cid, birth, stream, n, len(data), tag=tag, dims=dims), np.asarray(sig, np.float32))
            self.counters["written"] += 1
            self._enforce(protect=cid)
        return cid

    def _enforce(self, protect: Optional[int] = None) -> None:
        while self.bytes > self.max_bytes and len(self._ids) > 1:
            victim = self._choose_victim(protect)
            if victim is None:
                break
            self.counters["evicted"] += 1
            if self.keep_evicted:
                e = self._detach(victim)                # pending chunks are counted by number (pending_max), not in the budget
                e.pending = True
                self.pending[victim] = e
            else:
                self._remove(victim)

    def _candidates(self, protect: Optional[int]) -> List[int]:
        """The base policy's victim first (the ANCHOR: it decides which age is evicted), then, for informative retention, the
        anchor's nearest neighbours in age. Choosing among same-age chunks keeps the base policy's age profile; choosing among
        any chunks would not (found by contract E: survivors of many rounds are the most unique, so a free choice skewed the
        store old, 0.72 against 0.36 of residents from the first half)."""
        ids = [i for i in self._ids if i != protect and not self.entries[i].pinned]
        if not ids:
            return []
        m = self.candidates if self.informative else 1
        if self.retention == "fifo":
            ids.sort(key=lambda i: self.entries[i].birth)
            return ids[:m]
        pool = ids
        if self.retention == "spaced":
            # equal numbers per doubling of age; the victim comes from the fullest band (ties: the older band)
            now = self.offered
            bands: Dict[int, List[int]] = {}
            for i in ids:
                age = max(0, now - self.entries[i].birth)
                bands.setdefault(int(math.log2(1 + age / self.spaced_unit)), []).append(i)
            pool = bands[max(bands, key=lambda k: (len(bands[k]), k))]
        anchor = pool[int(self.rng.integers(len(pool)))]
        if m == 1:
            return [anchor]
        b0 = self.entries[anchor].birth
        near = sorted((i for i in pool if i != anchor), key=lambda i: abs(self.entries[i].birth - b0))[: m - 1]
        return [anchor] + near

    def _choose_victim(self, protect: Optional[int]) -> Optional[int]:
        cands = self._candidates(protect)
        if not cands:
            return None
        if not self.informative or len(cands) == 1:
            return cands[0]
        j = int(np.argmin(self._values(cands)))
        if j != 0:
            self.counters["evicted_informative"] += 1
        return cands[j]

    def _is_repeat(self, sig: np.ndarray) -> bool:
        """Informative retention at the door: once the store is full, a chunk whose signature lies within `repeat_radius` of
        the median nearest-neighbour distance of a resident is a repeat and is not written. Rejecting at the door cannot
        skew the age of what is kept; before the store is full nothing is refused."""
        with self.lock:
            if len(self._ids) < 2 or self.bytes + self.bytes / len(self._ids) <= self.max_bytes:
                return False
            pool = (list(self._ids) if len(self._ids) <= self.dedup_sample
                    else [self._ids[j] for j in self.rng.choice(len(self._ids), self.dedup_sample, replace=False)])
            P = np.stack([self.sigs[i] for i in pool])
        dp = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(dp, np.inf)
        m = dp.min(1)
        fin = m[np.isfinite(m) & (m > 0)]
        ref = float(np.median(fin)) if len(fin) else 0.0
        if ref <= 0:
            return False
        return float(np.sqrt(((P - sig[None]) ** 2).sum(-1)).min()) <= self.repeat_radius * ref

    def _values(self, cands: List[int]) -> np.ndarray:
        """Uniqueness x (0.5 + 0.5 surprise) x noise guard, for each candidate (part 4)."""
        pool = (list(self._ids) if len(self._ids) <= self.dedup_sample
                else [self._ids[j] for j in self.rng.choice(len(self._ids), self.dedup_sample, replace=False)])
        P = np.stack([self.sigs[i] for i in pool])
        C = np.stack([self.sigs[i] for i in cands])
        d = np.sqrt(((C[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        where = {pid: k for k, pid in enumerate(pool)}
        for a, cid in enumerate(cands):
            if cid in where:
                d[a, where[cid]] = np.inf
        nn = d.min(1)
        if len(pool) > 1:
            dp = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(dp, np.inf)
            m = dp.min(1)
            ref = float(np.median(m[np.isfinite(m)])) if np.isfinite(m).any() else 1.0
        else:
            ref = 1.0
        uniq = np.clip(nn / max(ref, 1e-6), 0.0, 1.0)
        errs = [self.entries[i].err_last for i in pool if self.entries[i].n_meas > 0]
        med = float(np.median(errs)) if errs else 1.0
        out = []
        for a, cid in enumerate(cands):
            e = self.entries[cid]
            s = e.err_last / (e.err_last + max(med, 1e-12)) if (e.n_meas > 0 and math.isfinite(e.err_last)) else 0.5
            guard = 0.5 if (e.n_meas >= 3 and s > 0.5 and e.err_last >= 0.9 * e.err_first) else 1.0
            out.append(uniq[a] * (0.5 + 0.5 * s) * guard)
        return np.asarray(out)

    def update_scores(self, ids, errs) -> None:
        with self.lock:
            for cid, err in zip(ids, np.asarray(errs, np.float64).reshape(-1)):
                e = self.entries.get(int(cid))
                if e is None or not math.isfinite(err):
                    continue
                if e.n_meas == 0:
                    e.err_first = float(err)
                e.err_last = float(err)
                e.n_meas += 1

    # -- reading
    def sample_ids(self, k: int, accept=None, tries: int = 4) -> List[int]:
        with self.lock:
            if not self._ids:
                return []
            out = []
            for _ in range(k * tries):
                cid = self._ids[int(self.rng.integers(len(self._ids)))]
                if accept is None or accept(self.entries[cid]):
                    out.append(cid)
                if len(out) >= k:
                    break
            return out

    def read(self, cid: int) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, Any]]]:
        try:
            with open(self.path(cid), "rb") as f:
                return decode_chunk(f.read())
        except (OSError, ValueError, zlib.error):
            with self.lock:
                self.counters["missing"] += 1
            return None

    def ages(self) -> np.ndarray:
        with self.lock:
            return np.asarray([self.offered - self.entries[i].birth for i in self._ids], np.int64)


# ---------------------------------------------------------------- the memory the trainer holds (parts 2 and 5)
class LifelongMemory:
    def __init__(self, cfg: Dict[str, Any], num_streams: int, obs_dim: int, action_dim: int, proprio_dim: int = 0,
                 store_timing: bool = False):
        if store_timing:
            raise ValueError("lifelong_memory does not store transition timing (world_model.experimental elapsed_time)")
        self.cfg = dict(cfg)
        g = self.cfg.get
        self.num_streams, self.obs_dim, self.action_dim = int(num_streams), int(obs_dim), int(action_dim)
        self.proprio_dim = int(proprio_dim or 0)
        self.dir = str(g("dir", "brain_universal/lifelong_memory"))
        self.chunk_len = max(4, int(g("chunk_len", 64)))
        self.min_len = max(2, int(g("min_len", 33)))
        self.long_fraction = min(1.0, max(0.0, float(g("long_fraction", 0.25))))
        self.min_chunks = max(1, int(g("min_chunks", 16)))
        self.cache_chunks = max(0, int(g("cache_chunks", 32)))
        lat = dict(g("latent_archive") or {})
        self.latent_on = bool(lat.get("enabled", False))
        seed = int(g("seed", 0))
        self.store = ChunkStore(os.path.join(self.dir, "pixels"), float(g("max_gb", 50.0)) * 1e9, str(g("retention", "reservoir")),
                                int(g("spaced_unit", 8)), g("informative") or {}, seed, float(g("min_free_gb", 20.0)), int(g("level", 3)),
                                keep_evicted=self.latent_on)
        self.latent = None
        if self.latent_on:
            self.latent = ChunkStore(os.path.join(self.dir, "latent"), float(lat.get("max_gb", 2.0)) * 1e9,
                                     str(lat.get("retention", "reservoir")), 8, None, seed + 1, float(g("min_free_gb", 20.0)), int(g("level", 3)))
            self.lat_every = max(1, int(lat.get("every", 4)))
            self.lat_batch = max(1, int(lat.get("batch", 8)))
            self.lat_weight = float(lat.get("weight", 1.0))
            self.pending_max = max(1, int(lat.get("pending_max", 256)))
            self.per_block = max(0, int(lat.get("consolidate_per_block", 8)))
            self.n_probes = max(0, int(lat.get("probes", 8)))
            self.probe_every = max(1, int(lat.get("probe_every_blocks", 4)))
            self.floor = min(0.99, max(0.0, float(lat.get("agreement_floor", 0.5))))
            self.probe_hist: deque = deque(maxlen=max(2, int(lat.get("probe_history", 16))))
            self._load_probes()
        self.need_scores = bool((g("informative") or {}).get("enabled", False))
        self._acc: List[Dict[str, list]] = [self._empty() for _ in range(self.num_streams)]
        self._q: "queue.Queue" = queue.Queue(maxsize=max(1, int(g("writer_queue", 64))))
        self._cache: "OrderedDict[int, Dict[str, np.ndarray]]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self.counters = {"rows": 0, "chunks_offered": 0, "short_dropped": 0, "queue_dropped": 0, "mixed_rows": 0, "mixed_batches": 0,
                         "shape_skipped": 0, "latent_steps": 0, "consolidated": 0, "latent_skipped": 0, "write_errors": 0}
        self.last: Dict[str, float] = {}
        self._steps = 0
        self._blocks = 0
        self._closed = False
        self._writer = threading.Thread(target=self._write_loop, name="lifelong-memory-writer", daemon=True)
        self._writer.start()

    @staticmethod
    def _empty() -> Dict[str, list]:
        return {"observations": [], "actions": [], "rewards": [], "dones": [], "proprio": []}

    # -- acting thread: one row per transition (the tap in ReplayBuffer.add)
    def observe(self, stream: int, observation, action, reward, done, restart=False, proprio=None) -> None:
        if self._closed or not 0 <= int(stream) < self.num_streams:
            return
        obs = np.asarray(observation)
        if obs.dtype != np.uint8:
            obs = np.clip(np.round(obs.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        acc = self._acc[stream]
        acc["observations"].append(obs.reshape(-1))
        acc["actions"].append(np.asarray(action, np.float32).copy())
        acc["rewards"].append(float(reward))
        acc["dones"].append(float(done))
        if self.proprio_dim:
            acc["proprio"].append(np.zeros(self.proprio_dim, np.float32) if proprio is None
                                  else np.asarray(proprio, np.float32)[: self.proprio_dim].copy())
        self.counters["rows"] += 1
        # a restart is a rebuilt world: the chunk ends with it, so no stored window crosses two worlds
        if restart or len(acc["rewards"]) >= self.chunk_len:
            self._flush(stream)

    def _flush(self, stream: int) -> None:
        acc = self._acc[stream]
        self._acc[stream] = self._empty()
        n = len(acc["rewards"])
        if n == 0:
            return
        if n < self.min_len:
            self.counters["short_dropped"] += 1
            return
        cols = {"observations": np.stack(acc["observations"]), "actions": np.stack(acc["actions"]),
                "rewards": np.asarray(acc["rewards"], np.float32), "dones": np.asarray(acc["dones"], np.float32)}
        if self.proprio_dim:
            cols["proprio"] = np.stack(acc["proprio"])
        self.counters["chunks_offered"] += 1
        try:
            self._q.put_nowait((stream, cols))
        except queue.Full:
            self.counters["queue_dropped"] += 1     # the ring still holds it; never block the acting thread

    def _write_loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                stream, cols = item
                if self.store.admit():
                    self.store.add(cols, stream)
            except Exception as e:                    # a full or broken disk must not kill the run
                self.counters["write_errors"] += 1
                if self.counters["write_errors"] in (1, 10) or self.counters["write_errors"] % 1000 == 0:
                    logger.warning("lifelong memory: write failed (%s)", e)
            finally:
                self._q.task_done()

    def drain(self, timeout: float = 30.0) -> None:
        """Wait until the writer has stored everything queued (tests, and before a save)."""
        t0 = time.time()
        while self._q.unfinished_tasks and time.time() - t0 < timeout and self._writer.is_alive():
            time.sleep(0.01)

    # -- trainer thread: the batch mix (part 2)
    def ready(self) -> bool:
        return self.long_fraction > 0 and len(self.store) >= self.min_chunks

    def _get(self, cid: int) -> Optional[Dict[str, np.ndarray]]:
        with self._cache_lock:
            c = self._cache.get(cid)
            if c is not None:
                self._cache.move_to_end(cid)
                return c
        r = self.store.read(cid)
        if r is None:
            return None
        cols, _ = r
        if cols["observations"].shape[1] != self.obs_dim or cols["actions"].shape[1] != self.action_dim:
            self.counters["shape_skipped"] += 1        # an image-size or pad change: skipped, never mis-shaped into a batch
            return None
        if self.cache_chunks:
            with self._cache_lock:
                self._cache[cid] = cols
                while len(self._cache) > self.cache_chunks:
                    self._cache.popitem(last=False)
        return cols

    def sample_windows(self, k: int, seq_len: int) -> Tuple[List[int], Optional[Dict[str, np.ndarray]]]:
        ids = self.store.sample_ids(k, accept=lambda e: e.n >= seq_len, tries=8)
        rows, got = [], []
        for cid in ids:
            c = self._get(cid)
            if c is None or len(c["rewards"]) < seq_len:
                continue
            with self.store.lock:
                s = int(self.store.rng.integers(0, len(c["rewards"]) - seq_len + 1))
            rows.append({k_: v[s:s + seq_len] for k_, v in c.items()})
            got.append(cid)
        if not rows:
            return [], None
        return got, {k_: np.stack([r[k_] for r in rows]) for k_ in rows[0]}

    def mix_into(self, batch: Dict[str, Any], seq_len: int) -> Dict[str, Any]:
        """Replace the last round(long_fraction x B) rows of a ring batch with lifetime windows. Batch size, and so compute and
        memory, are unchanged. The ring's rows keep their PER indices; the store's rows are named in batch['_lm_ids']."""
        if not self.ready():
            return batch
        obs = batch["observations"]
        B = int(obs.shape[0])
        n = min(B - 1, max(1, int(round(self.long_fraction * B)))) if B > 1 else 0
        if n <= 0:
            return batch
        ids, w = self.sample_windows(n, seq_len)
        if w is None:
            return batch
        n = len(ids)
        dev, nh = obs.device, B - n
        out = dict(batch)
        out["observations"] = torch.cat([obs[:nh], torch.from_numpy(w["observations"].astype(np.float32) / 255.0).to(dev, obs.dtype)], 0)
        out["actions"] = torch.cat([batch["actions"][:nh], torch.from_numpy(w["actions"]).to(dev, batch["actions"].dtype)], 0)
        out["rewards"] = torch.cat([batch["rewards"][:nh], torch.from_numpy(w["rewards"]).to(dev, batch["rewards"].dtype)], 0)
        out["continues"] = torch.cat([batch["continues"][:nh], torch.from_numpy(1.0 - w["dones"]).to(dev, batch["continues"].dtype)], 0)
        if "weights" in batch:
            wt = batch["weights"]
            out["weights"] = torch.cat([wt[:nh], torch.ones(n, *wt.shape[1:], device=wt.device, dtype=wt.dtype)], 0)
        if "proprio" in batch:
            pp, src = batch["proprio"], w.get("proprio")
            extra = (torch.from_numpy(src).to(dev, pp.dtype) if src is not None and src.shape[-1] == pp.shape[-1]
                     else torch.zeros(n, *pp.shape[1:], device=dev, dtype=pp.dtype))
            out["proprio"] = torch.cat([pp[:nh], extra], 0)
        for key in ("policy_logp", "policy_value", "policy_reward"):
            if key in batch:                           # the store keeps no policy columns: NaN = unknown, as the ring writes
                t = batch[key]
                out[key] = torch.cat([t[:nh], torch.full((n, *t.shape[1:]), float("nan"), device=t.device, dtype=t.dtype)], 0)
        out["_lm_n_hot"] = nh
        out["_lm_ids"] = ids
        self.counters["mixed_rows"] += n
        self.counters["mixed_batches"] += 1
        return out

    def update_scores(self, ids, errs) -> None:
        self.store.update_scores(ids, errs)

    # -- trainer thread: the latent archive (part 5)
    @staticmethod
    def _dims(wm) -> Tuple[int, int, int]:
        r = wm.rssm
        return int(r.deterministic_size), int(r.stochastic_size), int(r.stochastic_classes)

    @staticmethod
    def latent_supported(wm) -> Optional[str]:
        r = wm.rssm
        if getattr(r, "experiment", None) is not None:
            return "an RSSM experiment is active"
        if getattr(r, "hebbian", False):
            return "the predictive-coding core learns locally"
        if r.stochastic_classes > 256:
            return "more than 256 classes"
        return None

    @torch.no_grad()
    def _encode(self, wm, cols: Dict[str, np.ndarray]) -> np.ndarray:
        dev = next(wm.parameters()).device
        obs = torch.from_numpy(cols["observations"].astype(np.float32) / 255.0).to(dev)[None]
        act = torch.from_numpy(cols["actions"]).to(dev)[None]
        pp = torch.from_numpy(cols["proprio"]).to(dev)[None] if ("proprio" in cols and getattr(wm, "proprio_dim", 0) > 0) else None
        was = wm.training
        wm.eval()
        try:
            _, info = wm.observe_sequence(obs, act, pp)
        finally:
            wm.train(was)
        _, S, K = self._dims(wm)
        return info["posterior_logits"].reshape(obs.shape[1], S, K).argmax(-1).to(torch.uint8).cpu().numpy()

    def consolidate(self, wm) -> int:
        """Encode up to `consolidate_per_block` evicted chunks into the archive, oldest eviction first. Also keeps the probe
        set pinned and, every `probe_every_blocks`, takes a probe snapshot."""
        if self.latent is None:
            return 0
        why = self.latent_supported(wm)
        if why:
            self.counters["latent_skipped"] += 1
            if self.counters["latent_skipped"] == 1:
                logger.warning("lifelong memory: latent archive off for this model (%s)", why)
            return 0
        self._blocks += 1
        dims = pack_dims(*self._dims(wm))
        step = int(getattr(wm, "_lm_steps", 0))
        if self.probe_hist and self.probe_hist[-1]["dims"] != dims:
            self.probe_hist.clear()                    # a growth: older codes have another shape
            self._retire_all_but(dims)
        with self.store.lock:
            while len(self.store.pending) > self.pending_max:
                cid, _ = self.store.pending.popitem(last=False)
                self.store.sigs.pop(cid, None)
                try:
                    os.remove(self.store.path(cid))
                except OSError:
                    pass
                self.store.counters["pending_dropped"] += 1
            todo = list(self.store.pending)[: self.per_block]
        done = 0
        for cid in todo:
            r = self.store.read(cid)
            with self.store.lock:
                self.store.pending.pop(cid, None)
                self.store.sigs.pop(cid, None)
            if r is not None and r[0]["observations"].shape[1] == self.obs_dim and r[0]["actions"].shape[1] == self.action_dim:
                cols, meta = r
                lc = {"codes": self._encode(wm, cols), "actions": cols["actions"], "rewards": cols["rewards"], "dones": cols["dones"]}
                if self.latent.admit():
                    self.latent.add(lc, meta.get("stream", 0), tag=step, dims=dims, sig=np.zeros(SIG_DIM, np.float32))
                done += 1
            try:
                os.remove(self.store.path(cid))
            except OSError:
                pass
        self.counters["consolidated"] += done
        self._probe(wm, dims, step)
        return done

    def _probe(self, wm, dims: int, step: int) -> None:
        if not self.n_probes:
            return
        with self.store.lock:
            pinned = [i for i in self.store._ids if self.store.entries[i].pinned]
            free = [i for i in self.store._ids if not self.store.entries[i].pinned]
            while len(pinned) < self.n_probes and free:
                cid = free.pop(int(self.store.rng.integers(len(free))))
                self.store.entries[cid].pinned = True
                pinned.append(cid)
        if not pinned or (self._blocks - 1) % self.probe_every:
            return
        codes = {}
        for cid in sorted(pinned):
            r = self.store.read(cid)
            if r is not None and r[0]["observations"].shape[1] == self.obs_dim and r[0]["actions"].shape[1] == self.action_dim:
                codes[cid] = self._encode(wm, r[0])
        self.probe_hist.append({"step": step, "dims": dims, "codes": codes})
        self.last["latent_agreement_oldest"] = self._agreement(self.probe_hist[0]) if len(self.probe_hist) > 1 else 1.0
        self._save_probes()

    def _retire_all_but(self, dims: int) -> None:
        with self.latent.lock:
            for cid in [c for c, e in self.latent.entries.items() if e.dims != dims]:
                self.latent._remove(cid)
                self.latent.counters["retired"] += 1

    def _agreement(self, snap: Dict[str, Any]) -> float:
        """Share of probe codes unchanged between `snap` and the newest snapshot."""
        now = self.probe_hist[-1]["codes"]
        common = [c for c in snap["codes"] if c in now and snap["codes"][c].shape == now[c].shape]
        if not common:
            return 1.0
        return float(np.mean([np.mean(snap["codes"][c] == now[c]) for c in common]))

    def entry_weight(self, e: _Entry) -> float:
        """How much an archived entry still means: the code agreement between now and the probe snapshot of its own time,
        mapped so that agreement_floor -> 0 and 1 -> 1. No snapshot yet (or none of its shape) -> 1."""
        snaps = [s for s in self.probe_hist if s["dims"] == e.dims]
        if not snaps:
            return 1.0
        older = [s for s in snaps if s["step"] <= e.tag]
        snap = older[-1] if older else snaps[0]
        a = self._agreement(snap)
        return float(np.clip((a - self.floor) / (1.0 - self.floor), 0.0, 1.0))

    def latent_due(self) -> bool:
        if self.latent is None:
            return False
        self._steps += 1
        return self._steps % self.lat_every == 0 and len(self.latent) > 0

    def latent_step(self, wm, seq_len: int) -> Optional[Dict[str, float]]:
        """One rehearsal step of the dynamics on archived codes (teacher-forced prior CE + continue BCE)."""
        if self.latent is None or self.latent_supported(wm):
            return None
        dims = pack_dims(*self._dims(wm))
        retire = []

        def ok(e):
            if e.dims != dims or e.n < seq_len:
                return False
            w = self.entry_weight(e)
            if w <= 0.0:
                retire.append(e.id)
                return False
            return self.latent.rng.random() < w
        ids = self.latent.sample_ids(self.lat_batch, accept=ok, tries=8)
        if retire:
            with self.latent.lock:
                for cid in set(retire):
                    self.latent._remove(cid)
                    self.latent.counters["retired"] += 1
        rows = []
        for cid in ids:
            r = self.latent.read(cid)
            if r is None or r[0]["actions"].shape[1] != self.action_dim:
                continue
            c = r[0]
            with self.latent.lock:
                s = int(self.latent.rng.integers(0, len(c["dones"]) - seq_len + 1))
            rows.append({k: v[s:s + seq_len] for k, v in c.items()})
        if not rows:
            return None
        dev = next(wm.parameters()).device
        codes = torch.from_numpy(np.stack([r["codes"] for r in rows])).to(dev).long()
        act = torch.from_numpy(np.stack([r["actions"] for r in rows])).to(dev)
        cont = torch.from_numpy(1.0 - np.stack([r["dones"] for r in rows])).to(dev)
        was = wm.training
        wm.train()
        try:
            loss, m = latent_rehearsal_loss(wm, codes, act, cont)
            wm.optimizer.zero_grad()
            (self.lat_weight * loss).backward()
            params = [p for p in wm.parameters() if p.grad is not None]
            gn = torch.nn.utils.clip_grad_norm_(params, max_norm=100.0)
            if bool(torch.isfinite(gn)):
                wm.optimizer.step()
            wm.optimizer.zero_grad()
        finally:
            wm.train(was)
        self.counters["latent_steps"] += 1
        self.last.update({k: float(v) for k, v in m.items()})
        return {k: float(v) for k, v in m.items()}

    @staticmethod
    def tick(wm) -> None:
        """Count one world-model gradient step (the archive's clock for code age)."""
        wm._lm_steps = int(getattr(wm, "_lm_steps", 0)) + 1

    # -- persistence and telemetry
    def _probe_path(self) -> str:
        return os.path.join(self.dir, "latent", "probes.pt")

    def _save_probes(self) -> None:
        try:
            torch.save(list(self.probe_hist), self._probe_path() + ".tmp")
            os.replace(self._probe_path() + ".tmp", self._probe_path())
        except OSError:
            pass

    def _load_probes(self) -> None:
        try:
            for s in torch.load(self._probe_path(), weights_only=False):
                self.probe_hist.append(s)
        except (OSError, RuntimeError, EOFError, ValueError):
            pass

    def save(self) -> None:
        self.drain(10.0)
        self.store.save_index()
        if self.latent is not None:
            self.latent.save_index()

    def close(self) -> None:
        if self._closed:
            return
        for s in range(self.num_streams):
            self._flush(s)
        self._closed = True
        self._q.put(None)
        self._writer.join(timeout=60.0)
        self.save()

    def stats(self) -> Dict[str, Any]:
        ages = self.store.ages()
        with self.store.lock:
            rows = max(1, sum(int(self.store.entries[i].n) for i in self.store._ids))
            pending = len(self.store.pending)
        d = {"chunks": len(self.store), "gb": round(self.store.bytes / 1e9, 4), "offered": self.store.offered, "pending": pending,
             "oldest_age": int(ages.max()) if len(ages) else 0, "median_age": float(np.median(ages)) if len(ages) else 0.0,
             "bytes_per_frame": round(self.store.bytes / rows, 1), "raw_bytes_per_frame": self.obs_dim,
             **self.counters, **{"store_" + k: v for k, v in self.store.counters.items()}}
        if self.latent is not None:
            d.update({"latent_chunks": len(self.latent), "latent_gb": round(self.latent.bytes / 1e9, 5),
                      **{"latent_" + k: v for k, v in self.latent.counters.items()}, **self.last})
        return d

    def report(self) -> str:
        s = self.stats()
        line = (f"lifelong memory: {s['chunks']} chunks {s['gb']:.3f} GB ({s['bytes_per_frame']:.0f} B/frame of {s['raw_bytes_per_frame']}), "
                f"offered {s['offered']} rejected {s['store_rejected']} repeats {s['store_rejected_repeat']} evicted {s['store_evicted']} "
                f"(informative {s['store_evicted_informative']}), "
                f"oldest age {s['oldest_age']} median {s['median_age']:.0f}, mixed rows {s['mixed_rows']}, dropped queue {s['queue_dropped']} "
                f"disk {s['store_disk_low']}")
        if self.latent is not None:
            line += (f"; latent {s['latent_chunks']} chunks {s['latent_gb']:.4f} GB, consolidated {s['consolidated']}, steps {s['latent_steps']}, "
                     f"retired {s['latent_retired']}, agreement {s.get('latent_agreement_oldest', 1.0):.2f}, "
                     f"loss {s.get('latent_dyn', float('nan')):.3f}")
        return line


def latent_rehearsal_loss(wm, codes: torch.Tensor, actions: torch.Tensor, continues: torch.Tensor, return_h: bool = False):
    """Teacher-forced dynamics on stored posterior codes, the same recursion as WorldModel.observe_sequence with the
    posterior replaced by the stored code: h_t = GRU([z_{t-1}, a_{t-1}], h_{t-1}); loss = -log prior_t(code_t) summed over
    categoricals, plus the continue head on [h_t, z_t]. Only the GRU, the prior and the continue head receive gradient."""
    r = wm.rssm
    B, T, S = codes.shape
    K = r.stochastic_classes
    z = F.one_hot(codes, K).float().view(B, T, S * K)
    a = actions
    if getattr(wm, "action_shift", False):
        a = torch.zeros_like(actions)
        a[:, 1:] = actions[:, :-1]
    h = torch.zeros(B, r.deterministic_size, device=codes.device)
    zp = torch.zeros(B, S * K, device=codes.device)
    ce, feats = [], []
    for t in range(T):
        # the same GRU input as RSSM.observe_step: FiLM-modulated z, or [z, a]
        x = r.film(a[:, t], zp) if getattr(r, "film", None) is not None else torch.cat([zp, a[:, t]], -1)
        h = r.gru_norm(r.gru(r.gru_input_proj(x), h))
        p = r.categorical.mixed_probs(r.prior_net(h).view(B, S, K))
        ce.append(-(p.clamp_min(1e-8).log().gather(-1, codes[:, t].unsqueeze(-1))).squeeze(-1).sum(-1))
        feats.append(torch.cat([h, z[:, t]], -1))
        zp = z[:, t]
    dyn = torch.stack(ce, 1).mean()
    fs = torch.stack(feats, 1)
    cl = wm.continue_predictor(fs.reshape(B * T, -1)).view(B, T)
    cont = F.binary_cross_entropy_with_logits(cl, continues.float())
    m = {"latent_dyn": dyn.detach(), "latent_continue": cont.detach()}
    if return_h:
        m["h"] = fs[..., : r.deterministic_size].detach()
    return dyn + cont, m
