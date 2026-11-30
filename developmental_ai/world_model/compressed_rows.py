"""GOV-023 CP-7: the replay's frame column kept compressed in RAM. Default OFF (`world_model.buffer_growth.compress.enabled`).

WHY. The frame column is ~99 % of a replay row (3 x 128 x 128 uint8 = 49,152 B against ~20 KB of everything else at most) and the
ring held ~5.25 GB on `main`. Measured on 2,000 real Doom frames of the WP-21 pilot data (`main`, 2026-11-05): a time delta then
zlib level 1 keeps them at 1 / 2.55 of their size in chunks of 16 to 64 rows, compressing at ~105 MB/s and decompressing at ~330 MB/s.
lz4 and zstandard are not installed on `main`, and adding them is a host change, so this uses the standard library only.

LOSSLESS. A chunk stores row 0 and then each row minus the one before it (uint8, wrapping); decoding is a cumulative sum in uint8,
which wraps the same way, so every byte read back is the byte written. The world model sees the same frames as without it.

SAME INTERFACE AS BlockArray (the forms ReplayBuffer uses: scalar and fancy reads, scalar and fancy writes, `[:n]` slices,
`add_block`, `len`, `nbytes`, `any`). Rows live in chunks of `chunk` consecutive rows; a chunk is written raw and sealed (compressed)
when writing moves on to another chunk. Writes in this buffer are sequential at the write head (add) or bulk (load).

THREADS. Sampling reads OUTSIDE the buffer's lock (replay_buffer.sample_sequences keeps every sampled window >= 4096 rows from the
write head), so this column has its own small lock for its dictionaries; decompression runs outside it. Sealing runs on one shared
background thread so the acting thread never pays for compression; until a seal finishes the raw chunk is read instead.

MEMORY. `nbytes` is what is held now: sealed bytes, raw chunks and the decoded-chunk cache. `bytes_per_row_estimate` is what the
replay's memory budget charges per row: obs_dim / budget_ratio until 32 chunks are sealed, then the measured mean x 1.15, so a worse
ratio than assumed is charged as it is, not as hoped.
"""
from __future__ import annotations

import threading
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import numpy as np

_EXEC: Optional[ThreadPoolExecutor] = None
_EXEC_LOCK = threading.Lock()


def _executor() -> ThreadPoolExecutor:
    global _EXEC
    with _EXEC_LOCK:
        if _EXEC is None:
            _EXEC = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-seal")
        return _EXEC


def encode(rows: np.ndarray, level: int = 1) -> bytes:
    """Rows [n, ...] uint8 -> time delta along axis 0, then zlib."""
    d = rows.copy()
    d[1:] -= rows[:-1]                      # uint8 arithmetic wraps mod 256
    return zlib.compress(d.tobytes(), int(level))


def decode(data: bytes, n: int, row_shape: Tuple[int, ...]) -> np.ndarray:
    d = np.frombuffer(zlib.decompress(data), dtype=np.uint8).reshape((n,) + tuple(row_shape))
    return np.cumsum(d, axis=0, dtype=np.uint8)


class CompressedRows:
    __slots__ = ("block", "row_shape", "dtype", "fill", "chunk", "level", "cache_chunks", "background", "budget_ratio",
                 "_n", "_sealed", "_raw", "_cache", "_open", "_lk", "_gen", "_sealed_bytes", "_sealed_count")

    def __init__(self, block: int, row_shape: Tuple[int, ...], dtype=np.uint8, fill: float = 0.0, chunk: int = 16, level: int = 1,
                 cache_chunks: int = 8, background: bool = True, budget_ratio: float = 2.0, initial_blocks: int = 1):
        if np.dtype(dtype) != np.uint8:
            raise ValueError("CompressedRows stores uint8 frames only (obs_uint8)")
        self.block, self.chunk = int(block), int(chunk)
        if self.block % self.chunk:
            raise ValueError(f"block {self.block} is not a multiple of chunk {self.chunk}")
        self.row_shape, self.dtype, self.fill = tuple(row_shape), np.uint8, fill
        self.level, self.cache_chunks, self.background = int(level), int(cache_chunks), bool(background)
        self.budget_ratio = max(1.0, float(budget_ratio))
        self._n = 0
        self._sealed: Dict[int, bytes] = {}
        self._raw: Dict[int, np.ndarray] = {}
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._gen: Dict[int, int] = {}          # bumped when a chunk is reopened, so a late seal of an old copy is dropped
        self._open: Optional[int] = None
        self._lk = threading.Lock()
        self._sealed_bytes, self._sealed_count = 0, 0
        for _ in range(max(1, int(initial_blocks))):
            self.add_block()

    # ---------------------------------------------------------------- shape
    def add_block(self) -> None:
        self._n += self.block

    def __len__(self) -> int:
        return self._n

    def _rows_in(self, c: int) -> int:
        return min(self.chunk, self._n - c * self.chunk)

    @property
    def nbytes(self) -> int:
        with self._lk:
            return (sum(len(b) for b in self._sealed.values()) + sum(a.nbytes for a in self._raw.values())
                    + sum(a.nbytes for a in self._cache.values()))

    def bytes_per_row_estimate(self) -> float:
        row = float(np.prod(self.row_shape))
        if self._sealed_count >= 32:
            return max(1.0, self._sealed_bytes / (self._sealed_count * self.chunk) * 1.15)
        return row / self.budget_ratio

    def ratio(self) -> Optional[float]:
        if not self._sealed_count:
            return None
        return float(np.prod(self.row_shape)) * self._sealed_count * self.chunk / max(1, self._sealed_bytes)

    # --------------------------------------------------------------- chunks
    def _chunk_for_read(self, c: int) -> np.ndarray:
        with self._lk:
            a = self._raw.get(c)
            if a is not None:
                return a
            a = self._cache.get(c)
            if a is not None:
                self._cache.move_to_end(c)
                return a
            data = self._sealed.get(c)
        if data is None:
            a = np.empty((self._rows_in(c),) + self.row_shape, np.uint8)
            a.fill(self.fill)
            return a
        a = decode(data, self._rows_in(c), self.row_shape)
        with self._lk:
            if self.cache_chunks > 0 and c in self._sealed:
                self._cache[c] = a
                while len(self._cache) > self.cache_chunks:
                    self._cache.popitem(last=False)
        return a

    def _chunk_for_write(self, c: int) -> np.ndarray:
        """Called with self._lk held. The raw rows of chunk c, decoded from its sealed copy so unwritten rows keep their data."""
        a = self._raw.get(c)
        if a is not None:
            if c != self._open:                     # re-entering a chunk whose seal may be pending: that seal is now stale
                self._gen[c] = self._gen.get(c, 0) + 1
            return a
        data = self._sealed.pop(c, None)
        self._cache.pop(c, None)
        self._gen[c] = self._gen.get(c, 0) + 1
        if data is not None:
            self._sealed_bytes -= len(data)
            self._sealed_count -= 1
            a = decode(data, self._rows_in(c), self.row_shape).copy()
        else:
            a = np.empty((self._rows_in(c),) + self.row_shape, np.uint8)
            a.fill(self.fill)
        self._raw[c] = a
        return a

    def _seal(self, c: int) -> None:
        """Called with self._lk held. Compress chunk c's raw rows (in the background when enabled)."""
        a = self._raw.get(c)
        if a is None:
            return
        gen = self._gen.get(c, 0)
        snap = a.copy() if self.background else a

        def _do():
            data = encode(snap, self.level)
            with self._lk:
                if self._gen.get(c, 0) != gen or self._raw.get(c) is not a:
                    return                          # reopened meanwhile: this copy is stale
                self._sealed[c] = data
                self._sealed_bytes += len(data)
                self._sealed_count += 1
                del self._raw[c]

        self._lk.release()
        try:
            if self.background:
                _executor().submit(_do)
            else:
                _do()
        finally:
            self._lk.acquire()

    def flush(self) -> None:
        """Seal every raw chunk except the one being written, and wait for pending seals (tests and saves)."""
        with self._lk:
            for c in [k for k in self._raw if k != self._open]:
                self._seal(c)
        if self.background:
            _executor().submit(lambda: None).result()

    # ------------------------------------------------------------- indexing
    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._n)
            if step != 1:
                raise IndexError("CompressedRows: strided slices unsupported")
            return self[np.arange(start, stop, dtype=np.int64)]
        if np.isscalar(key):
            c, o = divmod(int(key), self.chunk)
            return self._chunk_for_read(c)[o].copy()
        idx = np.asarray(key, dtype=np.int64)
        out = np.empty(idx.shape + self.row_shape, dtype=np.uint8)
        if idx.size == 0:
            return out
        c, o = np.divmod(idx, self.chunk)
        for ci in np.unique(c):
            m = (c == ci)
            out[m] = self._chunk_for_read(int(ci))[o[m]]
        return out

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._n)
            if step != 1:
                raise IndexError("CompressedRows: strided slices unsupported")
            key = np.arange(start, stop, dtype=np.int64)
        if np.isscalar(key):
            c, o = divmod(int(key), self.chunk)
            with self._lk:
                if self._open is not None and c != self._open:
                    self._seal(self._open)
                self._chunk_for_write(c)[o] = value
                self._open = c
            return
        idx = np.asarray(key, dtype=np.int64)
        if idx.size == 0:
            return
        value = np.asarray(value, dtype=np.uint8)
        target = idx.shape + self.row_shape
        if value.shape != target:
            value = np.broadcast_to(value, target)
        c, o = np.divmod(idx, self.chunk)
        with self._lk:
            touched = []
            for ci in np.unique(c):
                m = (c == ci)
                self._chunk_for_write(int(ci))[o[m]] = value[m]
                touched.append(int(ci))
            self._open = int(c.flat[-1])
            for ci in touched:                       # bulk writes (load) seal what they filled, except the last chunk written
                if ci != self._open:
                    self._seal(ci)

    def any(self) -> bool:
        return any(bool(self._chunk_for_read(c).any()) for c in range((self._n + self.chunk - 1) // self.chunk))
