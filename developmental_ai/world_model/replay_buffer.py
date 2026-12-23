"""
Replay Buffer for World Model Training
========================================
Stores transitions (obs, action, reward, done) from real environment
interaction. The world model trains on randomly sampled SEQUENCES from this
buffer, not individual transitions — this is critical because the RSSM
needs temporal context to learn dynamics.

Design decisions:
  - Fixed-capacity circular buffer (oldest experience is overwritten)
  - Samples contiguous sequences, not random individual transitions
  - Stores everything as numpy arrays, converts to torch on sampling
  - Episode boundaries are tracked to avoid sampling across episodes

Performance / quality features (added for the parallel/async refactor):
  - VECTORIZED sampling: valid-start detection and sequence gathering are
    done with numpy fancy-indexing instead of Python loops. The old
    double-loop over the whole buffer on every sample was a real bottleneck.
  - PRIORITIZED EXPERIENCE REPLAY (PER): sequences can be sampled in
    proportion to how badly the world model predicted them (prediction
    error). New experience starts at max priority so it is seen at least
    once. Importance-sampling weights correct the bias this introduces.
    PER is OPT-IN — with prioritized=False the buffer behaves exactly as
    the original uniform sampler.
  - ASYNCHRONOUS sampling: a BackgroundSampler prefetches the next batch in
    a worker thread while the main thread runs the (CPU/GPU-bound) gradient
    step, so sampling and training overlap. This is safe because sampling
    only reads numpy arrays + builds tensors; it never touches model params.
"""

import json
import logging
import os
import shutil
import threading
import time
import queue
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Files a saved buffer is made of. `manifest.json` is written LAST and is the
# commit record: a directory without a readable manifest is treated as absent,
# which makes the whole save atomic in effect without needing an atomic
# directory rename. (world_model.pt is written non-atomically and a truncated
# one has already cost this project a silent partial restore — the same
# mistake is not repeated here.)
_BUF_ARRAYS = ("observations", "actions", "rewards", "dones", "priorities")
_BUF_MANIFEST = "manifest.json"


# ---------------------------------------------------------------------------
# Block storage + a memory budget (2026-09-01, cluster migration)
# ---------------------------------------------------------------------------
# WHY THIS EXISTS. `np.zeros((capacity, obs_dim))` at capacity 1e6 and obs_dim
# 49152 reserves ~24.5 GB PER STREAM. calloc hands back lazily-mapped zero
# pages, so nothing fails at startup — RSS just climbs as the buffer fills and
# the process is killed part-way. At ~7 transitions/s that is ~40 hours in,
# i.e. precisely the multi-day runs this project exists to do.
# `buffer_persist_max_gb` caps only what is written to DISK and never touched
# this.
#
# THE HONEST BOUND. A buffer cannot grow without limit. What this gives is:
# grow in blocks, on the training cadence rather than the acting path, up to a
# ceiling derived from the CONTAINER's real memory limit — and when that
# ceiling is reached, fall back to the circular overwrite that shipped before,
# loudly. Degradation instead of death.

class BlockArray:
    """A grow-only array stored as a list of fixed-size blocks.

    Growth appends a block: no reallocation, no copy, and therefore no
    transient 2x spike — which is the whole reason for not simply resizing a
    contiguous array (a 24.5 GB column would need 49 GB to grow by one row).

    Supports the indexing forms this buffer actually uses: integer, 1-D index
    arrays, 2-D (batch, seq) gathers, `[:n]` slices, and boolean-free scatter
    assignment. Deliberately NOT a general ndarray substitute — an unsupported
    form raises rather than silently returning something plausible.
    """

    __slots__ = ("block", "row_shape", "dtype", "fill", "_blocks", "_n")

    def __init__(self, block: int, row_shape: Tuple[int, ...],
                 dtype, fill: float = 0.0, initial_blocks: int = 1):
        self.block = int(block)
        self.row_shape = tuple(row_shape)
        self.dtype = dtype
        self.fill = fill
        self._blocks: List[np.ndarray] = []
        self._n = 0
        for _ in range(max(1, int(initial_blocks))):
            self.add_block()

    # ---- capacity -----------------------------------------------------
    def add_block(self) -> None:
        b = np.empty((self.block,) + self.row_shape, dtype=self.dtype)
        b.fill(self.fill)
        self._blocks.append(b)
        self._n += self.block

    def __len__(self) -> int:
        return self._n

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self._blocks)

    # ---- access -------------------------------------------------------
    def _split(self, idx):
        idx = np.asarray(idx)
        return np.divmod(idx, self.block)

    def __getitem__(self, key):
        if isinstance(key, slice):
            # only the `[:n]` / `[:]` forms the buffer uses
            start, stop, step = key.indices(self._n)
            if step != 1:
                raise IndexError("BlockArray: strided slices unsupported")
            return self[np.arange(start, stop, dtype=np.int64)]
        if np.isscalar(key):
            b, o = divmod(int(key), self.block)
            return self._blocks[b][o]
        b, o = self._split(key)
        if b.size == 0:
            return np.empty(b.shape + self.row_shape, dtype=self.dtype)
        # ---- FAST PATH, AND IT IS THE COMMON ONE (2026-09-01) -----------
        # A sampled window is `seq_len` CONTIGUOUS transitions — 32 rows
        # against a 25,000-row block — so the overwhelming majority of
        # gathers land wholly inside one block. Doing np.unique plus a
        # boolean mask plus a scatter for that is three allocations to
        # accomplish one fancy-index, on a path that runs
        # batch_size x train_iters times per world-model block (8 x 384).
        # This whole storage change exists to stop the buffer killing long
        # runs; it must not pay for that by slowing the training block.
        _b0 = int(b.flat[0])
        if int(b.min()) == _b0 and int(b.max()) == _b0:
            return self._blocks[_b0][o]
        out = np.empty(b.shape + self.row_shape, dtype=self.dtype)
        # one gather per touched block; `b` is small (few blocks) so this
        # stays a handful of vectorized copies, not a Python loop over rows
        for bi in np.unique(b):
            m = (b == bi)
            out[m] = self._blocks[int(bi)][o[m]]
        return out

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._n)
            if step != 1:
                raise IndexError("BlockArray: strided slices unsupported")
            key = np.arange(start, stop, dtype=np.int64)
        if np.isscalar(key):
            b, o = divmod(int(key), self.block)
            self._blocks[b][o] = value
            return
        b, o = self._split(key)
        if b.size == 0:
            return
        value = np.asarray(value, dtype=self.dtype)
        # ---- BROADCAST ONCE, UP FRONT (fix 2026-09-04) -------------------
        # This container stands in for a plain ndarray, so it must honour
        # ndarray broadcasting. It did not, and the failure was expensive.
        #
        # `update_priorities` does the textbook thing:
        #     idx = starts[:, None] + arange(seq_len)          # (n_seq, L)
        #     priorities[idx] = errors[:, None]                # (n_seq, 1)
        # which numpy broadcasts across each sequence's window. Here `_split`
        # flattens the index, so the MULTI-BLOCK branch below did
        # `value[m]` with a (n_seq, 1) value against a 1-D mask of the
        # elements landing in that block — shapes that cannot align:
        #     ValueError: shape mismatch: value array of shape (8,1) could
        #     not be broadcast to indexing result of shape (32,)
        #
        # It only triggers when a sampled window SPANS TWO BLOCKS, so it
        # appeared when the buffer became block storage and was invisible
        # before. The single-block fast path above happened to work, which
        # is why this survived review.
        #
        # WHAT IT COST (measured live, 2026-09-04). The raise propagated out
        # of `_train_world_model`'s `for _ in range(train_iters)` loop into
        # its ValueError handler, which returned {}. So every block ran
        # exactly ONE gradient step instead of `train_iters` (384), and its
        # metrics were discarded. Downstream: the stage controller never
        # received a reconstruction error, sat at `WM-error=inf` for the
        # life of the project, IMAGINE stayed unreachable, and the dream
        # never ran. One shape bug in a container, throttling the world
        # model 384x and blinding the curriculum.
        _target = b.shape + self.row_shape
        if value.shape != _target:
            # Raises if genuinely incompatible — a real error, not silenced.
            value = np.broadcast_to(value, _target)
        # Same single-block fast path as __getitem__ — this is the
        # update_priorities scatter, which runs once per training iteration.
        _b0 = int(b.flat[0])
        if int(b.min()) == _b0 and int(b.max()) == _b0:
            self._blocks[_b0][o] = value
            return
        for bi in np.unique(b):
            m = (b == bi)
            # value is now element-aligned with b, so the mask applies to
            # both — no `bcast` special case can go wrong.
            self._blocks[int(bi)][o[m]] = value[m]

    def any(self) -> bool:
        return any(bool(b.any()) for b in self._blocks)


class _MemoryBudget:
    """How much RAM the replay buffers may collectively occupy.

    ONE budget for the whole process. Every stream asking the machine how big
    it is and taking a fraction is an N-times overshoot, and the fleet size is
    exactly the thing that varies.

    CGROUP FIRST, and that ordering is load-bearing: under a container
    (`/sys/fs/cgroup/...`) the host's RAM is not the limit, and reading the
    host figure is the container-vs-host measurement trap this project has
    already paid for once. On a cluster the container is the normal case.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.reserved = 0
        self.limit = 0
        self.source = "unset"

    def configure(self, max_ram_frac: float, hard_max_gb: float) -> None:
        with self._lock:
            if self.limit:
                return          # first configuration wins; streams share it
            total, src = self._detect_total()
            lim = int(total * float(max_ram_frac)) if total else 0
            if hard_max_gb and hard_max_gb > 0:
                cap = int(float(hard_max_gb) * 1e9)
                lim = min(lim, cap) if lim else cap
                src += "+hard_max_gb"
            self.limit, self.source = lim, src
            logger.info(
                "replay memory budget: %.1f GB (%.0f%% of %.1f GB, source=%s)",
                lim / 1e9, 100.0 * float(max_ram_frac),
                (total or 0) / 1e9, src)

    @staticmethod
    def _detect_total() -> Tuple[int, str]:
        # cgroup v2
        try:
            with open("/sys/fs/cgroup/memory.max") as fh:
                v = fh.read().strip()
            if v.isdigit():
                return int(v), "cgroup2"
        except Exception:
            pass
        # cgroup v1
        try:
            with open(
                "/sys/fs/cgroup/memory/memory.limit_in_bytes") as fh:
                v = int(fh.read().strip())
            # v1 reports a sentinel ~2^63 when unlimited
            if 0 < v < (1 << 62):
                return v, "cgroup1"
        except Exception:
            pass
        try:
            import psutil
            return int(psutil.virtual_memory().total), "psutil"
        except Exception:
            pass
        try:
            return (os.sysconf("SC_PHYS_PAGES")
                    * os.sysconf("SC_PAGE_SIZE")), "sysconf"
        except Exception:
            return 0, "unknown"

    def charge(self, nbytes: int) -> bool:
        """Count `nbytes` that are ALLOCATED REGARDLESS (a stream's first
        block). Never refuses -- the memory exists either way -- but counting
        it is what makes `limit` true: before 2026-10-18 the first block of
        every stream was never counted, so 8 Doom streams reported "2.0 GB"
        while holding 5.6 GB (mock deploy on `main`, memory census).
        False = this charge alone took the budget past its limit."""
        with self._lock:
            self.reserved += int(nbytes)
            return self.reserved <= self.limit

    def request(self, nbytes: int) -> bool:
        """Reserve `nbytes` if the budget allows. False = at the ceiling."""
        with self._lock:
            if self.limit <= 0:
                return False
            if self.reserved + nbytes > self.limit:
                return False
            self.reserved += nbytes
            return True


MEMORY_BUDGET = _MemoryBudget()


def bytes_per_row(obs_dim: int, action_dim: int, proprio_dim: int = 0,
                  obs_uint8: bool = False, policy_cols: bool = False) -> int:
    """Bytes ONE transition occupies across every column of a growable
    buffer: observations, actions, rew/done/priority (4 B each), restart
    (1 B) and the proprio column. THE PROPRIO COLUMN WAS MISSING from the
    grow request until 2026-10-18 -- at 5170 float32 (Doom/Minecraft sensor
    bus) it is 20.7 KB of a 69.9 KB row, so every grown block reserved ~70 %
    of what it allocated."""
    return (int(obs_dim) * (1 if obs_uint8 else 4)
            + int(action_dim) * 4
            + (4 + 4 + 4 + 1)
            + int(proprio_dim or 0) * 4
            + (12 if policy_cols else 0))   # WP-2: logp, value, reward


class ReplayBuffer:
    """
    Stores experience for world model training.

    The key difference from a standard RL replay buffer is that we sample
    SEQUENCES of consecutive transitions, because the RSSM needs to
    process temporal sequences to learn dynamics.

    Usage:
        buffer = ReplayBuffer(capacity=100000, obs_dim=4, action_dim=2)
        buffer.add(obs, action, reward, done)
        batch = buffer.sample_sequences(batch_size=16, seq_len=50)

    Prioritized usage:
        batch = buffer.sample_sequences(16, 50, prioritized=True)
        # ... train, get per-sequence prediction error ...
        buffer.update_priorities(batch["start_indices"], seq_len, errors)
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_epsilon: float = 1e-2,
        obs_uint8: bool = False,
        growth: Optional[Dict] = None,
        proprio_dim: int = 0,
        sensor_layout: str = "",
        policy_cols: bool = False,
        store_timing: bool = False,
    ):
        self.store_timing = bool(store_timing)
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        # ---- POLICY COLUMNS (WP-2, GOV-011; default OFF) ------------------
        # The behaviour policy's log-prob and value for the decision that
        # produced each row, and the reward the policy was PAID for it (the
        # mixed reward; the `rewards` column holds the extrinsic/shaped
        # reward only). NaN = unknown (an option step, a stream not in PPO,
        # a row from an older buffer). Off = no column, no file, byte-
        # identical saves. Older buffers always load: the columns read NaN.
        self.policy_cols = bool(policy_cols)
        # ---- PROPRIOCEPTION COLUMN (2026-09-18) --------------------------
        # The world model used to see pixels and the intended action only, so
        # "I turned my head" and "the world spun" were the same observation.
        # Optical flow in a first-person game is dominated by camera rotation,
        # so the flow head needs the body state that produced it. 13 float32
        # per row against 49152 uint8 of pixels — 0.03% of the row.
        #
        # 0 = no column at all = every array, every save file and every
        # sample_sequences return is byte-identical to before, which is what
        # keeps the ten non-Minecraft configs untouched.
        self.proprio_dim = int(proprio_dim or 0)
        # ---- LAYOUT HASH (2026-09-19) ------------------------------------
        # The sensor column is a FLAT CONCATENATION, so its meaning depends
        # entirely on the order and widths of its fields. Width alone is not
        # enough: two different sensor sets can be the same width and mean
        # completely different things field-for-field. The hash pins order
        # and width together, and a mismatch on load restores NEUTRAL rather
        # than reading someone else's layout as this one's.
        self.sensor_layout = str(sensor_layout or "")
        # ---- WHAT THE ACTION COLUMN MEANS (2026-10-18) -------------------
        # None (every synchronous stream, every legacy config): the action a
        # row stores is the one that drove its interval, as always — no
        # manifest key is written, files stay byte-identical. A REAL-TIME
        # stream with core/realtime_credit.py on sets "executed": its rows
        # now carry the executed action. A real-time buffer saved BEFORE that
        # fix has no stamp and LAGGED labels (row t holds a_t, but the
        # interval t -> t+1 was driven by a_{t-1}); `legacy_lag_policy`
        # decides what load() does with one: "relabel" | "keep" | "drop".
        self.action_semantics: Optional[str] = None
        self.legacy_lag_policy = "keep"
        self.relabelled_on_load = 0
        # uint8 observation storage (rich-env program, step 8): for [0,1]
        # pixel observations, store quantized uint8 (x255) and dequantize on
        # gather — a 4x RAM cut (100k x 12288-d drops ~4.9GB -> ~1.2GB) at a
        # quantization error of 1/255, far below reconstruction noise. ONLY
        # valid for [0,1] obs (the pixel path); vector envs keep float32
        # (their normalized obs can be negative / unbounded).
        self._obs_uint8 = bool(obs_uint8)

        # ---- STORAGE: BLOCKS WHEN GROWABLE, ONE ARRAY WHEN NOT -----------
        # growth disabled -> np.zeros exactly as before, byte-for-byte.
        # growth enabled  -> BlockArray, starting at ONE block rather than the
        # full configured capacity, so a run does not reserve 24.5 GB of
        # lazily-mapped pages up front and then walk RSS into the reaper. The
        # configured `capacity` becomes the STARTING TARGET, not a hard size.
        _g = dict(growth or {})
        self._growable = bool(_g.get("enabled", False))
        self._block = max(1000, int(_g.get("block_transitions", 25000)))
        self._grow_at = float(_g.get("grow_at_frac", 0.85))
        self._grow_pending = False
        self._growth_capped = False
        self._grow_events = 0
        _obs_dtype = np.uint8 if self._obs_uint8 else np.float32
        # ---- COMPRESSED FRAME COLUMN (GOV-023 CP-7, 2026-11-05; default OFF) ----
        # buffer_growth.compress.enabled keeps the uint8 frame column as time-delta + zlib chunks in RAM (world_model/
        # compressed_rows.py): lossless, same reads, ~2.5x less RAM on real Doom frames. Pixel path and growable buffers only;
        # off = None here, BlockArray below, byte-identical behaviour and files.
        _cz = dict(_g.get("compress") or {})
        self._obs_compress = _cz if (self._growable and self._obs_uint8 and _cz.get("enabled")) else None
        if self._obs_compress is not None:
            _ck = max(1, int(_cz.get("chunk_rows", 16)))
            self._block = max(_ck, self._block - self._block % _ck)
        if self._growable:
            MEMORY_BUDGET.configure(
                float(_g.get("max_ram_frac", 0.6)),
                float(_g.get("hard_max_gb", 0.0)))
            self.capacity = self._block
            # COUNTED (2026-10-18): this block is allocated without asking, so
            # it is charged rather than requested. See _MemoryBudget.charge.
            if not MEMORY_BUDGET.charge(self._block * self._row_bytes()):
                logger.warning(
                    "replay buffer: a stream's FIRST block (%d transitions) "
                    "took the budget past its %.1f GB limit (%.2f GB "
                    "counted); no stream can grow. Fewer streams, a smaller "
                    "buffer_growth.block_transitions or a larger hard_max_gb.",
                    self._block, MEMORY_BUDGET.limit / 1e9,
                    MEMORY_BUDGET.reserved / 1e9)
            if self._obs_compress is not None:
                from developmental_ai.world_model.compressed_rows import CompressedRows
                _cz = self._obs_compress
                self.observations = CompressedRows(
                    self._block, (obs_dim,), np.uint8, chunk=int(_cz.get("chunk_rows", 16)), level=int(_cz.get("level", 1)),
                    cache_chunks=int(_cz.get("cache_chunks", 8)), background=bool(_cz.get("background", True)),
                    budget_ratio=float(_cz.get("budget_ratio", 2.0)))
            else:
                self.observations = BlockArray(
                    self._block, (obs_dim,), _obs_dtype)
            self.actions = BlockArray(self._block, (action_dim,), np.float32)
            self.rewards = BlockArray(self._block, (), np.float32)
            self.dones = BlockArray(self._block, (), np.float32)
            self.proprio = (BlockArray(self._block, (self.proprio_dim,),
                                       np.float32)
                            if self.proprio_dim else None)
            self.pol_logp, self.pol_value, self.pol_reward = (
                (BlockArray(self._block, (), np.float32, fill=np.nan)
                 for _ in range(3)) if self.policy_cols
                else (None, None, None))
        else:
            self.observations = np.zeros((capacity, obs_dim), dtype=_obs_dtype)
            self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
            self.rewards = np.zeros(capacity, dtype=np.float32)
            self.dones = np.zeros(capacity, dtype=np.float32)
            self.proprio = (np.zeros((capacity, self.proprio_dim),
                                     dtype=np.float32)
                            if self.proprio_dim else None)
            self.pol_logp, self.pol_value, self.pol_reward = (
                (np.full(capacity, np.nan, dtype=np.float32)
                 for _ in range(3)) if self.policy_cols
                else (None, None, None))
        self.elapsed = ((BlockArray(self._block, (), np.float32, fill=np.nan) if self._growable
                         else np.full(capacity,np.nan,np.float32)) if store_timing else None)
        # ---- RESTART IS NOT A DEATH (2026-09-01) -------------------------
        # The loop stores `done = terminal or crash_restart`, because for the
        # ADVANTAGE trace both sever the trajectory identically. For the
        # WORLD MODEL they are opposite things: a terminal is an event the
        # continue head should learn to predict; a crash restart is a client
        # rebuild that splices two DIFFERENT WORLDS across one index, and
        # every earlier note in this project says a new mission means a new
        # world. Teaching that splice as dynamics is teaching a fiction, and
        # oversampling it (terminal_fraction) taught it hardest of all.
        # Flagged separately so sequences can EXCLUDE it while `dones` keeps
        # meaning what the GAE path needs it to mean.
        self.max_priority = 1.0
        if self._growable:
            self.restarts = BlockArray(self._block, (), bool, fill=False)
            # PER: a fresh block must start at MAX priority, not 0, or every
            # newly grown slot is unsamplable until something writes it.
            self.priorities = BlockArray(
                self._block, (), np.float32, fill=self.max_priority)
        else:
            self.restarts = np.zeros(capacity, dtype=bool)
            # ---- Prioritized Experience Replay state ----
            # Per-transition priority. New transitions get max_priority so they
            # are guaranteed to be sampled at least once before being
            # deprioritized.
            self.priorities = np.zeros(capacity, dtype=np.float32)
        # Size of the goal-replay candidate pool at the last sample. -1 until
        # a sample with reward_fraction > 0 has run, so "never asked" is
        # distinguishable from "asked and found nothing".
        self.last_reward_pool = -1
        # Seconds spent WAITING for _lock in add(), and seconds spent HOLDING
        # it. Monotonic; the profiler diffs them across a run.
        self.lock_wait_s = 0.0
        self.lock_held_s = 0.0
        self.per_alpha = per_alpha      # how strongly to prioritize (0 = uniform)
        self.per_beta = per_beta        # importance-sampling correction strength
        self.per_epsilon = per_epsilon  # floor so nothing has zero probability

        # Track episode boundaries so we don't sample across episode breaks
        self.episode_starts = []  # Indices where new episodes begin

        self.position = 0    # Current write position (circular)
        self.size = 0        # How many transitions stored so far

        # ---- THE VALID-STARTS CACHE (2026-09-20) -------------------------
        # `_find_valid_starts` and `_find_reward_starts` each build an
        # (n_starts x seq_len) index matrix and gather over it. At the
        # configured 1,000,000 capacity that is a 32-MILLION-entry matrix,
        # ~256 MB, TWICE per call — rebuilt identically 384 times per
        # training block, while holding the lock the acting thread needs to
        # store a step. It also grows with the buffer, so the agent got
        # slower the longer it ran.
        #
        # The answer barely changes between calls: a training block adds only
        # a handful of rows. So it is computed once and reused until enough
        # new experience has arrived to matter.
        self._writes = 0                    # monotonic; bumped by add()
        self._n_added = 0                   # monotonic; ONLY add() bumps it
        self._starts_cache: Dict[Tuple, Tuple] = {}
        # How many new rows may arrive before a rescan. The newest rows are
        # simply not sampleable until then — a mild recency bias, traded for
        # one scan per block instead of 384.
        self._starts_refresh_after = 64
        # THE MARGIN THAT MAKES STALENESS SAFE, and it is the whole reason
        # this is correct rather than merely fast. The scan excludes starts
        # whose window crosses the write head. `position` keeps advancing
        # after the scan — and now also DURING the gather, which happens
        # outside the lock — so the exclusion is widened by far more rows
        # than can be written in that time. At 1M capacity this costs 0.4%
        # of sampleable starts.
        #
        # Without it, a stale start could be handed out after the write head
        # had run into it, and the model would learn a splice between two
        # unrelated worlds as if it were dynamics — exactly what the
        # dones-based exclusion exists to prevent.
        self._seam_margin = 4096
        self._current_episode_start = 0

        # A lock guarding writes so a background sampler can read safely.
        self._lock = threading.Lock()
        self._reset_sample_stats()

    # ---- SAMPLER TELEMETRY (2026-10-07, measurement only) ------------------
    # Counted inside sample_sequences under the existing lock, AFTER every
    # random draw, from arrays the sampler already built: no extra RNG use,
    # no change to what is sampled. pop_sample_stats() reads and resets.
    def _reset_sample_stats(self) -> None:
        self._ss_calls = 0
        self._ss_sequences = 0
        self._ss_rejected = 0
        self._ss_candidates = 0
        self._ss_pri_sum = 0.0
        self._ss_pri_n = 0

    def _count_sample(self, indices, seq_len: int, n_valid: int,
                      n_terminal_pool: int) -> None:
        try:
            if not hasattr(self, "_ss_calls"):
                self._reset_sample_stats()
            cand = max(0, int(self.size) - int(seq_len))
            self._ss_calls += 1
            self._ss_sequences += int(len(indices))
            self._ss_candidates += cand
            # Starts the scan excluded: the window crosses a done (other than
            # at its last step), a restart, or the ring's write seam.
            self._ss_rejected += max(0, cand - int(n_valid)
                                     - int(n_terminal_pool))
            if len(indices) and self.priorities is not None:
                idx = ((np.asarray(indices, dtype=np.int64)[:, None]
                        + np.arange(seq_len)[None, :]) % self.capacity)
                pri = np.asarray(self.priorities[idx], dtype=np.float64)
                self._ss_pri_sum += float(pri.max(axis=1).sum())
                self._ss_pri_n += int(len(indices))
        except Exception:
            pass                      # telemetry never breaks sampling

    def _sample_stats_raw(self) -> dict:
        if not hasattr(self, "_ss_calls"):
            self._reset_sample_stats()
        with self._lock:
            raw = {"calls": self._ss_calls, "sequences": self._ss_sequences,
                   "rejected": self._ss_rejected,
                   "candidates": self._ss_candidates,
                   "pri_sum": self._ss_pri_sum, "pri_n": self._ss_pri_n}
            self._reset_sample_stats()
        return raw

    @staticmethod
    def _sample_stats_from_raw(raw: dict) -> dict:
        return {
            "sequences_sampled": int(raw["sequences"]),
            # Summed over sample calls: candidate starts the boundary scan
            # excluded (each call re-scans the whole buffer, so this is
            # exposure-weighted; use rejected_boundary_frac for a rate).
            "rejected_boundary": int(raw["rejected"]),
            "rejected_boundary_frac": (
                float(raw["rejected"]) / raw["candidates"]
                if raw["candidates"] else None),
            # Mean SEQUENCE priority (window max, as the PER sampler scores
            # it) of what was drawn, uniform or not.
            "mean_priority": (float(raw["pri_sum"]) / raw["pri_n"]
                              if raw["pri_n"] else None),
            "sample_calls": int(raw["calls"]),
        }

    def pop_sample_stats(self) -> dict:
        """{sequences_sampled, rejected_boundary, rejected_boundary_frac,
        mean_priority, sample_calls} since the last pop, then reset."""
        return self._sample_stats_from_raw(self._sample_stats_raw())

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        restart: bool = False,
        proprio: Optional[np.ndarray] = None,
        policy_logp: Optional[float] = None,
        policy_value: Optional[float] = None,
        policy_reward: Optional[float] = None,
        elapsed: Optional[float] = None,
    ) -> None:
        """
        Add a single transition to the buffer.

        Args:
            observation: Current observation
            action: Action taken (will be converted to array if scalar)
            reward: Reward received
            done: Whether episode ended
            restart: this `done` is a CLIENT REBUILD, not a real terminal —
                the frames either side belong to different worlds. Defaults
                False so every existing caller (and every buffer written
                before 2026-09-01) behaves exactly as it did.
        """
        if self.elapsed is not None and (elapsed is None or not np.isfinite(elapsed) or elapsed<=0):
            raise ValueError('timed replay requires a measured positive transition duration')
        # Handle scalar/discrete actions by converting to array
        if np.isscalar(action):
            action_array = np.zeros(self.action_dim, dtype=np.float32)
            action_array[int(action)] = 1.0  # One-hot encode discrete actions
        else:
            action_array = np.asarray(action, dtype=np.float32)

        if self._obs_uint8:
            observation = np.clip(
                np.round(np.asarray(observation, np.float32) * 255.0),
                0, 255).astype(np.uint8)

        # ---- WHY THIS IS TIMED (2026-09-20) ------------------------------
        # The sub-phase profile put 605 ms/step (36.2%) in the buffer write —
        # more than the MineRL client. Two candidates, and they need
        # different fixes, so they get measured apart rather than guessed
        # between:
        #
        #   * WAITING for the lock. `sample_sequences` holds this same lock
        #     through a 25 MB -> 100 MB gather, and with train_iters 384 the
        #     async trainer takes it hundreds of times per block. If this
        #     dominates, the LEARNER IS STARVING THE ACTOR — it caps data
        #     collection, which is the one thing this model is short of.
        #   * The work under the lock: seven column writes.
        #
        # Two counters, read by scripts/host_checks/host_profile_step.py. The cost of the
        # timing itself is two perf_counter calls per add.
        _t_wait = time.perf_counter()
        with self._lock:
            self.lock_wait_s += time.perf_counter() - _t_wait
            _t_write = time.perf_counter()
            self.observations[self.position] = observation
            if getattr(self, "_look_id", None) is not None:          # FIX-2: group the new row by its look (off: no work)
                self._look_fit()
                self._look_id[self.position] = self._look_assign(observation)
            self.actions[self.position] = action_array
            self.rewards[self.position] = reward
            if self.elapsed is not None:self.elapsed[self.position]=elapsed
            self.dones[self.position] = float(done)
            self.restarts[self.position] = bool(restart)
            if self.proprio is not None:
                # A stream with no body sense writes NEUTRAL ZEROS rather than
                # raising — the same convention _augment_proprio uses for every
                # missing sense, and what lets a scout share one buffer schema
                # with the lifelong stream.
                self.proprio[self.position] = (
                    np.zeros(self.proprio_dim, np.float32) if proprio is None
                    else np.asarray(proprio, np.float32)[:self.proprio_dim])
            if self.pol_logp is not None:       # WP-2 (NaN = unknown)
                _nan = float("nan")
                self.pol_logp[self.position] = (
                    _nan if policy_logp is None else policy_logp)
                self.pol_value[self.position] = (
                    _nan if policy_value is None else policy_value)
                self.pol_reward[self.position] = (
                    _nan if policy_reward is None else policy_reward)
            # New experience enters at max priority so PER will sample it soon.
            self.priorities[self.position] = self.max_priority

            self.position = (self.position + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            self._writes += 1
            # Pure add() count — unlike `_writes`, load() never bumps it. save()
            # diffs it across a lock-free write to learn how many of the
            # oldest saved slots the acting thread overwrote mid-save.
            self._n_added += 1
            self.lock_held_s += time.perf_counter() - _t_write

            # GROWTH IS FLAGGED HERE, NEVER PERFORMED HERE. This runs on the
            # acting thread once per env step; allocating a 1.2 GB block in it
            # would stall the agent mid-episode. `maybe_grow()` does the work
            # on the world-model cadence instead. Flagged at 85% so the block
            # is in place BEFORE the write position reaches the end and no
            # transition is ever overwritten while the buffer could have grown.
            if (self._growable and not self._growth_capped
                    and self.size >= self._grow_at * self.capacity):
                self._grow_pending = True

            # Track episode boundaries
            if done:
                self.episode_starts.append(self.position)
                self._current_episode_start = self.position

        # LIFELONG MEMORY TAP (2026-11-04, world_model.lifelong_memory, default off: the tap is None). Every row the ring
        # receives, from every stepping body, also goes to the disk store; outside the lock, and the tap only appends.
        _tap = getattr(self, "lifelong_tap", None)
        if _tap is not None:
            _tap[0].observe(_tap[1], observation, action_array, reward, done, restart=restart, proprio=proprio)
        _tap = getattr(self, "diary_tap", None)                   # GOV-039 LB-1 (diary.enabled, default off: None)
        if _tap is not None:
            _tap[0].observe(_tap[1], observation, action_array, reward, done, restart=restart, proprio=proprio)

    DEFAULT_SEAM_MARGIN = 4096

    def set_seam_margin(self, rows: int) -> None:
        """GOV-025 section 17 (owner, 2026-11-08; world_model.replay_seam_margin, default null = this is never called and the
        margin stays DEFAULT_SEAM_MARGIN). The write-seam margin was sized for a 1M-row ring (0.4 % of starts); a live Doom
        stream's ring is about 9,400 rows, where `seq_len + 64 + 4096` excludes about 45 % of the ring: the newest ~13 minutes
        of every stream never train the world model. What the margin must cover is the rows written DURING one unlocked
        gather (the cached scan's staleness is already covered by `_starts_refresh_after`), which is a few rows at live rates.
        Calling this also starts `seam_stats`, the effect counter: sampled windows newer than the DEFAULT margin allowed."""
        rows = int(rows)
        if rows < 0:
            raise ValueError("replay_seam_margin must be >= 0 rows")
        with self._lock:
            self._seam_margin = rows
            self._starts_cache.clear()
            self.seam_stats = {"calls": 0, "windows": 0, "newer_than_default": 0}

    TAIL_GATHER_ROWS = 64

    def set_stochastic_quota(self, on: bool) -> None:
        """RF-0 AU-04 (reward_fixes.terminal_training, default off = never called): round the terminal and reward quotas
        stochastically, so a per-stream batch of 1 draws them at their fractions in expectation (see sample_sequences).
        `quota_stats` is the effect counter: asked and drawn windows of each stratum, cumulative."""
        with self._lock:
            self._stochastic_quota = bool(on)
            self.quota_stats = {"calls": 0, "terminal_asked": 0, "terminal_drawn": 0, "reward_asked": 0,
                                "reward_drawn": 0, "terminal_pool": 0}

    def set_tail_guard(self, on: bool) -> None:
        """GOV-025 section 18 (owner, 2026-11-08: "Build the tail guard and queue its A/B"; world_model.replay_tail_guard,
        default null = never called). THE TAIL OF THE SEAM. The start cache is reused for up to `_starts_refresh_after`
        writes; the seam margin protects the HEAD, but a cached start among the OLDEST rows can be overwritten by those
        writes, and its window then glues the newest rows onto old ones (GOV-025 section 17.2: 1.7 % of windows after 60
        writes in a contract, about 0.3 to 0.9 % live by estimate). On, a full ring's scans also refuse starts within
        `_starts_refresh_after + TAIL_GATHER_ROWS` rows AHEAD of the write head. Calling this with on=False changes NO sample
        (contract A) and only starts `tail_stats`, the measurement both arms of the A/B carry: `stale_spliced` counts sampled
        windows that overlap rows written since their scan."""
        with self._lock:
            self._tail_guard = bool(on)
            self._starts_cache.clear()
            self.tail_stats = {"calls": 0, "windows": 0, "stale_spliced": 0, "guarded": 0}

    def set_event_share(self, fraction: float, keep: int = 1024) -> None:
        """GOV-032 FL-3b, EVENT REHEARSAL (owner 2026-11-17; world_model.event_rehearsal, default null = never called: no
        attribute, no draw, byte-identical sampling and saves). When SkyBot writes an event record (AF-10: its own surprise
        spiked), the loop calls note_event() and the newest row of that stream becomes an ANCHOR. Up to `fraction` of every
        world-model batch is then drawn from usable windows that hold an anchor row: the moments SkyBot's own appraisal marked
        are rehearsed more often, for as long as their rows survive in the ring (an overwritten anchor is dropped). Anchors
        are saved beside the replay (event_anchors.json) and restored with it, so they cross relaunches and games."""
        f = float(fraction)
        if not 0.0 <= f <= 1.0:
            raise ValueError("event_rehearsal.fraction must be in [0, 1]")
        from collections import deque
        with self._lock:
            self._ev_share = f
            old = list(getattr(self, "_ev_anchors", None) or [])
            self._ev_anchors = deque(old, maxlen=max(1, int(keep)))
            self.event_share_stats = {"calls": 0, "asked": 0, "drawn": 0, "pool": 0, "noted": 0, "live": 0, "restored": 0}

    def note_event(self, salience: Optional[float] = None) -> None:
        """FL-3b: anchor the newest row of this stream (called when an event record is written). No-op unless set.
        GOV-030 AF-20: `salience` (the record's own surprise z) is kept beside the anchor for failure dreams; it changes no
        sampling. Not saved: an anchor restored from disk has no salience (NaN; the dream draw then uses the median)."""
        with self._lock:
            an = getattr(self, "_ev_anchors", None)
            if an is None or self.size == 0:
                return
            an.append((int((self.position - 1) % self.capacity), int(self._n_added)))
            self._ev_version = getattr(self, "_ev_version", 0) + 1
            self.event_share_stats["noted"] += 1
            if salience is not None:
                sal = getattr(self, "_ev_sal", None)
                if sal is None:
                    sal = self._ev_sal = {}
                sal[int(self._n_added)] = float(salience)
                if len(sal) > 4 * max(1, an.maxlen or 1):              # drop the saliences of anchors no longer held
                    live = {a for _, a in an}
                    for k in [k for k in sal if k not in live]:
                        del sal[k]

    def _event_live(self) -> List[int]:
        """FL-3b: rows of anchors not yet overwritten (dead ones are dropped). Caller holds the lock."""
        an = getattr(self, "_ev_anchors", None)
        if not an:
            return []
        full = self.size >= self.capacity
        keep = [(r, a) for r, a in an if r < self.size and (not full or int(self._n_added) - a < self.capacity)]
        if len(keep) != len(an):
            an.clear()
            an.extend(keep)
            self._ev_version = getattr(self, "_ev_version", 0) + 1
        return [r for r, _ in keep]

    def _event_pool(self, seq_len: int, valid_starts: np.ndarray) -> np.ndarray:
        """FL-3b: usable window starts (from `valid_starts`, so no seam, restart or unusable window) whose window holds a live
        anchor row AND the row after it. The loop's appraisal runs before that step's row is written, so the anchor is the row
        just before the event and the event's own row is the next one (cold review, 2026-11-17): a window must hold both.
        Caller holds the lock."""
        rows = self._event_live()
        if not rows or len(valid_starts) == 0 or int(seq_len) < 2:
            return np.array([], dtype=np.int64)
        # cached until the anchors or the start scan change (3.6 ms a call uncached at 1,024 anchors, 0.25 ms off; 2026-11-17)
        key = (getattr(self, "_ev_version", 0), id(valid_starts), len(valid_starts), int(seq_len), int(self.capacity),
               self.size >= self.capacity)
        hit = getattr(self, "_ev_pool_cache", None)
        if hit is not None and hit[0] == key:
            return hit[1]
        k = np.arange(int(seq_len) - 1, dtype=np.int64)
        c = (np.asarray(rows, dtype=np.int64)[:, None] - k[None, :]).reshape(-1)
        c = c % self.capacity if self.size >= self.capacity else c[c >= 0]
        pool = np.intersect1d(np.unique(c), np.asarray(valid_starts, dtype=np.int64))
        self._ev_pool_cache = (key, pool, valid_starts)      # holding valid_starts keeps its id from being reused
        return pool

    def failure_starts(self, seq_len: int, lead: int):
        """GOV-030 AF-20, DREAMS FROM IMPORTANT FAILURES (dream_training.failure_dreams, default null: never called). Usable
        window starts whose window ENDS `lead` rows before a live event anchor (FL-3b's anchors: the rows SkyBot's own
        appraisal marked), so a dream rooted at the window's last state begins `lead` decisions BEFORE the moment that went
        wrong and the dream actor can try other actions from there (the counterfactual). The window must be usable (no seam,
        restart or earlier episode end) and no episode end or restart may lie between its last row and the anchor (the
        dream starts in the same life as the failure). Returns (starts, salience); salience is NaN where none was noted."""
        empty = (np.array([], dtype=np.int64), np.array([], dtype=np.float64))
        L, lead = int(seq_len), int(lead)
        if L < 1 or lead < 0:
            return empty
        with self._lock:
            if not getattr(self, "_ev_anchors", None):
                return empty
            self._event_live()
            pairs = list(self._ev_anchors)
            if not pairs:
                return empty
            valid = np.asarray(self._find_valid_starts(L)[0], dtype=np.int64)
            if len(valid) == 0:
                return empty
            full = self.size >= self.capacity
            rows = np.asarray([r for r, _ in pairs], dtype=np.int64)
            s = rows - lead - (L - 1)
            ok = np.ones(len(s), dtype=bool) if full else s >= 0
            if full:            # the window's first row must not have been overwritten, with 64 writes of start-cache staleness
                age = int(self._n_added) - np.asarray([a for _, a in pairs], dtype=np.int64)        # (cold review 2026-11-18)
                ok &= age + lead + (L - 1) + self._starts_refresh_after < self.capacity
            s = s % self.capacity if full else np.where(ok, s, 0)
            ok &= np.isin(s, valid)
            gap = (s[:, None] + (L - 1) + np.arange(lead + 1)[None, :]) % self.capacity     # last row .. the anchor
            ok &= ~np.asarray(self.dones[gap], dtype=bool).any(axis=1)
            ok &= ~np.asarray(self.restarts[gap], dtype=bool).any(axis=1)
            sal = getattr(self, "_ev_sal", None) or {}
            z = np.asarray([sal.get(a, np.nan) for _, a in pairs], dtype=np.float64)
            return s[ok].astype(np.int64), z[ok]

    def set_heldout_reserve(self, rows) -> None:
        """GOV-029 IP-2 (ASS-033 A-02; world_model.heldout_reserve, default null = never called: no attribute, no work).
        THE HELD-OUT RESERVE AT ANY FILL. `newest_sequence` is scored as `fresh=`, but only a FULL ring keeps the sampler
        away from it. Before the ring fills, the ordinary scan's newest start is seq_len + 1 rows old and MEM-1's pool
        (`_scan_recent_starts`, lo = seq_len) holds the newest window itself, so an arm with MEM-1 can train on the window
        `fresh=` scores. A start of age a (rows behind the write head) covers row ages [a - seq_len + 1, a]; it touches the
        newest seq_len rows iff 0 < a < 2 * seq_len.
        rows=False: MEASURE only (no sample changes). `heldout_stats` counts sampled windows that overlap the newest seq_len
        rows at sample time (`fresh_overlap`: an UPPER bound on the leak, a reading scores the window newest at ITS time) and
        the newest seq_len + rows rows (`in_reserve`). An int >= 0: ALSO refuse, at every fill, every start younger than
        2 * seq_len + rows, in the ordinary, reward and newest-rows pools alike (`refused` counts starts dropped per scan).
        ESCAPE (no latch, CLAUDE.md 4.1): when nothing else is usable the scan's "every start" fallback still samples, and
        those windows read `in_reserve` > 0. Row ages only grow, so a cached start cannot re-enter the reserve. Counts every
        consumer of this ring (the reserve is a property of the ring); the lifelong store samples by its own rules and is
        NOT covered."""
        # CORRECTED 2026-11-10 while writing the contracts: row ages do NOT only grow on a full ring. A stale cached start
        # among the oldest rows is overwritten and then begins in the newest rows, so an integer also applies the tail
        # guard's rule in the cached scans, and the counter (either mode) sees every such window.
        if rows is True or (rows is not False and int(rows) < 0):
            raise ValueError("heldout_reserve must be false (measure only) or an integer >= 0 rows")
        with self._lock:
            self._heldout_enforce = rows is not False
            self._heldout_rows = 0 if rows is False else int(rows)
            self._starts_cache.clear()
            self.heldout_stats = {"calls": 0, "windows": 0, "fresh_overlap": 0, "in_reserve": 0, "refused": 0}

    def set_last_policy_reward(self, reward: float) -> None:
        """WP-2: write the reward the policy was paid for the row `add()`
        just wrote (the mixed reward is only known after the write). No-op
        without the policy columns."""
        if self.pol_reward is None:
            return
        with self._lock:
            self.pol_reward[(self.position - 1) % self.capacity] = float(reward)

    def _row_bytes(self) -> int:
        _b = bytes_per_row(self.obs_dim, self.action_dim,
                           self.proprio_dim, self._obs_uint8,
                           getattr(self, "policy_cols", False)) + (4 if self.store_timing else 0)
        _cz = getattr(self, "_obs_compress", None)
        if _cz is not None:
            # GOV-023 CP-7: the frame column is charged at its compressed size, assumed until measured (compressed_rows.py)
            _obs = getattr(self, "observations", None)
            _est = (_obs.bytes_per_row_estimate() if hasattr(_obs, "bytes_per_row_estimate")
                    else self.obs_dim / max(1.0, float(_cz.get("budget_ratio", 2.0))))
            _b = _b - self.obs_dim + int(np.ceil(_est))
        return _b

    def maybe_grow(self) -> bool:
        """Append one block to every column if the buffer is nearly full.

        CALLED FROM THE TRAINING CADENCE, not from add(). That is the whole
        point: allocation happens during the world-model block — the "async
        learning period between intervals" — where a pause costs nothing,
        rather than on the acting thread where it would stall the agent
        mid-episode.

        Returns True if the buffer grew.

        AT THE CEILING it does not raise and does not keep trying: it says so
        once, sets `_growth_capped`, and from then on add() wraps circularly
        exactly as the fixed-capacity buffer always did. The newest N
        transitions are kept and the run continues. A memory guard that kills
        the process is not a guard.
        """
        if not (self._growable and self._grow_pending
                and not self._growth_capped):
            return False
        _need = self._block * self._row_bytes()   # every column, proprio too
        if not MEMORY_BUDGET.request(_need):
            self._growth_capped = True
            self._grow_pending = False
            logger.warning(
                "replay buffer AT ITS MEMORY CEILING at %d transitions "
                "(%.1f GB budget, source=%s). Growth stops here and the "
                "buffer reverts to circular overwrite — the newest %d "
                "transitions are kept and the run continues. Raise "
                "world_model.buffer_growth.max_ram_frac / hard_max_gb, or "
                "give the container more memory, to go further.",
                self.capacity, MEMORY_BUDGET.limit / 1e9,
                MEMORY_BUDGET.source, self.capacity)
            return False
        with self._lock:
            # GROWTH MOVES `capacity`, so every cached start index could now
            # mean a different row. Drop the cache outright rather than try
            # to reason about which entries survive.
            self._starts_cache.clear()
            # PUBLISH ORDER IS LOAD-BEARING: every column gets its block
            # BEFORE `capacity` moves. A reader racing this sees the old
            # capacity over a consistent buffer, never an index past the end
            # of a column that has not grown yet.
            for _c in (self.observations, self.actions, self.rewards,
                       self.dones, self.priorities, self.restarts,
                       self.proprio, self.pol_logp, self.pol_value,
                       self.pol_reward, self.elapsed):
                if _c is None:      # proprio column absent (proprio_dim == 0)
                    continue
                _c.add_block()
            self.capacity += self._block
            self._grow_pending = False
            self._grow_events += 1
        logger.info("replay buffer grew to %d transitions (%.1f GB reserved "
                    "of %.1f GB)", self.capacity,
                    MEMORY_BUDGET.reserved / 1e9, MEMORY_BUDGET.limit / 1e9)
        return True

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device = torch.device("cpu"),
        terminal_fraction: float = 0.25,
        prioritized: bool = False,
        beta: Optional[float] = None,
        reward_fraction: float = 0.0,
        reward_threshold: float = 1e-3,
        recent_fraction: float = 0.0,
        recent_window: int = 0,
        cross_episode: bool = False,
        look_strata: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample random contiguous sequences for world model training.

        GOV-025 MEM-1b, windows across episode ends (owner decision M5, 2026-11-08; world_model.cross_episode_windows,
        default OFF): with cross_episode True a window with an episode end before its last step is USABLE (ordinary, reward
        and newest-rows pools alike); restarts and the write seam still exclude a window. The world model resets its state
        where a new episode starts inside the window (WorldModel.compute_loss). Only a caller that resets may pass True: the
        two world-model training paths. False = byte-identical sampling.

        GOV-025 MEM-1, the new-data share (2026-11-07; world_model.new_data_share, default OFF): with recent_fraction > 0
        and recent_window > 0, up to recent_fraction of the batch is drawn from usable windows that START within the newest
        recent_window rows of this stream (age = rows written since, by insertion order only; no game label). The quota
        shrinks to what that pool can supply without repeats; the freed slots go to the ordinary stratum, as the terminal
        quota does. Off (either value 0) = no extra random draw, byte-identical sampling.

        Ensures a fraction of sequences include episode termination so the
        continue predictor sees enough done=True examples to learn from.
        This terminal oversampling is preserved even when PER is on, because
        the continue predictor depends on it.

        Args:
            batch_size: Number of sequences to sample
            seq_len: Length of each sequence
            device: Torch device for output tensors
            terminal_fraction: Target fraction of sequences that include a done
            prioritized: If True, sample in proportion to transition priority
                (prediction error) and return importance-sampling weights.
            beta: Importance-sampling exponent (defaults to self.per_beta).

        Returns:
            Dict with 'observations', 'actions', 'rewards', 'continues',
            'weights' (importance-sampling weights, all 1.0 when not
            prioritized) and 'start_indices' (buffer indices of each
            sequence start, used to update priorities after training).
            The first four have shape (batch_size, seq_len, ...).
        """
        if self.size < seq_len + 1:
            raise ValueError(
                f"Buffer has {self.size} transitions but needs at least {seq_len + 1}. "
                f"Collect more experience first."
            )

        beta = self.per_beta if beta is None else beta

        # Take a consistent snapshot under the lock (cheap — just views/copies
        # of small index arrays). The heavy gather is done outside the lock.
        with self._lock:
            valid_starts, terminal_starts = self._find_valid_starts(seq_len, cross_episode)
            n_valid = len(valid_starts)
            n_terminal = int(batch_size * terminal_fraction)
            n_reward = int(batch_size * reward_fraction)
            if getattr(self, "_stochastic_quota", False):
                # RF-0 AU-04 (ASS-037 section 2.4; reward_fixes.terminal_training, default off = never set). Live, each stream
                # samples ONE window per call (batch 8 over 8 streams), so int(1 x 0.05) = 0 terminal windows and
                # int(1 x 0.15) = 0 reward windows: neither stratum was ever drawn (95 of 95 pre-death rows never sampled),
                # the class of MEM-1's defect (ASS-013 section 30). The whole part plus one with probability equal to the
                # remainder keeps each expected share at its fraction at any per-stream batch.
                _qt, _qr = float(batch_size) * float(terminal_fraction), float(batch_size) * float(reward_fraction)
                if _qt - n_terminal > 1e-9 and np.random.random() < _qt - n_terminal:
                    n_terminal += 1
                if _qr - n_reward > 1e-9 and np.random.random() < _qr - n_reward:
                    n_reward += 1
                _sq = self.quota_stats
                _sq["calls"] += 1
                _sq["terminal_asked"] += n_terminal
                _sq["reward_asked"] += n_reward
                _sq["terminal_pool"] = int(len(terminal_starts))

            # --- choose terminal sequences (preserves continue-predictor fix) ---
            # ---- QUOTA SHRINKS, IT DOES NOT DUPLICATE (2026-09-01) -------
            # `replace=True` against a small pool is how a fixed FRACTION
            # becomes a fixed set. In lifelong mode `done` fires only on a
            # real death, so the pool is a few dozen windows for a run of
            # millions of steps — and at terminal_fraction 0.25, train_iters
            # 384 and batch_size 8, that is 768 draws per training block,
            # every 250 env steps, from the same handful of death frames.
            # The world model was spending a quarter of its capacity
            # memorizing them.
            # Cap the quota at what the pool can supply WITHOUT repeats; the
            # freed slots go to `n_normal` below (ordinary experience),
            # which is the honest thing to train on when there are no
            # terminals to learn from. When the pool IS large the behaviour
            # is unchanged apart from being repeat-free.
            n_terminal = min(n_terminal, len(terminal_starts))
            if len(terminal_starts) > 0 and n_terminal > 0:
                t_probs = self._priority_probs(terminal_starts, seq_len) if prioritized else None
                t_pick = np.random.choice(
                    len(terminal_starts), size=n_terminal, replace=False,
                    p=t_probs
                )
                t_idx = terminal_starts[t_pick]
            else:
                t_idx = np.array([], dtype=np.int64)
                n_terminal = 0
            if getattr(self, "_stochastic_quota", False):
                self.quota_stats["terminal_drawn"] += int(n_terminal)

            # --- choose reward-bearing sequences (GOAL-PRIORITIZED REPLAY) ---
            # On sparse-reward tasks the goal transition is rare, so the world
            # model rarely sees the reward/continue/dynamics near the goal. Carve
            # out a fraction of the batch for windows that actually contain a
            # nonzero reward, so the WM gets the goal signal far more often. The
            # terminal oversampling above does NOT cover this: most terminals are
            # timeouts (reward 0) on hard envs.
            if n_reward > 0:
                # ---- THE THRESHOLD IS THE WHOLE STRATUM (2026-09-18) -----
                # This call used to take the 1e-3 default, which asks "did
                # ANYTHING pay in this window". That question is sharp on a
                # SCOUT stream (it stores the raw env reward, and
                # _break_reward pays 0.0 for everything that is not a log or
                # an ore) and nearly meaningless on the PRIMARY one, which
                # stores `prim_extrinsic` — raw reward PLUS magnet shaping,
                # approach and goal-dwell, i.e. terms that are nonzero on
                # most steps. So on the one stream that matters,
                # "reward-bearing window" was approximately "any window", and
                # goal_replay_fraction bought close to nothing on a run whose
                # entire history contains ~35 log breaks.
                #
                # A LOG-SIZED threshold is correct whether or not that
                # dilution is as bad as it looks: at >= 5.0 only a log
                # (20.0 + 0.5/tick) or an ore (10.0) can clear it, and no
                # amount of shaping reaches that.
                reward_starts = self._find_reward_starts(
                    seq_len, threshold=reward_threshold, cross_episode=cross_episode)
                self.last_reward_pool = int(len(reward_starts))
                if len(reward_starts) > 0:
                    r_probs = self._priority_probs(reward_starts, seq_len) if prioritized else None
                    # Repeats ARE allowed here, unlike the terminal pool
                    # above, and deliberately: the reward pool is the SIGNAL
                    # this task is starved of (399 breaks, 1 log, ever), so
                    # seeing the same log break several times per batch is
                    # the point rather than the pathology. It is also
                    # self-limiting — the pool grows every time the agent
                    # succeeds, which is exactly when it needs less help.
                    r_pick = np.random.choice(
                        len(reward_starts), size=n_reward, replace=True, p=r_probs
                    )
                    r_idx = reward_starts[r_pick]
                else:
                    r_idx = np.array([], dtype=np.int64)
                    n_reward = 0
            else:
                r_idx = np.array([], dtype=np.int64)
                n_reward = 0
            if getattr(self, "_stochastic_quota", False):
                self.quota_stats["reward_drawn"] += int(n_reward)

            # --- GOV-025 MEM-1: the new-data share (default off) ---
            # A guaranteed slice of the batch from the NEWEST rows, by age only. Measured on `main` (GOV-025 section 10):
            # after a tour, a new game's windows were 0.7 % (FrozenLake) and 18 % (CliffWalking) of what the world model
            # trained on, and it learned the new game 10 to 15 x worse than with the old replay removed. The pool is the
            # same USABLE windows as everywhere else (no done inside, none across the seam or a restart): this does not
            # change what counts as a valid window, only how often the newest ones are chosen.
            rc_pool = np.array([], dtype=np.int64)
            n_recent = 0
            rc_idx = np.array([], dtype=np.int64)
            if recent_fraction > 0.0 and recent_window > 0:
                # FRESH, NOT FROM THE START CACHE (2026-11-07, found by revision 15's end-to-end check): the cached scan is
                # rebuilt only every `_starts_refresh_after` (64) writes, so the newest rows (the very ones this stratum is
                # for) are missing from it; a leg of 64 rows per stream never appeared in it at all. The pool is computed
                # here over the newest `recent_window` rows only, with the same usability rules as the full scan.
                rc_pool = (self._scan_recent_starts(int(seq_len), int(recent_window), cross_episode=True) if cross_episode
                           else self._scan_recent_starts(int(seq_len), int(recent_window)))
                # STOCHASTIC ROUNDING (2026-11-08, ASS-013 section 30): live, each stream samples ONE window per call (batch 8
                # over 8 streams), and int(1 x 0.5) = 0 meant MEM-1 never fired. The whole part, plus one with probability
                # equal to the remainder, keeps the expected share at `recent_fraction` at any per-stream batch; a whole
                # quota draws no random number, so every harness result (quota 2 of 4) is unchanged.
                _q = float(batch_size) * float(recent_fraction)
                _ask = int(_q)
                if _q - _ask > 1e-9 and np.random.random() < _q - _ask:
                    _ask += 1
                n_recent = min(_ask, len(rc_pool), max(0, batch_size - n_terminal - n_reward))
                if n_recent > 0:
                    rc_idx = rc_pool[np.random.choice(len(rc_pool), size=n_recent, replace=False)]
                st = getattr(self, "new_share_stats", None)
                if st is None:
                    st = self.new_share_stats = {"calls": 0, "asked": 0, "drawn": 0, "pool": 0}
                st["calls"] += 1
                st["asked"] += _ask
                st["drawn"] += int(n_recent)
                st["pool"] += int(len(rc_pool))

            # --- GOV-032 FL-3b: event rehearsal (default off: no attribute, no draw) ---
            ev_pool = np.array([], dtype=np.int64)
            n_event = 0
            ev_idx = np.array([], dtype=np.int64)
            _evf = float(getattr(self, "_ev_share", 0.0) or 0.0)
            if _evf > 0.0:
                ev_pool = self._event_pool(int(seq_len), valid_starts)
                _q = float(batch_size) * _evf              # stochastic rounding: one window per stream per call live (MEM-1's lesson)
                _eask = int(_q)
                if _q - _eask > 1e-9 and np.random.random() < _q - _eask:
                    _eask += 1
                n_event = min(_eask, len(ev_pool), max(0, batch_size - n_terminal - n_reward - n_recent))
                if n_event > 0:
                    ev_idx = ev_pool[np.random.choice(len(ev_pool), size=n_event, replace=False)]
                _es = self.event_share_stats
                _es["calls"] += 1
                _es["asked"] += _eask
                _es["drawn"] += int(n_event)
                _es["pool"] += int(len(ev_pool))
                _es["live"] = len(getattr(self, "_ev_anchors", None) or [])

            # --- choose the remaining (normal) sequences ---
            n_normal = max(0, batch_size - n_terminal - n_reward - n_recent - n_event)
            source = valid_starts if n_valid > 0 else terminal_starts
            n_probs = self._priority_probs(source, seq_len) if prioritized else None
            if n_normal > 0 and look_strata and len(source) > 0:
                # FIX-2, LOOK STRATA (world_model.look_strata, default off). Every row is put in a group by how it LOOKS (a coarse
                # signature of SkyBot's own view, grouped online as rows arrive; no game label), and every draw first picks a
                # group uniformly, then a window starting in it. Each kind of scene gets an equal share however many rows it
                # holds, so a long old game no longer outnumbers a short new one. (The first form cut the replay into equal AGE
                # bands; a steadily filled ring holds equal rows per band, so it changed nothing: contract B caught it.)
                self._look_ready()
                gid = self._look_id[source]
                groups = [np.flatnonzero(gid == g) for g in np.unique(gid)]
                # within a group by priority when PER is on (uniform otherwise); the probability each start was ACTUALLY drawn
                # with, (1 / groups) x its share inside its group, replaces n_probs so the importance weights stay correct
                eff = np.zeros(len(source), dtype=np.float64)
                inner = []
                for g in groups:
                    q = (n_probs[g] / max(float(n_probs[g].sum()), 1e-12)) if n_probs is not None else np.full(len(g), 1.0 / len(g))
                    inner.append(q)
                    eff[g] = q / len(groups)
                pick = np.random.randint(0, len(groups), size=n_normal)
                n_idx = source[np.asarray([groups[p][np.random.choice(len(groups[p]), p=inner[p])] for p in pick], dtype=np.int64)]
                n_probs = eff
                _ls = getattr(self, "look_strata_stats", None)
                if _ls is None:
                    _ls = self.look_strata_stats = {"calls": 0, "windows": 0, "groups_live": 0}
                _ls["calls"] += 1
                _ls["windows"] += int(n_normal)
                _ls["groups_live"] += len(groups)
            elif n_normal > 0:
                n_pick = np.random.choice(
                    len(source), size=n_normal, replace=True, p=n_probs
                )
                n_idx = source[n_pick]
            else:
                n_idx = np.array([], dtype=np.int64)

            indices = np.concatenate(
                [a for a in (t_idx, r_idx, rc_idx, ev_idx, n_idx) if len(a) > 0]
            )
            # GOV-025 section 17: the margin's effect counter, only once set_seam_margin was called (off: no attribute, no work)
            _ss = getattr(self, "seam_stats", None)
            if _ss is not None and len(indices):
                _ss["calls"] += 1
                _ss["windows"] += int(len(indices))
                if self.size == self.capacity:
                    _age = (int(self.position) - indices.astype(np.int64)) % self.capacity
                    _old = int(seq_len) + self._starts_refresh_after + self.DEFAULT_SEAM_MARGIN
                    _ss["newer_than_default"] += int(((_age > 0) & (_age < _old)).sum())
            # GOV-025 section 18: windows that overlap rows written since their scan (the tail splice), only while measuring
            _ts = getattr(self, "tail_stats", None)
            if _ts is not None and len(indices):
                _ts["calls"] += 1
                _ts["windows"] += int(len(indices))
                _w = int(self._writes - getattr(self, "_last_scan_writes", self._writes))
                if self.size == self.capacity and _w > 0:
                    _w = min(_w, int(self.capacity))
                    _p0 = (int(self.position) - _w) % self.capacity
                    _rel = (indices.astype(np.int64) - _p0) % self.capacity
                    # spliced = the window crosses the boundary between the newest row written and the oldest surviving row
                    # (a window wholly inside the new rows, or running from the newest old rows into them, is contiguous)
                    _ts["stale_spliced"] += int(((_rel < _w) & (_rel + int(seq_len) > _w)).sum())
            # GOV-029 IP-2: sampled windows that touch the newest rows `fresh=` scores, only once set_heldout_reserve was called
            _hs = getattr(self, "heldout_stats", None)
            if _hs is not None and len(indices):
                _hage = (int(self.position) - indices.astype(np.int64)) % self.capacity
                _hs["calls"] += 1
                _hs["windows"] += int(len(indices))
                _hs["fresh_overlap"] += int(((_hage > 0) & (_hage < 2 * int(seq_len))).sum())
                _hs["in_reserve"] += int(((_hage > 0) & (_hage < 2 * int(seq_len) + self._heldout_rows)).sum())

            # --- importance-sampling weights (only meaningful for PER) ---
            if prioritized:
                # The true sampling distribution is a MIXTURE over the three
                # strata (terminal / reward / normal), each with its own
                # within-stratum probabilities: P(s) = sum_X frac_X * p_X(s).
                # The old code looked up only the normal stratum, so the
                # oversampled terminal/reward windows silently fell back to a
                # uniform probability — wrong IS weights for exactly the rare
                # high-value windows PER is meant to correct. (The constant
                # buffer-size factor cancels under max-normalization below.)
                batch_n = float(max(1, len(indices)))
                strata = []
                if n_terminal > 0:
                    strata.append((terminal_starts, t_probs, n_terminal))
                if n_reward > 0:
                    strata.append((reward_starts, r_probs, n_reward))
                if n_recent > 0:                      # MEM-1: uniform within the newest window
                    strata.append((rc_pool, None, n_recent))
                if n_event > 0:                       # FL-3b: uniform within the anchored windows
                    strata.append((ev_pool, None, n_event))
                if len(indices) > n_terminal + n_reward + n_recent + n_event:
                    strata.append(
                        (source, n_probs, len(indices) - n_terminal - n_reward - n_recent - n_event))
                mixture = {}
                for st_starts, st_probs, st_n in strata:
                    frac = st_n / batch_n
                    if st_probs is None:  # uniform fallback within the stratum
                        st_probs = np.full(
                            len(st_starts), 1.0 / max(1, len(st_starts)))
                    for s, p in zip(st_starts, st_probs):
                        mixture[int(s)] = mixture.get(int(s), 0.0) + frac * float(p)
                sampled_p = np.array(
                    [mixture[int(s)] for s in indices], dtype=np.float32)
                weights = sampled_p ** (-beta)
                weights = weights / (weights.max() + 1e-8)
            else:
                weights = np.ones(len(indices), dtype=np.float32)

            # SNAPSHOT THE CHOICE, THEN LET GO OF THE KEY (2026-09-20).
            # This used to gather INSIDE the lock, on the reasoning that a
            # concurrent write could otherwise tear a row. The gather is the
            # slow part — ~2.3 s per call — and holding the lock through it
            # made the acting thread queue behind 384 of them per training
            # block, which measured as 36% of SkyBot's step time.
            #
            # It is safe to release here because the seam margin above keeps
            # every selected window clear of the write head by
            # seq_len + refresh_after + 4096 rows, while a gather admits at
            # most a handful of writes at any realistic step rate. The choice
            # is copied so a later write cannot change it underneath us.
            indices = np.array(indices, dtype=np.int64, copy=True)
            self._count_sample(indices, seq_len, n_valid,
                               len(terminal_starts))

        obs_seqs, act_seqs, rew_seqs, cont_seqs, pp_seqs = self._gather(
            indices, seq_len)
        if cross_episode:
            # MEM-1b's own counters: windows sampled, and how many hold an episode start (an evaluation reading only)
            xs = getattr(self, "cross_episode_stats", None)
            if xs is None:
                xs = self.cross_episode_stats = {"calls": 0, "windows": 0, "crossing": 0, "starts": 0}
            _d = np.asarray(cont_seqs)[:, :-1] < 0.5
            xs["calls"] += 1
            xs["windows"] += int(len(indices))
            xs["crossing"] += int(_d.any(axis=1).sum())
            xs["starts"] += int(_d.sum())

        batch = {
            "observations": torch.from_numpy(obs_seqs).to(device),
            "actions": torch.from_numpy(act_seqs).to(device),
            "rewards": torch.from_numpy(rew_seqs).to(device),
            "continues": torch.from_numpy(cont_seqs).to(device),
            "weights": torch.from_numpy(weights).to(device),
            "start_indices": indices.astype(np.int64),
        }
        if self.elapsed is not None:
            ix=(indices[:,None]+np.arange(seq_len)[None,:])%self.capacity
            batch['elapsed']=torch.from_numpy(np.asarray(self.elapsed[ix],np.float32)).to(device)
            if not torch.isfinite(batch['elapsed']).all() or (batch['elapsed']<=0).any():
                raise ValueError('sampled replay has missing transition timing')
        # ABSENT, NOT ZERO-FILLED, when there is no body column: a consumer
        # that asks for `proprio` and gets None knows the buffer never had it,
        # whereas a silent zero tensor would look like a body that reads flat.
        if pp_seqs is not None:
            batch["proprio"] = torch.from_numpy(pp_seqs).to(device)
        if self.pol_logp is not None:
            # WP-2: the behaviour policy's columns for the same windows
            _pi = (indices[:, None] + np.arange(seq_len)[None, :]) % self.capacity
            for _k, _c in (("policy_logp", self.pol_logp),
                           ("policy_value", self.pol_value),
                           ("policy_reward", self.pol_reward)):
                batch[_k] = torch.from_numpy(
                    np.asarray(_c[_pi], dtype=np.float32)).to(device)
        # HOW MANY WINDOWS THE GOAL STRATUM ACTUALLY HAD TO CHOOSE FROM.
        # This is the measurement that tells us whether the threshold above
        # is doing anything: if the pool was previously ~every window and is
        # now a few dozen, the stratum has gone from decorative to real.
        batch["reward_pool"] = int(getattr(self, "last_reward_pool", -1))
        return batch

    def newest_sequence(self, seq_len: int):
        """The most recent `seq_len` transitions, oldest-first, or None.

        HELD OUT ONLY ON A FULL RING, AND ONLY BY THE MARGIN IN FORCE (the
        autoscaler's fresh-data signal, 2026-10-17; corrected 2026-11-10,
        ASS-033 A-02 / A-11). On a full ring `sample_sequences` keeps every
        window clear of the write head by seq_len + refresh_after + the seam
        margin (4096 by default; `set_seam_margin` can lower it, and margin 0
        leaves this window nearly in-sample). BEFORE the ring is full nothing
        is reserved: the ordinary scan's newest start is seq_len + 1 rows old
        (it shares up to seq_len - 1 rows with this window) and MEM-1's pool
        (`_scan_recent_starts`) holds this window itself. `set_heldout_reserve`
        (GOV-029 IP-2, default off) makes the reserve hold at any fill.
        Returns the `_gather` tuple (obs, act, rew, cont, proprio).
        """
        with self._lock:
            if self.size < seq_len:
                return None
            start = (int(self.position) - int(seq_len)) % self.capacity
            idx = np.array([start], dtype=np.int64)
        part = self._gather(idx, int(seq_len))
        if self.elapsed is not None:
            ix = (idx[:, None] + np.arange(seq_len)[None, :]) % self.capacity
            timing = np.asarray(self.elapsed[ix], dtype=np.float32)
            if not np.isfinite(timing).all() or (timing <= 0).any():
                raise ValueError('invalid measured durations in newest replay window')
            part += (timing,)
        return part

    def _gather(self, indices: np.ndarray, seq_len: int):
        """Vectorized gather of contiguous sequences (no Python loops).

        Returns (obs, act, rew, cont, proprio); `proprio` is None when the
        buffer has no body column, which is what every non-Minecraft config
        gets and what makes this change a no-op for them.
        """
        # (batch, seq_len) matrix of absolute buffer indices.
        idx = (indices[:, None] + np.arange(seq_len)[None, :]) % self.capacity
        obs_seqs = self.observations[idx]          # (B, T, obs_dim)
        # ---- ONE CONVERSION, NOT SIX (2026-09-20) ------------------------
        # This used to convert the pixels to float32 and then call astype on
        # ALL FIVE return values. astype copies unconditionally — even when
        # the dtype already matches — so five of those six copies produced a
        # byte-identical duplicate and threw the original away.
        #
        # np.asarray is a no-op when the dtype already matches. The pixels
        # are converted exactly once; nothing else is copied. Fancy indexing
        # above already returns fresh arrays, so none of these alias storage.
        #
        # HONEST ABOUT THE PAYOFF: this is strictly less work and it is NOT
        # measurably faster. Interleaved, min of 9 runs at a 12,288-wide
        # observation: 1.115 ms before, 1.140 ms after. The scattered-row
        # gather dominates, not the copying. The wall-clock win in this
        # change set comes from the valid-starts cache and from releasing
        # the lock before the gather — not from here.
        if self._obs_uint8:
            obs_seqs = obs_seqs.astype(np.float32) / 255.0
        else:
            obs_seqs = np.asarray(obs_seqs, dtype=np.float32)
        act_seqs = self.actions[idx]               # (B, T, action_dim)
        rew_seqs = self.rewards[idx]               # (B, T)
        cont_seqs = 1.0 - self.dones[idx]          # (B, T) continue = not done
        pp_seqs = (np.asarray(self.proprio[idx], dtype=np.float32)
                   if self.proprio is not None else None)
        return (
            obs_seqs,
            np.asarray(act_seqs, dtype=np.float32),
            np.asarray(rew_seqs, dtype=np.float32),
            np.asarray(cont_seqs, dtype=np.float32),
            pp_seqs,
        )

    def _priority_probs(self, starts: np.ndarray, seq_len: int) -> Optional[np.ndarray]:
        """Probability of sampling each start, proportional to priority^alpha.

        A sequence's priority is the MAX transition priority inside its window
        (so a single high-error transition makes the whole window attractive).
        """
        if len(starts) == 0:
            return None
        idx = (starts[:, None] + np.arange(seq_len)[None, :]) % self.capacity
        seq_pri = self.priorities[idx].max(axis=1) + self.per_epsilon
        scaled = seq_pri ** self.per_alpha
        total = scaled.sum()
        if total <= 0 or not np.isfinite(total):
            return None  # fall back to uniform
        return scaled / total

    def update_priorities(
        self, start_indices: np.ndarray, seq_len: int, errors: np.ndarray
    ) -> None:
        """Update transition priorities after a training step.

        Args:
            start_indices: buffer indices returned by sample_sequences
            seq_len: sequence length used when sampling
            errors: per-sequence prediction error (one scalar per sequence)
        """
        if start_indices is None or len(start_indices) == 0:
            return
        errors = np.asarray(errors, dtype=np.float32).reshape(-1)
        errors = np.abs(errors) + self.per_epsilon
        with self._lock:
            idx = (start_indices[:, None] + np.arange(seq_len)[None, :]) % self.capacity
            # Broadcast each sequence's error across its window.
            self.priorities[idx] = errors[:, None]
            self.max_priority = max(self.max_priority, float(errors.max()))

    def _cached_starts(self, key, build):
        """Return a cached scan, rebuilding only when enough has been written.

        The cache is keyed by the scan's parameters, stamped with the write
        counter, and dropped wholesale by `maybe_grow`/`load` — the two places
        where capacity, size or position move discontinuously and every
        previously computed index could mean something else.
        """
        hit = self._starts_cache.get(key)
        if hit is not None:
            value, writes_at = hit
            if self._writes - writes_at <= self._starts_refresh_after:
                if getattr(self, "tail_stats", None) is not None:     # GOV-025 section 18: measurement only
                    self._last_scan_writes = writes_at
                return value
        value = build()
        self._starts_cache[key] = (value, self._writes)
        if getattr(self, "tail_stats", None) is not None:
            self._last_scan_writes = self._writes
        return value

    def _find_valid_starts(self, seq_len: int, cross_episode: bool = False):
        # MEM-1b: the mode is part of the key ONLY when on, so the default path's cache is the one it always had
        if not cross_episode:                # off: the call it always was (a test stubs the scan with one argument)
            return self._cached_starts(
                ("valid", int(seq_len)),
                lambda: self._scan_valid_starts(seq_len))
        return self._cached_starts(
            ("valid", int(seq_len), "xep"), lambda: self._scan_valid_starts(seq_len, cross_episode=True))

    def _find_reward_starts(self, seq_len: int, threshold: float = 1e-3, cross_episode: bool = False):
        if not cross_episode:
            return self._cached_starts(
                ("reward", int(seq_len), float(threshold)),
                lambda: self._scan_reward_starts(seq_len, threshold))
        return self._cached_starts(
            ("reward", int(seq_len), float(threshold), "xep"),
            lambda: self._scan_reward_starts(seq_len, threshold, cross_episode=True))

    # ---- FIX-2, LOOK STRATA (world_model.look_strata) ------------------------------------------------------------------
    LOOK_PATCHES, LOOK_RADIUS, LOOK_MAX_GROUPS = 16, 0.1, 32

    def _look_sig(self, obs) -> np.ndarray:
        """A coarse signature of a view: the mean of LOOK_PATCHES contiguous blocks of the stored observation vector."""
        a = np.asarray(obs)
        v = a.astype(np.float32).reshape(-1)
        if a.dtype == np.uint8:              # stored pixels are 0..255; the radius is on the 0..1 scale (ASS-035 5a item 2)
            v = v / 255.0
        k = self.LOOK_PATCHES
        e = (len(v) // k) * k
        return v[:e].reshape(k, -1).mean(axis=1) if e else np.zeros(k, np.float32)

    def _look_assign(self, obs) -> int:
        """Online leader grouping: the nearest group within LOOK_RADIUS (RMS over the patches) takes the row and drifts toward
        it slowly; else a new group, up to LOOK_MAX_GROUPS (then the nearest)."""
        s = self._look_sig(obs)
        C = self._look_centroids
        if C:
            d = np.sqrt(((np.asarray(C) - s) ** 2).mean(axis=1))
            j = int(np.argmin(d))
            if d[j] <= self.LOOK_RADIUS or len(C) >= self.LOOK_MAX_GROUPS:
                C[j] = C[j] + 0.01 * (s - C[j])
                return j
        C.append(s.copy())
        return len(C) - 1

    def _look_fit(self) -> None:
        """The group array follows the replay's capacity when it grows (ASS-035 5a item 1)."""
        if self._look_id is not None and len(self._look_id) < int(self.capacity):
            self._look_id = np.concatenate([self._look_id, np.zeros(int(self.capacity) - len(self._look_id), dtype=np.int16)])

    def _look_ready(self) -> None:
        """Built at the first look-strata draw, over the rows already held (so a resumed replay is grouped too)."""
        if getattr(self, "_look_id", None) is not None:
            self._look_fit()
            return
        self._look_centroids = []
        ids = np.zeros(int(self.capacity), dtype=np.int16)
        n, pos, cap = int(self.size), int(self.position), int(self.capacity)
        order = [(pos - n + i) % cap for i in range(n)]               # oldest first, as they arrived
        for i in order:
            ids[i] = self._look_assign(self.observations[i])
        self._look_id = ids

    def _scan_recent_starts(self, seq_len: int, window: int, cross_episode: bool = False) -> np.ndarray:
        """GOV-025 MEM-1: the usable window starts among the newest `window` rows, computed now (not from the start cache).

        Age of a start = rows written since it, (position - start) mod capacity. The rules are `_scan_valid_starts`'s: no
        episode end inside the window except on its last step, no restart row, and, once the ring has wrapped, nothing within
        seq_len + refresh_after + seam_margin of the write head (so a live `window` must exceed that or the pool is empty).
        Cost: window x seq_len, independent of the buffer's size."""
        size, pos, cap = int(self.size), int(self.position), int(self.capacity)
        if size < seq_len + 1 or window <= 0:
            return np.array([], dtype=np.int64)
        lo = seq_len + (self._starts_refresh_after + self._seam_margin if size == cap else 0)
        if getattr(self, "_heldout_enforce", False):     # GOV-029 IP-2: the reserve holds at any fill (default off)
            lo = max(lo, 2 * int(seq_len) + self._heldout_rows)
        hi = min(int(window), size)
        if hi < lo:
            return np.array([], dtype=np.int64)
        starts = (pos - np.arange(lo, hi + 1, dtype=np.int64)) % cap
        idx = (starts[:, None] + np.arange(seq_len)[None, :]) % cap
        done = np.asarray(self.dones[idx]) > 0.5
        any_done = done.any(axis=1)
        first = np.where(any_done, done.argmax(axis=1), -1)
        ok = ~any_done | (first == seq_len - 1)
        if cross_episode:                    # MEM-1b: an episode end inside the window no longer refuses it
            ok = np.ones(len(starts), dtype=bool)
        if self.restarts.any():
            ok &= ~np.asarray(self.restarts[idx]).any(axis=1)
        return starts[ok]

    def _scan_valid_starts(self, seq_len: int, cross_episode: bool = False):
        """
        Find buffer positions where a sequence of seq_len can be sampled.
        Vectorized with numpy — replaces the old O(size * seq_len) Python loop.

        Returns (normal_starts, terminal_starts) — terminal_starts are
        sequences where done=True occurs at or near the end (last 3 steps),
        used to guarantee the continue predictor sees terminations.
        """
        n_starts = self.size - seq_len
        if n_starts <= 0:
            fallback = np.arange(max(1, self.size - seq_len), dtype=np.int64)
            return fallback, np.array([], dtype=np.int64)

        starts = np.arange(n_starts, dtype=np.int64)
        # Exclude windows that straddle the circular write seam once the
        # buffer has wrapped: a window containing the write position at an
        # offset > 0 splices the newest and oldest transitions as if they
        # were temporally contiguous.
        if self.size == self.capacity:
            # WIDENED BY THE SEAM MARGIN (2026-09-20). The plain `seq_len`
            # exclusion was exact only while the scan was recomputed on every
            # call and the gather happened under the lock. Neither is true
            # now: the result is cached across writes, and the gather runs
            # unlocked. The margin covers both, with orders of magnitude to
            # spare at realistic step rates.
            _excl = seq_len + self._starts_refresh_after + self._seam_margin
            offset = (self.position - starts) % self.capacity
            starts = starts[~((offset > 0) & (offset < _excl))]
            if getattr(self, "_tail_guard", False):     # GOV-025 section 18: the tail of the seam (default off)
                _ahead = (starts - self.position) % self.capacity
                _keep = _ahead >= self._starts_refresh_after + self.TAIL_GATHER_ROWS
                self.tail_stats["guarded"] += int((~_keep).sum())
                starts = starts[_keep]
        if getattr(self, "_heldout_enforce", False):     # GOV-029 IP-2: the held-out reserve, at any fill (default off)
            _age = (int(self.position) - starts) % self.capacity
            _hk = ~((_age > 0) & (_age < 2 * int(seq_len) + self._heldout_rows))
            # A cached start the next writes overwrite then BEGINS in the newest rows (the tail splice, GOV-025 section 18),
            # so it is refused too, by the tail guard's rule (it only bites on a full ring or one about to wrap).
            _hk &= ((starts - int(self.position)) % self.capacity) >= self._starts_refresh_after + self.TAIL_GATHER_ROWS
            self.heldout_stats["refused"] += int((~_hk).sum())
            starts = starts[_hk]
        idx = (starts[:, None] + np.arange(seq_len)[None, :]) % self.capacity
        done_window = self.dones[idx] > 0.5            # (n_starts, seq_len)
        any_done = done_window.any(axis=1)
        first_done = np.where(any_done, done_window.argmax(axis=1), -1)

        normal_mask = ~any_done
        # Terminal windows must END exactly on the done: a done earlier than
        # the last step means the window's tail belongs to the NEXT episode,
        # and observe_sequence would roll the GRU straight through the reset,
        # training a spurious done->reset "teleport" into the dynamics.
        terminal_mask = any_done & (first_done == seq_len - 1)
        if cross_episode:
            # GOV-025 MEM-1b: the "teleport" above is exactly what the world model's reset at the boundary removes, so with
            # it on every window is ordinary experience; the terminal pool (windows ending on a done) is unchanged.
            normal_mask = np.ones(len(starts), dtype=bool)

        # ---- A CLIENT REBUILD IS NOT A TERMINAL (2026-09-01) -------------
        # Windows containing a restart row are dropped from BOTH pools. The
        # same argument the write-seam exclusion above already makes: those
        # frames are not temporally contiguous, so nothing true can be
        # learned from the transition across them. Previously they were not
        # merely included, they were the ones OVERSAMPLED — restarts land in
        # `dones`, `dones` feeds terminal_starts, and terminal_fraction 0.25
        # drew from that pool with replacement 768 times per training block.
        # The rarest, most corrupt windows in the buffer had the highest
        # sampling weight.
        if self.restarts.any():
            has_restart = self.restarts[idx].any(axis=1)
            normal_mask = normal_mask & ~has_restart
            terminal_mask = terminal_mask & ~has_restart

        normal = starts[normal_mask]
        terminal = starts[terminal_mask]

        if len(normal) == 0 and len(terminal) == 0:
            normal = np.arange(max(1, self.size - seq_len), dtype=np.int64)

        return normal, terminal

    def _scan_reward_starts(self, seq_len: int, threshold: float = 1e-3, cross_episode: bool = False):
        """Buffer positions whose length-`seq_len` window contains a nonzero
        reward (|reward| > threshold) — the goal-prioritized-replay candidates."""
        n_starts = self.size - seq_len
        if n_starts <= 0:
            return np.array([], dtype=np.int64)
        starts = np.arange(n_starts, dtype=np.int64)
        # Same write-seam exclusion as _find_valid_starts.
        if self.size == self.capacity:
            # WIDENED BY THE SEAM MARGIN (2026-09-20). The plain `seq_len`
            # exclusion was exact only while the scan was recomputed on every
            # call and the gather happened under the lock. Neither is true
            # now: the result is cached across writes, and the gather runs
            # unlocked. The margin covers both, with orders of magnitude to
            # spare at realistic step rates.
            _excl = seq_len + self._starts_refresh_after + self._seam_margin
            offset = (self.position - starts) % self.capacity
            starts = starts[~((offset > 0) & (offset < _excl))]
            if getattr(self, "_tail_guard", False):     # GOV-025 section 18: the tail of the seam (default off)
                _ahead = (starts - self.position) % self.capacity
                _keep = _ahead >= self._starts_refresh_after + self.TAIL_GATHER_ROWS
                self.tail_stats["guarded"] += int((~_keep).sum())
                starts = starts[_keep]
        if getattr(self, "_heldout_enforce", False):     # GOV-029 IP-2: the held-out reserve, at any fill (default off)
            _age = (int(self.position) - starts) % self.capacity
            _hk = ~((_age > 0) & (_age < 2 * int(seq_len) + self._heldout_rows))
            # A cached start the next writes overwrite then BEGINS in the newest rows (the tail splice, GOV-025 section 18),
            # so it is refused too, by the tail guard's rule (it only bites on a full ring or one about to wrap).
            _hk &= ((starts - int(self.position)) % self.capacity) >= self._starts_refresh_after + self.TAIL_GATHER_ROWS
            self.heldout_stats["refused"] += int((~_hk).sum())
            starts = starts[_hk]
        idx = (starts[:, None] + np.arange(seq_len)[None, :]) % self.capacity
        has_reward = (np.abs(self.rewards[idx]) > threshold).any(axis=1)
        # Reward windows must not cross an episode boundary either: on
        # sparse-reward tasks the goal reward is immediately followed by
        # done, so an unchecked reward window usually drags 1+ steps of the
        # NEXT episode in as fake contiguous dynamics — corrupting the model
        # exactly at the goal states this oversampling exists to emphasize.
        # Keep windows with no done, or with the done exactly on the last step.
        done_window = self.dones[idx] > 0.5
        any_done = done_window.any(axis=1)
        first_done = np.where(any_done, done_window.argmax(axis=1), seq_len - 1)
        boundary_ok = ~any_done | (first_done == seq_len - 1)
        if cross_episode:                    # GOV-025 MEM-1b: the model resets at the boundary
            boundary_ok = np.ones(len(starts), dtype=bool)
        return starts[has_reward & boundary_ok]

    # ------------------------------------------------------------------
    # PERSISTENCE (2026-08-23)
    #
    # This buffer had NO save/load path at all, so a crash-relaunch — which
    # the supervisor performs automatically, and which live Python exceptions
    # have caused — restarted world-model training from an EMPTY buffer. On a
    # multi-day run the effective memory was never the configured capacity;
    # it was "however long since the last crash".
    #
    # Stored in CHRONOLOGICAL order (oldest first) rather than as the raw
    # circular layout, so a restore still works when `capacity` changes
    # between runs: the newest min(n, capacity) entries are kept and the rest
    # are dropped exactly as the circular buffer would have dropped them.
    # ------------------------------------------------------------------
    def _chronological(self) -> np.ndarray:
        """Indices oldest-first. Before wrap that is [0, size); after wrap the
        write position is the oldest slot."""
        if self.size < self.capacity:
            return np.arange(self.size, dtype=np.int64)
        return (np.arange(self.capacity, dtype=np.int64)
                + int(self.position)) % self.capacity

    # ---- BOUNDED-MEMORY SAVE (2026-10-07) --------------------------------
    # THE INCIDENT. On the 16 GB host, memory near-full and swap climbing,
    # the machine went unresponsive seconds after
    #     replay buffer saved: 50000 transitions in 5.2s
    # save() used to gather a FULL in-RAM copy of every column
    # (`self.observations[order]`, ~1.2 GB per 25k-row stream of 3x128x128
    # uint8) before np.save — a ~2.4 GB transient over two streams that the
    # memory budget never saw, and it ran on EVERY periodic checkpoint, not
    # only at stop. It also held the buffer lock across the whole gather, so
    # the acting thread's add() stalled behind it.
    #
    # NOW: each column is streamed to its .npy in chunks of at most
    # `_SAVE_CHUNK_BYTES` (and `_SAVE_CHUNK_ROWS`). The lock is held only for
    # one chunk's gather, never across a column, so add() keeps running.
    # That concurrency is what makes the save non-trivial: add() overwrites
    # the OLDEST slot, so rows gathered late may be newer than the snapshot.
    # Because the saved set is chronological and overwrites walk it from the
    # oldest end, every possibly-overwritten saved row lies in a PREFIX; its
    # length is bounded from the add counter after the last chunk and stored
    # as `start`, which load() skips. Bytes on disk are what np.save would
    # write (same header writer), so old readers read new files and vice
    # versa (an absent `start` means 0).
    _SAVE_CHUNK_BYTES = 8 << 20      # max bytes gathered per lock hold
    _SAVE_CHUNK_ROWS = 1024          # max rows gathered per lock hold
    _SAVE_SYNC_BYTES = 64 << 20      # flush + fdatasync cadence (dirty pages)

    def _save_columns(self):
        cols = [("observations", self.observations),
                ("actions", self.actions),
                ("rewards", self.rewards),
                ("dones", self.dones),
                ("priorities", self.priorities),
                ("restarts", self.restarts)]
        if self.proprio is not None:
            cols.append(("proprio", self.proprio))
        if self.pol_logp is not None:
            cols += [("pol_logp", self.pol_logp), ("pol_value", self.pol_value),
                     ("pol_reward", self.pol_reward)]
        if self.elapsed is not None:cols.append(('elapsed',self.elapsed))
        return cols

    @staticmethod
    def _col_layout(col):
        # Plain ints: a numpy integer in the shape would be written into the
        # .npy header as `np.int64(512)` under numpy 2 and break readers.
        if isinstance(col, BlockArray) or hasattr(col, "row_shape"):   # BlockArray or CompressedRows (GOV-023 CP-7)
            return (np.dtype(col.dtype),
                    tuple(int(x) for x in col.row_shape))
        return col.dtype, tuple(int(x) for x in col.shape[1:])

    def _stream_column(self, fpath: str, col, order: np.ndarray) -> None:
        """Write `col[order]` to `fpath` as a .npy, one chunk at a time."""
        dtype, row_shape = self._col_layout(col)
        n = int(len(order))
        row_bytes = max(1, int(dtype.itemsize * int(np.prod(row_shape))))
        rows = int(max(1, min(self._SAVE_CHUNK_ROWS,
                              self._SAVE_CHUNK_BYTES // row_bytes)))
        header = {"descr": np.lib.format.dtype_to_descr(dtype),
                  "fortran_order": False,
                  "shape": (n,) + row_shape}
        _sync = getattr(os, "fdatasync", os.fsync)
        _fadv = getattr(os, "posix_fadvise", None)
        with open(fpath, "wb") as fh:
            # The same header writer np.save uses (format 1.0), so the file
            # is byte-identical to np.save(fpath, col[order]).
            np.lib.format.write_array_header_1_0(fh, header)
            unsynced = 0
            for i in range(0, n, rows):
                idx = order[i:i + rows]
                with self._lock:
                    chunk = col[idx]
                chunk = np.ascontiguousarray(chunk, dtype=dtype)
                fh.write(chunk.reshape(-1).view(np.uint8).data)
                unsynced += chunk.nbytes
                del chunk
                if unsynced >= self._SAVE_SYNC_BYTES:
                    # Bound dirty pages: on a near-full host a 1.2 GB burst
                    # of unwritten page cache is itself memory pressure.
                    fh.flush()
                    try:
                        _sync(fh.fileno())
                        if _fadv is not None:
                            _fadv(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                    unsynced = 0

    def save(self, path: str, max_transitions: Optional[int] = None) -> int:
        """Write the most recent experience to directory `path`.

        The manifest is written LAST and is the commit record — a reader that
        finds no manifest treats the directory as absent rather than loading
        a half-written buffer.

        Extra memory is bounded by one chunk (`_SAVE_CHUNK_BYTES`), not by
        the buffer; the lock is held per chunk, not per column. See the
        block comment above for how concurrent add()s are made safe.
        """
        with self._lock:
            full = self._chronological()
            n_full = int(len(full))
            order = full
            if max_transitions is not None and n_full > int(max_transitions):
                order = full[-int(max_transitions):]       # keep the NEWEST
            order = np.array(order, dtype=np.int64, copy=True)
            n = int(len(order))
            cap0 = int(self.capacity)
            size0 = int(self.size)
            added0 = int(self._n_added)
            cols = self._save_columns()
            meta = {
                "n": n,
                "obs_dim": int(self.obs_dim),
                "action_dim": int(self.action_dim),
                "obs_uint8": bool(self._obs_uint8),
                "max_priority": float(self.max_priority),
                "proprio_dim": int(self.proprio_dim),
                "sensor_layout": str(self.sensor_layout),
            }
            if self.action_semantics:
                meta["action_semantics"] = str(self.action_semantics)
            _ev_rows = None                                   # GOV-032 FL-3b: only when anchors exist (off: no file)
            if getattr(self, "_ev_anchors", None):
                _chron = {int(r): j for j, r in enumerate(order.tolist())}
                _ev_rows = sorted({_chron[r] for r in self._event_live() if r in _chron})
        tmp = path + ".tmp"
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp, exist_ok=True)
        for k, col in cols:
            self._stream_column(os.path.join(tmp, k + ".npy"), col, order)
        with self._lock:
            added = int(self._n_added) - added0
        # add() fills the (cap0 - size0) free slots first, then overwrites the
        # oldest slot onward, in chronological order. If capacity grew
        # mid-save there were MORE free slots than this assumes, so the
        # estimate only ever over-counts (drops a few good rows, never keeps
        # a bad one).
        overwritten = max(0, added - (cap0 - size0))
        start = int(min(n, max(0, overwritten - (n_full - n))))
        meta["start"] = start
        if start:
            logger.info("replay buffer save: %d of %d oldest rows were "
                        "overwritten during the write and are marked "
                        "skipped (start=%d)", start, n, start)
        if _ev_rows is not None:
            with open(os.path.join(tmp, "event_anchors.json"), "w") as fh:
                json.dump({"rows": _ev_rows}, fh)
        with open(os.path.join(tmp, _BUF_MANIFEST), "w") as fh:
            json.dump(meta, fh)                       # COMMIT
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        os.replace(tmp, path)
        return n - start

    @staticmethod
    def _open_col(fpath: str):
        """Memory-map a saved column read-only (no full in-RAM copy at boot);
        fall back to a plain load where mmap is impossible (empty file)."""
        try:
            return np.load(fpath, mmap_mode="r")
        except (ValueError, OSError):
            return np.load(fpath)

    def load(self, path: str) -> int:
        """Restore from `path`. Returns the number of transitions loaded.

        FIX-2 (ASS-035 5a item 1): the look groups are rebuilt over the loaded rows at the next look-strata draw.

        PRE-FLIGHT BEFORE ANY MUTATION, the same discipline the world-model
        restore now uses: a payload whose shapes cannot fill this buffer is
        refused while the buffer is still pristine, rather than half-copied
        into a hybrid that reports success.

        Columns are memory-mapped and copied in chunks, so boot no longer
        holds the file contents AND the buffer in RAM at once. Rows before
        the manifest's `start` (overwritten during a concurrent save) are
        skipped; an absent `start` (every save before 2026-10-07) is 0.
        """
        self._look_id = None                 # FIX-2: regroup the loaded rows at the next look-strata draw (ASS-035 5a item 1)
        mpath = os.path.join(path, _BUF_MANIFEST)
        if not os.path.isfile(mpath):
            raise FileNotFoundError(
                f"{path} has no {_BUF_MANIFEST} — the save did not commit "
                f"(partial or interrupted write); treating as absent")
        with open(mpath) as fh:
            meta = json.load(fh)
        if int(meta.get("obs_dim", -1)) != int(self.obs_dim):
            raise ValueError(
                f"buffer obs_dim {meta.get('obs_dim')} != {self.obs_dim} — "
                f"the observation changed shape since this was written; "
                f"refusing before touching the buffer")
        if int(meta.get("action_dim", -1)) != int(self.action_dim):
            raise ValueError(
                f"buffer action_dim {meta.get('action_dim')} != "
                f"{self.action_dim} (action_dim moved 10 -> 12 once already) "
                f"— refusing before touching the buffer")
        if bool(meta.get("obs_uint8", False)) != bool(self._obs_uint8):
            raise ValueError(
                f"buffer obs dtype differs (saved obs_uint8="
                f"{meta.get('obs_uint8')}, live={self._obs_uint8}) — the "
                f"stored values would be off by 255x; refusing")
        for k in _BUF_ARRAYS:
            if not os.path.isfile(os.path.join(path, k + ".npy")):
                raise FileNotFoundError(f"{path} is missing {k}.npy")
        cols = {k: self._open_col(os.path.join(path, k + ".npy"))
                for k in _BUF_ARRAYS}
        _n0 = int(cols["observations"].shape[0])
        # `restarts` is NOT in _BUF_ARRAYS: it arrived 2026-09-01 and the live
        # host's persisted buffer predates it. Absent means "nothing is known
        # to be a rebuild splice", which is precisely the pre-change
        # behaviour — so an old buffer resumes identically rather than
        # refusing to load. Making a new column mandatory would have bricked
        # the only copy of the agent's experience.
        _rp = os.path.join(path, "restarts.npy")
        cols["restarts"] = (self._open_col(_rp) if os.path.isfile(_rp)
                            else None)                # None => all False
        # `proprio` gets the SAME treatment as `restarts`, for the same
        # reason: it arrived 2026-09-18 and the live host's persisted buffer
        # predates it. Absent means "this experience carries no body sense",
        # which reads as neutral zeros — identical to how a scout stream is
        # stored. Making it mandatory would brick the only copy of the
        # agent's experience over a column worth 0.03% of a row.
        _pp = os.path.join(path, "proprio.npy")
        if self.proprio is not None:
            _saved_layout = str(meta.get("sensor_layout", ""))
            # An EMPTY layout on either side means "unknown", which is the
            # pre-bus case and must still load — the host's buffer is the only
            # copy of the agent's experience.
            _layout_ok = (not self.sensor_layout or not _saved_layout
                          or _saved_layout == self.sensor_layout)
            if not _layout_ok:
                logger.warning(
                    "buffer sensor layout %s != live %s — restoring NEUTRAL "
                    "ZEROS. The widths may match by coincidence; the FIELDS "
                    "do not, and reading one layout as another teaches the "
                    "model a body it does not have.",
                    _saved_layout, self.sensor_layout)
            _loaded = None
            if os.path.isfile(_pp) and _layout_ok:
                _loaded = self._open_col(_pp)
                if int(_loaded.shape[1]) != self.proprio_dim:
                    # A WIDTH CHANGE IS NOT RESTORABLE. Field k means a
                    # different sense than it did, so carrying the values
                    # over would teach the model a body it does not have.
                    logger.warning(
                        "buffer proprio width %d != live %d — restoring "
                        "NEUTRAL ZEROS for %d transitions rather than "
                        "misaligned senses",
                        int(_loaded.shape[1]), self.proprio_dim, _n0)
                    _loaded = None
            cols["proprio"] = _loaded                 # None => neutral zeros
        if self.elapsed is not None:
            timing = os.path.join(path, 'elapsed.npy')
            if not os.path.isfile(timing):
                raise ValueError('timed replay cannot restore an archive without measured durations')
            cols['elapsed'] = self._open_col(timing)
            if (cols['elapsed'].shape != (_n0,) or not np.isfinite(cols['elapsed']).all()
                    or (cols['elapsed'] <= 0).any()):
                raise ValueError('invalid archived timing')
        # Rows overwritten while the save was streaming (see save()).
        start = int(min(_n0, max(0, int(meta.get("start", 0) or 0))))
        n = _n0 - start
        # LAGGED LEGACY LABELS (2026-10-18): a real-time stream saved before
        # the realtime-credit fix stores the CHOSEN action on each row, while
        # the interval was driven by the previous row's. See __init__.
        _lagged = (self.action_semantics == "executed"
                   and meta.get("action_semantics") != "executed")
        if _lagged and self.legacy_lag_policy == "drop":
            logger.warning("replay %s: lagged real-time labels and "
                           "legacy_lag_policy=drop -> not restored", path)
            del cols
            return 0
        _relabel = _lagged and self.legacy_lag_policy == "relabel"
        # GROW TO FIT rather than discard (2026-09-01). Truncating to "newest"
        # is right for a shrunken fixed buffer, but with growth on it would
        # throw away experience the machine has room for — and the restored
        # buffer is the one thing on a rebuilt node that cannot be
        # re-collected.
        while (self._growable and not self._growth_capped
               and n > self.capacity):
            self._grow_pending = True
            if not self.maybe_grow():
                break
        if n > self.capacity:                 # capacity shrank: keep newest
            start = _n0 - self.capacity
            n = self.capacity
        _dst = {"observations": self.observations, "actions": self.actions,
                "rewards": self.rewards, "dones": self.dones,
                "priorities": self.priorities, "restarts": self.restarts}
        if self.proprio is not None:
            _dst["proprio"] = self.proprio
        if self.pol_logp is not None:
            # WP-2: a buffer saved without the columns loads with NaN
            # (unknown); a buffer saved WITH them loads into one without
            # them by simply not reading them.
            for _k, _c in (("pol_logp", self.pol_logp),
                           ("pol_value", self.pol_value),
                           ("pol_reward", self.pol_reward)):
                _dst[_k] = _c
                _fp = os.path.join(path, _k + ".npy")
                cols[_k] = self._open_col(_fp) if os.path.isfile(_fp) else None
        if self.elapsed is not None:
            _dst['elapsed']=self.elapsed
        with self._lock:
            for k, dst in _dst.items():
                src = cols.get(k)
                dtype, row_shape = self._col_layout(dst)
                row_bytes = max(1, int(dtype.itemsize
                                       * int(np.prod(row_shape))))
                rows = int(max(1, min(self._SAVE_CHUNK_ROWS,
                                      self._SAVE_CHUNK_BYTES // row_bytes)))
                for i in range(0, n, rows):
                    j = min(n, i + rows)
                    if src is None:
                        dst[i:j] = (False if k == "restarts"
                                    else float("nan") if k.startswith("pol_")
                                    else 0.0)
                    elif k == "restarts":
                        dst[i:j] = np.asarray(
                            src[start + i:start + j]).astype(bool)
                    else:
                        dst[i:j] = np.asarray(src[start + i:start + j])
            if _relabel and n > 0:
                self._relabel_lagged(cols, start, n)
            self.size = n
            self.position = n % self.capacity
            # A RESTORED BUFFER IS A DIFFERENT BUFFER. size and position both
            # move discontinuously here, so nothing scanned before this point
            # describes the rows that are now in place.
            self._starts_cache.clear()
            self._writes += 1
            self.max_priority = float(meta.get("max_priority", 1.0)) or 1.0
            # Episode boundaries are deliberately NOT restored: those indices
            # describe the old layout, and `_find_valid_starts` reads `dones`
            # (which IS restored) to avoid sampling across a boundary.
            # Carrying stale indices would be worse than carrying none.
            self.episode_starts = []
            self._current_episode_start = self.position
            # GOV-032 FL-3b: anchors saved beside the replay come back on the same rows (load writes the saved order from 0)
            _evp = os.path.join(path, "event_anchors.json")
            if getattr(self, "_ev_anchors", None):           # anchors of the replaced rows mean nothing now
                self._ev_anchors.clear()
                self._ev_version = getattr(self, "_ev_version", 0) + 1
            if os.path.isfile(_evp):
                try:
                    _er = [int(j) - start for j in json.load(open(_evp)).get("rows", [])]
                except (OSError, ValueError, TypeError, AttributeError):
                    _er = []
                _er = [k for k in _er if 0 <= k < n]
                if _er:
                    from collections import deque
                    if getattr(self, "_ev_anchors", None) is None:
                        self._ev_anchors = deque(maxlen=1024)
                    self._ev_anchors.clear()
                    self._ev_anchors.extend((k, int(self._n_added) - (n - 1 - k)) for k in _er)
                    self._ev_version = getattr(self, "_ev_version", 0) + 1
                    if getattr(self, "event_share_stats", None) is not None:
                        self.event_share_stats["restored"] += len(_er)
        del cols
        return n

    def _relabel_lagged(self, cols, start: int, n: int) -> None:
        """Rewrite a lagged real-time buffer's actions to EXECUTED actions,
        in place, chunked (no full-column copy):

            new[t] = old[t-1]          the interval t -> t+1 ran a_{t-1}
            new[t] = no-op             if done[t-1]: the reset released the
                                       buttons before row t's interval
            restart[t] |= restart[t-1] the action held across a gap or a
                                       rebuild is unknown: exclude the row
            new[0] = no-op, restart    (row 0's predecessor may have been
                                       overwritten during the save)
        """
        A, D = cols["actions"], cols["dones"]
        R = cols.get("restarts")
        noop = np.zeros(self.action_dim, dtype=np.float32)
        noop[0] = 1.0
        row_b = max(1, int(self.action_dim) * 4)
        chunk = int(max(1, min(self._SAVE_CHUNK_ROWS,
                               self._SAVE_CHUNK_BYTES // row_b)))
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            m = j - i
            pa = np.empty((m, int(self.action_dim)), dtype=np.float32)
            pd = np.zeros(m, dtype=bool)
            pr = np.zeros(m, dtype=bool)
            if i == 0:
                pa[0], pd[0], pr[0] = noop, False, True
                if m > 1:
                    pa[1:] = np.asarray(A[start:start + m - 1], np.float32)
                    pd[1:] = np.asarray(D[start:start + m - 1]) > 0.5
                    if R is not None:
                        pr[1:] = np.asarray(R[start:start + m - 1]).astype(bool)
            else:
                lo = start + i - 1
                pa[:] = np.asarray(A[lo:lo + m], np.float32)
                pd[:] = np.asarray(D[lo:lo + m]) > 0.5
                if R is not None:
                    pr[:] = np.asarray(R[lo:lo + m]).astype(bool)
            pa[pd] = noop
            self.actions[i:j] = pa
            self.restarts[i:j] = np.asarray(self.restarts[i:j]).astype(bool) | pr
        self.relabelled_on_load = int(n)
        logger.warning("replay: %d real-time rows saved with LAGGED action "
                       "labels relabelled to executed actions", n)

    def __len__(self) -> int:
        return self.size

    @property
    def is_ready(self) -> bool:
        """Whether the buffer has enough data for a useful training batch."""
        return self.size >= 100


class MultiStreamReplayBuffer:
    """
    Replay buffer for PARALLEL environments.

    With N parallel envs we get N independent streams of experience. Storing
    them in one circular array would interleave timesteps from different envs
    and destroy the temporal contiguity the RSSM needs. So this buffer keeps
    N independent ReplayBuffers (one per env stream) and samples sequences
    that each live wholly inside a single stream.

    It exposes the SAME interface as ReplayBuffer (add / sample_sequences /
    update_priorities / is_ready / __len__) so the rest of the codebase does
    not care which buffer type it is holding. The only difference: add() takes
    an optional `stream` argument, and `start_indices` is returned as an
    (batch, 2) array of [stream_id, index] so priorities can be routed back to
    the right stream.
    """

    def __init__(
        self,
        num_streams: int,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_epsilon: float = 1e-2,
        obs_uint8: bool = False,
        growth: Optional[Dict] = None,
        proprio_dim: int = 0,
        sensor_layout: str = "",
        policy_cols: bool = False,
        store_timing: bool = False,
    ):
        self.num_streams = num_streams
        self.store_timing = bool(store_timing)
        self.policy_cols = bool(policy_cols)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.proprio_dim = int(proprio_dim or 0)
        # Split capacity across streams so total memory matches the single buffer.
        per_stream_cap = max(1000, capacity // max(1, num_streams))
        # ---- N FIRST BLOCKS MUST FIT THE BUDGET (2026-10-18) -------------
        # Every stream allocates one block up front, so N streams hold
        # N x block_transitions rows before the budget is consulted. At 8
        # Doom streams x 5000 rows x 69.9 KB that was 2.8 GB against a
        # 2.0 GB budget -- over the ceiling before the first step. Shrink the
        # block (never below the 1000-row floor ReplayBuffer enforces) so the
        # first blocks fit; with few streams this changes nothing.
        _g = dict(growth or {})
        if _g.get("enabled"):
            MEMORY_BUDGET.configure(float(_g.get("max_ram_frac", 0.6)),
                                    float(_g.get("hard_max_gb", 0.0)))
            _row = bytes_per_row(obs_dim, action_dim, self.proprio_dim,
                                 obs_uint8, self.policy_cols) + (4 if self.store_timing else 0)
            _cz = dict(_g.get("compress") or {})
            if obs_uint8 and _cz.get("enabled"):     # GOV-023 CP-7: first blocks charged at the assumed compressed frame size
                _row = _row - obs_dim + int(np.ceil(obs_dim / max(1.0, float(_cz.get("budget_ratio", 2.0)))))
            _blk = max(1000, int(_g.get("block_transitions", 25000)))
            _free = MEMORY_BUDGET.limit - MEMORY_BUDGET.reserved
            _fit = int(_free // max(1, num_streams * _row))
            if 0 < _fit < _blk:
                logger.warning(
                    "replay buffer: %d streams x %d-row first blocks would "
                    "take %.2f GB of a %.1f GB budget -> block %d rows",
                    num_streams, _blk, num_streams * _blk * _row / 1e9,
                    MEMORY_BUDGET.limit / 1e9, max(1000, _fit))
                _g["block_transitions"] = max(1000, _fit)
            growth = _g
        self.streams: List[ReplayBuffer] = [
            ReplayBuffer(
                capacity=per_stream_cap,
                obs_dim=obs_dim,
                action_dim=action_dim,
                per_alpha=per_alpha,
                per_beta=per_beta,
                per_epsilon=per_epsilon,
                obs_uint8=obs_uint8,
                # ONE shared MEMORY_BUDGET across every stream — see
                # _MemoryBudget. Each stream grows independently (a busy
                # stream outgrows a quiet one, which is correct), but they
                # draw on the same pool, so N streams cannot each take a
                # fraction of the machine and overshoot by N.
                growth=growth,
                # EVERY stream gets the column, including scouts that write
                # neutral zeros into it. A per-stream schema would mean the
                # world model's input width depended on which body the batch
                # came from.
                proprio_dim=self.proprio_dim,
                sensor_layout=sensor_layout,
                policy_cols=self.policy_cols,
                store_timing=self.store_timing,
            )
            for _ in range(num_streams)
        ]

    def maybe_grow(self) -> bool:
        """Give every stream a chance to grow. Called on the WM cadence."""
        return any(s.maybe_grow() for s in self.streams)

    def attach_lifelong(self, memory) -> None:
        """Every stream's add() also feeds `memory` (world_model/lifelong_memory.py); None detaches."""
        for i, s in enumerate(self.streams):
            s.lifelong_tap = None if memory is None else (memory, i)

    def newest_sequences(self, seq_len: int,
                         device: torch.device = torch.device("cpu")):
        """One newest window per stream that has one (held out only as ReplayBuffer.newest_sequence says),
        as a batch shaped like sample_sequences', or None."""
        parts = [s.newest_sequence(seq_len) for s in self.streams]
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        # each part is already a batch of 1: concatenate, do not stack
        cols = [np.concatenate([p[k] for p in parts], 0) for k in range(4)]
        batch = {"observations": torch.from_numpy(cols[0]).to(device),
                 "actions": torch.from_numpy(cols[1]).to(device),
                 "rewards": torch.from_numpy(cols[2]).to(device),
                 "continues": torch.from_numpy(cols[3]).to(device)}
        if parts[0][4] is not None:
            batch["proprio"] = torch.from_numpy(
                np.concatenate([p[4] for p in parts], 0)).to(device)
        if self.store_timing:
            batch['elapsed'] = torch.from_numpy(np.concatenate([p[5] for p in parts], 0)).to(device)
        return batch

    @property
    def capacity(self) -> int:
        return sum(s.capacity for s in self.streams)

    def add(self, observation, action, reward, done, stream: int = 0,
            restart: bool = False, proprio=None, policy_logp=None,
            policy_value=None, policy_reward=None, elapsed=None) -> None:
        self.streams[stream].add(observation, action, reward, done,
                                 restart=restart, proprio=proprio,
                                 policy_logp=policy_logp,
                                 policy_value=policy_value,
                                 policy_reward=policy_reward,elapsed=elapsed)

    def set_last_policy_reward(self, stream: int, reward: float) -> None:
        self.streams[stream].set_last_policy_reward(reward)

    def set_seam_margin(self, rows: int) -> None:
        """GOV-025 section 17: the same write-seam margin on every stream (see ReplayBuffer.set_seam_margin)."""
        for s in self.streams:
            s.set_seam_margin(rows)

    def set_stochastic_quota(self, on: bool) -> None:
        """RF-0 AU-04: the same stochastic quota rounding on every stream (see ReplayBuffer.set_stochastic_quota)."""
        for s in self.streams:
            s.set_stochastic_quota(on)

    def set_tail_guard(self, on: bool) -> None:
        """GOV-025 section 18: the same tail guard (and its measurement) on every stream (see ReplayBuffer.set_tail_guard)."""
        for s in self.streams:
            s.set_tail_guard(on)

    def set_event_share(self, fraction: float, keep: int = 1024) -> None:
        """GOV-032 FL-3b: the same event rehearsal on every stream (see ReplayBuffer.set_event_share)."""
        for s in self.streams:
            s.set_event_share(fraction, keep)

    def note_event(self, stream: int, salience: Optional[float] = None) -> None:
        """GOV-032 FL-3b: anchor the newest row of `stream` (GOV-030 AF-20: with the record's salience beside it)."""
        if 0 <= int(stream) < len(self.streams):
            self.streams[int(stream)].note_event(salience)

    def failure_candidates(self, m: int, seq_len: int, lead: int, device: torch.device = torch.device("cpu")):
        """GOV-030 AF-20: up to `m` windows drawn uniformly from every stream's failure starts (ReplayBuffer.failure_starts),
        gathered like sample_sequences' windows, with each window's `salience` (NaN = unknown) and `stream`. None when no
        stream has one. Never called unless dream_training.failure_dreams is on."""
        pool = []
        for i, s in enumerate(self.streams):
            st, z = s.failure_starts(seq_len, lead)
            pool.extend((i, int(a), float(b)) for a, b in zip(st, z))
        if not pool or int(m) <= 0:
            return None
        pick = np.random.choice(len(pool), size=min(int(m), len(pool)), replace=False)
        chosen = [pool[k] for k in pick]
        obs_l, act_l, pp_l, el_l = [], [], [], []
        for i, a, _ in chosen:
            s = self.streams[i]
            idx = np.array([a], dtype=np.int64)
            o, act, _r, _c, pp = s._gather(idx, int(seq_len))
            obs_l.append(o)
            act_l.append(act)
            pp_l.append(pp)
            if self.store_timing:
                ix = (idx[:, None] + np.arange(int(seq_len))[None, :]) % s.capacity
                el_l.append(np.asarray(s.elapsed[ix], dtype=np.float32))
        out = {"observations": torch.from_numpy(np.concatenate(obs_l)).to(device),
               "actions": torch.from_numpy(np.concatenate(act_l)).to(device),
               "salience": np.asarray([z for _, _, z in chosen], dtype=np.float64),
               "stream": np.asarray([i for i, _, _ in chosen], dtype=np.int64)}
        if all(p is not None for p in pp_l):
            out["proprio"] = torch.from_numpy(np.concatenate(pp_l)).to(device)
        if self.store_timing:
            out["elapsed"] = torch.from_numpy(np.concatenate(el_l)).to(device)
        return out

    def set_heldout_reserve(self, rows) -> None:
        """GOV-029 IP-2: the same held-out reserve (and its counter) on every stream (see ReplayBuffer.set_heldout_reserve)."""
        for s in self.streams:
            s.set_heldout_reserve(rows)

    def save(self, path: str, max_transitions: Optional[int] = None) -> int:
        """Persist every stream under `path/stream_<i>`. Returns total written.

        `max_transitions` is PER STREAM, so the cap means the same thing
        however many bodies are feeding the brain.
        """
        os.makedirs(path, exist_ok=True)
        total = 0
        for i, s in enumerate(self.streams):
            total += s.save(os.path.join(path, f"stream_{i}"),
                            max_transitions=max_transitions)
        return total

    def load(self, path: str) -> int:
        """Restore every stream. Missing streams are skipped, not fatal: the
        env count can legitimately change between runs (4 clients broke the
        Paper server once and the fleet was scaled to 2), and a brain that
        refused to start because it now has fewer bodies would be worse than
        one that resumes with the experience it can still account for.
        """
        # restored rows were fed to the lifelong memory when they were first lived: no tap while loading (the splice
        # below re-adds rows through add())
        _taps = [getattr(s, "lifelong_tap", None) for s in self.streams]
        for s in self.streams:
            s.lifelong_tap = None
        try:
            return self._load(path)
        finally:
            for s, t in zip(self.streams, _taps):
                s.lifelong_tap = t

    def _load(self, path: str) -> int:
        total = 0
        for i, s in enumerate(self.streams):
            _p = os.path.join(path, f"stream_{i}")
            if not os.path.isdir(_p):
                continue
            total += s.load(_p)
        # ---- A STREAM CUT KEEPS ITS EXPERIENCE (2026-10-18) ---------------
        # Saved streams beyond the live count used to be skipped: the scale
        # test on main cut tiny x 8 to x 7 and restored 66,124 of 71,124
        # transitions — stream_7 was silently gone. Each extra saved stream
        # is now APPENDED into the live stream with the most free capacity
        # (grown first, inside the shared MEMORY_BUDGET), newest rows first
        # if it cannot all fit, with a restart flag on its first and last
        # row so no training window crosses either splice.
        try:
            extra = sorted(
                int(d[len("stream_"):]) for d in os.listdir(path)
                if d.startswith("stream_") and d[len("stream_"):].isdigit()
                and int(d[len("stream_"):]) >= self.num_streams)
        except OSError:
            extra = []
        for k in extra:
            total += self._append_saved_stream(
                os.path.join(path, f"stream_{k}"))
        return total

    def _append_saved_stream(self, p: str) -> int:
        """Append the saved stream at `p` into the live stream with the most
        free room. Returns rows appended (0 if nothing fits or on failure)."""
        try:
            if not os.path.isfile(os.path.join(p, _BUF_MANIFEST)):
                return 0
            with open(os.path.join(p, _BUF_MANIFEST)) as fh:
                meta = json.load(fh)
            _n0 = int(np.load(os.path.join(p, "observations.npy"),
                              mmap_mode="r").shape[0])
            n_saved = _n0 - int(min(_n0, max(0, int(meta.get("start", 0)
                                                    or 0))))
            if n_saved < 2:
                return 0

            def _free(s):
                return (s.capacity - s.size) if s.size < s.capacity else 0

            tgt = max(self.streams, key=_free)
            while (tgt._growable and not tgt._growth_capped
                   and _free(tgt) < n_saved):
                tgt._grow_pending = True
                if not tgt.maybe_grow():
                    break
            rows = min(_free(tgt), n_saved)
            if rows < 2:
                logger.warning("replay %s: no room in any live stream (budget "
                               "full) — its %d transitions are not restored",
                               p, n_saved)
                return 0
            # Loaded through ReplayBuffer.load itself (every pre-flight, the
            # proprio-layout rule and the lagged-label policy apply), into a
            # transient, unbudgeted buffer of exactly the rows that fit: the
            # newest `rows`, which is what load keeps when capacity is short.
            tmp = ReplayBuffer(capacity=rows, obs_dim=self.obs_dim,
                               action_dim=self.action_dim,
                               obs_uint8=tgt._obs_uint8, growth=None,
                               proprio_dim=self.proprio_dim,
                               sensor_layout=tgt.sensor_layout,
                               store_timing=self.store_timing)
            tmp.action_semantics = getattr(tgt, "action_semantics", None)
            tmp.legacy_lag_policy = getattr(tgt, "legacy_lag_policy", "keep")
            m = int(tmp.load(p))
            if m < 2:
                return 0
            for j in range(m):
                obs = tmp.observations[j]
                if tgt._obs_uint8:
                    obs = obs.astype(np.float32) / 255.0   # add() re-quantizes
                tgt.add(obs, np.asarray(tmp.actions[j], np.float32),
                        float(tmp.rewards[j]), bool(tmp.dones[j] > 0.5),
                        restart=bool(tmp.restarts[j]) or j in (0, m - 1),
                        proprio=(None if tmp.proprio is None
                                 else tmp.proprio[j]),
                        elapsed=(None if tmp.elapsed is None else float(tmp.elapsed[j])))
            del tmp
            logger.info("replay %s: appended %d of %d transitions into a live "
                        "stream (stream count shrank; restart-marked splice)",
                        p, m, n_saved)
            return m
        except Exception as exc:
            if self.store_timing:
                raise ValueError('timed stream redistribution failed') from exc
            logger.warning("replay %s: could not append (%r) — skipped", p, exc)
            return 0

    def __len__(self) -> int:
        return sum(len(s) for s in self.streams)

    def pop_sample_stats(self) -> dict:
        """Aggregate of every stream's sampler counters since the last pop
        (counts summed, mean_priority weighted by sequences), then reset."""
        tot = {"calls": 0, "sequences": 0, "rejected": 0, "candidates": 0,
               "pri_sum": 0.0, "pri_n": 0}
        for st in self.streams:
            raw = st._sample_stats_raw()
            for k in tot:
                tot[k] += raw[k]
        return ReplayBuffer._sample_stats_from_raw(tot)

    @property
    def is_ready(self) -> bool:
        return len(self) >= 100

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device = torch.device("cpu"),
        terminal_fraction: float = 0.25,
        prioritized: bool = False,
        beta: Optional[float] = None,
        reward_fraction: float = 0.0,
        reward_threshold: float = 1e-3,
        recent_fraction: float = 0.0,
        recent_window: int = 0,
        cross_episode: bool = False,
        look_strata: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # Only sample from streams that have enough data for one sequence.
        ready = [i for i, s in enumerate(self.streams) if s.size >= seq_len + 1]
        if not ready:
            raise ValueError(
                f"No stream has at least {seq_len + 1} transitions yet."
            )

        # Distribute the batch across ready streams (as evenly as possible).
        n_ready = len(ready)
        base = batch_size // n_ready
        remainder = batch_size - base * n_ready
        counts = [base + (1 if k < remainder else 0) for k in range(n_ready)]

        obs_l, act_l, rew_l, cont_l, w_l, pp_l = [], [], [], [], [], []
        pol_l = []
        elapsed_l = []
        stream_ids, local_idx = [], []
        # SUMMED ACROSS STREAMS, not averaged: the question this answers is
        # "how many goal windows exist in the whole brain's experience", and
        # a fleet of two bodies genuinely has two pools to draw from.
        pool_total = -1
        for k, stream_i in enumerate(ready):
            count = counts[k]
            if count <= 0:
                continue
            sub = self.streams[stream_i].sample_sequences(
                batch_size=count,
                seq_len=seq_len,
                device=device,
                terminal_fraction=terminal_fraction,
                prioritized=prioritized,
                beta=beta,
                reward_fraction=reward_fraction,
                reward_threshold=reward_threshold,
                recent_fraction=recent_fraction,   # GOV-025 MEM-1: per stream, by age within that stream
                recent_window=recent_window,
                cross_episode=cross_episode,       # GOV-025 MEM-1b (default off)
                look_strata=look_strata,           # FIX-2 (default off)
            )
            if "elapsed" in sub:elapsed_l.append(sub["elapsed"])
            obs_l.append(sub["observations"])
            act_l.append(sub["actions"])
            rew_l.append(sub["rewards"])
            cont_l.append(sub["continues"])
            w_l.append(sub["weights"])
            if "proprio" in sub:
                pp_l.append(sub["proprio"])
            if "policy_logp" in sub:
                pol_l.append(sub)
            _rp = int(sub.get("reward_pool", -1))
            if _rp >= 0:
                pool_total = max(0, pool_total) + _rp
            stream_ids.append(np.full(count, stream_i, dtype=np.int64))
            local_idx.append(sub["start_indices"])

        start_indices = np.stack(
            [np.concatenate(stream_ids), np.concatenate(local_idx)], axis=1
        )  # (batch, 2) = [stream_id, index]

        batch = {
            "observations": torch.cat(obs_l, dim=0),
            "actions": torch.cat(act_l, dim=0),
            "rewards": torch.cat(rew_l, dim=0),
            "continues": torch.cat(cont_l, dim=0),
            "weights": torch.cat(w_l, dim=0),
            "start_indices": start_indices,
        }
        # ALL-OR-NOTHING across streams. Every stream is built with the same
        # proprio_dim, so a partial list means one of them failed to produce
        # its column — concatenating the rest would silently misalign rows
        # against observations. Dropping the key degrades to "no body sense
        # this batch", which the world model already handles.
        if self.store_timing:
            if len(elapsed_l)!=len(obs_l):raise ValueError('partial timing across replay streams')
            batch['elapsed']=torch.cat(elapsed_l,0)
        if pp_l and len(pp_l) == len(obs_l):
            batch["proprio"] = torch.cat(pp_l, dim=0)
        if pol_l and len(pol_l) == len(obs_l):      # WP-2 policy columns
            for _k in ("policy_logp", "policy_value", "policy_reward"):
                batch[_k] = torch.cat([q[_k] for q in pol_l], dim=0)
        batch["reward_pool"] = int(pool_total)
        return batch

    def update_priorities(
        self, start_indices: np.ndarray, seq_len: int, errors: np.ndarray
    ) -> None:
        if start_indices is None or len(start_indices) == 0:
            return
        start_indices = np.asarray(start_indices)
        errors = np.asarray(errors, dtype=np.float32).reshape(-1)
        stream_col = start_indices[:, 0]
        idx_col = start_indices[:, 1]
        for stream_i in np.unique(stream_col):
            mask = stream_col == stream_i
            self.streams[int(stream_i)].update_priorities(
                idx_col[mask], seq_len, errors[mask]
            )


class BackgroundSampler:
    """
    Asynchronous prefetcher for replay sequences.

    Runs sampling in a worker thread so it overlaps with the main thread's
    gradient step. Use it inside a training loop like this:

        sampler.request(n_batches)          # enqueue n sampling jobs
        for _ in range(n_batches):
            batch = sampler.get()           # ready (or waits briefly)
            metrics = world_model.train_step(**batch)

    Thread-safety: sampling only reads the buffer's numpy arrays (guarded by
    the buffer's internal lock) and builds CPU/GPU tensors. It never touches
    model parameters, so it cannot race with autograd. For CUDA, host->device
    copies happen on the worker thread; this is fine in practice but if you
    ever see stream issues, set device='cpu' here and move in the main thread.
    """

    def __init__(
        self,
        buffer: ReplayBuffer,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        prioritized: bool = False,
        terminal_fraction: float = 0.25,
        # 4 -> 2 (2026-09-24). Each queued batch is a GPU tensor:
        # 16 x 32 x 3x128x128 fp32 = 101 MB of observations alone, so a depth
        # of 4 parks ~400 MB of VRAM in a QUEUE, doing nothing, on a card with
        # 7.56 GiB total where training already wants 6.66 GiB and the run
        # died on a 96 MiB allocation. Depth 2 still hides the sampling
        # latency this class exists for (one batch training, one ready) and
        # gives ~200 MB back. This is a pure memory/latency trade -- it does
        # not change a single number the model learns from.
        max_prefetch: int = 2,
        reward_fraction: float = 0.0,
        reward_threshold: float = 1e-3,
        recent_fraction: float = 0.0,      # GOV-025 MEM-1 (default off)
        recent_window: int = 0,
        cross_episode: bool = False,       # GOV-025 MEM-1b (default off)
        look_strata: bool = False,         # GOV-031 FIX-2 (default off)
        # ---- ASSEMBLE ON THE CPU (2026-09-28) ---------------------------
        # The queue above holds whole batches. Built on the GPU, that parks
        # VRAM in a container doing nothing -- and `torch.cat` in the
        # multi-stream path is the exact line the run died on:
        #   replay_buffer.py:1400 "observations": torch.cat(obs_l, dim=0)
        #   torch.OutOfMemoryError: Tried to allocate 96.00 MiB
        # Assembling on the host and moving ONE tensor per batch at
        # consumption keeps the queue in system RAM, where there is room.
        # The docstring above has recommended exactly this all along:
        #   "if you ever see stream issues, set device='cpu' here and move
        #    in the main thread."
        # It is also FEWER transfers, not more: the multi-stream path used to
        # copy each stream to the GPU separately and concatenate there.
        # DEFAULT OFF (2026-09-28). Built and kept, but not switched on: it
        # trades ~150 MB of VRAM for ~150 MB of SYSTEM RAM, and system RAM is
        # the scarcer resource on this box -- 15.3 GB total, swap already at
        # 1.8 GB. Worse, the transfer path pins (page-locks) that memory, so
        # the kernel can neither swap nor reclaim it; under pressure that is
        # strictly more harmful than an ordinary allocation of the same size.
        # TURN ON WHEN: host RAM is comfortable and VRAM is the binding
        # constraint. That is the opposite of today.
        cpu_assembly: bool = False,
    ):
        self.buffer = buffer
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.prioritized = prioritized
        self.terminal_fraction = terminal_fraction
        self.reward_fraction = reward_fraction
        self.reward_threshold = reward_threshold
        self.recent_fraction = float(recent_fraction)
        self.recent_window = int(recent_window)
        self.cross_episode = bool(cross_episode)
        self.look_strata = bool(look_strata)
        # Only meaningful when the target is CUDA; on CPU it is already true
        # and pinning would cost RAM for nothing.
        self._cpu_assembly = bool(cpu_assembly) and device.type == "cuda"
        self._assemble_device = (torch.device("cpu") if self._cpu_assembly
                                 else device)

        self._jobs: "queue.Queue[int]" = queue.Queue()
        self._results: "queue.Queue" = queue.Queue(maxsize=max_prefetch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                self._jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                batch = self.buffer.sample_sequences(
                    batch_size=self.batch_size,
                    seq_len=self.seq_len,
                    device=self._assemble_device,
                    terminal_fraction=self.terminal_fraction,
                    prioritized=self.prioritized,
                    reward_fraction=self.reward_fraction,
                    reward_threshold=self.reward_threshold,
                    recent_fraction=self.recent_fraction,
                    recent_window=self.recent_window,
                    cross_episode=self.cross_episode,
                    look_strata=self.look_strata,
                )
                self._results.put(batch)
            except Exception as e:  # surface sampling errors to the consumer
                self._results.put(e)

    def request(self, n: int = 1) -> None:
        """Enqueue n sampling jobs for the worker to prefetch."""
        for _ in range(n):
            self._jobs.put(1)

    def get(self, timeout: float = 30.0):
        """Block until the next prefetched batch is ready and return it.

        With `cpu_assembly`, the host->device move happens HERE, in the
        CONSUMER thread, not in the worker. That is the point: the queue then
        holds system RAM instead of VRAM, and the transfer is issued on the
        stream that is about to use it.
        """
        item = self._results.get(timeout=timeout)
        if isinstance(item, Exception):
            raise item
        if not self._cpu_assembly:
            return item
        out = {}
        for k, v in item.items():
            if not torch.is_tensor(v):
                out[k] = v                 # start_indices stays numpy
                continue
            # non_blocking is only honoured from PAGE-LOCKED memory, so pin
            # first. Wrapped because pinning can fail under host memory
            # pressure -- on a 15.3 GB box that is a real possibility, and a
            # failed pin must degrade to a normal copy, not kill the run.
            try:
                v = v.pin_memory()
                out[k] = v.to(self.device, non_blocking=True)
            except Exception:
                out[k] = v.to(self.device)
        return out

    def close(self) -> None:
        """Stop the worker thread (call on shutdown)."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
