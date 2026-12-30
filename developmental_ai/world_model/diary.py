"""The diary: every moment a brain has lived, on disk, exactly as it was (GOV-039 LB-1; `diary.enabled`, default off).

What makes it a diary and not a replay store (world_model/lifelong_memory.py, whose lossless chunk format it reuses):
  * nothing lived is ever evicted, changed or invented. A moment that could not be kept is a GAP, and a gap is told as a gap:
    every moment has its number, and `clip` returns nothing rather than join two moments that did not follow each other;
  * a moment without a body reading says so (`felt` False, the feeling is NaN), never zeros;
  * a file that cannot be read is left where it is and counted; its moments are a gap;
  * each brain has its own folder and is never given another's; each waking (a process) is a numbered session.
No reward is kept, and nothing the evaluator knows.

Files: <root>/<brain>/s<session>/e<stream>/<first moment>_<moments>.dy, so the names alone are the index. `brain.json` says whose it is.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import struct
import threading
import time
import uuid
import zlib
from bisect import bisect_right
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np

from developmental_ai.world_model.lifelong_memory import decode_chunk, encode_chunk

logger = logging.getLogger(__name__)
NAME = re.compile(r"^(\d{12})_(\d{6})\.dy$")
BRAIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{5,63}$")


def new_brain_id() -> str:
    return uuid.uuid4().hex[:16]                                  # the machine's own randomness: no learning seed moves


def _write(path: str, data: bytes) -> None:
    with open(path + ".tmp", "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


class Diary:
    def __init__(self, root: str, brain: str, streams: int, home: str = "", chunk: int = 64, min_free_gb: float = 200.0,
                 level: int = 1, waiting: int = 64, write: bool = True):
        if not BRAIN.match(brain or ""):
            raise ValueError(f"diary: not a brain's name: {brain!r}")
        self.dir, self.brain, self.streams = os.path.join(root, brain), brain, int(streams)
        self.chunk, self.min_free, self.level = int(chunk), float(min_free_gb) * 1e9, int(level)
        self.count = dict(lived=0, kept=0, lost=0, unreadable=0, bytes=0)
        self._lock, self._cache, self._index = threading.Lock(), OrderedDict(), {}
        who = os.path.join(self.dir, "brain.json")
        if os.path.exists(who):
            with open(who) as f:
                self.who = json.load(f)
            if self.who.get("brain") != brain:
                raise ValueError(f"diary: this is the life of {self.who.get('brain')}, not of {brain}")
        elif not write:
            raise FileNotFoundError(who)
        else:
            os.makedirs(self.dir, exist_ok=True)
            self._room()
            self.who = {"format": 1, "brain": brain, "born": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.session = 0
        self._scan()
        if not write:
            return
        self._room()
        self.who["home"] = home or self.who.get("home", "")       # where this brain is saved: tools/diaries.py asks if it still lives
        _write(who, json.dumps(self.who, indent=1).encode())
        self.session = 1 + max([s for s, _ in self._index] + [int(d[1:]) for d in os.listdir(self.dir) if re.match(r"^s\d+$", d)] + [0])
        os.makedirs(os.path.join(self.dir, f"s{self.session:06d}"))   # raises if another process woke the same brain just now
        self.t = [0] * self.streams                               # the number of the next moment
        self.rows: List[list] = [[] for _ in range(self.streams)]
        self.surprise = [float("nan")] * self.streams             # how surprised it was to see the moment about to be written
        self._q: "queue.Queue" = queue.Queue(maxsize=int(waiting))
        self._open = True
        self._writer = threading.Thread(target=self._loop, name="diary-writer", daemon=True)
        self._writer.start()

    def _room(self) -> None:
        free = shutil.disk_usage(self.dir).free                   # a life that would lose every page from the start is refused, not lived
        if free < self.min_free:
            raise OSError(f"diary: {free / 1e9:.0f} GB free at {self.dir}, {self.min_free / 1e9:.0f} GB must stay free")

    # ------------------------------------------------------------------------------------------------ living (the acting thread)
    def observe(self, stream: int, observation, action, reward, done, restart=False, proprio=None) -> None:
        """One moment: what was seen, the movement then made, what the body felt when it saw it. (`reward` is not kept.)"""
        x = np.asarray(observation)
        if x.dtype != np.uint8:
            x = np.clip(np.round(x.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        feel = None if proprio is None else np.array(proprio, np.float32)
        self.rows[stream].append((self.t[stream], x.reshape(-1).copy(), np.array(action, np.float32).reshape(-1), feel,
                                  self.surprise[stream], bool(done), bool(restart)))
        self.surprise[stream] = float("nan")
        self.t[stream] += 1
        self.count["lived"] += 1
        if restart or len(self.rows[stream]) >= self.chunk:
            self._hand_over(stream)

    def _hand_over(self, stream: int, wait: Optional[float] = None) -> None:
        rows, self.rows[stream] = self.rows[stream], []
        if not rows:
            return
        try:
            self._q.put((stream, rows), block=wait is not None, timeout=wait)
        except queue.Full:                                        # living never waits for the disk; what is lost is a numbered gap
            self._lose(len(rows), "the disk is behind")

    def _lose(self, n: int, why: str) -> None:
        with self._lock:
            first, self.count["lost"] = self.count["lost"] == 0, self.count["lost"] + n
        if first:
            logger.warning("diary: moments are being lost (%s); they are kept as gaps", why)

    # ------------------------------------------------------------------------------------------------ keeping (its own thread)
    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                self._keep(*item)
            except Exception as e:                                # a full or broken disk must not end the life
                self._lose(len(item[1]), f"{type(e).__name__}: {e}")
            finally:
                self._q.task_done()

    def _keep(self, stream: int, rows: list) -> None:
        if shutil.disk_usage(self.dir).free < self.min_free:      # asked again at every chunk: writing resumes by itself
            return self._lose(len(rows), "the drive is nearly full")
        t, x, a, feel, s, done, restart = zip(*rows)
        dim = max([len(f) for f in feel if f is not None], default=0)
        cols = {"observations": np.stack(x), "actions": np.stack(a), "t": np.asarray(t, np.int64),
                "feel": np.stack([np.full(dim, np.nan, np.float32) if f is None else f for f in feel]),
                "felt": np.asarray([f is not None for f in feel]), "surprise": np.asarray(s, np.float32),
                "done": np.asarray(done), "restart": np.asarray(restart)}
        meta = {"brain": self.brain, "session": self.session, "stream": stream, "t0": int(t[0]), "n": len(t), "written": time.time()}
        data = encode_chunk(cols, meta, self.level)
        d = os.path.join(self.dir, f"s{self.session:06d}", f"e{stream:03d}")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{t[0]:012d}_{len(t):06d}.dy")
        _write(p, data)
        with self._lock:
            self._index.setdefault((self.session, stream), []).append((int(t[0]), len(t), p))
            self.count["kept"] += len(t)
            self.count["bytes"] += len(data)

    def save(self) -> None:
        """Everything lived so far is on disk when this returns (called at a checkpoint)."""
        for i in range(self.streams):
            self._hand_over(i, wait=60.0)
        self._q.join()

    def close(self) -> None:
        if getattr(self, "_open", False):
            self._open = False
            self.save()
            self._q.put(None)
            self._writer.join(timeout=60.0)

    # ------------------------------------------------------------------------------------------------ looking back (any thread)
    def _scan(self) -> None:
        for s in sorted(os.listdir(self.dir)):
            if not re.match(r"^s\d+$", s):
                continue
            for e in sorted(os.listdir(os.path.join(self.dir, s))):
                got = [(int(m[1]), int(m[2]), os.path.join(self.dir, s, e, m[0]))
                       for m in map(NAME.match, sorted(os.listdir(os.path.join(self.dir, s, e)))) if m]
                if got:
                    self._index[(int(s[1:]), int(e[1:]))] = got

    def spans(self) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
        """(session, stream) -> the unbroken stretches [first, end) on disk."""
        out = {}
        with self._lock:
            for k, chunks in self._index.items():
                runs: List[List[int]] = []
                for t0, n, _ in chunks:
                    if runs and runs[-1][1] == t0:
                        runs[-1][1] = t0 + n
                    else:
                        runs.append([t0, t0 + n])
                out[k] = [tuple(r) for r in runs]
        return out

    def _chunk(self, path: str) -> Optional[dict]:
        with self._lock:
            if path in self._cache:
                self._cache.move_to_end(path)
                return self._cache[path]
        try:
            with open(path, "rb") as f:
                cols, meta = decode_chunk(f.read())
            if meta["brain"] != self.brain:
                raise ValueError(f"a page of {meta['brain']}'s life")
        except (OSError, ValueError, KeyError, zlib.error, struct.error) as e:      # struct.error: a page cut off inside its first bytes
            with self._lock:
                self.count["unreadable"] += 1
            logger.warning("diary: %s cannot be read (%s); it is left as it is, and its moments are a gap", path, e)
            return None
        with self._lock:
            self._cache[path] = cols
            while len(self._cache) > 32:
                self._cache.popitem(last=False)
        return cols

    def clip(self, session: int, stream: int, t: int, n: int) -> Optional[Dict[str, np.ndarray]]:
        """The n moments from moment t on, as lived. None if a single one of them is missing: moments are never joined over a gap."""
        with self._lock:
            chunks = list(self._index.get((session, stream), ()))
        i, parts, at = bisect_right([c[0] for c in chunks], t) - 1, [], t
        while at < t + n:
            if i < 0 or i >= len(chunks) or not chunks[i][0] <= at < chunks[i][0] + chunks[i][1]:
                return None
            c = self._chunk(chunks[i][2])
            if c is None:
                return None
            a, b = at - chunks[i][0], min(chunks[i][1], t + n - chunks[i][0])
            parts.append({k: v[a:b] for k, v in c.items()})
            at, i = chunks[i][0] + b, i + 1
        if len({p["feel"].shape[1] for p in parts}) > 1:          # a page where nothing was felt has no width of its own
            w = max(p["feel"].shape[1] for p in parts)
            for p in parts:
                if p["feel"].shape[1] != w:
                    if p["felt"].any():
                        return None
                    p["feel"] = np.full((len(p["felt"]), w), np.nan, np.float32)
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def line(self) -> str:
        c = self.count
        return (f"diary {self.brain} session {self.session}: lived {c['lived']}, kept {c['kept']}, lost {c['lost']}, unreadable {c['unreadable']}, "
                f"{c['bytes'] / max(1, c['kept']):.0f} bytes a moment")
