"""The event store (GOV-030 Phase 3: AF-10 records, AF-13 persistence). Holds event records written by
developmental_ai/affect/events.py: cause, context, effect and feeling, NEVER frames.

`add` refuses any record that carries an image-like payload: a numpy array or tensor of two or more dimensions anywhere in it, a
nested list of numbers, or a flat list longer than `max_vector` numbers. The store is bounded (`max_records`, oldest first for
now; consolidation, AF-11, will decide what to keep). Optionally every accepted record is appended to a JSON-lines file, with the
game's truth labels beside it for scoring only.

AF-13 persistence (`path`): the store is saved with the brain (`save`, atomic: a temporary file then a rename, so a crash mid-write
leaves the old store) and loaded when it is built, so it is carried across lives, relaunches and games. The saved file names the
width of the latent its summaries were computed from (`latent_dim`): a brain whose latent changed (a growth, a different core)
gives the summaries a different meaning even at the same summary width, so such a file is REFUSED cleanly: the store starts
empty, `load_refused` counts it, and the file is moved aside (`<path>.refused.N`), never overwritten. A stored record that carries
an image-like payload is refused the same way. JSON keeps Python floats exactly, so a carried store is bit-identical (`digest`).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from typing import Any, Dict, Optional


class PixelPayloadError(ValueError):
    pass


def _check(x: Any, max_vector: int, path: str = "record") -> None:
    nd = getattr(x, "ndim", None)
    if nd is not None:
        if nd >= 2:
            raise PixelPayloadError(f"{path}: an array of {nd} dimensions")
        if getattr(x, "size", 0) > max_vector:
            raise PixelPayloadError(f"{path}: {x.size} numbers")
        return
    if isinstance(x, dict):
        for k, v in x.items():
            _check(v, max_vector, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        if any(isinstance(v, (list, tuple)) or getattr(v, "ndim", 0) for v in x):
            raise PixelPayloadError(f"{path}: a nested list")
        if len(x) > max_vector:
            raise PixelPayloadError(f"{path}: {len(x)} entries")
        for k, v in enumerate(x):
            if isinstance(v, dict):
                _check(v, max_vector, f"{path}[{k}]")


FORMAT = 1


class EventStore:
    def __init__(self, max_records: int = 50_000, max_vector: int = 512, dump: Optional[str] = None,
                 path: Optional[str] = None, latent_dim: Optional[int] = None):
        self.max_vector = int(max_vector)
        self.records: deque = deque(maxlen=int(max_records))
        self.added = 0
        self.refused = 0
        self.path = path
        self.latent_dim = None if latent_dim is None else int(latent_dim)
        self.loaded = 0
        self.load_refused = 0
        self.refuse_reason: Optional[str] = None
        self.saved = 0
        self.loaded_digest: Optional[str] = None
        self._fh = None
        if dump:
            os.makedirs(os.path.dirname(os.path.abspath(dump)) or ".", exist_ok=True)
            self._fh = open(dump, "a")
        if path:
            self.load()

    # ---- AF-13 persistence -------------------------------------------------------------------------------------------
    def digest(self) -> str:
        """sha256 of the stored records, order included: equal digests = a bit-identical store."""
        return hashlib.sha256(json.dumps(list(self.records), sort_keys=True).encode()).hexdigest()

    def save(self, path: Optional[str] = None) -> bool:
        p = path or self.path
        if not p:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
        payload = {"format": FORMAT, "latent_dim": self.latent_dim, "max_records": self.records.maxlen,
                   "added": self.added, "records": list(self.records)}
        tmp = p + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
        self.saved += 1
        return True

    def _refuse(self, p: str, why: str) -> int:
        k = 0
        while os.path.exists(f"{p}.refused.{k}"):
            k += 1
        try:
            os.replace(p, f"{p}.refused.{k}")
        except OSError:
            pass
        self.load_refused += 1
        self.refuse_reason = why
        return 0

    def load(self, path: Optional[str] = None) -> int:
        """Load a saved store into this one; returns the number of records loaded (0 when there is none or it is refused)."""
        p = path or self.path
        if not p or not os.path.exists(p):
            return 0
        try:
            with open(p) as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            return self._refuse(p, f"unreadable: {exc!r}")
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            return self._refuse(p, f"format {data.get('format') if isinstance(data, dict) else None!r}, expected {FORMAT}")
        if data.get("latent_dim") != self.latent_dim:
            return self._refuse(p, f"latent width {data.get('latent_dim')} saved, {self.latent_dim} now")
        recs = data.get("records") or []
        try:
            for r in recs:
                _check(r, self.max_vector)
        except PixelPayloadError as exc:
            return self._refuse(p, f"image-like payload: {exc}")
        self.records.extend(recs)
        self.added += int(data.get("added", len(recs)) or 0)
        self.loaded = len(recs)
        self.loaded_digest = hashlib.sha256(json.dumps(list(recs), sort_keys=True).encode()).hexdigest()
        return self.loaded

    def summary(self) -> Dict[str, Any]:
        return {"stored": len(self.records), "added": self.added, "refused": self.refused, "loaded": self.loaded,
                "load_refused": self.load_refused, "refuse_reason": self.refuse_reason, "saved": self.saved,
                "latent_dim": self.latent_dim, "digest": self.digest(), "loaded_digest": self.loaded_digest}

    def add(self, record: Dict, truth: Optional[Dict] = None) -> bool:
        """Store one record; `truth` (the game's labels around it) goes to the dump only, for scoring, never into memory."""
        try:
            _check(record, self.max_vector)
        except PixelPayloadError:
            self.refused += 1
            raise
        self.records.append(record)
        self.added += 1
        if self._fh is not None:
            self._fh.write(json.dumps(dict(record, truth=truth) if truth is not None else record) + "\n")
        return True

    def __len__(self) -> int:
        return len(self.records)

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
