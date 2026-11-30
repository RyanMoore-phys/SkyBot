"""Anticipation, channel R (GOV-030 Phase 4 step 4.3, AF-16; RES-018; feeds GOV-032 FL-4). MEASUREMENT ONLY.

Not to be confused with infra/anticipation.py (a legacy VLM-predicate reward that PAYS); this module pays nothing.

At each decision, SkyBot's current situation (the same latent summary its event records are built from, affect/events.py) is
matched against the event records it wrote BEFORE this step (AF-10, kept by memory/event_store.py, carried across lives and
games by AF-13). R is what those memories say followed here:

    R = sum_j w_j * C_j / sum_j w_j     over the top-k records with cosine similarity w_j >= `floor`

where C_j is the record's consequence (the change of SkyBot's own predicted remaining life at the spike, the appraisal's channel
C). R < 0 is fear before the event, R > 0 hope. Similarity is the cosine of contexts standardised with the stored records' own
statistics, as AF-12's recall does (memory/recall.py). R is 0 when fewer than `min_records` records have a consequence, or when
no record is similar enough: with recall off or an empty memory, R reads 0.

MEMORY, NOT THE LAST FEW SECONDS (cold review, 2026-11-18). A query never recalls its own stream's records from the CURRENT life
(records with that stream and a step at or after the life's start, `life_start[i]`): otherwise R would fall before a death only
because a bad moment was recorded a few steps earlier in the same life, which is the short-term autocorrelation channel C already
shows, and a circular-shift null cannot remove it. The record of the death that ended a life belongs to that life, so the next
life recalls it. Other streams' records are memory too (peers may observe one another, ADR-006).

A record's context is a tag-weighted mean of the moments BEFORE its spike, the query a single moment: the same 64-number summary,
compared by cosine (scale-free), a little noisier than smoothed against smoothed.

No game label, no engine read, nothing declared: the memories, their contexts and their consequences are all SkyBot's own.
Nothing here pays, gates or changes learning (ADR-012 clause 16: a channel pays only after it is validated).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


class Anticipator:
    def __init__(self, k: int = 8, floor: float = 0.3, min_records: int = 16, rebuild_every: int = 16):
        if k < 1:
            raise ValueError("affect.anticipation.k must be >= 1")
        self.k, self.floor, self.min_records, self.rebuild_every = int(k), float(floor), int(min_records), max(1, int(rebuild_every))
        self._seen = -1                          # the store's records-ever count (added + loaded) at the last refresh
        self._raw = np.zeros((0, 0))             # contexts of the store's records, in store order (rows kept in step with it)
        self._cons = np.zeros(0)
        self._stream = np.zeros(0, dtype=np.int64)
        self._step = np.zeros(0, dtype=np.int64)
        self._ok = np.zeros(0, dtype=bool)       # finite context and consequence
        self._Cz = None
        self.stats = {"queries": 0, "cold": 0, "matched": 0, "used": 0, "excluded_same_life": 0, "r_sum": 0.0, "memory": 0,
                      "rebuilds": 0, "width_mismatch": 0}

    @staticmethod
    def _rows(records: Sequence[Dict]):
        ctx, cons, stream, step, ok = [], [], [], [], []
        for r in records:
            c = r.get("context") or []
            v = (r.get("effect") or {}).get("consequence")
            ctx.append([float(x) for x in c])
            try:
                fv = float(v) if v is not None else float("nan")
            except (TypeError, ValueError):
                fv = float("nan")
            cons.append(fv)
            stream.append(int(r.get("stream", -1)))
            step.append(int(r.get("step", -1)))
        lens = [len(c) for c in ctx if c]
        width = max(set(lens), key=lens.count) if lens else 0     # the commonest width; a stray one must not void the rest
        A = np.full((len(ctx), width), np.nan)
        for j, c in enumerate(ctx):
            if len(c) == width:                  # a ragged context (another latent width) is unusable, not fatal
                A[j] = c
        cons_a = np.asarray(cons, float)
        ok = np.isfinite(A).all(1) & np.isfinite(cons_a) if len(ctx) else np.zeros(0, bool)
        return A, cons_a, np.asarray(stream, np.int64), np.asarray(step, np.int64), ok

    def refresh(self, store) -> None:
        """Bring the cached arrays in step with the store: convert only the records written since the last refresh, drop the
        rows the store let go (a full deque drops its oldest), and re-standardise every `rebuild_every` new records."""
        seen = int(getattr(store, "added", 0)) + int(getattr(store, "loaded", 0))
        recs = getattr(store, "records", [])
        n = len(recs)
        new = seen - self._seen
        if self._seen < 0 or new < 0 or new > n or self._raw.shape[0] + new < n:
            A, c, s, t, ok = self._rows(list(recs))
            self._raw, self._cons, self._stream, self._step, self._ok = A, c, s, t, ok
        elif new > 0:
            A, c, s, t, ok = self._rows(list(recs)[n - new:])
            if A.shape[1] != self._raw.shape[1] and self._raw.shape[0] and A.shape[0]:
                # new rows of another commonest width (a single stray record, or a changed brain): rebuild from the whole store
                A, c, s, t, ok = self._rows(list(recs))
                self._raw, self._cons, self._stream, self._step, self._ok = A, c, s, t, ok
            else:
                self._raw = np.vstack([self._raw, A]) if self._raw.size else A
                self._cons = np.concatenate([self._cons, c])
                self._stream = np.concatenate([self._stream, s])
                self._step = np.concatenate([self._step, t])
                self._ok = np.concatenate([self._ok, ok])
            drop = self._raw.shape[0] - n
            if drop > 0:
                self._raw, self._cons, self._stream, self._step, self._ok = (
                    self._raw[drop:], self._cons[drop:], self._stream[drop:], self._step[drop:], self._ok[drop:])
        else:
            return
        if self._Cz is None or new < 0 or self._seen < 0 or (seen - getattr(self, "_built_at", -10 ** 9)) >= self.rebuild_every:
            self._standardise()
            self._built_at = seen
        self._seen = seen

    def _standardise(self) -> None:
        self.stats["rebuilds"] += 1
        ok = self._ok
        self.stats["memory"] = int(ok.sum())
        if int(ok.sum()) < self.min_records:
            self._Cz = None
            return
        C = self._raw[ok]
        self._m, s = C.mean(0), C.std(0)
        self._s = np.where(s > 1e-9, s, 1.0)
        self._Cz = (C - self._m) / self._s
        self._norm = np.linalg.norm(self._Cz, axis=1)
        self._zc = self._cons[ok]
        self._zs = self._stream[ok]
        self._zt = self._step[ok]

    def r(self, query: Sequence[float], stream: int = -1, life_start: Optional[int] = None) -> float:
        """Channel R for one situation of `stream` (0.0 with no usable memory or no match)."""
        return self._batch([query], [stream], [life_start])[0]

    def _batch(self, queries, streams, life_starts) -> List[float]:
        """R for several queries at once: one matrix product over the memory (the live loop asks for every stream each step)."""
        out = [0.0] * len(queries)
        self.stats["queries"] += len(queries)
        if self._Cz is None:
            self.stats["cold"] += len(queries)
            return out
        width = self._Cz.shape[1]
        good = [j for j, q in enumerate(queries) if len(q) == width and np.isfinite(np.asarray(q, float)).all()]
        self.stats["width_mismatch"] += len(queries) - len(good)
        if not good:
            return out
        Q = (np.asarray([queries[j] for j in good], float) - self._m) / self._s
        nq = np.linalg.norm(Q, axis=1)
        sim = (Q @ self._Cz.T) / np.maximum(nq[:, None] * self._norm[None, :], 1e-12)
        k = min(self.k, sim.shape[1])
        for row, j in enumerate(good):
            if nq[row] < 1e-12:
                continue
            sj = sim[row]
            st, ls = streams[j], life_starts[j]
            if ls is not None and st is not None and st >= 0:
                same = (self._zs == int(st)) & (self._zt >= int(ls))
                n_same = int(same.sum())
                if n_same:
                    self.stats["excluded_same_life"] += n_same
                    sj = np.where(same, -np.inf, sj)
            top = np.argpartition(-sj, k - 1)[:k]
            top = top[sj[top] >= self.floor]
            if len(top) == 0:
                continue
            w = sj[top]
            val = float((w * self._zc[top]).sum() / w.sum())
            out[j] = val
            self.stats["matched"] += 1
            self.stats["used"] += int(len(top))
            self.stats["r_sum"] += val
        return out

    def values(self, store, queries: List[Optional[Sequence[float]]], life_start: Optional[List[int]] = None) -> List[Optional[float]]:
        """R for every stream (None where there is no query). The store must hold only records written BEFORE this step;
        `life_start[i]` is the first record step of stream i's current life (its own records from then on are not recalled)."""
        self.refresh(store)
        idx = [i for i, q in enumerate(queries) if q is not None]
        res = self._batch([queries[i] for i in idx], idx, [None if life_start is None else life_start[i] for i in idx])
        out: List[Optional[float]] = [None] * len(queries)
        for i, v in zip(idx, res):
            out[i] = v
        return out

    def summary(self) -> Dict:
        s = dict(self.stats)
        warm = s["queries"] - s["cold"]
        s["match_rate"] = s["matched"] / warm if warm else 0.0
        s["r_mean"] = s["r_sum"] / s["matched"] if s["matched"] else 0.0
        return s
