"""Recall of event records (GOV-030 Phase 3 step 3.3, AF-12; RES-018 section 3.5). MEASUREMENT ONLY in this form.

A query (the current situation) is matched against stored records; partial matches are allowed and ranked by

    score = similarity + w_salience * salience + w_recency * recency

  similarity  cosine of the standardised contexts (standardised with the statistics of the records available to the query)
  salience    the record's surprise z at its spike, squashed to [0, 1) by z / (z + 3)
  recency     exp(-(now - step) / tau)

GOV-030 3.3 asks to query by the current SLOT SET (objects) and to beat a pixel-kNN baseline on object-similar, pixel-different
layouts. Slots are not in the records yet (the loop's hook has no binding of slots to objects, and binding is unmeasured), so this
first form queries by the latent context; `slot_sim` is the slot-set similarity for when both sides carry one (ASS-034
Amendment 10). Nothing here pays, gates or changes learning.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np


def slot_sim(a: Optional[Sequence[str]], b: Optional[Sequence[str]]) -> Optional[float]:
    """Jaccard overlap of two slot sets (keys of learned slots); None when either side has none."""
    if not a or not b:
        return None
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(1, len(sa | sb))


def rank(query: Sequence[float], contexts: np.ndarray, z: np.ndarray, steps: np.ndarray, now: int, w_salience: float = 0.1,
         w_recency: float = 0.1, tau: float = 2048.0) -> np.ndarray:
    """Scores of every stored record for one query (higher = recalled first). `contexts` [n, d] raw; `z` the records' spike z;
    `steps` their steps. Standardised with the stored records' own statistics."""
    if len(contexts) == 0:
        return np.zeros(0)
    C = np.asarray(contexts, float)
    m, s = C.mean(0), C.std(0)
    s = np.where(s > 1e-9, s, 1.0)
    Cz = (C - m) / s
    q = (np.asarray(query, float) - m) / s
    nrm = np.linalg.norm(Cz, axis=1) * (np.linalg.norm(q) or 1e-12)
    sim = np.where(nrm > 1e-12, Cz @ q / np.maximum(nrm, 1e-12), 0.0)
    zz = np.maximum(np.asarray(z, float), 0.0)
    rec = np.exp(-np.maximum(now - np.asarray(steps, float), 0.0) / tau)
    return sim + w_salience * zz / (zz + 3.0) + w_recency * rec


def recall(query: Sequence[float], records: List[Dict], now: int, k: int = 1, **kw) -> List[int]:
    """Indices of the k best records for a query (records as written by affect/events.py)."""
    if not records:
        return []
    C = np.asarray([r["context"] for r in records], float)
    sc = rank(query, C, np.asarray([r.get("z", 0.0) for r in records], float), np.asarray([r["step"] for r in records]), now, **kw)
    return [int(i) for i in np.argsort(-sc, kind="stable")[:k]]
