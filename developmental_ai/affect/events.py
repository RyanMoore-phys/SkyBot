"""Event records from SkyBot's own appraisal (GOV-030 Phase 3 step 3.1, AF-10; RES-018 section 3.3; ARC-011 part B). MEASURED ONLY.

Every recent moment of a stream carries a FADING TAG. When surprise spikes (S at least `z_spike` standard deviations above its own
mean over the `base` steps before, the same causal rule as AF-08's segmentation), the moments before the spike are captured in
proportion to their tags (backward weighting: the most recent counts most), and one EVENT RECORD is written:

  context  the tag-weighted mean of the latent summaries of the moments BEFORE the spike (what the situation was)
  cause    the tag-weighted histogram of SkyBot's own actions in those moments (another object's change needs slots: None here)
  effect   the latent summary at the spike minus the context, and C (the change of predicted remaining life) at the spike
  feeling  the appraisal channels S, K, C, N at the spike

A latent summary is the latent row averaged over `summary_dim` contiguous blocks: a fixed, deterministic compression of SkyBot's
own state, never a frame. A record never holds a pixel array (memory/event_store.py refuses one). With `tags: false` only the
spike moment is kept (the falsifier of contract B). Nothing here pays, gates or changes learning; recall, consolidation and use
are later packages (AF-11 to AF-16).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence

CHANNELS = ("S", "K", "C", "N")


def latent_summary(row, dim: int = 64) -> List[float]:
    """Mean over `dim` contiguous blocks of a 1-D latent row (torch tensor, numpy array or list); shorter rows are kept whole."""
    vals = [float(x) for x in (row.reshape(-1).tolist() if hasattr(row, "reshape") else row)]
    n = len(vals)
    if n <= dim:
        return vals
    out = []
    for b in range(dim):
        a, e = (b * n) // dim, ((b + 1) * n) // dim
        out.append(sum(vals[a:e]) / max(1, e - a))
    return out


class EventTagger:
    """Per-stream moments with fading tags; one record per surprise spike."""

    def __init__(self, streams: int, span: int = 16, decay: float = 0.8, z_spike: float = 3.0, base: int = 256, tags: bool = True):
        self.n, self.span, self.decay, self.z_spike, self.base, self.tags = int(streams), int(span), float(decay), float(z_spike), int(base), bool(tags)
        self.moments: List[deque] = [deque(maxlen=self.span) for _ in range(self.n)]
        self.hist: List[deque] = [deque(maxlen=self.base) for _ in range(self.n)]
        self.records = 0

    def _z(self, i: int, s: float) -> Optional[float]:
        h = self.hist[i]
        if len(h) < self.base // 2:
            return None
        m = sum(h) / len(h)
        sd = math.sqrt(max(sum((x - m) ** 2 for x in h) / len(h), 1e-12))
        return (s - m) / sd

    def observe(self, i: int, step: int, summary: Sequence[float], action: Optional[int], chans: Dict[str, Optional[float]],
                game: str = "", boundary: bool = False) -> Optional[Dict]:
        """One decision of stream i. Returns a record when S spikes, else None. `boundary` (a death, respawn or rewind) ends the
        stream's moments after this step: the next life starts with no tagged past."""
        s = chans.get("S")
        z = None
        if s is not None and math.isfinite(s):
            z = self._z(i, float(s))
            self.hist[i].append(float(s))
        self.moments[i].append({"step": int(step), "summary": [float(x) for x in summary], "action": action,
                                "chans": {c: chans.get(c) for c in CHANNELS}})
        rec = self._record(i, step, game, z) if (z is not None and z >= self.z_spike) else None
        if boundary:
            self.moments[i].clear()
        return rec

    def _record(self, i: int, step: int, game: str, z: float) -> Dict:
        ms = list(self.moments[i])
        now = ms[-1]
        before = ms[:-1] if self.tags else []
        ages = [len(ms) - 1 - k for k in range(len(before))]          # 1 = the moment just before the spike
        w = [self.decay ** a for a in ages]
        tot = sum(w)
        w = [x / tot for x in w] if tot > 0 else []
        dim = len(now["summary"])
        ctx = [sum(wj * m["summary"][d] for wj, m in zip(w, before)) for d in range(dim)] if before else list(now["summary"])
        cause: Dict[str, float] = {}
        for wj, m in zip(w, before):
            if m["action"] is not None:
                cause[str(m["action"])] = cause.get(str(m["action"]), 0.0) + wj
        self.records += 1
        r6 = lambda v: [round(x, 6) for x in v]  # noqa: E731
        return {"stream": i, "step": int(step), "game": game, "z": round(float(z), 4),
                "moments": [{"step": m["step"], "age": a, "weight": round(wj, 6), "action": m["action"]} for m, a, wj in zip(before, ages, w)]
                + [{"step": now["step"], "age": 0, "weight": None, "action": now["action"]}],
                "context": r6(ctx),
                "cause": {"own_actions": {k: round(v, 6) for k, v in sorted(cause.items())}, "other_object": None},
                "effect": {"latent_change": r6([a - b for a, b in zip(now["summary"], ctx)]), "consequence": now["chans"].get("C")},
                "feeling": dict(now["chans"])}
