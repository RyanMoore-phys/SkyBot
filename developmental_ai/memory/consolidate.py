"""Consolidation of event records (GOV-030 Phase 3 step 3.2, AF-11; RES-018 section 3.4). MEASUREMENT ONLY in this form.

Event records (developmental_ai/affect/events.py) arrive one by one. Each is matched to a MEMORY by its context; a memory is
judged by whether the effect it stores keeps being CONFIRMED when its context comes again, which is learned from experience, not
declared:

  match      a record whose standardised context has cosine >= `merge` with a memory's centroid joins it (near-duplicates
             merge and count); otherwise it starts a new memory
  confirm    the record's standardised effect has cosine >= `agree` with the memory's mean effect: strength +1
  contradict cosine <= `disagree`: strength -1
  kind       after `min_seen` matches, a memory whose confirmations are under `kind_rate` of its matches is unresolvable
             randomness: it keeps only a summary (mean and spread of its effects, count) and DROPS its instances
  demote     at least `min_contra` contradictions, more contradictions than confirmations, and the contradicting effects agree
             with EACH OTHER (resultant of their unit directions >= `consistent`): a consistent other outcome, so the memory's
             prediction is wrong; status `demoted`, instances dropped. The prediction (mean effect) moves only with confirmations
  (scattered contradictions are randomness: they lead to `kind`, below)
  fade       at each pass, a memory that met nothing since the last pass loses strength by `decay`; under `floor` it fades
             (its instances are dropped, the summary stays); the world model is never touched, so what it learned stays

Memories store context and effect RAW; both sides are standardised with the running mean and spread of everything seen so far
(causal) at each comparison, so a memory made early still matches its later copies as the scale drifts. The first form of GOV-030 3.2 judges a
memory by the world model's drop in prediction error after training on it; that needs a model copy per candidate inside the
loop and is a later form (ASS-034 Amendment 9). Nothing here pays, gates or changes learning.
"""
from __future__ import annotations

import math

import numpy as np
from typing import Dict, List, Optional, Sequence


class _Running:
    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    def add(self, v: Sequence[float]) -> None:
        self.n += 1
        if self.mean is None:
            self.mean, self.m2 = list(v), [0.0] * len(v)
            return
        for d, x in enumerate(v):
            dx = x - self.mean[d]
            self.mean[d] += dx / self.n
            self.m2[d] += dx * (x - self.mean[d])

    def z(self, v: Sequence[float]) -> List[float]:
        if self.mean is None or self.n < 2:
            return list(v)
        return [(x - m) / math.sqrt(max(q / (self.n - 1), 1e-12)) for x, m, q in zip(v, self.mean, self.m2)]


def _cos(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return 0.0 if na < 1e-12 or nb < 1e-12 else sum(x * y for x, y in zip(a, b)) / (na * nb)


class Consolidator:
    def __init__(self, merge: float = 0.9, agree: float = 0.5, disagree: float = 0.0, min_seen: int = 5, kind_rate: float = 0.3,
                 min_contra: int = 3, decay: float = 0.9, floor: float = 0.2, max_instances: int = 32, consistent: float = 0.7):
        self.merge, self.agree, self.disagree = float(merge), float(agree), float(disagree)
        self.min_seen, self.kind_rate, self.min_contra = int(min_seen), float(kind_rate), int(min_contra)
        self.decay, self.floor, self.max_instances = float(decay), float(floor), int(max_instances)
        self.consistent = float(consistent)
        self.ctx, self.eff = _Running(), _Running()
        self.memories: List[Dict] = []
        self.passes = 0

    def add(self, rid: int, context: Sequence[float], effect: Sequence[float]) -> int:
        """One record (id `rid`). Returns the index of the memory it joined or started."""
        self.ctx.add(context)
        self.eff.add(effect)
        zc, ze = self.ctx.z(context), self.eff.z(effect)
        best, bi = -2.0, -1
        live = [i for i, m in enumerate(self.memories) if m["status"] not in ("faded", "demoted")]
        if live:                                            # stored RAW, standardised now: the scale drifts, the memory does not
            C = np.asarray([self.memories[i]["centroid"] for i in live], float)
            if self.ctx.n >= 2:
                C = (C - np.asarray(self.ctx.mean)) / np.sqrt(np.maximum(np.asarray(self.ctx.m2) / (self.ctx.n - 1), 1e-12))
            q = np.asarray(zc, float)
            nrm = np.linalg.norm(C, axis=1) * (np.linalg.norm(q) or 1e-12)
            cs = np.where(nrm > 1e-12, C @ q / np.maximum(nrm, 1e-12), 0.0)
            j = int(np.argmax(cs))
            best, bi = float(cs[j]), live[j]
        if bi < 0 or best < self.merge:
            e = [float(x) for x in effect]
            self.memories.append({"centroid": [float(x) for x in context], "effect": list(e), "n_pred": 1, "seen": 1,
                                  "confirm": 0, "contra": 0, "contra_dir": [0.0] * len(e), "strength": 1.0, "status": "active",
                                  "instances": [rid], "touched": True, "effect_sq": [x * x for x in e], "effect_all": list(e)})
            return len(self.memories) - 1
        m = self.memories[bi]
        agree = _cos(ze, self.eff.z(m["effect"]))
        if agree >= self.agree:
            m["confirm"] += 1
            m["strength"] += 1.0
            m["n_pred"] += 1                               # the PREDICTION moves only with what confirms it
            m["effect"] = [p + (x - p) / m["n_pred"] for p, x in zip(m["effect"], effect)]
        elif agree <= self.disagree:
            m["contra"] += 1
            m["strength"] -= 1.0
            nz = math.sqrt(sum(x * x for x in ze)) or 1.0
            m["contra_dir"] = [d + x / nz for d, x in zip(m["contra_dir"], ze)]
        m["seen"] += 1
        k = m["seen"]
        m["centroid"] = [c + (x - c) / k for c, x in zip(m["centroid"], context)]
        m["effect_all"] = [e + (x - e) / k for e, x in zip(m["effect_all"], effect)]
        m["effect_sq"] = [q + (x * x - q) / k for q, x in zip(m["effect_sq"], effect)]
        m["touched"] = True
        if m["status"] == "active":
            m["instances"].append(rid)
            del m["instances"][:-self.max_instances]
        self._judge(m)
        return bi

    def _judge(self, m: Dict) -> None:
        """Demoted: contradicted repeatedly by effects that AGREE WITH EACH OTHER (a consistent other outcome; the resultant of
        their unit directions is at least `consistent`). Kind: confirmed too rarely, with scattered outcomes (randomness)."""
        if m["status"] != "active":
            return
        res = math.sqrt(sum(d * d for d in m["contra_dir"])) / max(1, m["contra"])
        if m["contra"] >= self.min_contra and m["contra"] > m["confirm"] and res >= self.consistent:
            m["status"] = "demoted"
            m["instances"] = []
        elif m["seen"] >= self.min_seen and m["confirm"] < self.kind_rate * (m["seen"] - 1):
            m["status"] = "kind"
            m["instances"] = []

    def consolidate(self) -> Dict[str, int]:
        """One pass (between segments or in sleep): untouched memories fade; returns counts by status."""
        self.passes += 1
        for m in self.memories:
            if m["status"] in ("faded", "demoted"):
                continue
            if not m["touched"]:
                m["strength"] *= self.decay
                if m["strength"] < self.floor:
                    m["status"] = "faded"
                    m["instances"] = []
            m["touched"] = False
        return self.counts()

    def counts(self) -> Dict[str, int]:
        out = {"active": 0, "kind": 0, "demoted": 0, "faded": 0}
        for m in self.memories:
            out[m["status"]] += 1
        out["instances"] = sum(len(m["instances"]) for m in self.memories)
        return out

    def summary(self, m: Dict) -> Dict:
        spread = [math.sqrt(max(q - e * e, 0.0)) for q, e in zip(m["effect_sq"], m["effect_all"])]
        return {"status": m["status"], "seen": m["seen"], "confirm": m["confirm"], "contra": m["contra"],
                "strength": round(m["strength"], 4), "instances": len(m["instances"]),
                "effect_spread": round(sum(spread) / max(1, len(spread)), 4)}
