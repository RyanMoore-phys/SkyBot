"""The FAST LEARNER: an episodic controller that ACTS DIRECTLY, learning without gradients (GOV-032, ADR-014; owner, 2026-11-17:
"This fast learner should act directly"). The hippocampus to the world model's and policy's neocortex.

What it remembers. Every decision of every stream becomes, once its outcome is known, an entry (situation key, action, value):

  key    the deterministic recurrent state h of the world model at the decision (the slow learner's belief, without the
         sampling noise of z), as a cortex gives the hippocampus its codes
  value  what SkyBot EXPERIENCED after the action, in its own felt currency (owner, 2026-11-17: values drawn "from their
         experiences"): the change of log v, the life-value head's predicted remaining life, from the decision to `horizon`
         decisions later. The experience sets the value; the neocortex's prediction only completes it at the horizon (log v
         there), the way a person's memory of an outcome is what happened plus how things looked afterwards. A death inside
         the horizon ends it at once: log v_min minus the value at the decision (the life-value module's own price of a death,
         core/life_value.py), written IMMEDIATELY, one-shot, for the action that led there and the ones before it, fading by
         `blame` (0.8) a step back from the death, as AF-10's event tags fade.

How it acts. At a decision it finds remembered situations like this one (cosine of centred keys, a smooth kernel so only close
memories count) and, per action, the similarity-weighted mean of what followed. Actions never tried here count as 0 (no
expected change). It ACTS when, and only when, it has earned trust: its own predictions of outcomes, scored on every decision it
had an estimate for, must have been more accurate than the slow learner's expectation (no change in log v: a value function's
own forecast of its change under the current behaviour) in squared error over at least `min_scored` outcomes. It then takes the action with the
best remembered outcome, except with probability `eps` (curiosity: the slow policy still explores). Nothing is trained: there is
no optimiser and no gradient here.

How it reaches PPO. The loop hands its choice to the policy through the explore channel, explore=(1.0, action): the policy takes
that action, the row keeps the policy's own log-probability of it, and its importance weight is min(1, pi(action)) (RES-015
IMP-41/42), so PPO learns from the fast learner's choices only as far as they are its own; nothing in PPO changes.

Persistence: `save` / `load` (np.savez) carry the memory and the trust record across lives and processes (GOV-030 AF-13).

Fixes after FL-1 (ASS-036 Result 1; GOV-032 FT-1, FT-2), each a default-off switch:
  trust="situation"  the FL-1 rule compared its prediction with "no change", so any predictable drift of log v earned trust, even
                     in a world where no action matters (it acted on 38 to 64 % of decisions in `static`). Now the comparison is
                     the situation's own action-averaged prediction from the same memories, and it acts only where, HERE, the best
                     and worst remembered actions differ beyond their pooled noise (Bonferroni over the pairs, alpha 0.01 a decision): trust
                     means "here, WHICH action matters". Untried actions count as the situation's average.
  key="frame"        the key h comes from a world model that keeps training, so a place stored on one leg looks unfamiliar on a
                     later one. Now the key is the encoder's embedding of the frame (+ body) and every memory keeps its frame, so
                     the whole memory is re-keyed with the current encoder every `rekey_every` writes and after a load.
  act="random"       a falsifier: it acts exactly when trusted, with a random action (the override without its values).
"""
from __future__ import annotations

import math
import os
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence

import numpy as np


class FastLearner:
    def __init__(self, streams: int, actions: int, horizon: int = 16, capacity: int = 50_000, tau: float = 0.05,
                 support: float = 0.5, eps: float = 0.1, min_scored: int = 20, trust_rate: float = 0.01, merge: float = 0.995,
                 v_floor: float = math.log(1e-3), seed: int = 0, path: Optional[str] = None, k: int = 8, blame: float = 0.8,
                 trust: str = "zero", key: str = "h", rekey_every: int = 512, act: str = "best",
                 local_alpha: float = 0.01):
        if trust not in ("zero", "situation") or key not in ("h", "frame") or act not in ("best", "random"):
            raise ValueError(f"fast_learner: trust {trust!r} (zero|situation), key {key!r} (h|frame), act {act!r} (best|random)")
        self.trust_mode, self.key_mode, self.act_mode = trust, key, act
        self.rekey_every = max(1, int(rekey_every))
        self.local_alpha = float(local_alpha)
        self.n, self.A, self.H = int(streams), int(actions), max(1, int(horizon))
        self.cap, self.tau, self.support, self.eps = int(capacity), float(tau), float(support), float(eps)
        self.min_scored, self.rate, self.merge, self.v_floor = int(min_scored), float(trust_rate), float(merge), float(v_floor)
        self.path, self.k, self.blame = path, max(1, int(k)), float(blame)
        self.best_n, self.best_mean, self.best_m2 = 0, 0.0, 0.0          # the running record of best-match similarity
        self.rng = np.random.default_rng(int(seed) + 7717)
        self.keys: Optional[np.ndarray] = None
        self.acts = np.zeros(self.cap, dtype=np.int32)
        self.vals = np.zeros(self.cap, dtype=np.float32)
        self.cnts = np.zeros(self.cap, dtype=np.float32)
        self.m2 = np.zeros(self.cap, dtype=np.float32)      # FT-1: the spread behind each merged memory (Welford)
        self.size = 0
        self.head = 0
        self.kmean: Optional[np.ndarray] = None
        self.kn = 0
        self.err_fast: Optional[float] = None
        self.err_base: Optional[float] = None
        self.scored = 0
        self.last_key: List[Optional[np.ndarray]] = [None] * self.n
        self.last_logv: List[Optional[float]] = [None] * self.n
        self.last_est: List[Dict[int, float]] = [{} for _ in range(self.n)]
        # GOV-032 FL-3a: the trusted choice at the last decision of each stream (the action it took, or under its curiosity draw the
        # best remembered action, ties to the lowest index; None when it had no estimate or no trust). Draws no random number, so
        # the fast learner's own decisions are unchanged by it.
        self.last_advice: List[Optional[int]] = [None] * self.n
        self.pending: List[list] = [[] for _ in range(self.n)]
        self.stats = {"decisions": 0, "acted": 0, "estimates": 0, "entries": 0, "merged": 0, "death_writes": 0, "finalized": 0}
        # FL-1 audit: deaths split by who chose the action that led to them (every arm; counters only)
        self.stats.update({"deaths_acted": 0, "deaths_slow": 0})
        self.last_acted: List[bool] = [False] * self.n
        self.rng_act = np.random.default_rng(int(seed) + 9917)          # act="random" only: never touches self.rng
        # FT-1: the situation's action-averaged prediction at each stream's last decision, and the paired error difference
        self._q_base: Optional[float] = None
        self._q_stats: Dict[int, tuple] = {}
        self.last_base: List[Optional[float]] = [None] * self.n
        self.d_mean: Optional[float] = None
        self.d_sq: Optional[float] = None
        # FT-2: frames (uint8) and bodies behind each memory, the encoder the loop lends, and the re-key record
        self.frames: Optional[np.ndarray] = None
        self.props: Optional[np.ndarray] = None
        self.encode = None
        self._since_rekey = 0
        self._rekey_due = False
        self.rekey_cos = -1.0
        if key == "frame" or trust == "situation":
            self.stats.update({"rekeys": 0, "reset_width": 0, "base_missing": 0, "local_pass": 0})
        if path and os.path.exists(path):
            self.load(path)

    # ---- memory -------------------------------------------------------------------------------------------------------------
    def _norm(self, k: np.ndarray) -> np.ndarray:
        c = np.asarray(k, dtype=np.float32) - (self.kmean if self.kmean is not None else 0.0)
        return (c / (np.linalg.norm(c) + 1e-8)).astype(np.float32)

    def _write(self, key: np.ndarray, action: int, value: float, frame=None, prop=None) -> None:
        nk = self._norm(key)
        if self.keys is not None and self.keys.shape[1] != len(nk):    # FT-2: a key of another width cannot share the memory
            self.keys, self.frames, self.props, self.size, self.head = None, None, None, 0, 0
            self.stats["reset_width"] = self.stats.get("reset_width", 0) + 1
        self._since_rekey += 1
        if self.keys is None:
            self.keys = np.zeros((self.cap, len(nk)), dtype=np.float32)
        if self.size:
            same = np.flatnonzero(self.acts[:self.size] == action)
            if len(same):
                sims = self.keys[same] @ nk
                j = int(np.argmax(sims))
                if sims[j] >= self.merge:                 # a near-identical moment: one memory, counted again
                    r = int(same[j])
                    self.cnts[r] += 1.0
                    _d = value - self.vals[r]
                    self.vals[r] += _d / self.cnts[r]
                    self.m2[r] += _d * (value - self.vals[r])
                    self.stats["merged"] += 1
                    return
        r = self.head
        self.keys[r] = nk
        self.acts[r], self.vals[r], self.cnts[r] = int(action), float(value), 1.0
        self.m2[r] = 0.0
        if self.key_mode == "frame" and frame is not None:
            self._store_frame(r, frame, prop)
        self.head = (self.head + 1) % self.cap
        self.size = min(self.size + 1, self.cap)
        self.stats["entries"] += 1

    def estimates(self, key) -> Dict[int, float]:
        """Per action, what followed it in the situations MOST LIKE this one: its k nearest memories, weighted by how close each is
        RELATIVE to the closest memory of all (exp((sim - best) / tau)), the way recall brings back the nearest experiences
        whatever their absolute distance. UNFAMILIAR situations get no estimate: the best match is more than 2 SD below the best
        matches of earlier queries (a running record, learned, not a fixed similarity). (The first form weighted by absolute
        similarity, exp((sim - 1) / tau); in the real trainer almost no memory came that close, so it rarely had an estimate.)"""
        self._q_base = None
        self._q_stats = {}
        if self.size == 0 or key is None:
            return {}
        if self.keys.shape[1] != len(key):          # FT-2: a query from another encoder width finds nothing
            return {}
        sims = self.keys[:self.size] @ self._norm(key)
        best = float(sims.max())
        familiar = True
        if self.best_n >= 50:
            sd = math.sqrt(max(self.best_m2 / (self.best_n - 1), 1e-12))
            familiar = best >= self.best_mean - 2.0 * sd
        self.best_n += 1
        d = best - self.best_mean
        self.best_mean += d / self.best_n
        self.best_m2 += d * (best - self.best_mean)
        if not familiar:
            return {}
        acts = self.acts[:self.size]
        vals = self.vals[:self.size]
        out = {}
        for a in np.unique(acts):
            idx = np.flatnonzero(acts == a)
            top = idx[np.argsort(-sims[idx])[:self.k]]
            w = np.exp((sims[top] - best) / self.tau)
            if float(w.sum()) >= self.support:
                out[int(a)] = float((w * vals[top]).sum() / w.sum())
        if self.trust_mode == "situation" and out:
            # FT-1: per action, the weighted mean, variance and effective count of its k nearest memories (the local test)
            self._q_stats = {}
            for a in np.unique(acts):
                idx = np.flatnonzero(acts == a)
                top = idx[np.argsort(-sims[idx])[:self.k]]
                w = np.exp((sims[top] - best) / self.tau)
                if float(w.sum()) >= self.support:
                    c = self.cnts[top].astype(np.float64)       # a merged memory stands for c outcomes with its own spread
                    wc = w * c
                    mu = float((wc * vals[top]).sum() / wc.sum())
                    within = self.m2[top].astype(np.float64) / np.maximum(c, 1.0)
                    var = float((wc * (within + (vals[top] - mu) ** 2)).sum() / wc.sum())
                    self._q_stats[int(a)] = (mu, var, float(wc.sum() ** 2 / (w * w * c).sum()))
            # the situation's own prediction, whatever the action: the k nearest memories of ANY action, same kernel
            kk = min(self.k, len(sims))
            top = np.argpartition(-sims, kk - 1)[:kk]
            w = np.exp((sims[top] - best) / self.tau)
            if float(w.sum()) >= self.support:
                self._q_base = float((w * vals[top]).sum() / w.sum())
        return out

    # ---- acting -------------------------------------------------------------------------------------------------------------
    def trust_margin(self) -> Optional[float]:
        """FT-1: the paired gain of the per-action prediction over the situation's, in standard errors (None before any)."""
        if self.d_mean is None or self.d_sq is None:
            return None
        var = max(self.d_sq - self.d_mean ** 2, 0.0)
        n_eff = max(1.0, min(float(self.scored), (2.0 - self.rate) / self.rate) / self.H)   # overlapping horizons: window / H
        se = math.sqrt(var / n_eff)
        return self.d_mean / se if se > 0 else (math.inf if self.d_mean > 0 else 0.0)

    def local_ok(self) -> bool:
        """FT-1, per situation: do the remembered actions HERE differ beyond their noise? The best and the worst estimated action
        (each with an effective count of at least 2) are compared with a pooled-variance z, against a Bonferroni-corrected
        threshold over the pairs that could have been compared (`local_alpha`, 0.01: the test runs at every decision, so this is
        the share of decisions a world where no action matters may still be acted on), and a deadly action stands out."""
        st = {a: v for a, v in (self._q_stats or {}).items() if v[2] >= 2.0}
        if len(st) < 2:
            return False
        hi = max(st, key=lambda a: st[a][0])
        lo = min(st, key=lambda a: st[a][0])
        (m1, v1, n1), (m2, v2, n2) = st[hi], st[lo]
        diff = m1 - m2
        if diff <= 0.0:
            return False
        dof = n1 + n2 - 2.0
        pv = ((n1 - 1.0) * v1 * n1 / (n1 - 1.0) + (n2 - 1.0) * v2 * n2 / (n2 - 1.0)) / dof if dof > 0 else 0.0
        se = math.sqrt(max(pv, 0.0) * (1.0 / n1 + 1.0 / n2))
        if se <= 0.0:
            return True
        k = len(st)
        z = NormalDist().inv_cdf(1.0 - self.local_alpha / (2.0 * k * (k - 1) / 2.0))
        # Student's t at the test's degrees of freedom (Cornish-Fisher series; no scipy): with few outcomes the normal value
        # is too generous, and an early false pass condemns an action that is then never tried again (a lock-in)
        crit = (z + (z ** 3 + z) / (4.0 * dof) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96.0 * dof ** 2)
                + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384.0 * dof ** 3))
        return diff / se > crit

    def trusted(self) -> bool:
        if self.trust_mode == "situation":
            # FT-1, globally: the per-action record beats the situation's own average (the margin is reported, not required:
            # the gain sits in rare moments, so a global noise margin never opens in a leg; the local test guards each act)
            return self.scored >= self.min_scored and self.d_mean is not None and self.d_mean > 0.0
        return (self.scored >= self.min_scored and self.err_fast is not None and self.err_base is not None
                and self.err_fast < self.err_base)

    def decide(self, i: int) -> Optional[int]:
        """The fast learner's action for stream i at this decision, or None to leave it to the slow policy."""
        self.stats["decisions"] += 1
        self.last_advice[i] = None
        self.last_acted[i] = False
        self._q_base = None
        est = self.estimates(self.last_key[i]) if self.last_key[i] is not None else {}
        self.last_est[i] = est
        self.last_base[i] = self._q_base
        if not est:
            return None
        self.stats["estimates"] += 1
        if not self.trusted():
            return None
        if self.trust_mode == "situation":
            if not self.local_ok():             # FT-1: the actions here do not differ beyond their noise: the slow policy acts
                return None
            self.stats["local_pass"] = self.stats.get("local_pass", 0) + 1
        fill = (self._q_base if (self.trust_mode == "situation" and self._q_base is not None) else 0.0)
        q = np.full(self.A, fill, dtype=np.float64)
        for a, v in est.items():
            if 0 <= a < self.A:
                q[a] = v
        best = np.flatnonzero(q >= q.max() - 1e-12)
        self.last_advice[i] = int(best[0])
        if self.rng.random() < self.eps:
            return None
        a = int(best[self.rng.integers(len(best))])
        if self.act_mode == "random":           # the falsifier: the same decisions overridden, with no values behind the choice
            a = int(self.rng_act.integers(self.A))
        self.last_advice[i] = a
        self.last_acted[i] = True
        self.stats["acted"] += 1
        return a

    # ---- learning from experience ---------------------------------------------------------------------------------------------
    def _score(self, pred: Optional[float], realized: float, base: Optional[float] = None) -> None:
        if pred is None:
            return
        if self.trust_mode == "situation":
            if base is None:                    # FT-1: no situation reference at that decision: nothing to compare
                self.stats["base_missing"] = self.stats.get("base_missing", 0) + 1
                return
            ef, eb = (realized - pred) ** 2, (realized - base) ** 2
            r = self.rate
            d = eb - ef
            self.err_fast = ef if self.err_fast is None else (1 - r) * self.err_fast + r * ef
            self.err_base = eb if self.err_base is None else (1 - r) * self.err_base + r * eb
            self.d_mean = d if self.d_mean is None else (1 - r) * self.d_mean + r * d
            self.d_sq = d * d if self.d_sq is None else (1 - r) * self.d_sq + r * d * d
            self.scored += 1
            return
        # SQUARED errors: the fast learner predicts a mean, which squared error rewards; with absolute errors "no change" sits at
        # the median of outcomes that are mostly 0 with rare deaths, and a mean predictor could almost never win (the first form,
        # 2026-11-17: error 1.42 against 0.81 in the real trainer)
        ef, eb = (realized - pred) ** 2, realized ** 2
        r = self.rate
        self.err_fast = ef if self.err_fast is None else (1 - r) * self.err_fast + r * ef
        self.err_base = eb if self.err_base is None else (1 - r) * self.err_base + r * eb
        self.scored += 1

    def observe(self, i: int, new_key: Sequence[float], action: Optional[int], logv: Optional[float], died: bool,
                broke: bool, frame=None, prop=None) -> None:
        """After stream i's step: the executed action, the new state's key and log v, and whether the life ended (died) or the
        stream was rewound or healed (broke: the pending outcomes are dropped; nothing is learned across a discontinuity)."""
        k = np.asarray(new_key, dtype=np.float32)
        if self.kmean is not None and self.kmean.shape != k.shape:     # FT-2: another key width restarts the running mean
            self.kmean, self.kn = None, 0
        if self._rekey_due and self.encode is not None:                 # FT-2: a loaded memory is re-keyed with this encoder
            self.rekey()
        if died and action is not None:
            self.stats["deaths_acted" if self.last_acted[i] else "deaths_slow"] += 1
        self.kn += 1
        self.kmean = k.copy() if self.kmean is None else self.kmean + (k - self.kmean) / self.kn
        if broke and not died:
            self.pending[i] = []
        elif action is not None and self.last_key[i] is not None and self.last_logv[i] is not None:
            self.pending[i].append([self.last_key[i], int(action), float(self.last_logv[i]), 0,
                                    self.last_est[i].get(int(action)), self.last_base[i],
                                    getattr(self, "_last_frame", [None] * self.n)[i], getattr(self, "_last_prop", [None] * self.n)[i]])
        keep = []
        for e in self.pending[i]:
            e[3] += 1
            if died:
                # the death's price, fading with distance from it like the event tags of AF-10 (0.8 a step): the action just
                # before carries it fully, one 15 steps earlier a few per cent (the first form blamed all 16 equally, which
                # spread death values over safe situations)
                v = (self.v_floor - e[2]) * (self.blame ** (e[3] - 1))
                self.stats["death_writes"] += 1
            elif logv is not None and e[3] >= self.H:
                v = float(logv) - e[2]
            else:
                keep.append(e)
                continue
            self._score(e[4], v, e[5])
            self._write(e[0], e[1], v, e[6], e[7])
            self.stats["finalized"] += 1
        self.pending[i] = [] if died else keep
        self.last_key[i] = k
        self.last_logv[i] = None if logv is None else float(logv)
        self.last_est[i] = {}
        self.last_base[i] = None
        if self.key_mode == "frame":
            if not hasattr(self, "_last_frame"):
                self._last_frame, self._last_prop = [None] * self.n, [None] * self.n
            self._last_frame[i] = None if frame is None else np.asarray(frame, dtype=np.uint8)
            self._last_prop[i] = None if prop is None else np.asarray(prop, dtype=np.float32)
            if self.encode is not None and self._since_rekey >= self.rekey_every:
                self.rekey()

    # ---- FT-2: frames behind the memories, and re-keying ------------------------------------------------------------------------
    def _store_frame(self, r: int, frame, prop) -> None:
        f = np.asarray(frame, dtype=np.uint8)
        if self.frames is None or self.frames.shape[1:] != f.shape:
            self.frames = np.zeros((min(self.cap, 4096),) + f.shape, dtype=np.uint8)
            self.props = None
        if r >= len(self.frames):
            grown = np.zeros((min(self.cap, max(r + 1, 2 * len(self.frames))),) + f.shape, dtype=np.uint8)
            grown[:len(self.frames)] = self.frames
            self.frames = grown
            if self.props is not None:
                gp = np.zeros((len(grown), self.props.shape[1]), dtype=np.float32)
                gp[:len(self.props)] = self.props
                self.props = gp
        self.frames[r] = f
        if prop is not None:
            p = np.asarray(prop, dtype=np.float32).reshape(-1)
            if self.props is None or self.props.shape[1] != len(p):
                self.props = np.zeros((len(self.frames), len(p)), dtype=np.float32)
            self.props[r] = p

    def rekey(self) -> None:
        """FT-2: every memory's key recomputed from its frame with the encoder as it is NOW; the centring mean and the familiarity
        record restart from the re-keyed memory. `rekey_cos` = mean cosine between each memory's old and new key (1 = no drift)."""
        self._rekey_due = False
        self._since_rekey = 0
        n = self.size
        if n == 0 or self.frames is None or self.encode is None or len(self.frames) < n:
            return
        raw = np.concatenate([np.asarray(self.encode(self.frames[a:min(a + 256, n)],
                                                     None if self.props is None else self.props[a:min(a + 256, n)]),
                                         dtype=np.float32).reshape(min(256, n - a), -1) for a in range(0, n, 256)])
        km = raw.mean(0)
        c = raw - km
        new = (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
        if self.keys is not None and self.keys.shape[1] == new.shape[1]:
            self.rekey_cos = float(np.mean(np.sum(new * self.keys[:n], axis=1)))
            self.keys[:n] = new
        else:
            self.keys = np.zeros((self.cap, new.shape[1]), dtype=np.float32)
            self.keys[:n] = new
            self.rekey_cos = -1.0
        self.kmean, self.kn = km.astype(np.float32), n
        self.best_n, self.best_mean, self.best_m2 = 0, 0.0, 0.0
        self.stats["rekeys"] = self.stats.get("rekeys", 0) + 1

    # ---- persistence ----------------------------------------------------------------------------------------------------------
    def save(self, path: Optional[str] = None) -> None:
        p = path or self.path
        if not p or self.keys is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
        tmp = p + ".tmp.npz"
        np.savez(tmp, keys=self.keys[:self.size], acts=self.acts[:self.size], vals=self.vals[:self.size],
                 cnts=self.cnts[:self.size], head=self.head, kmean=self.kmean if self.kmean is not None else np.zeros(0),
                 kn=self.kn, trust=np.asarray([np.nan if self.err_fast is None else self.err_fast,
                                               np.nan if self.err_base is None else self.err_base, self.scored], dtype=np.float64),
                 best=np.asarray([self.best_n, self.best_mean, self.best_m2], dtype=np.float64),
                 m2=self.m2[:self.size],
                 trust2=np.asarray([np.nan if self.d_mean is None else self.d_mean,
                                    np.nan if self.d_sq is None else self.d_sq], dtype=np.float64),
                 frames=(self.frames[:self.size] if (self.key_mode == "frame" and self.frames is not None
                                                     and len(self.frames) >= self.size) else np.zeros(0, dtype=np.uint8)),
                 props=(self.props[:self.size] if (self.key_mode == "frame" and self.props is not None
                                                   and len(self.props) >= self.size) else np.zeros(0, dtype=np.float32)))
        os.replace(tmp, p)

    def load(self, path: str) -> None:
        d = np.load(path)
        n = len(d["acts"])
        if n:
            self.cap = max(self.cap, n)
            self.keys = np.zeros((self.cap, d["keys"].shape[1]), dtype=np.float32)
            self.acts = np.zeros(self.cap, dtype=np.int32)
            self.vals = np.zeros(self.cap, dtype=np.float32)
            self.cnts = np.zeros(self.cap, dtype=np.float32)
            self.m2 = np.zeros(self.cap, dtype=np.float32)
            if "m2" in d.files and len(d["m2"]) == n:
                self.m2[:n] = d["m2"]
            self.keys[:n] = d["keys"]
            self.acts[:n], self.vals[:n], self.cnts[:n] = d["acts"], d["vals"], d["cnts"]
        self.size, self.head = n, int(d["head"]) % self.cap
        self.kmean = d["kmean"] if d["kmean"].size else None
        self.kn = int(d["kn"])
        ef, eb, sc = d["trust"].tolist()
        self.err_fast = None if math.isnan(ef) else ef
        self.err_base = None if math.isnan(eb) else eb
        self.scored = int(sc)
        if "best" in d.files:                      # the familiarity record travels with the memory
            bn, bm, b2 = d["best"].tolist()
            self.best_n, self.best_mean, self.best_m2 = int(bn), float(bm), float(b2)
        if "trust2" in d.files:                    # FT-1: the paired error difference travels with the trust record
            dm, dq = d["trust2"].tolist()
            self.d_mean = None if math.isnan(dm) else dm
            self.d_sq = None if math.isnan(dq) else dq
        if self.key_mode == "frame" and n:
            fr = d["frames"] if "frames" in d.files else np.zeros(0)
            if fr.ndim < 2 or len(fr) != n:        # memories without their frames cannot be re-keyed: start empty
                self.keys, self.size, self.head, self.kmean, self.kn = None, 0, 0, None, 0
                self.stats["reset_width"] = self.stats.get("reset_width", 0) + 1
            else:
                self.frames = np.zeros((self.cap,) + fr.shape[1:], dtype=np.uint8)
                self.frames[:n] = fr
                pr = d["props"] if "props" in d.files else np.zeros(0)
                if pr.ndim == 2 and len(pr) == n:
                    self.props = np.zeros((self.cap, pr.shape[1]), dtype=np.float32)
                    self.props[:n] = pr
                self._rekey_due = True

    def summary(self) -> Dict[str, float]:
        out = {k: float(v) for k, v in self.stats.items()}
        out.update({"memories": float(self.size), "scored": float(self.scored), "trusted": float(self.trusted()),
                    "err_fast": -1.0 if self.err_fast is None else float(self.err_fast),
                    "err_base": -1.0 if self.err_base is None else float(self.err_base)})
        if self.trust_mode == "situation":
            m = self.trust_margin()
            out["trust_margin"] = -1.0 if m is None else float(min(m, 1e6))
        if self.key_mode == "frame":
            out["rekey_cos"] = float(self.rekey_cos)
        return out
