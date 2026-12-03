"""IMP-50, the learned replay mix, smallest version (GOV-033; owner 2026-11-30: "go with the small IMP-50, build it").

The world-model trainer picks MEM-1's new-data share (GOV-025) for each training block from a few levels, instead of a
hand-set fraction, and learns which level buys the most held-out improvement. It selects DATA for the world model only:
nothing here enters the policy's income (it is not a reward), and no source is defined by a game name.

    world_model.replay_mix: {mode: fixed | bandit | bandit_shuffled, levels: [0.0, 0.25, 0.5, 0.75],
                             explore: 0.1, min_share: 0.05, window_rows: 256}

`fixed` (the default) = this module is never built and sampling is byte-identical to today.

The rule, per block:
  * before the block, `choose()` picks a level: every level once first (seeded random order), then a draw from
    p = (1 - explore) * softmax(mean_gain / scale) + explore / K, floored at min_share by water-filling (sums to 1);
  * after the block, `observe(level, before, after)` records gain = log(before / after) of the held-out loss on the newest
    window (the SAME window before and after: the loop reads it once per block) (a log ratio, so a level tried late in a leg, when every drop is smaller, is not penalised for that).
`scale` is the spread of all gains seen so far, so the rule has no unit to tune.

Escape from a latch (CLAUDE.md section 4, "guard becomes latch"): no level's probability can fall below min_share, so a level
written off on early noise is always retried. `bandit_shuffled` is the falsifier (GOV-033 P-TM-6): it plays the same rule
but credits each observed gain to a level drawn at random, so any gain it shows comes from mixing, not from the record.

The outcome window must be one training cannot draw from, or picking "more newest rows" would lower its own score by
construction: the loop refuses bandit modes unless world_model.heldout_reserve is an integer (GOV-029 IP-2).
Standard library only; no torch.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence

MODES = ("fixed", "bandit", "bandit_shuffled")


class ReplayMixBandit:
    """A softmax bandit over MEM-1 share levels with a probability floor. Pure bookkeeping; the loop does the I/O."""

    def __init__(self, levels: Sequence[float] = (0.0, 0.25, 0.5, 0.75), explore: float = 0.1,
                 min_share: float = 0.05, mode: str = "bandit", seed: int = 0):
        if mode not in ("bandit", "bandit_shuffled"):
            raise ValueError(f"replay_mix mode must be bandit or bandit_shuffled to build a bandit, not {mode!r}")
        self.levels: List[float] = [float(x) for x in levels]
        if len(self.levels) < 2 or any(not 0.0 <= x < 1.0 for x in self.levels):
            raise ValueError("replay_mix.levels needs at least two shares, each in [0, 1)")
        k = len(self.levels)
        if not 0.0 <= float(explore) <= 1.0:
            raise ValueError("replay_mix.explore must be in [0, 1]")
        if not 0.0 <= float(min_share) * k <= 1.0:
            raise ValueError("replay_mix.min_share x number of levels must be at most 1")
        self.explore = float(explore)
        self.min_share = float(min_share)
        self.mode = mode
        self._rng = random.Random(int(seed))
        self.n = [0] * k               # blocks whose gain was CREDITED to each level
        self.picked = [0] * k          # blocks each level was actually played
        self.sum = [0.0] * k           # sum of credited gains
        self._all: List[float] = []    # every gain seen (for the scale)
        self.skipped = 0               # blocks with no usable before/after reading
        self._first = list(range(k))   # the first round, played in a seeded random order
        self._rng.shuffle(self._first)

    # ---- the rule ----------------------------------------------------------------------------------------------------
    def probabilities(self) -> List[float]:
        k = len(self.levels)
        if min(self.n) == 0:           # not every level has a credited reading yet: uniform
            return [1.0 / k] * k
        means = [s / c for s, c in zip(self.sum, self.n)]
        scale = _spread(self._all) or 1.0
        top = max(means)
        w = [math.exp((m - top) / scale) for m in means]
        z = sum(w)
        p = [(1.0 - self.explore) * x / z + self.explore / k for x in w]
        return _floor(p, self.min_share)                 # the floor: no level can be starved (the escape)

    def choose(self) -> int:
        """The level index to play this block: each level once first, in an order shuffled by the seed (a fixed order would
        give the first level the early, fastest-falling loss: review 2026-11-30), then a draw from probabilities()."""
        if self._first:
            i = self._first.pop()
            self.picked[i] += 1
            return i
        p = self.probabilities()
        r, acc = self._rng.random(), 0.0
        i = len(p) - 1
        for j, x in enumerate(p):
            acc += x
            if r < acc:
                i = j
                break
        self.picked[i] += 1
        return i

    def observe(self, idx: int, before: Optional[float], after: Optional[float]) -> Optional[float]:
        """Record the block's gain log(before / after). Returns the gain, or None when the reading is unusable (then nothing
        is credited, and `skipped` counts it). In bandit_shuffled the gain is credited to a random level (the falsifier)."""
        if (before is None or after is None or not math.isfinite(before) or not math.isfinite(after)
                or before <= 0.0 or after <= 0.0):
            self.skipped += 1
            return None
        g = math.log(before / after)
        j = self._rng.randrange(len(self.levels)) if self.mode == "bandit_shuffled" else int(idx)
        self.n[j] += 1
        self.sum[j] += g
        self._all.append(g)
        return g

    # ---- the effect counter --------------------------------------------------------------------------------------------
    def stats(self) -> Dict[str, object]:
        p = self.probabilities()
        return {"mode": self.mode, "levels": list(self.levels), "picked": list(self.picked), "credited": list(self.n),
                "mean_gain": [round(s / c, 6) if c else None for s, c in zip(self.sum, self.n)],
                "p": [round(x, 4) for x in p], "skipped": self.skipped, "blocks": sum(self.picked),
                "levels_used": sum(1 for c in self.picked if c > 0)}

    def report_line(self, asked: int = 0, drawn: int = 0) -> str:
        s = self.stats()
        fmt = lambda xs: "/".join("-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x)) for x in xs)
        return (f"  replay/mix: mode={s['mode']} blocks={s['blocks']} levels_used={s['levels_used']} "
                f"levels={fmt(s['levels'])} picked={fmt(s['picked'])} credited={fmt(s['credited'])} "
                f"mean_gain={fmt(s['mean_gain'])} p={fmt(s['p'])} skipped={s['skipped']} "
                f"nds_asked={asked} nds_drawn={drawn} drawn_over_asked={(drawn / asked) if asked else 0.0:.3f}")


def _floor(p: Sequence[float], m: float) -> List[float]:
    """Probabilities summing to 1 with every entry >= m, by water-filling: entries below m are pinned at m and the rest are
    scaled to share what is left, repeated until none falls below (clip-then-renormalise does NOT hold the floor: the
    renormalisation pushes a clipped entry back under it; review 2026-11-30 measured 0.0491 against 0.05)."""
    p = [float(x) for x in p]
    pinned = [False] * len(p)
    while True:
        free = [i for i in range(len(p)) if not pinned[i]]
        room = 1.0 - m * (len(p) - len(free))
        tot = sum(p[i] for i in free)
        q = list(p)
        for i in range(len(p)):
            q[i] = m if pinned[i] else (p[i] * room / tot if tot > 0 else room / max(1, len(free)))
        low = [i for i in free if q[i] < m - 1e-15]
        if not low:
            return q
        for i in low:
            pinned[i] = True


def _spread(xs: Sequence[float]) -> float:
    """Population standard deviation; 0 for fewer than two values."""
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def build(cfg: Optional[dict], seed: int = 0) -> Optional[ReplayMixBandit]:
    """None for a missing config or mode `fixed` (nothing built, nothing changes); else the bandit."""
    cfg = dict(cfg or {})
    mode = str(cfg.get("mode", "fixed"))
    if mode not in MODES:
        raise ValueError(f"world_model.replay_mix.mode must be one of {MODES}, not {mode!r}")
    if mode == "fixed":
        return None
    return ReplayMixBandit(levels=cfg.get("levels", (0.0, 0.25, 0.5, 0.75)), explore=cfg.get("explore", 0.1),
                           min_share=cfg.get("min_share", 0.05), mode=mode, seed=seed)
