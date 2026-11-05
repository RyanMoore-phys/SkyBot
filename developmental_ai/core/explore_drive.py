"""The explore drive: when interest falls, or imagination spikes, act closer to random for a while (RES-015 IMP-41, IMP-42; owner 2026-11-02).

The owner's picture: stuck in a room, a person's interest in the room falls, and they do not give up; they get curious about how to
get out and start trying things. And when something surprising happens, curiosity rises and they poke at it. Two triggers, one
action: a mixture of the policy with a held random action,

    mu(a) = (1 - eps) * pi(a) + eps * [a == held],     held drawn uniformly over the primitive actions, kept for a geometric
                                                       number of decisions (mean `hold_mean`): "pick a direction and try it",
                                                       temporally extended exploration (Dabney et al., 2020), not dithering.

  boredom   interest = this stream's novelty pay per decision. A short running mean far below the long one (ratio < `ratio`) means
            nothing new is coming in. Boredom then RISES by 1/`ramp` a decision, so the longer the agent is stuck the closer it acts
            to random (eps = eps_max x boredom), and decays by `decay` a decision once novelty returns. It does not latch: it falls
            on its own as soon as the short mean recovers (CLAUDE.md section 4.1).
  surprise  the stream's imagination bonus, a probe every few seconds, against its own running mean and spread: a probe more than
            `z` standard deviations above starts a burst of `burst` decisions at eps_max.

What is NOT done, on purpose: the reward is never raised during a burst. Paying more while surprised would teach the policy to seek
surprise for its own sake (the noisy-TV trap); the drive changes what the agent TRIES, and what it finds is paid by the same rule as
always. PPO sees the policy's own log-probability, so its trust region is unchanged, and a truncated importance weight
min(1, pi(a) / mu(a)) on each row (policy/actor_critic.py) corrects for actions the policy itself would rarely have chosen.

UNIVERSAL (CLAUDE.md section 1): the inputs are the agent's own novelty pay and its own imagination bonus, which exist identically in
every game; the output goes through the one `select_action` every game's decisions use; nothing here knows which game is running.

CONTROL, `trigger: shifted`: the same rule computed in shadow, and the arm acts on the shadow's eps from `shift` decisions earlier
(`shift` drawn once per stream in [shift_min, shift_max]). Same amount and shape of randomness, timing unrelated to the state, so a
difference between `act` and `shifted` is the trigger's doing and not just more randomness.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

MODES = ("off", "boredom", "surprise")
TRIGGERS = ("act", "shifted")


class ExploreDrive:
    def __init__(self, n_actions: int, mode: str = "off", trigger: str = "act", eps_max: float = 0.9, hold_mean: float = 4.0,
                 short: int = 30, long: int = 600, ratio: float = 0.5, ramp: int = 60, decay: float = 0.9, warmup: int = 300,
                 z: float = 2.5, burst: int = 12, probe_ema: float = 0.98, probe_warmup: int = 20,
                 shift_min: int = 300, shift_max: int = 900, seed: int = 0):
        if mode not in MODES or trigger not in TRIGGERS:
            raise ValueError(f"explore: mode must be one of {MODES} and trigger one of {TRIGGERS}, got {mode!r}, {trigger!r}")
        if not (0.0 < eps_max <= 1.0) or int(n_actions) < 1:
            raise ValueError(f"explore: need 0 < eps_max <= 1 and n_actions >= 1, got {eps_max}, {n_actions}")
        self.n_actions, self.mode, self.trigger, self.eps_max, self.hold_mean = int(n_actions), mode, trigger, float(eps_max), float(hold_mean)
        self.short, self.long, self.ratio, self.ramp, self.decay, self.warmup = int(short), int(long), float(ratio), int(ramp), float(decay), int(warmup)
        self.z, self.burst, self.probe_ema, self.probe_warmup = float(z), int(burst), float(probe_ema), int(probe_warmup)
        self.shift_min, self.shift_max = int(shift_min), int(shift_max)
        self.rng = np.random.default_rng(int(seed) + 20261102)
        self.st: Dict[int, Dict[str, Any]] = {}
        self._tel_reset()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def _tel_reset(self) -> None:
        self.tel = {"decisions": 0, "explored": 0, "eps_sum": 0.0, "shadow_sum": 0.0, "starts": 0, "spikes": 0, "probes": 0, "life_ends": 0}

    def _s(self, e: int) -> Dict[str, Any]:
        s = self.st.get(int(e))
        if s is None:
            shift = int(self.rng.integers(self.shift_min, self.shift_max + 1))
            s = self.st[int(e)] = {"s": 0.0, "l": 0.0, "c": 0, "B": 0.0, "burst": 0, "pm": 0.0, "pv": 0.0, "pn": 0,
                                   "hold": 0, "held": None, "prev": 0.0, "shift": shift, "buf": deque(maxlen=shift + 1)}
        return s

    def observe_interest(self, e: int, pay: float) -> None:
        """This stream's novelty pay for the decision just made (0 when nothing was paid)."""
        s = self._s(e)
        p = float(pay)
        s["s"] += (p - s["s"]) / self.short
        s["l"] += (p - s["l"]) / self.long
        s["c"] += 1

    def observe_imagination(self, e: int, value: float) -> None:
        """One imagination probe of this stream. Judged against the stream's own history BEFORE it joins it."""
        s = self._s(e)
        v = float(value)
        self.tel["probes"] += 1
        if s["pn"] >= self.probe_warmup and s["pv"] > 1e-12 and (v - s["pm"]) / s["pv"] ** 0.5 > self.z:
            s["burst"] = self.burst
            self.tel["spikes"] += 1
        if s["pn"] == 0:
            s["pm"], s["pv"] = v, 0.0
        else:
            d = v - s["pm"]
            s["pm"] += (1.0 - self.probe_ema) * d
            s["pv"] = self.probe_ema * s["pv"] + (1.0 - self.probe_ema) * d * d
        s["pn"] += 1

    def life_end(self, e: int) -> None:
        """A new life starts calm: boredom, a burst and a held action end with the life. The running means are the agent's, and stay."""
        s = self._s(e)
        s["B"], s["burst"], s["hold"], s["held"] = 0.0, 0, 0, None
        self.tel["life_ends"] += 1

    def _shadow(self, s: Dict[str, Any]) -> float:
        """The rule's eps for this decision; advances its state once."""
        if self.mode == "boredom":
            stuck = s["c"] >= self.warmup and s["l"] > 1e-12 and s["s"] < self.ratio * s["l"]
            s["B"] = min(1.0, s["B"] + 1.0 / self.ramp) if stuck else (s["B"] * self.decay if s["B"] > 1e-3 else 0.0)
            return self.eps_max * s["B"]
        if s["burst"] > 0:
            s["burst"] -= 1
            return self.eps_max
        return 0.0

    def decide(self, e: int) -> Tuple[float, Optional[int]]:
        """Call once per decision of stream `e`, just before it acts: (eps, held action) for `select_action(explore=...)`."""
        if not self.enabled:
            return 0.0, None
        s = self._s(e)
        sh = self._shadow(s)
        if self.trigger == "act":
            eps = sh
        else:
            s["buf"].append(sh)
            eps = s["buf"][0] if len(s["buf"]) == s["buf"].maxlen else 0.0
        if eps > 0.0:
            if s["hold"] <= 0 or s["held"] is None:
                s["held"] = int(self.rng.integers(self.n_actions))
                s["hold"] = int(self.rng.geometric(1.0 / max(1.0, self.hold_mean)))
            s["hold"] -= 1
            self.tel["explored"] += 1
            self.tel["starts"] += int(s["prev"] <= 0.0)
        else:
            s["hold"], s["held"] = 0, None
        s["prev"] = eps
        self.tel["decisions"] += 1
        self.tel["eps_sum"] += eps
        self.tel["shadow_sum"] += sh
        return (eps, s["held"]) if eps > 0.0 else (0.0, None)

    def summary(self) -> Dict[str, float]:
        """Since the last call, for the segment log line; resets the counters."""
        t = self.tel
        n = max(1, t["decisions"])
        out = {"decisions": float(t["decisions"]), "explored_frac": t["explored"] / n, "eps_mean": t["eps_sum"] / n,
               "shadow_eps_mean": t["shadow_sum"] / n, "starts": float(t["starts"]), "spikes": float(t["spikes"]),
               "probes": float(t["probes"]), "life_ends": float(t["life_ends"])}
        self._tel_reset()
        return out
