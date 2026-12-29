"""The learnable-surprise drive on WM2's own error (GOV-037 C-8; ASS-047 B-1; owner 2026-12-16: "learnable surprise" is
approved; owner 2026-12-22: "go ahead and fix the reset problem and the curiosity reward").

    pay = how much better WM2 predicts THIS moment than an older copy of itself did

Both copies predict the same transition, so whatever neither can predict (noise) cancels, and whatever both already
predict (a mastered view) gives nothing. Only what WM2 has recently learned pays, and only until the older copy has
learned it too. The idea is published as gamma-progress (Kim et al. 2020, "Active World Model Learning with Progress
Curiosity"), built there to reproduce how infants look.

Why it replaces the bucketed gate (`learning_progress.py`): that one needs the agent to come back to the same view 4 to 30
times and then runs a significance test on a handful of errors. It pays fast learning at 0 % (GOV-024 7.10) and paid
0.10 % of scored visits over every surviving run (ASS-047 3.1). Here one transition is enough.

Rules it keeps (GOV-037 C-8, CLAUDE.md section 4):
  * the error itself is never paid (the noisy-TV trap), and nothing is multiplied by agency;
  * the gain is weighed by its SIZE (`unit="typical"`): d / WM2's typical error over everything it has met since the start.
    The first form, d / max(old, now) (`unit="relative"`, kept for comparison), paid 0.19 for a picture already mastered,
    because a tiny gain on a tiny error is a large percentage (ASS-047 5.1, 2026-12-22);
  * the pay is ANTISYMMETRIC in the two copies. Two copies that know equally much earn zero ON AVERAGE.
    Clipping at zero would turn every coin flip on noise into a wage, so a loss (forgetting) is a small negative, unclipped;
  * the older copy is a SNAPSHOT, not a running average: averaged weights predict better than any single step of the same
    training, so an average would read as "you got worse" everywhere on a mastered world;
  * no latch: with no training there is no new snapshot and the pay is 0; it resumes with the next training steps;
  * a restart costs no knowledge: the older copy starts as a copy of the restored WM2, and pays again once WM2 learns.
"""
from __future__ import annotations

import copy
from typing import Dict, Optional

import torch


class WMProgress:
    """`lag` training updates between snapshots: the older copy is between `lag` and 2 x `lag` updates behind WM2."""

    def __init__(self, lag: int = 500, warmup: int = 8, dead_zone: float = 0.02, floor: float = 1e-5,
                 unit: str = "typical"):
        if int(lag) < 1 or int(warmup) < 1 or not 0.0 <= float(dead_zone) < 1.0 or not float(floor) > 0.0:
            raise ValueError("wm_progress: need lag >= 1, warmup >= 1, 0 <= dead_zone < 1, floor > 0")
        if unit not in ("typical", "relative"):
            raise ValueError(f"wm_progress.unit must be typical|relative, got {unit!r}")
        self.unit, self._err_sum, self._err_n = unit, 0.0, 0      # the typical error over every transition scored so far
        self.lag, self.warmup, self.dead_zone, self.floor = int(lag), int(warmup), float(dead_zone), float(floor)
        self._mid = self._old = None              # WM2 cores: one snapshot ago, two snapshots ago
        self._mid_at: Optional[int] = None
        self._state: Optional[Dict[str, torch.Tensor]] = None
        self._age: Optional[torch.Tensor] = None  # frames the older copy has seen of this row's current world
        self.last_rel: Optional[torch.Tensor] = None
        self.last_scored: Optional[torch.Tensor] = None
        self.stats = {"scored": 0, "paid_up": 0, "paid_down": 0, "sum_pay": 0.0, "swaps": 0, "warming": 0}

    @staticmethod
    def _freeze(core):
        c = copy.deepcopy(core).eval()
        for p in c.parameters():
            p.requires_grad_(False)
            p.grad = None
        return c

    def sync(self, core, updates: int) -> None:
        """Take a snapshot when WM2 has trained `lag` updates since the last one. Call under the world model's lock."""
        updates = int(updates)
        if self._mid is None or updates < self._mid_at:           # first call, or the counter restarted (a new process)
            self._mid = self._freeze(core)
            self._old, self._mid_at, self._state = self._mid, updates, None
        elif updates - self._mid_at >= self.lag:
            self._old, self._mid, self._mid_at = self._mid, self._freeze(core), updates
            self._state = None                                    # the older copy's slots belong to its own encoder
            self.stats["swaps"] += 1

    def reset(self) -> None:
        """Every stream starts a new world (a fleet reset): the older copy forgets what it was watching."""
        self._state = None

    @torch.no_grad()
    def pay(self, wm, err_now: torch.Tensor, action: torch.Tensor, next_obs: torch.Tensor,
            valid: Optional[torch.Tensor] = None, body: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(n,) signed progress in (-1, 1) for this step's transition. `err_now` is WM2's own surprise at it
        (`get_prediction_error`); `valid` False marks a row whose previous frame belongs to another world. `body` is what WM2 felt with that
        frame: with wm2.scene_token on, a copy that felt nothing would be paid for another past, not for having learned."""
        n, dev = len(next_obs), next_obs.device
        core = self._old
        if self._state is None or len(self._age) != n:
            self._state, self._age = core.initial_state(n, dev), torch.zeros(n, dtype=torch.long, device=dev)
        action = action.float()
        if valid is not None and not bool(valid.all()):
            bad = ~valid.bool()
            fresh = core.initial_state(n, dev)
            self._state = {k: torch.where(bad[:, None], fresh[k], v) for k, v in self._state.items()}
            self._age = torch.where(bad, torch.zeros_like(self._age), self._age)
            action = torch.where(bad[:, None], torch.zeros_like(action), action)
        x64, tgt = wm._frames(next_obs)
        parts = [core.features(x64).flatten(1), tgt.flatten(1)]
        if core.proprio_dim > 0:                                  # only the scene state h reads it; the slots never do
            parts.append(x64.new_zeros(n, core.proprio_dim) if body is None else body[:, :core.proprio_dim].to(x64.dtype))
        self._state, info = core.observe_step(self._state, action, torch.cat(parts, -1))
        old, now = info["surprise"], err_now.to(info["surprise"].dtype)
        rel = (old - now) / (torch.maximum(old, now) + self.floor)
        rel = torch.where(rel.abs() < self.dead_zone, torch.zeros_like(rel), rel)
        ready = self._age >= self.warmup
        both = (old + now) / 2                                    # both copies count, so swapping them only flips the sign
        seen = ready & torch.isfinite(both)
        self._err_sum += float(both[seen].sum())
        self._err_n += int(seen.sum())
        if self.unit == "typical" and self._err_n:
            size = ((old - now) / (self._err_sum / self._err_n + self.floor)).clamp(-1.0, 1.0)
            rel = torch.where(rel == 0, rel, size)                # the dead zone stays relative: noise wobbles in percent
        self._age = self._age + 1
        same = self._old is self._mid                             # no snapshot of a DIFFERENT age yet: nothing to compare
        out = torch.where(ready & torch.isfinite(rel), rel, torch.zeros_like(rel)) * (0.0 if same else 1.0)
        self.last_rel, self.last_scored = out, ready & (not same)     # which of these zeros are readings and which are "cannot say"
        s = self.stats
        s["scored"] += int(ready.sum()) * int(not same)
        s["warming"] += int((~ready).sum())
        s["paid_up"] += int((out > 0).sum())
        s["paid_down"] += int((out < 0).sum())
        s["sum_pay"] += float(out.sum())
        return out

    def lines(self) -> list:
        s = self.stats
        return [f"  wm_progress: scored={s['scored']} up={s['paid_up']} down={s['paid_down']} "
                f"mean={s['sum_pay'] / max(1, s['scored']):+.4f} swaps={s['swaps']} warming={s['warming']}"]


def from_config(cur_cfg, wm_kind: str) -> Optional[WMProgress]:
    """`curiosity.wm_progress.enabled` (default off). Refused without WM2: the RSSM's error is not this quantity."""
    c = dict((cur_cfg or {}).get("wm_progress") or {})
    if not c.pop("enabled", False):
        return None
    if wm_kind != "wm2":
        raise ValueError("curiosity.wm_progress needs world_model.kind wm2 (it compares two copies of WM2)")
    return WMProgress(**c)
