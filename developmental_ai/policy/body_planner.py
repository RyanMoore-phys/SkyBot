"""Acting by imagining, in SkyBot's own loop (GOV-038 3.8; owner 2026-12-23: "go ahead and build imagining first into the main brain").

What P-A2 proved on a frozen model (GOV-038 3.1.7), now lived: `body_planner.enabled` (default OFF) lets a body with joints choose its
movements inside WM2 instead of from the policy head.
  1. newborn   it moves at random, each movement held for a few moments (`birth` decisions, all streams together);
  2. feels     a small reader learns, all its life, to tell from WM2's slots what its own body feels (its own sight against its own
               body sense: nothing is given). It learns from the clips WM2 is replaying, as WM2 sees them NOW: slots kept from earlier
               were seen with other eyes, because WM2 is learning too (GOV-038 3.8.1);
  3. chooses   a posture it has FELT before becomes the goal. One goal in five is instead a stretch of random movement, for good, so
               no movement is ever closed off;
  4. imagines  one held movement is searched for (the cross-entropy method) whose imagined feeling comes closest to the goal, again at
               every decision.
No reward, target or distance enters. A TOLD goal (a feeling handed over by the evaluator, `info["told_goal"]`) is an exam on throwaway
brains: it says how well SkyBot reaches when asked, and never exists in the continuing brain's world.

`body_planner.touch` (default -1 = off; GOV-038 3.9): the column of the body sense that says "my hand is touching something". A second small
reader learns, from the same clips, what a touch LOOKS like, and an exam can then ask for "touch" instead of a posture: nobody says where
the thing is; SkyBot has to see it, and it imagines which held movement would end in the feeling of touching.

The policy head does not act while this does, so its rows are not stored: PPO may only learn from what it chose itself.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

HOLD = (3, 12)                            # a random movement is held this many decisions (P-A's babbling)
SETTLE = 3                                # first moments of an episode the reader does not learn from


class SlotReader(nn.Module):
    """Order-free over slots: each slot votes, a learned weight says how much its vote counts. Slots [.., K, D] -> feeling."""

    def __init__(self, slot_dim: int = 64, feel: int = 4):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(slot_dim), nn.Linear(slot_dim, 128), nn.SiLU(), nn.Linear(128, 129))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, feel))

    def forward(self, z):
        v = self.f(z)
        return self.out((torch.softmax(v[..., 128:], -2) * v[..., :128]).sum(-2))


@torch.no_grad()
def plan_held(core, reader, state, goal, mu, rng, candidates=128, elite=16, iters=3, horizon=8, init_std=0.6):
    """One held action per row [N, A]: the cross-entropy method on imagined feeling. `core` is WM2's `rssm`."""
    dev, (n, A) = goal.device, mu.shape
    sd = np.full((n, A), init_std)
    st0 = {k: v.repeat_interleave(candidates, 0) for k, v in state.items()}
    g = goal.repeat_interleave(candidates, 0)
    for _ in range(iters):
        a = np.clip(mu[:, None] + sd[:, None] * rng.standard_normal((1, candidates, A)), -1, 1)
        act = torch.as_tensor(a.reshape(-1, A), dtype=torch.float32, device=dev)
        st, cost = st0, torch.zeros(n * candidates, device=dev)
        for t in range(horizon):
            st = core.imagine_step(st, act)
            if t >= horizon // 2:
                cost = cost + ((reader(core.slots_of(st)) - g) ** 2).mean(-1)
        best = torch.argsort(cost.view(n, candidates), 1)[:, :elite].cpu().numpy()
        top = np.take_along_axis(a, best[..., None], 1)
        mu, sd = top.mean(1), top.std(1) + 0.05
    return mu


def angle_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Mean joint-angle difference (rad) between feelings [.., 2J] laid out as cos of every joint, then sin."""
    J = a.shape[-1] // 2
    d = np.arctan2(a[..., J:], a[..., :J]) - np.arctan2(b[..., J:], b[..., :J])
    return np.abs(np.arctan2(np.sin(d), np.cos(d))).mean(-1)


class TouchCost(nn.Module):
    """plan_held minimises (read - goal)^2; read as the root of -log p(touch), with goal 0, that is -log p(touch)."""

    def __init__(self, skin: nn.Module):
        super().__init__()
        self.skin = skin

    def forward(self, z):
        return nn.functional.softplus(-self.skin(z)).sqrt()


def rank_score(score, hit):
    """How often a moment with a touch is read as more touch-like than one without. Not 0.5 for a brain that cannot see the
    thing: some postures touch more often (about 0.79 from the hand's place alone in the reach world). None without both kinds."""
    score, hit = np.asarray(score, float), np.asarray(hit, bool)
    p, n = int(hit.sum()), int((~hit).sum())
    if not p or not n:
        return None
    rank = np.empty(len(score))
    rank[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    return float((rank[hit].sum() - p * (p + 1) / 2) / (p * n))


class BodyPlanner:
    def __init__(self, action_dim: int, n: int, device, slot_dim: int = 64, seed: int = 0, feel: int = 4, birth: int = 2000,
                 goal_steps: int = 25, explore: float = 0.2, candidates: int = 128, iters: int = 3, horizon: int = 8,
                 memory: int = 16384, recent: int = 4096, learn_steps: int = 4, lr: float = 1e-3, touch: int = -1, enabled: bool = True):
        if feel < 2 or feel % 2:
            raise ValueError("body_planner.feel counts cos and sin of every joint: an even number")
        self.A, self.n, self.dev, self.feel = int(action_dim), int(n), device, int(feel)
        self.birth, self.goal_steps, self.explore = int(birth), int(goal_steps), float(explore)
        self.search = dict(candidates=int(candidates), elite=max(2, int(candidates) // 8), iters=int(iters), horizon=int(horizon))
        self.learn_steps = int(learn_steps)                       # reader updates for every WM2 update
        self.rng = np.random.default_rng([int(seed), 77])
        with torch.random.fork_rng(devices=[]):                   # its birth must not shift the brain's own random numbers
            torch.manual_seed(int(seed) + 77)
            self.reader = SlotReader(slot_dim, self.feel).to(device)
        self.opt = torch.optim.Adam(self.reader.parameters(), lr)
        self.touch, self.skin, self.S, self.kept = int(touch), None, None, {}      # off: no second reader, no draw, nothing changes
        if self.touch >= 0:
            if self.touch < self.feel:
                raise ValueError(f"body_planner.touch {self.touch} is one of the {self.feel} posture columns")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) + 78)
                self.skin = SlotReader(slot_dim, 1).to(device)
            self.skin_opt, self.skin_rng = torch.optim.Adam(self.skin.parameters(), lr), np.random.default_rng([int(seed), 78])
            self.seen, self.touched = [], 0                       # (how touch-like it looked, was it one), before learning from it
        self.size, self.at, self.full = int(memory), 0, False
        self.Y = np.zeros((self.size, self.feel), np.float32)     # postures it has felt while following its own aims: its goals
        self.recent, self.Z, self.F = int(recent), None, None     # the last few training batches: slots and what was felt then
        self.lived = 0
        self.count = dict(planned=0, random=0, told=0, goals=0, learned=0)
        self.gaps = {"own": [], "told": []}                       # posture against goal when a goal's time is up (rad)
        self.start_gaps = {"own": [], "told": []}
        self.errors = []                                          # the reader on pairs it has not learned from yet (rad)
        self._fresh(range(self.n))

    # ---------------------------------------------------------------------------------------------- one stream's aim
    def _fresh(self, streams):
        if not hasattr(self, "goal"):
            self.goal = np.zeros((self.n, self.feel), np.float32)
            self.kind = ["random"] * self.n
            self.want = ["posture"] * self.n                      # what an aim is made of; "touch" only when an exam asks for it
            self.mu, self.left = np.zeros((self.n, self.A)), np.zeros(self.n, int)
            self.hold, self.hold_a = np.zeros(self.n, int), np.zeros((self.n, self.A))
            self.age, self.felt = np.zeros(self.n, int), np.zeros((self.n, self.feel), np.float32)
        for i in streams:
            self.left[i] = self.hold[i] = self.age[i] = 0
            self.mu[i] = 0.0

    def _pairs(self) -> int:
        return self.size if self.full else self.at

    def _choose(self, i: int):
        self.left[i], self.mu[i], self.hold[i] = self.goal_steps, 0.0, 0
        if self.lived < self.birth or self._pairs() < 256 or self.rng.random() < self.explore:
            self.kind[i] = "random"
            return
        self.kind[i], self.want[i] = "own", "posture"
        self.goal[i] = self.Y[int(self.rng.integers(self._pairs()))]
        self.count["goals"] += 1
        self.start_gaps["own"].append(float(angle_gap(self.felt[i], self.goal[i])))

    def _close(self, i: int):
        if self.kind[i] in self.gaps and self.left[i] <= 0 and self.want[i] == "posture":
            self.gaps[self.kind[i]].append(float(angle_gap(self.felt[i], self.goal[i])))

    # ---------------------------------------------------------------------------------------------- acting
    def act(self, core, state) -> np.ndarray:
        """[n, A] movements in [-1, 1] for the state every stream is in now."""
        for i in range(self.n):
            if self.left[i] <= 0 and self.kind[i] != "told":
                self._choose(i)
        out, aim = np.zeros((self.n, self.A), np.float32), [i for i in range(self.n) if self.kind[i] != "random"]
        for i in range(self.n):
            if self.kind[i] == "random":
                if self.hold[i] <= 0:
                    self.hold_a[i], self.hold[i] = self.rng.uniform(-1, 1, self.A), int(self.rng.integers(HOLD[0], HOLD[1] + 1))
                self.hold[i] -= 1
                out[i] = self.hold_a[i]
                self.count["random"] += 1
        for want, part in (("posture", [i for i in aim if self.want[i] == "posture"]), ("touch", [i for i in aim if self.want[i] == "touch"])):
            if not part:
                continue
            ix = torch.as_tensor(part, device=self.dev)
            read, goal = (self.reader, self.goal[part]) if want == "posture" else (TouchCost(self.skin), np.zeros((len(part), 1), np.float32))
            self.mu[part] = plan_held(core, read, {k: v[ix] for k, v in state.items()}, torch.as_tensor(goal, device=self.dev),
                                      self.mu[part], self.rng, **self.search)
        if aim:
            out[aim] = np.clip(self.mu[aim], -1, 1)
            self.count["planned"] += len(aim)
            self.count["told"] += sum(self.kind[i] == "told" for i in aim)
        self.left -= 1
        return out

    # ---------------------------------------------------------------------------------------------- living
    def observe(self, core, state, body: torch.Tensor, ended, told=None) -> None:
        """After every step: what it sees now (WM2's state), what it feels now ([n, >= feel]), which episodes just ended, and a told
        goal per stream (None = none; a posture, or the word "touch")."""
        feel = body[:, :self.feel].float()
        real = self._real(feel)                                   # a crashed step has no body reading: zeros are not a posture
        self.age += 1
        with torch.no_grad():                                     # how well it reads itself, before it ever learns from this moment
            slots = core.slots_of(state).float()
            read = self.reader(slots)
            looks = None if self.skin is None else self.skin(slots)[:, 0].cpu().numpy()
        hand = None if self.skin is None else body[:, self.touch].float().cpu().numpy() > 0.5
        read, felt, real = read.cpu().numpy(), feel.cpu().numpy(), real.cpu().numpy()
        self.felt = np.where(real[:, None], felt, self.felt)
        self.lived += self.n
        for i in range(self.n):
            if real[i] and self.age[i] > SETTLE:
                self.errors.append(float(angle_gap(read[i], felt[i])))
                if hand is not None:
                    self.seen.append((float(looks[i]), bool(hand[i])))
                    self.touched += int(hand[i])
                if self.kind[i] != "told":                        # where the evaluator sent it never becomes an aim of its own
                    self.Y[self.at] = felt[i]
                    self.at += 1
                    if self.at == self.size:
                        self.at, self.full = 0, True
        del self.errors[:-2000]
        if hand is not None:
            del self.seen[:-4000]
        for i in range(self.n):
            self._close(i)
            t = None if told is None else told[i]
            if ended[i]:
                if self.kind[i] == "told":                        # asked for the whole episode: read at its end
                    self.left[i] = 0
                    self._close(i)
                self.kind[i], self.want[i] = "random", "posture"
                self._fresh([i])
            elif isinstance(t, str):
                if t != "touch" or self.skin is None:
                    raise ValueError(f"told goal {t!r}: only \"touch\", and only with body_planner.touch set")
                if self.kind[i] != "told" or self.want[i] != "touch":
                    self.kind[i], self.want[i], self.mu[i], self.left[i] = "told", "touch", 0.0, 1 << 30
            elif t is not None:
                t = np.asarray(t, np.float32)
                if self.kind[i] != "told" or self.want[i] != "posture" or not np.array_equal(t, self.goal[i]):
                    self.want[i] = "posture"
                    self.kind[i], self.goal[i], self.mu[i], self.left[i] = "told", t, 0.0, 1 << 30
                    self.start_gaps["told"].append(float(angle_gap(self.felt[i], t)))
            elif self.kind[i] == "told":
                self._fresh([i])
                self.kind[i], self.want[i] = "random", "posture"

    def _real(self, feel: torch.Tensor) -> torch.Tensor:
        J = self.feel // 2
        return ((feel[..., :J] ** 2 + feel[..., J:] ** 2 - 1).abs() < 0.05).all(-1)

    def lesson(self, slots: torch.Tensor, body: torch.Tensor) -> None:
        """After every WM2 update: that batch's slots [B, T, K, D], as WM2 just saw them, and the body sense lived then [B, T, >= feel]."""
        z, y = slots[:, SETTLE:].flatten(0, 1).float(), body[:, SETTLE:, :self.feel].flatten(0, 1).float()
        ok = self._real(y)
        z, y = z[ok], y[ok]
        if self.skin is not None:
            t = (body[:, SETTLE:, self.touch].flatten()[ok] > 0.5).float()
            self.S = t if self.S is None else torch.cat([self.S, t])[-self.recent:]
        self.Z = z if self.Z is None else torch.cat([self.Z, z])[-self.recent:]
        self.F = y if self.F is None else torch.cat([self.F, y])[-self.recent:]
        if len(self.Z) < 64:
            return
        with torch.enable_grad():
            for _ in range(self.learn_steps):
                j = torch.as_tensor(self.rng.integers(0, len(self.Z), 256), device=self.dev)
                loss = ((self.reader(self.Z[j]) - self.F[j]) ** 2).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
            for _ in range(self.learn_steps if self.skin is not None else 0):
                j = torch.as_tensor(self.skin_rng.integers(0, len(self.Z), 256), device=self.dev)
                loss = nn.functional.binary_cross_entropy_with_logits(self.skin(self.Z[j])[:, 0], self.S[j])
                self.skin_opt.zero_grad(set_to_none=True)
                loss.backward()
                self.skin_opt.step()
        self.count["learned"] += self.learn_steps

    # ---------------------------------------------------------------------------------------------- the record, and the brain's save
    def stats(self, last: int = 40) -> dict:
        r = lambda x: round(float(np.mean(x[-last:])), 4) if x else None
        e = round(float(np.median(self.errors[-400:])), 4) if self.errors else None
        out = dict(self.count, lived=self.lived, reader_unseen_rad=e, own_start_rad=r(self.start_gaps["own"]),
                   own_end_rad=r(self.gaps["own"]), told_start_rad=r(self.start_gaps["told"]), told_end_rad=r(self.gaps["told"]))
        if self.skin is not None:                                 # moments its hand touched something; does a touch look like one (rank_score)
            a = rank_score(*zip(*self.seen)) if self.seen else None
            out.update(touched=self.touched, touch_seen=None if a is None else round(a, 4))
        return out

    def lines(self):
        return ["body planner: " + ", ".join(f"{k} {v}" for k, v in self.stats().items())]

    def state_dict(self) -> dict:
        y = np.concatenate([self.Y[self.at:], self.Y[:self.at]]) if self.full else self.Y[:self.at]         # oldest first
        d = {"reader": self.reader.state_dict(), "opt": self.opt.state_dict(), "lived": self.lived, "count": dict(self.count),
             "Y": torch.as_tensor(y.copy()), "feel": self.feel, **self.kept}
        if self.skin is not None:
            d.update(touch=self.touch, skin=self.skin.state_dict(), skin_opt=self.skin_opt.state_dict(), touched=self.touched)
        return d

    def load_state_dict(self, d: dict) -> None:
        if int(d["feel"]) != self.feel:
            raise ValueError(f"body planner: feel stored={d['feel']} live={self.feel}")
        if self.skin is not None and "skin" in d:                 # a brain saved before it had touch learns it from here on
            if int(d["touch"]) != self.touch:
                raise ValueError(f"body planner: touch stored={d['touch']} live={self.touch}")
            self.skin.load_state_dict(d["skin"])
            self.skin_opt.load_state_dict(d["skin_opt"])
            self.touched = int(d["touched"])
        elif "skin" in d:                                         # lived without the sense for a while: what it had learned is kept for later
            self.kept = {k: d[k] for k in ("touch", "skin", "skin_opt", "touched")}
        self.reader.load_state_dict(d["reader"])
        self.opt.load_state_dict(d["opt"])
        self.lived, self.count = int(d["lived"]), dict(self.count, **d["count"])
        y = d["Y"].cpu().numpy()[-self.size:]                     # the newest that fit
        self.Y[:len(y)] = y
        self.full, self.at = len(y) == self.size, len(y) % self.size


def from_config(cfg: dict, wm, wm_kind: str, discrete: bool, options: bool, action_dim: int, n: int, device, seed: int = 0,
                background: bool = False):
    """`body_planner:` in the config; None unless enabled. Refuses what it cannot do instead of quietly not acting."""
    c = dict((cfg or {}).get("body_planner") or {})
    if not c.get("enabled", False):
        return None
    for bad, why in ((wm_kind != "wm2", "needs world_model.kind wm2"), (discrete, "needs a body with joints (game.body)"),
                     (options, "needs skills_as_options off"), (background, "needs async_wm off: its reader learns beside WM2"),
                     (wm.proprio_dim < max(int(c.get("feel", 4)), int(c.get("touch", -1)) + 1), "needs the body sense (world_model.proprio)")):
        if bad:
            raise ValueError(f"body_planner {why}")
    return BodyPlanner(action_dim, n, device, slot_dim=wm.rssm.D, seed=seed, **c)
