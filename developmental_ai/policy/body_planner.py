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

`body_planner.touch_young` (default 0 = off; GOV-038 3.9.14-3.9.15): a touch reader that learned while WM2's eyes were still changing stays poor however long
it goes on learning; a newborn one does not. So after this many lessons a young one is born and learns beside it, from the same clips. After as many
again the two are compared on the newest moments, each read before anybody learned from it, and only those whose movement the touch reader did not
choose itself. The young one takes over if it tells touches better; if not it is let go. Either way another one is born, and one that never meets
touches enough to be compared is let go too, so none grows old waiting. Nothing else in the brain changes.
`touch_elder` (default false, tests only): the FIRST touch reader goes on learning after it was replaced, exactly as if it had not been; it never acts.

`body_planner.goals` (default "random" = step 3 as above; ASS-047 5.3): "progress" aims at postures round which WM2 has lately got BETTER at foreseeing what
happens (curiosity/wm_progress.py, the approved learnable-surprise drive, whose pay the loop hands over with every moment). The pay is averaged over
neighbouring postures and a place counts only when that average is above the average of all by more than luck explains, counted over goals pursued, not moments
(GOV-038 3.5). Nothing paying more: a random goal, as before; and one in five stays random movement for good. The controls: "level", the same pay with every
place's own mean made equal and its luck left where it was; "shuffled", the same pay slid to other moments.

The policy head does not act while this does, so its rows are not stored: PPO may only learn from what it chose itself.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

HOLD = (3, 12)                            # a random movement is held this many decisions (P-A's babbling)
SETTLE = 3                                # first moments of an episode the reader does not learn from
GOALS = ("random", "progress", "shuffled", "level")
LATELY, MENU, NEAR, BEST, DOUBT = 2048, 256, 100, 0.2, 2.0      # moments whose pay counts; postures considered; neighbours averaged; share of them counted as best; standard errors
PROOF, FROM, WAIT = 20, 0.5, 4            # to compare two touch readers: moments with a touch; from which share of the young one's age; ages it may wait for them


def _own_draws(device):
    """A birth seeds every generator: what the brain draws next, on the processor and on its card, must not be moved by it."""
    d = torch.device(device)
    return torch.random.fork_rng(devices=[torch.cuda.current_device() if d.index is None else d.index] if d.type == "cuda" else [])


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
    _, which, many = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(many) - (many - 1) / 2)[which]              # equal readings share their rank: a reader that says one thing always scores 0.5
    return float((rank[hit].sum() - p * (p + 1) / 2) / (p * n))


def worth(at, feel, pay, tries, near: int = NEAR, doubt: float = DOUBT):
    """How much more than the average moment the `near` lived moments closest to each posture in `at` paid, less `doubt` standard errors of that difference (the
    average has one too). Against zero instead, a drive that pays the same everywhere shuns the places where it is less certain (review, 2026-12-26). Moments of one goal pursued
    rise and fall together, so the error is counted over goals (`tries`), and a place known from fewer than 3 of them is worth -inf (play_goals.smooth)."""
    near = min(near, len(feel))
    ix = np.argpartition(((at[:, None] - feel[None]) ** 2).sum(-1), near - 1, axis=1)[:, :near]
    def known(p, t):                                              # (mean, its error squared, goals)
        _, g = np.unique(t, return_inverse=True)
        n, mean = g.max() + 1, p.mean()
        return mean, (np.bincount(g, p - mean) ** 2).sum() * n / max(1, n - 1) / len(p) ** 2, n
    out, (every, unsure, _) = np.full(len(at), -np.inf), known(pay, tries)
    for i, row in enumerate(ix):
        mean, e, n = known(pay[row], tries[row])
        if n >= 3:
            out[i] = mean - every - doubt * np.sqrt(e + unsure)
    return out


def levelled(feel, pay, near: int = NEAR):
    """The same pay with every place's own mean taken out and the mean of all put in: each moment keeps its luck where it happened, and no place pays more than another.
    A drive that only shuns places where the pay is uncertain steers by this as well as by the true pay."""
    near, f = min(near, len(feel)), np.asarray(feel, np.float32)
    ix = np.argpartition(((f[:, None] - f[None]) ** 2).sum(-1), near - 1, axis=1)[:, :near]
    return pay - pay[ix].mean(1) + pay.mean()


class BodyPlanner:
    def __init__(self, action_dim: int, n: int, device, slot_dim: int = 64, seed: int = 0, feel: int = 4, birth: int = 2000,
                 goal_steps: int = 25, explore: float = 0.2, candidates: int = 128, iters: int = 3, horizon: int = 8,
                 memory: int = 16384, recent: int = 4096, learn_steps: int = 4, lr: float = 1e-3, touch: int = -1, touch_young: int = 0, touch_elder: bool = False,
                 goals: str = None, enabled: bool = True):
        self.settings = {k: v for k, v in locals().items() if k not in ("self", "device")}      # as asked, under the names they are asked by (infra/whole_save.py same_settings)
        if feel < 2 or feel % 2:
            raise ValueError("body_planner.feel counts cos and sin of every joint: an even number")
        self.A, self.n, self.dev, self.feel = int(action_dim), int(n), device, int(feel)
        self.birth, self.goal_steps, self.explore = int(birth), int(goal_steps), float(explore)
        self.search = dict(candidates=int(candidates), elite=max(2, int(candidates) // 8), iters=int(iters), horizon=int(horizon))
        self.learn_steps = int(learn_steps)                       # reader updates for every WM2 update
        self.rng = np.random.default_rng([int(seed), 77])
        with _own_draws(device):                                  # its birth must not shift the brain's own random numbers
            torch.manual_seed(int(seed) + 77)
            self.reader = SlotReader(slot_dim, self.feel).to(device)
        self.opt = torch.optim.Adam(self.reader.parameters(), lr)
        self.touch, self.skin, self.S, self.kept = int(touch), None, None, {}      # off: no second reader, no draw, nothing changes
        if self.touch >= 0:
            if self.touch < self.feel:
                raise ValueError(f"body_planner.touch {self.touch} is one of the {self.feel} posture columns")
            with _own_draws(device):
                torch.manual_seed(int(seed) + 78)
                self.skin = SlotReader(slot_dim, 1).to(device)
            self.skin_opt, self.skin_rng = torch.optim.Adam(self.skin.parameters(), lr), np.random.default_rng([int(seed), 78])
            self.seen, self.touched = [], 0                       # (how touch-like it looked, was it one), before learning from it
        self.young_age, self.young, self.elder, self.seed, self.lr, self.slot_dim = int(touch_young), None, None, int(seed), float(lr), int(slot_dim)
        self.keep_elder, self.born, self.trial, self.trials = bool(touch_elder), 0, [], []      # trial: (old, young, was it a touch); trials: how each ended
        if self.young_age < 0 or (self.young_age and self.skin is None) or (self.keep_elder and not self.young_age):
            raise ValueError("body_planner.touch_young counts lessons and needs body_planner.touch; touch_elder needs touch_young")
        self.alone = 0                                            # lessons before the first young one: born together, the two would be the same age
        self.size, self.at, self.full = int(memory), 0, False
        self.Y = np.zeros((self.size, self.feel), np.float32)     # postures it has felt while following its own aims: its goals
        self.recent, self.Z, self.F = int(recent), None, None     # the last few training batches: slots and what was felt then
        if goals is not None and goals not in GOALS:
            raise ValueError(f"body_planner.goals must be one of {GOALS}, got {goals!r}")
        self.by_pay = goals not in (None, "random")
        self.goals, self.paid, self.aims = goals, [], []          # paid: (posture, pay, which goal was pursued), lately; aims: (when, posture chosen, was it the pay's choice)
        self.pursuit, self.pursuits = np.zeros(self.n, int), 0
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

    # ---------------------------------------------------------------------------------------------- the young touch reader
    def _bear(self):
        """A newborn touch reader, with random numbers of its own: nothing else in the brain is moved by its birth."""
        self.born += 1
        with _own_draws(self.dev):
            torch.manual_seed(self.seed + 78 + 1000 * self.born)
            net = SlotReader(self.slot_dim, 1).to(self.dev)
        self.young = {"net": net, "opt": torch.optim.Adam(net.parameters(), self.lr), "rng": np.random.default_rng([self.seed, 78, self.born]), "age": 0}
        self.trial = []

    def _compare(self):
        """Old enough, and touches enough to tell: the better reader of the newest touches stays, the other goes."""
        if self.young["age"] < self.young_age:
            return
        old, young, hit = zip(*self.trial) if self.trial else ((), (), ())
        a, b = rank_score(old, hit), rank_score(young, hit)
        if a is None or sum(hit) < PROOF:
            if self.young["age"] >= WAIT * self.young_age:        # it has grown old waiting for touches
                self._bear()
            return
        self.trials.append({"at": self.count["learned"] // self.learn_steps, "old": round(a, 4), "young": round(b, 4), "touches": int(sum(hit)),
                            "moments": len(hit), "took": bool(b > a)})
        if b > a:
            if self.keep_elder and self.elder is None:
                self.elder = {"net": self.skin, "opt": self.skin_opt, "rng": self.skin_rng}
            self.skin, self.skin_opt, self.skin_rng = (self.young[k] for k in ("net", "opt", "rng"))
        self._bear()

    def _pairs(self) -> int:
        return self.size if self.full else self.at

    def _paying(self):
        """A posture round which it has lately learned, or None when nothing pays."""
        if len(self.paid) < NEAR:
            return None
        feel, pay, tries = (np.array(x) for x in zip(*self.paid))
        if self.goals == "shuffled":                              # the same pay in the same order, at other moments
            pay = np.roll(pay, int(self.rng.integers(len(pay) // 10, len(pay) - len(pay) // 10)))
        elif self.goals == "level":
            pay = levelled(feel, pay)
        menu = self.Y[self.rng.integers(self._pairs(), size=MENU)]
        v = worth(menu, feel, pay, tries)
        best = np.argsort(-v, kind="stable")[:int(BEST * MENU)]
        best = best[v[best] > 0]
        return menu[best[int(self.rng.integers(len(best)))]].copy() if len(best) else None

    def _choose(self, i: int):
        self.left[i], self.mu[i], self.hold[i] = self.goal_steps, 0.0, 0
        self.pursuits += 1
        self.pursuit[i] = self.pursuits
        if self.lived < self.birth or self._pairs() < 256 or self.rng.random() < self.explore:
            self.kind[i] = "random"
            return
        self.kind[i], self.want[i] = "own", "posture"
        aim = self._paying() if self.by_pay else None
        self.goal[i] = self.Y[int(self.rng.integers(self._pairs()))] if aim is None else aim
        self.count["goals"] += 1
        if self.goals is not None:
            self.aims.append((int(self.lived), self.goal[i].tolist(), aim is not None))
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
    def observe(self, core, state, body: torch.Tensor, ended, told=None, pay=None) -> None:
        """After every step: what it sees now (WM2's state), what it feels now ([n, >= feel]), which episodes just ended, a told
        goal per stream (None = none; a posture, or the word "touch"), and how much better WM2 foresaw this moment than it used to ([n])."""
        if self.by_pay:
            if pay is None:
                raise ValueError(f"body_planner.goals {self.goals} needs the pay of every moment (curiosity.wm_progress)")
            pay = pay.float().cpu().numpy()
        feel = body[:, :self.feel].float()
        real = self._real(feel)                                   # a crashed step has no body reading: zeros are not a posture
        self.age += 1
        with torch.no_grad():                                     # how well it reads itself, before it ever learns from this moment
            slots = core.slots_of(state).float()
            read = self.reader(slots)
            looks = None if self.skin is None else self.skin(slots)[:, 0].cpu().numpy()
            fresh = self.young["net"](slots)[:, 0].cpu().numpy() if self.young and self.young["age"] >= FROM * self.young_age else None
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
                    if fresh is not None and not (self.kind[i] == "told" and self.want[i] == "touch"):      # where a reader steers, its own mistakes
                        self.trial.append((float(looks[i]), float(fresh[i]), bool(hand[i])))                # pile up: that would favour the young one
                if self.kind[i] != "told":                        # where the evaluator sent it never becomes an aim of its own
                    if self.by_pay and np.isfinite(pay[i]):       # not a number = the drive could not say (a fresh episode, a fresh copy), which is not zero
                        self.paid.append((felt[i].copy(), float(pay[i]), int(self.pursuit[i])))
                    self.Y[self.at] = felt[i]
                    self.at += 1
                    if self.at == self.size:
                        self.at, self.full = 0, True
        del self.errors[:-2000], self.paid[:-LATELY]
        if hand is not None:
            del self.seen[:-4000], self.trial[:-4000]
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
            if self.skin is not None:
                self._touch_steps(self.skin, self.skin_opt, self.skin_rng)
            for x in (self.young, self.elder):
                if x:
                    self._touch_steps(x["net"], x["opt"], x["rng"])
        self.count["learned"] += self.learn_steps
        if self.young:
            self.young["age"] += 1
            self._compare()
        elif self.young_age:
            self.alone += 1
            if self.alone >= self.young_age:
                self._bear()

    def _touch_steps(self, net, opt, rng):
        for _ in range(self.learn_steps):
            j = torch.as_tensor(rng.integers(0, len(self.Z), 256), device=self.dev)
            loss = nn.functional.binary_cross_entropy_with_logits(net(self.Z[j])[:, 0], self.S[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    # ---------------------------------------------------------------------------------------------- the record, and the brain's save
    def stats(self, last: int = 40) -> dict:
        r = lambda x: round(float(np.mean(x[-last:])), 4) if x else None
        e = round(float(np.median(self.errors[-400:])), 4) if self.errors else None
        out = dict(self.count, lived=self.lived, reader_unseen_rad=e, own_start_rad=r(self.start_gaps["own"]),
                   own_end_rad=r(self.gaps["own"]), told_start_rad=r(self.start_gaps["told"]), told_end_rad=r(self.gaps["told"]))
        if self.skin is not None:                                 # moments its hand touched something; does a touch look like one (rank_score)
            a = rank_score(*zip(*self.seen)) if self.seen else None
            out.update(touched=self.touched, touch_seen=None if a is None else round(a, 4))
        if self.young_age:                                        # comparisons made, how many the young one won, and how the last one stood
            t = self.trials[-1] if self.trials else {}
            out.update(young_tried=len(self.trials), young_took=sum(x["took"] for x in self.trials), last_old=t.get("old"), last_young=t.get("young"))
        if self.by_pay:                                # how many of its own goals the pay chose
            out.update(goals_by_pay=sum(a[2] for a in self.aims), pay_mean=None if not self.paid else round(float(np.mean([x[1] for x in self.paid])), 5))
        return out

    def lines(self):
        return ["body planner: " + ", ".join(f"{k} {v}" for k, v in self.stats().items())]

    def state_dict(self) -> dict:
        y = np.concatenate([self.Y[self.at:], self.Y[:self.at]]) if self.full else self.Y[:self.at]         # oldest first
        d = {"reader": self.reader.state_dict(), "opt": self.opt.state_dict(), "lived": self.lived, "count": dict(self.count),
             "Y": torch.as_tensor(y.copy()), "feel": self.feel, **({} if self.goals is None else {"aims": list(self.aims)}), **self.kept}
        if self.by_pay:
            d["paid"], d["pursuits"] = [(x[0].tolist(), x[1], x[2]) for x in self.paid], self.pursuits
        if self.skin is not None:
            d.update(touch=self.touch, skin=self.skin.state_dict(), skin_opt=self.skin_opt.state_dict(), touched=self.touched)
        if self.young_age:
            pack = lambda x: x and {"net": x["net"].state_dict(), "opt": x["opt"].state_dict(), "age": x.get("age", 0)}
            d["raising"] = {"young": pack(self.young), "elder": pack(self.elder), "born": self.born, "alone": self.alone, "trial": list(self.trial), "trials": list(self.trials)}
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
        w = d.get("raising")
        if w and self.young_age:
            self.born, self.alone, self.young = int(w["born"]), int(w["alone"]), None
            if w["young"]:
                self.born -= 1                                    # the same child again: its number names its random draws
                self._bear()
            self.elder = w["elder"] and {"net": SlotReader(self.slot_dim, 1).to(self.dev), "rng": np.random.default_rng([self.seed, 78])}
            if self.elder:
                self.elder["opt"] = torch.optim.Adam(self.elder["net"].parameters(), self.lr)
            for x, y in ((self.young, w["young"]), (self.elder, w["elder"])):
                if x:
                    x["net"].load_state_dict(y["net"])
                    x["opt"].load_state_dict(y["opt"])
                    x["age"] = int(y["age"])
            self.trial, self.trials = [tuple(x) for x in w["trial"]], list(w["trials"])
        elif w:
            self.kept["raising"] = w
        self.reader.load_state_dict(d["reader"])
        self.opt.load_state_dict(d["opt"])
        self.lived, self.count, self.aims = int(d["lived"]), dict(self.count, **d["count"]), [tuple(a) for a in d.get("aims", [])]
        if self.by_pay and "paid" in d:
            self.paid, self.pursuits = [(np.array(f, np.float32), p, t) for f, p, t in d["paid"]], int(d["pursuits"])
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
                     (c.get("goals") not in (None, "random") and not (((cfg or {}).get("curiosity") or {}).get("wm_progress") or {}).get("enabled", False),
                      "goals by pay need curiosity.wm_progress"),
                     (wm.proprio_dim < max(int(c.get("feel", 4)), int(c.get("touch", -1)) + 1), "needs the body sense (world_model.proprio)")):
        if bad:
            raise ValueError(f"body_planner {why}")
    return BodyPlanner(action_dim, n, device, slot_dim=wm.rssm.D, seed=seed, **c)
