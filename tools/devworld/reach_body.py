"""The reach world as a body SkyBot's own loop can live in (GOV-037 5.6, A2).

`ReachWorld` is unchanged; this only speaks the loop's language (WP-16, the game template): first-person 64 x 64 pictures, two joint
targets in [-1, 1], one episode every 50 decisions. No buttons, no reflexes. `game.body_sense` (default false, as the reference learner
A1c had it: pixels only): cos and sin of both joints and their speed, in the first six places of the body vector. `game.exam_every: k`
(default 0): every k-th episode SkyBot is TOLD the posture that puts the hand on the target, as a feeling (`info["told_goal"]`). That is
the evaluator asking, for throwaway brains only; the other episodes stay its own. `game.touch` (default false; GOV-038 3.9): the skin of the hand,
1 while it meets the ball, in the seventh place. `game.exam: touch` (default posture): the exam only says "touch it"; where the ball is, it has
to see. `game.toys: lamps | rich` (default none; GOV-038 3.5, 3.11): the play world's lamps, which answer the hand; how long the hand was in each zone goes to the
return log, never to SkyBot. `game.world: {forearm, ball_rgb, table_rgb}` (default none; GOV-038 3.12): the same world with something changed; `game.place: rails`: another
world altogether (rail_world.py) with the same two controls and senses; `game.place: lids` (GOV-038 3.13): every second ball is covered by one of two lids that the hand can
lift (lid_world.py; `game.lids: {every, shown}`), and an exam says "touch" only once they are down. `game.ball: glass` (default seen): the ball is there and can be felt, but not seen (the control). The reward, minus the hand-to-target distance x `diagnostic_reward.native`, is a
DIAGNOSTIC (ADR-011 clause 3; core/diagnostic.py refuses it outside a diagnostic run) and never enters the continuing brain.

One JSON line per episode goes to `game.return_log`: the final distance (what A2 is judged on) and the share of joint actions at the
bound. That is evaluator truth, never an input.

The world lives on ONE thread of its own: a renderer's graphics context belongs to the thread that made it, and the loop steps its
worlds from a pool (the first run in the loop stalled on its first step, 2026-12-22). It is closed there too, also when it is only
dropped: a renderer collected on another thread waits forever for its own lock.
"""
import json
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import numpy as np

from developmental_ai.game_template.adapter_template import GameAdapterTemplate
from tools.devworld import reach_world as R
from tools.devworld.lid_world import LidWorld
from tools.devworld.rail_world import RailWorld
from tools.devworld.play_world import SECTORS, ZONES, PlayWorld
from tools.devworld.reach_world import ReachWorld


def _close(own, world):
    try:
        own.submit(world.close).result(timeout=10)
    except (RuntimeError, TimeoutError):     # the interpreter is going down and takes no new work: the system frees the context.
        world.renderer = None                # never close it from this thread, and never raise or wait here (a stuck job blocks the queue)
        _KEEP.append(world)
    own.shutdown(wait=False)


_KEEP = []                                   # worlds left for the system to free


def world_of(toys, seed: int) -> dict:
    """What the play world of this seed is: which lamp is where. The same for every stream, and for whoever reads the life afterwards."""
    if not toys:
        return {}
    return dict(toys=toys, lawful_side=1 if seed % 2 else -1, lawful_sector=int(np.random.default_rng([seed, 11]).integers(1, SECTORS - 1)))


class ReachBody(GameAdapterTemplate):
    GAME_NAME = "reach_body"

    def __init__(self, game, image_size=64, sensors_cfg=None, stream_index=0, seed=0, action_slots=None):
        super().__init__(dict(game or {}, controller=[{}]), image_size, sensors_cfg, stream_index, seed, None)
        self._own = ThreadPoolExecutor(1, thread_name_prefix=f"reach{stream_index}")
        toys = self.game_cfg.get("toys")
        kw = dict(seed=int(seed) * 1000 + int(stream_index), size=int(image_size), action_mode=str(self.game_cfg.get("action_mode", "target")))
        kw.update(self.game_cfg.get("world") or {})
        if self.game_cfg.get("place") == "lids":
            kw.update(self.game_cfg.get("lids") or {})
        kw.update(world_of(toys, int(self.game_cfg.get("world_seed", seed))))
        place = self.game_cfg.get("place", "table")
        if place not in ("table", "rails", "lids") or (place == "lids" and toys) or (place == "rails" and (toys or self.game_cfg.get("world") or self.game_cfg.get("ball", "seen") != "seen")):
            raise ValueError(f"place {place!r} (table|rails|lids); lids and lamps are not combined; the rails have no lamps, no ball and nothing to change")
        self.world, self._zones = self._own.submit(RailWorld if place == "rails" else LidWorld if place == "lids" else PlayWorld if toys else ReachWorld, **kw).result(), dict.fromkeys(ZONES, 0) if toys else None
        self._out_ep = 0
        self._closer = weakref.finalize(self, _close, self._own, self.world)      # runs once: at close(), or when dropped
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.world.action_dim,), np.float32)
        self._native_w = float((self.game_cfg.get("diagnostic_reward") or {}).get("native", 0.0))
        self._log = self.game_cfg.get("return_log")
        self._frame, self._a = None, np.zeros(self.world.action_dim, np.float32)
        self.episodes, self._ret, self._edge = 0, 0.0, 0
        self._info = {}
        self._skin, self._ask, ball = bool(self.game_cfg.get("touch", False)), self.game_cfg.get("exam", "posture"), self.game_cfg.get("ball", "seen")
        if self._ask not in ("posture", "touch") or ball not in ("seen", "glass") or (self._ask == "touch" and not self._skin):
            raise ValueError(f"exam {self._ask!r} (posture|touch, touch needs game.touch), ball {ball!r} (seen|glass)")
        if ball == "glass":
            self.world.hide_target()
        self._touches = 0
        self._sense, self._exam = bool(self.game_cfg.get("body_sense", False)), int(self.game_cfg.get("exam_every", 0) or 0)

    def _told(self):
        """The goal as a feeling in an exam episode, else None. Streams take their exams at different times."""
        if self._exam <= 0 or (self.episodes + self.stream_index) % self._exam != self._exam - 1:
            return None
        if getattr(self.world, "down", None) is not None and not self.world.covered:
            return None                                                    # the question comes when the ball is hidden, not while it lies open
        if self._ask == "touch":
            return "touch"
        q = R.ik(self.world.target(), self.world.forearm)
        return np.concatenate([np.cos(q), np.sin(q)]).astype(np.float32)

    def _proprio(self, world):
        v = super()._proprio(world)
        if self._sense:
            q, qd = self.world.data.qpos[:2], self.world.data.qvel[:2]
            v[:6] = np.concatenate([np.cos(q), np.sin(q), qd * 0.1])
        if self._skin:
            v[6] = float(self.world.touching())
        return v

    def _engine_reset(self, seed):
        # the loop resets with one fixed seed every time: re-seeding here would show the same target for life
        self._frame, self._info = self._own.submit(self.world.reset).result()
        self._ret, self._edge, self._out_ep, self._touches = 0.0, 0, 0, 0
        self._zones = dict.fromkeys(self._zones, 0) if self._zones is not None else None

    def _engine_advance(self, slot):
        self._frame, r, _, trunc, self._info = self._own.submit(self.world.step, self._a).result()
        self._ret += r
        self._r = r
        self._touches += int(self.world.touching())
        self._edge += int((np.abs(self._a) >= 0.96).sum())
        if self._zones is not None:
            self._zones[self._info["zone"]] += 1
        if not trunc:
            return {}
        told = self._told() is not None
        self.episodes += 1
        if self._log:
            os.makedirs(os.path.dirname(self._log) or ".", exist_ok=True)
            with open(self._log, "a") as f:
                f.write(json.dumps({"t": time.time(), "stream": self.stream_index, "episode": self.episodes, "steps": self.steps + 1,
                                    "return": self._ret, "final": self._info["dist"], "told": told, "reached": self._info["reached"],
                                    "touches": self._touches, "touching": bool(self.world.touching()),
                                    "edge": self._edge / (self.world.t * self._a.size), "out_of_range": self._out_ep,
                                    **({"lids": self.world.covered, "lifted": self.world.lifted, "near": bool(self.world.near)} if hasattr(self.world, "lifted") else {}),
                                    **({"zones": self._zones} if self._zones is not None else {})}) + "\n")
        return {"events": ["life_end"]}

    def _engine_frame(self):
        return self._frame

    def _engine_evaluator(self):                                       # RED: analysis only
        return {"episodes": self.episodes, "dist": self._info.get("dist")}

    def _engine_close(self):
        self._closer()

    def step(self, action):
        a = np.asarray(action, np.float32).reshape(-1)
        if a.size != self.world.action_dim:
            raise ValueError(f"the body has {self.world.action_dim} joints, got an action of {a.size}")
        self._out_ep += int((np.abs(a) > 1.0).sum())                    # a squashed head never does this: counted, then clipped
        self._a, self._r = np.clip(a, -1.0, 1.0), 0.0
        obs, _, te, tr, info = super().step(0)
        if self._exam > 0 and not te:
            info["told_goal"] = self._told()
        return obs, self._native_w * self._r, te, tr, info
