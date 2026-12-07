"""D0's watch world: SkyBot watches physical events through its own eyes, and its actions change nothing (GOV-035 stage D0;
owner 2026-12-06: "keep building D0"; first person only, ADR-015 item 6).

A gymnasium env that plays saved clips (tools/devworld/make_voe_dataset.py) one frame per decision, so SkyBot's world
model trains on what it sees exactly as in any game, through the same adapter (gym_pixels, gym_id
"watch_env:DevWorld-Watch-v0"). Like an infant watching a stage, it cannot act on the scene:
- one native action (do nothing), reward 0 always;
- an episode is one clip (40 frames). After the last frame it TERMINATES with info died False (never a death).

Modes (environment variables, so the game YAML stays one line):
- DEVWORLD_CLIPS = the .npz clip set;
- DEVWORLD_MODE = "train" (default): the POSSIBLE training clips, one drawn at random per reset seed (the adapter
  reseeds every reset); with no seed, in order;
- DEVWORLD_MODE = "probe": the held-out pairs in a fixed order: pair 0 possible, pair 0 impossible, pair 1 possible, ...
  `current` names the clip shown (evaluator truth for the probe, never an input).
"""
from __future__ import annotations

import os

import gymnasium as gym
import numpy as np

_CACHE: dict = {}


def _load(path: str, mode: str) -> dict:
    key = (path, mode)
    if key not in _CACHE:
        z = np.load(path, allow_pickle=False)
        if mode == "train":
            _CACHE[key] = {"frames": z["train_frames"], "event": z["train_event"]}
        else:
            pp, pi = z["probe_possible"], z["probe_impossible"]
            n = len(pp)
            frames = np.empty((2 * n,) + pp.shape[1:], np.uint8)
            frames[0::2], frames[1::2] = pp, pi
            ev = np.repeat(z["probe_event"], 2)
            var = np.array(["possible", "impossible"] * n)
            on = np.repeat(z["probe_onset"], 2)
            pair = np.repeat(np.arange(n), 2)
            _CACHE[key] = {"frames": frames, "event": ev, "variant": var, "onset": on, "pair": pair}
    return _CACHE[key]


class WatchEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode: str | None = None, clips: str | None = None, mode: str | None = None):
        self.path = clips or os.environ.get("DEVWORLD_CLIPS")
        if not self.path:
            raise ValueError("DevWorld-Watch needs DEVWORLD_CLIPS (the clip set .npz)")
        self.mode = mode or os.environ.get("DEVWORLD_MODE", "train")
        if self.mode not in ("train", "probe"):
            raise ValueError(f"DEVWORLD_MODE {self.mode!r}: train or probe")
        self.data = _load(self.path, self.mode)
        n, T, H, W, C = self.data["frames"].shape
        self.n, self.T = n, T
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(1)
        self.observation_space = gym.spaces.Box(0, 255, (H, W, C), np.uint8)
        self._order, self._k, self._clip, self._t = np.arange(n), -1, 0, 0
        self.current: dict = {}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.mode == "train" and seed is not None:
            self._order = np.random.default_rng(int(seed)).permutation(self.n)
            self._k = -1
        self._k = (self._k + 1) % self.n
        self._clip = int(self._order[self._k]) if self.mode == "train" else self._k
        self._t = 0
        d = self.data
        self.current = {"index": self._clip, "event": str(d["event"][self._clip])}
        if self.mode == "probe":
            self.current.update(variant=str(d["variant"][self._clip]), onset=int(d["onset"][self._clip]),
                                pair=int(d["pair"][self._clip]))
        return self._frame(), {}

    def _frame(self):
        return np.ascontiguousarray(self.data["frames"][self._clip, self._t])

    def step(self, action):
        self._t = min(self._t + 1, self.T - 1)
        done = self._t == self.T - 1
        return self._frame(), 0.0, done, False, ({"died": False, **self.current} if done else {})

    def render(self):
        return self._frame()


if "DevWorld-Watch-v0" not in gym.registry:
    gym.register(id="DevWorld-Watch-v0", entry_point=f"{__name__}:WatchEnv")
