"""MiniGrid and Crafter as plain gymnasium pixel envs for the ladder (GOV-034 rungs R2b, R4b, R6; owner 2026-12-06:
"Meanwhile build the MiniGrid and Crafter adapters"). The SAME env for SkyBot (through ref_gym_adapter / gym_pixels, which
calls gym.make(gym_id, render_mode="rgb_array") and reads render()) and for the reference PPO (tools/reftest/ppo_ref.py,
`--env gym:<id>`), as vizdoom_scenario_env does for ViZDoom. Kept out of developmental_ai/: nothing live imports it.

Needs the packages in pylib_bench on PYTHONPATH (GOV-034 section 6: minigrid 3.1.0, crafter 1.8.3).

    Bench-MiniGrid-DoorKey-5x5-v0   pick up the key, open the door, reach the goal. 7 actions.
    Bench-MiniGrid-MemoryS7-v0      see an object in the start room, walk a corridor, choose the matching end. 7 actions.
    Bench-Crafter-v0                Crafter (Hafner 2021): open-ended survival, 22 achievements. 17 actions.

MiniGrid: the standard FIRST-PERSON view (7 x 7 cells, 8 px each: 56 x 56 x 3). The full-grid render would show the
Memory task's cue at every step and remove the memory demand. MiniGrid's own reward is 1 - 0.9 * steps / max_steps on
success, 0 otherwise. Success terminates (never a death: info["died"] False); the step limit truncates.

Crafter: 64 x 64 x 3, crafter's own reward (+1 per new achievement, +-0.1 per health point). Its single `done` is split
as SkyBot labels deaths:
- a death (crafter reports discount 0) TERMINATES with info["died"] True;
- the length limit (10,000 steps) TRUNCATES.

At an episode's end, info carries the achievements unlocked that episode (Crafter's score is built from these).
render() returns the current observation in every env, so SkyBot and the reference see the same pixels.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np


class MiniGridPixels(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, task: str = "DoorKey-5x5", render_mode: str | None = None, max_steps: int | None = None):
        from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper
        kw = {} if max_steps is None else {"max_steps": int(max_steps)}
        self.env = ImgObsWrapper(RGBImgPartialObsWrapper(gym.make(f"MiniGrid-{task}-v0", **kw), tile_size=8))
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(int(self.env.action_space.n))
        self.observation_space = self.env.observation_space
        self._last = np.zeros(self.observation_space.shape, np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o, _ = self.env.reset(seed=seed)
        self._last = np.ascontiguousarray(o, dtype=np.uint8)
        return self._last, {}

    def step(self, action):
        o, r, te, tr, _ = self.env.step(int(action))
        self._last = np.ascontiguousarray(o, dtype=np.uint8)
        info = {"died": False, "success": bool(te and r > 0)} if (te or tr) else {}
        return self._last, float(r), bool(te), bool(tr and not te), info

    def render(self):
        return self._last

    def close(self):
        self.env.close()


class CrafterPixels(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, render_mode: str | None = None, size: int = 64, length: int = 10000):
        import crafter
        self._crafter = crafter
        self.size, self.length = int(size), int(length)
        self.env = crafter.Env(size=(self.size, self.size), length=self.length)
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(int(self.env.action_space.n))
        self.observation_space = gym.spaces.Box(0, 255, (self.size, self.size, 3), np.uint8)
        self._last = np.zeros((self.size, self.size, 3), np.uint8)
        self._unlocked = set()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:          # crafter seeds its world at construction
            self.env = self._crafter.Env(size=(self.size, self.size), length=self.length, seed=int(seed))
        self._last = np.ascontiguousarray(self.env.reset(), dtype=np.uint8)
        self._unlocked = set()
        return self._last, {}

    def step(self, action):
        o, r, done, info = self.env.step(int(action))
        self._last = np.ascontiguousarray(o, dtype=np.uint8)
        for k, v in (info.get("achievements") or {}).items():
            if v:
                self._unlocked.add(k)
        died = bool(done and float(info.get("discount", 1.0)) == 0.0)
        out = {}
        if done:
            out = {"died": died, "achievements": sorted(self._unlocked)}
        return self._last, float(r), died, bool(done and not died), out

    def render(self):
        return self._last

    def close(self):
        pass


for _id, _kw in (("Bench-MiniGrid-DoorKey-5x5-v0", {"task": "DoorKey-5x5"}),
                 ("Bench-MiniGrid-MemoryS7-v0", {"task": "MemoryS7"})):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=f"{__name__}:MiniGridPixels", kwargs=_kw)
if "Bench-Crafter-v0" not in gym.registry:
    gym.register(id="Bench-Crafter-v0", entry_point=f"{__name__}:CrafterPixels")
