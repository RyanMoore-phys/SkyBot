"""The cue T-maze, the smallest memory task (owner 2026-11-30: "approve the T-maze design, build it"; ASS-041).

A plain gymnasium env, run through the same harness as the ViZDoom reference scenarios (`ref_gym_adapter.RefGymAdapter`,
`probe.py tour`). Kept out of developmental_ai/: nothing live imports it. The score is a DIAGNOSTIC reward (ADR-011 clause 3).

    10 x 10 grid of 8-pixel cells (80 x 80 RGB; the adapter resizes it). Walls everywhere except a vertical corridor
    (x = 5, y = 2..6) and a horizontal arm (y = 1, x = 2..8). The agent starts at (5, 6), the corridor's foot; the two goal
    cells are the arm's ends, (2, 1) LEFT and (8, 1) RIGHT, drawn alike.
    CUE: the bottom wall row is RED or BLUE (random per episode) on the first CUE_FRAMES frame(s) (the reset frame only),
    then grey like every wall. `visible` keeps it on all episode (the control variant).
    RED -> LEFT, BLUE -> RIGHT. Reaching the matching end scores +1, the other end -1; either ends the episode (terminated)
    and that last frame lights the reached end GREEN (right) or RED (wrong), so a model that predicts frames has a reason
    to carry the cue. MAX_STEPS without reaching an end: truncated, score 0. No deaths (`info["died"]` is always False).
    Actions: 0 no-op, 1 up, 2 down, 3 left, 4 right; a move into a wall does nothing.

The delay: the cue is gone from step 1; the junction is 5 moves up, so at least 4 frames without the cue come before the
choice (sized 2026-11-30 so a random policy reaches an end in about 23 % of episodes, not 1.4 %: ASS-041). A policy that sees only the current frame cannot tell RED from BLUE at the junction (pixel-identical frames,
contract C of tests/environments/_cue_tmaze_smoke.py) and can at best score 0 on average; one with memory can score +1.
The cue is never reported in `info` before the episode ends (truth for the evaluator only, never an input).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

GRID, CELL = 10, 8
CUE_FRAMES = 1
MAX_STEPS = 60
START = (5, 6)
LEFT, RIGHT = (2, 1), (8, 1)
OPEN = {(5, y) for y in range(2, 7)} | {(x, 1) for x in range(2, 9)}
COLOR = {"bg": (20, 20, 30), "wall": (110, 110, 110), "agent": (240, 240, 240), "goal": (230, 210, 40),
         "red": (220, 40, 40), "blue": (50, 80, 230), "right": (60, 220, 80), "wrong": (200, 30, 30)}
MOVES = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
VARIANTS = ("hidden", "visible", "forced", "forced_visible")


class CueTMazeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, variant: str = "hidden", render_mode: str | None = None, wait: int = 0):
        if variant not in VARIANTS:
            raise ValueError(f"variant {variant!r} not in {VARIANTS}")
        # GOV-036 L5b (owner 2026-12-15, step 3: "a longer delay"): `wait` forced no-op steps at the corridor's foot
        # BEFORE the forced walk, so the cue (frame 1) is gone for wait + 4 frames before the choice. Forced variants
        # only; 0 = the maze exactly as before.
        if wait and variant not in ("forced", "forced_visible"):
            raise ValueError("wait needs a forced variant")
        self.wait = int(wait)
        self.variant = variant
        self.render_mode = render_mode
        self.action_space = gym.spaces.Discrete(5)
        self.observation_space = gym.spaces.Box(0, 255, (GRID * CELL, GRID * CELL, 3), dtype=np.uint8)
        self.cue = "red"
        self.agent = START
        self.t = 0
        self.outcome = None             # None | "right" | "wrong", drawn on the reached end in the last frame
        self._last = self._draw()

    # ---- picture ----------------------------------------------------------------------------------------------------
    def _draw(self) -> np.ndarray:
        img = np.empty((GRID * CELL, GRID * CELL, 3), np.uint8)
        img[:] = COLOR["wall"]

        def fill(c, col):
            img[c[1] * CELL:(c[1] + 1) * CELL, c[0] * CELL:(c[0] + 1) * CELL] = COLOR[col]
        for c in OPEN:
            fill(c, "bg")
        fill(LEFT, "goal")
        fill(RIGHT, "goal")
        if (self.variant in ("visible", "forced_visible") or (self.variant == "forced" and self.t == 1)
                or (self.variant == "hidden" and self.t < CUE_FRAMES)):
            for x in range(GRID):
                fill((x, GRID - 1), self.cue)
        fill(self.agent, self.outcome if self.outcome is not None else "agent")
        return img

    # ---- gym API ------------------------------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.cue = "red" if self.np_random.random() < 0.5 else "blue"
        self.agent, self.t, self.outcome = START, 0, None
        self._last = self._draw()
        return self._last, {}

    def step(self, action):
        a = int(action)
        if self.variant in ("forced", "forced_visible"):
            if self.t < self.wait:
                a = 0
            elif self.t < self.wait + 5:
                a = 1
            elif a in (3, 4):
                self.agent = LEFT if a == 3 else RIGHT
                a = 0
        if a in MOVES:
            nx, ny = self.agent[0] + MOVES[a][0], self.agent[1] + MOVES[a][1]
            if (nx, ny) in OPEN:
                self.agent = (nx, ny)
        self.t += 1
        r, terminated = 0.0, False
        if self.agent in (LEFT, RIGHT):
            correct = (self.agent == LEFT) == (self.cue == "red")
            r, terminated = (1.0 if correct else -1.0), True
            self.outcome = "right" if correct else "wrong"
        truncated = (not terminated) and self.t >= MAX_STEPS
        self._last = self._draw()
        info = {}
        if terminated or truncated:      # evaluator truth on the finished step only; never an input
            info = {"died": False, "cue": self.cue, "correct": None if truncated else bool(r > 0), "steps": self.t}
        return self._last, r, terminated, truncated, info

    def render(self):
        return self._last

    def close(self):
        pass


# Registered so the gym-pixels adapter can make it: gym_id "cue_tmaze_env:CueTMaze-<variant>-v0".
for _v in VARIANTS:
    _id = f"CueTMaze-{_v}-v0"
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=f"{__name__}:CueTMazeEnv", kwargs={"variant": _v})
# GOV-036 L5b longer delays: "CueTMaze-forced-w<W>-v0" / "CueTMaze-forced_visible-w<W>-v0" (W forced waits first).
WAITS = (10,)
for _v in ("forced", "forced_visible"):
    for _w in WAITS:
        _id = f"CueTMaze-{_v}-w{_w}-v0"
        if _id not in gym.registry:
            gym.register(id=_id, entry_point=f"{__name__}:CueTMazeEnv", kwargs={"variant": _v, "wait": _w})
