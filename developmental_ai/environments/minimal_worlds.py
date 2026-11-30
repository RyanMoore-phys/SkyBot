"""The simplest worlds: the ground floor of the curriculum (GOV-030 Phase 1, AF-01 and AF-02; owner 2026-11-11).

Owner: "starting SkyBot from the most simple environments (frame wise and object wise) imaginable with as minimal actions then
slowly and surely working the way up when prediction error reaches a low value." A game interface and nothing else, built on
`GameAdapterTemplate` exactly as WP-16 asks of a new game (files only, no learning module edited). It follows
`synthetic_game.py`'s pattern; the MiniGrid worlds (`noisy_tv_gridworld.py`, `law_worlds.py`) are a different, legacy family.

An 8 x 8 grid of 8-pixel cells, drawn as a 64 x 64 RGB picture (the template resizes it to the brain's square). Four buttons
(slot 1 up, 2 down, 3 left, 4 right) and slot 0, the no-op. No reward (the template pays 0.0) and no body sense. A life ends
when the WORLD says so ("died": a hazard, a chaser) or at its step limit ("life_end"). Everything else that happens (a push, a
door opening, a gift, a stuck spell) is written on the evaluator (RED) record only, as truth for the instruments, never as
an input: `event_now` names this step's happening, `events` counts them, and the positions of every object are given.

Worlds (`game.world`):
  L0  dot      the agent moves inside the border
      walls    plus interior walls that block it
      push     plus a block it can push when the cell beyond is free
      hazard   plus a red cell that ends the life (the world's death, not the brain's)
  L1  door     a switch opens a door in a wall for 30 steps; the far side is reachable only then
      chaser   a green thing steps toward the agent every second step; reaching it ends the life
      gift     stepping on a pad makes a gift appear elsewhere; reaching it picks it up
      stuck    for spells of 20 steps (2 % chance a step) the buttons do nothing (the helplessness truth)
      static   the right part of the picture is fresh noise every frame (the noisy-TV truth); the agent moves on the left
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from developmental_ai.game_template.adapter_template import GameAdapterTemplate

GRID, CELL = 8, 8
WORLDS = ("dot", "walls", "push", "hazard", "door", "chaser", "gift", "stuck", "static")
LEVEL = {"dot": 0, "walls": 0, "push": 0, "hazard": 0, "door": 1, "chaser": 1, "gift": 1, "stuck": 1, "static": 1}
COLOR = {"bg": (20, 20, 30), "wall": (110, 110, 110), "agent": (240, 240, 240), "block": (230, 140, 40),
         "hazard": (220, 40, 40), "switch": (230, 210, 40), "door": (60, 90, 230), "chaser": (60, 200, 80),
         "pad": (150, 60, 200), "gift": (60, 220, 220)}
MOVES = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
DOOR_STEPS, STUCK_STEPS, STUCK_P = 30, 20, 0.02
STATIC_X = 5                      # columns >= this are noise in `static`


class MinimalWorldAdapter(GameAdapterTemplate):
    GAME_NAME = "minimal"

    def __init__(self, game, image_size=128, sensors_cfg=None, stream_index=0, seed=0, action_slots=None):
        super().__init__(game, image_size, sensors_cfg, stream_index, seed, action_slots)
        self.kind = str(self.game_cfg.get("world", ""))
        if self.kind not in WORLDS:
            raise ValueError(f"game.world must be one of {WORLDS}, got {self.kind!r}")
        if len(self.controller) != 5:
            raise ValueError("a minimal world needs slot 0 plus four buttons")
        self.GAME_NAME = str(self.game_cfg.get("name", "minimal_" + self.kind))
        self.max_steps = int(self.game_cfg.get("max_episode_steps", 200))
        self._resets = 0
        self.counts: Dict[str, int] = {}
        self._noise = np.random.default_rng(int(seed) + 104729 * (int(stream_index) + 1))
        self._engine_reset(seed)

    # ---- layout ------------------------------------------------------------------------------------------------------
    def _engine_reset(self, seed: Optional[int]) -> None:
        self._resets += 1
        self.rng = np.random.default_rng((0 if seed is None else int(seed)) * 7919 + self._resets)
        self.walls = {(x, y) for x in range(GRID) for y in range(GRID) if x in (0, GRID - 1) or y in (0, GRID - 1)}
        self.block = self.hazard = self.switch = self.door = self.chaser = self.pad = self.gift = None
        self.gift_cell = None
        if self.kind == "walls":
            self.walls |= {(3, 2), (3, 3), (3, 4), (5, 4), (5, 5)}
        if self.kind == "push":
            self.block = (3, 3)
        if self.kind == "hazard":
            self.hazard = (5, 5)
        if self.kind == "door":
            self.walls |= {(4, y) for y in range(1, GRID - 1) if y != 3}
            self.door, self.switch = (4, 3), (2, 5)
        if self.kind == "chaser":
            self.chaser = (6, 6)
        if self.kind == "gift":
            self.pad, self.gift_cell = (2, 6), (6, 2)
        if self.kind == "static":
            self.walls |= {(STATIC_X - 1, y) for y in range(1, GRID - 1)}
        free = [(x, y) for x in range(1, 4) for y in range(1, GRID - 1)
                if (x, y) not in self.walls and (x, y) not in (self.block, self.hazard, self.switch, self.pad)]
        self.agent = free[int(self.rng.integers(len(free)))]
        self.start = self.agent
        self.door_timer = 0
        self.stuck_left = 0
        self.life_steps = 0                 # per life (the template's own self.steps counts every step)
        self.event_now = ""

    # ---- dynamics ----------------------------------------------------------------------------------------------------
    def _blocked(self, c: Tuple[int, int]) -> bool:
        return c in self.walls or (c == self.door and self.door_timer <= 0)

    def _count(self, name: str) -> None:
        self.event_now = name
        self.counts[name] = self.counts.get(name, 0) + 1

    def _engine_advance(self, slot: int) -> Dict[str, Any]:
        self.event_now = ""
        self.life_steps += 1
        events = []
        if self.kind == "stuck":
            if self.stuck_left > 0:
                self.stuck_left -= 1
                if self.stuck_left == 0:
                    self._count("stuck_off")
            elif self.rng.random() < STUCK_P:
                self.stuck_left = STUCK_STEPS
                self._count("stuck_on")
        if slot in MOVES and self.stuck_left == 0:
            dx, dy = MOVES[slot]
            t = (self.agent[0] + dx, self.agent[1] + dy)
            if t == self.block:
                t2 = (t[0] + dx, t[1] + dy)
                if not self._blocked(t2) and t2 not in (self.hazard, self.switch):
                    self.block, self.agent = t2, t
                    self._count("push")
            elif not self._blocked(t):
                self.agent = t
        if self.door_timer > 0:
            self.door_timer -= 1
            if self.door_timer == 0:
                self._count("door_close")
        if self.switch is not None and self.agent == self.switch and self.door_timer == 0:
            self.door_timer = DOOR_STEPS
            self._count("door_open")
        if self.pad is not None and self.agent == self.pad and self.gift is None:
            self.gift = self.gift_cell
            self._count("gift_appears")
        if self.gift is not None and self.agent == self.gift:
            self.gift = None
            self._count("pickup")
        if self.chaser is not None and self.life_steps % 2 == 0:
            cx, cy = self.chaser
            ax, ay = self.agent
            for c in sorted(((cx + (ax > cx) - (ax < cx), cy), (cx, cy + (ay > cy) - (ay < cy))),
                            key=lambda p: abs(p[0] - ax) + abs(p[1] - ay)):
                if not self._blocked(c):
                    self.chaser = c
                    break
        if (self.hazard is not None and self.agent == self.hazard) or (self.chaser is not None and self.chaser == self.agent):
            self._count("died")
            events.append("died")
        elif self.life_steps >= self.max_steps:
            events.append("life_end")
        return {"events": events}

    # ---- picture and truth -------------------------------------------------------------------------------------------
    def _engine_frame(self) -> np.ndarray:
        img = np.empty((GRID * CELL, GRID * CELL, 3), np.uint8)
        img[:] = COLOR["bg"]

        def fill(c, col):
            if c is not None:
                img[c[1] * CELL:(c[1] + 1) * CELL, c[0] * CELL:(c[0] + 1) * CELL] = COLOR[col]
        for w in self.walls:
            fill(w, "wall")
        if self.door is not None and self.door_timer <= 0:
            fill(self.door, "door")
        for c, col in ((self.hazard, "hazard"), (self.switch, "switch"), (self.pad, "pad"), (self.gift, "gift"),
                       (self.block, "block"), (self.chaser, "chaser"), (self.agent, "agent")):
            fill(c, col)
        if self.kind == "static":
            img[CELL:(GRID - 1) * CELL, STATIC_X * CELL:(GRID - 1) * CELL] = self._noise.integers(
                0, 256, ((GRID - 2) * CELL, (GRID - 1 - STATIC_X) * CELL, 3), dtype=np.uint8)
        return img

    def _engine_evaluator(self) -> Dict[str, Any]:       # RED: analysis only, never an input
        return {"world": self.kind, "level": LEVEL[self.kind], "agent": list(self.agent), "start": list(self.start),
                "block": None if self.block is None else list(self.block),
                "chaser": None if self.chaser is None else list(self.chaser),
                "gift": None if self.gift is None else list(self.gift), "door_open": self.door_timer > 0,
                "stuck": self.stuck_left > 0, "event_now": self.event_now, "events": dict(self.counts), "life_steps": self.life_steps}

    def _engine_close(self) -> None:
        pass
