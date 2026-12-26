"""The table with two lids (GOV-037 5.1's P5; GOV-038 3.13): a ball SkyBot has seen is covered, and only its own hand can uncover it.

The reach world, and in every second episode (`every`; 1 = always): after 10 to 20 moments two equal lids come down, one over the ball, one over the empty place
mirrored on the other side. A lid the hand meets lifts and stays off. The ball never moves (GOV-039 section 3: test worlds do not lie), and it can be felt only where it is.
So the two lids look the same, and which one is worth lifting can only be remembered.
`covered`, `lifted` ("ball" | "empty" | None: the first lid lifted) and `near` (the hand was already beside a lid when they came down) are evaluator truth, never told.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reach_world as R  # noqa: E402

LID, SIDE = 0.05, 0.10                                           # a lid's radius (m); the ball lies at least this far to one side
DOWN = (10, 20)                                                  # the moment the lids come down: drawn from here
NEAR = 0.10                                                      # the hand this close to either lid as they come down: not a choice


class LidWorld(R.ReachWorld):
    def __init__(self, seed: int = 0, every: int = 2, shown: bool = True, **kw):
        """shown False: everything happens but no lid is drawn (the ball stays in sight): what this brain can do when nothing has to be remembered."""
        base = R.XML
        lids = "".join(f'<body name="lid{n}" pos="0 0.25 {R.TABLE_Z}" mocap="true"><geom name="lid{n}" type="sphere" size="{LID}" rgba="0.35 0.3 0.55 0" '
                       f'contype="0" conaffinity="0"/></body>' for n in "AB")
        try:
            R.XML = base.replace('<camera name="eye"', lids + '<camera name="eye"')
            super().__init__(seed=seed, **kw)
        finally:
            R.XML = base
        self.glass, self._ball_lid = False, 0
        self.every, self.shown, self.lid = int(every), bool(shown), [self.model.geom(f"lid{n}").id for n in "AB"]
        self.when = np.random.default_rng([seed, 5])             # its own numbers; the balls are the reach world's but for those too near the middle
        self.lives, self.down, self.covered, self.lifted, self.near, self.off = 0, None, False, None, False, [False, False]

    def places(self):
        """(over the ball, over the empty place)."""
        b = self.target()
        return b, b * np.array([-1.0, 1.0])

    def hide_target(self):
        self.glass = True
        super().hide_target()

    def _show(self):
        under = self.shown and self.covered and not self.off[self._ball_lid]
        self.model.geom("ball").rgba[3] = 0.0 if self.glass or under else 1.0      # drawn under its lid, its shadow changed one pixel by one step
        for k, i in enumerate(self.lid):
            self.model.geom_rgba[i, 3] = float(self.shown and self.covered and not self.off[k])

    def reset(self, seed=None):
        self.lives += 1
        self.covered, self.lifted, self.near, self.off = False, None, False, [False, False]
        self.down = int(self.when.integers(*DOWN)) if self.lives % self.every == 0 else None
        self._show()
        out = super().reset(seed)
        while abs(self.target()[0]) < SIDE:                      # a ball in the middle would lie under both lids
            out = super().reset()
        a = int(self.when.integers(2))                           # which of the two is the ball's lid means nothing
        for k, p in zip((a, 1 - a), self.places()):
            self.data.mocap_pos[1 + k][:2] = p
        self._ball_lid = a
        self._mj.mj_forward(self.model, self.data)
        return self._obs(), out[1]

    def step(self, action):
        if self.down is not None and self.t + 1 >= self.down and not self.covered:
            self.covered = True
            self.near = self._beside()
            out = super().step(action)
            self.near = self.near or self._beside()              # it swept there in the very step they came down
            return out
        return super().step(action)

    def _beside(self) -> bool:
        return bool(min(np.linalg.norm(self.hand() - p) for p in self.places()) < NEAR)

    def _obs(self):
        if self.covered:
            for k in range(2):
                p = self.places()[0 if k == self._ball_lid else 1]
                if not self.off[k] and np.linalg.norm(self.hand() - p) <= R.TOUCH:
                    self.off[k] = True
                    self.lifted = self.lifted or ("ball" if k == self._ball_lid else "empty")
        self._show()
        return super()._obs()
